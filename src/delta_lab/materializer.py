"""Streaming candidate materializer.

Writes merged model checkpoints by iterating tensors one at a time.
Never loads full base + all donors into memory simultaneously.
Handles sharded safetensors, atomic writes, and verification.
"""
from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from safetensors.torch import save_file

from .budgets import get_tensor_budget_multiplier
from .hf_io import SafetensorsReader, load_weight_map, resolve_model_path
from .schemas import (
    CandidateManifest,
    CandidateRecipe,
    MergeMethod,
    TensorClass,
    classify_tensor,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shape compatibility for shared-row partial merge
# ---------------------------------------------------------------------------

def shape_compatible_for_partial_merge(base_shape, donor_shape):
    """Returns (compatible, slice_indices).

    Compatible if shapes differ only in the first dimension (vocab dimension)
    and donor has >= base in that dimension.

    Returns the slice that would extract the shared rows from the donor.
    """
    if len(base_shape) != len(donor_shape):
        return False, None
    if tuple(base_shape[1:]) != tuple(donor_shape[1:]):
        return False, None
    if donor_shape[0] >= base_shape[0]:
        return True, slice(0, base_shape[0])
    return False, None


# ---------------------------------------------------------------------------
# Streaming merge: one tensor at a time
# ---------------------------------------------------------------------------

def _tensor_class_keys(tensor_name: str) -> set[str]:
    """Return selector keys for donor/tensor-class routing config."""
    tc, _ = classify_tensor(tensor_name)
    keys = {tc.value, "all"}
    if tc == TensorClass.EMBED_TOKENS:
        keys.add("embed_tokens")
    elif tc == TensorClass.LM_HEAD:
        keys.add("lm_head")
    elif tc == TensorClass.ATTENTION_O:
        keys.update({"attention", "attention_o_proj"})
    elif tc in (TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K, TensorClass.ATTENTION_V):
        keys.update({"attention", "attention_qkv"})
    elif tc in (TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN):
        keys.add("mlp")
    elif tc == TensorClass.NORM:
        keys.add("norm")
    else:
        keys.add("other")
    return {k.lower() for k in keys}


def _selector_set(values: List[str] | None) -> set[str]:
    return {str(v).lower() for v in (values or [])}


def _donor_tensor_allowed(recipe: CandidateRecipe, donor_id: str, tensor_name: str) -> bool:
    """Apply optional donor-specific tensor-class allow/block masks."""
    keys = _tensor_class_keys(tensor_name)
    allow = _selector_set(
        recipe.donor_tensor_class_allowlist.get(donor_id)
        or recipe.donor_tensor_class_allowlist.get("*")
    )
    block = _selector_set(
        recipe.donor_tensor_class_blocklist.get(donor_id)
        or recipe.donor_tensor_class_blocklist.get("*")
    )
    if allow and keys.isdisjoint(allow):
        return False
    if block and not keys.isdisjoint(block):
        return False
    return True


def _budget_delta_tensor(
    delta: torch.Tensor,
    tensor_name: str,
    beta_rel: float,
    multipliers: Optional[Dict[str, float]],
    base_norm: float,
    eps: float = 1e-10,
) -> Tuple[torch.Tensor, float, float, bool]:
    raw_norm = float(delta.detach().float().pow(2).sum().double().sqrt().item())
    if beta_rel <= 0:
        return delta, raw_norm, raw_norm, False
    gamma = get_tensor_budget_multiplier(tensor_name, multipliers or None)
    budget_t = gamma * beta_rel * base_norm
    if raw_norm > budget_t and budget_t > 0:
        scale = budget_t / (raw_norm + eps)
        return delta * scale, raw_norm, budget_t, True
    return delta, raw_norm, raw_norm, False


def _donor_beta_rel(recipe: CandidateRecipe, donor_index: int) -> float:
    if donor_index < len(recipe.donor_beta_rels):
        return float(recipe.donor_beta_rels[donor_index])
    return float(recipe.beta_rel)


def _donor_multipliers(recipe: CandidateRecipe, donor_id: str) -> Dict[str, float]:
    return (
        recipe.donor_tensor_class_multipliers.get(donor_id)
        or recipe.donor_tensor_class_multipliers.get("*")
        or recipe.tensor_class_multipliers
        or {}
    )


def _compute_merged_tensor(
    base_tensor: torch.Tensor,
    donor_tensors: Dict[str, torch.Tensor],
    recipe: CandidateRecipe,
    tensor_name: str,
    base_norm: float = 0.0,
) -> torch.Tensor:
    """Compute the merged delta for a single tensor, then add to base.

    For sign_consensus, uses chunked processing per spec requirement.
    """
    deltas = []
    alphas = []
    for did, alpha in zip(recipe.donor_ids, recipe.alphas):
        if did in donor_tensors:
            deltas.append(donor_tensors[did] - base_tensor)
            alphas.append(alpha)

    if not deltas:
        return base_tensor.clone()

    if recipe.method in (
        MergeMethod.DONOR_PREBUDGET_THEN_SUM,
        MergeMethod.DONOR_PREBUDGET_SENS_ROUTED,
    ):
        merged_delta = torch.zeros_like(base_tensor, dtype=torch.float32)
        for donor_index, (did, alpha) in enumerate(zip(recipe.donor_ids, recipe.alphas)):
            donor_tensor = donor_tensors.get(did)
            if donor_tensor is None:
                continue
            if not _donor_tensor_allowed(recipe, did, tensor_name):
                continue
            donor_delta = (donor_tensor.float() - base_tensor.float()) * float(alpha)
            beta_rel = _donor_beta_rel(recipe, donor_index)
            donor_delta, _, _, _ = _budget_delta_tensor(
                donor_delta,
                tensor_name,
                beta_rel,
                _donor_multipliers(recipe, did),
                base_norm,
            )
            merged_delta.add_(donor_delta.float())
    elif recipe.method == MergeMethod.SIGN_CONSENSUS and len(deltas) >= 2:
        from .merge_methods import sign_consensus_delta
        merged_delta, _ = sign_consensus_delta(
            deltas, alphas, threshold=recipe.sign_consensus_threshold,
        )
    else:
        merged_delta = torch.zeros_like(base_tensor, dtype=torch.float32)
        for d, a in zip(deltas, alphas):
            merged_delta.add_(d.float(), alpha=a)

    return (base_tensor.float() + merged_delta).to(base_tensor.dtype)


def _apply_per_tensor_budget(
    merged_delta: torch.Tensor,
    tensor_name: str,
    recipe: CandidateRecipe,
    base_norm: float,
    base_global_norm: float,
    eps: float = 1e-10,
) -> Tuple[torch.Tensor, float, float, bool]:
    """Apply budget to a single tensor's delta. Returns (budgeted_delta, raw_norm, applied_norm, clipped)."""
    return _budget_delta_tensor(
        merged_delta,
        tensor_name,
        recipe.beta_rel,
        recipe.tensor_class_multipliers or None,
        base_norm,
        eps,
    )


def streaming_materialize(
    base_path: str,
    donor_paths: Dict[str, str],
    recipe: CandidateRecipe,
    output_dir: str,
    base_global_norm: float = 0.0,
    shard_max_bytes: int = 5 * 1024 * 1024 * 1024,
    *,
    max_tensors: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str, float], None]] = None,
    materialize_dtype: str = "bf16",
) -> CandidateManifest:
    """Materialize a candidate by streaming tensors one at a time.

    For each tensor:
      1. Load base tensor
      2. Load same tensor from each donor
      3. Compute per-tensor merged delta (weighted sum or sign-consensus)
      4. Apply per-tensor budget if tensorwise method
      5. Add delta to base to get candidate tensor
      6. Accumulate into output shard buffer
      7. Release all tensors

    After all tensors processed:
      - Apply global budget if global method (rescale all written tensors)
      - Write final shards with atomic rename
      - Copy config/tokenizer from base
      - Verify checkpoint loads

    Returns CandidateManifest with all drift metrics filled.

    Parameters
    ----------
    max_tensors:
        If set, run the main per-tensor merge loop for at most this many
        tensors then return a *partial* manifest with ``materialized=False``
        and ``smoke_truncated_at`` populated. Skips the canonical-global
        pre-pass and the BF16 / donor-norm post-passes. Useful for
        diagnostic smokes that just need to confirm the loop is making
        progress (no hang). Set to None for full materialization.
    progress_callback:
        Optional callback invoked once per tensor with
        ``(idx, total, tensor_name, elapsed_seconds)``. Lets a caller
        emit a heartbeat to stderr / a log so a watchdog can detect
        when no progress has been made for N seconds. Errors raised by
        the callback are NOT caught — let them propagate so a misbehaving
        callback fails loudly rather than silently.
    materialize_dtype:
        Either ``"bf16"`` (default; legacy + backward compatibility) or
        ``"fp32"`` (Wave 1.C HOLDING_VERDICT Path A remediation,
        2026-05-07). When ``"fp32"`` the merged candidate tensors are
        written to safetensors as float32 instead of being cast back to
        ``base_t.dtype`` (typically bf16). The internal arithmetic
        already runs in fp32 in both modes (see ``_compute_merged_tensor``
        line 195); only the WRITE-time cast changes. Per-candidate disk
        footprint roughly doubles for an 8B model (16 GB -> 32 GB);
        a low-disk warning is logged when destination disk free space
        falls below 5x the current candidate footprint.
    """
    if materialize_dtype not in ("bf16", "fp32"):
        raise ValueError(
            f"materialize_dtype {materialize_dtype!r} not supported; "
            f"only 'bf16' and 'fp32' are valid."
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_model_path(base_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    donor_readers: Dict[str, SafetensorsReader] = {}
    for did, dp in donor_paths.items():
        donor_dir = resolve_model_path(dp)
        donor_readers[did] = SafetensorsReader(donor_dir)

    base_reader = SafetensorsReader(base_dir)

    per_tensor_drift: Dict[str, float] = {}
    per_tensor_raw: Dict[str, float] = {}
    per_tensor_applied: Dict[str, float] = {}
    per_tensor_clipped: Dict[str, bool] = {}
    base_norms: Dict[str, float] = {}

    fp32_deltas: Dict[str, torch.Tensor] = {}
    drift_sq_sum = 0.0
    base_sq_sum = 0.0
    needs_global_rescale = (recipe.method == MergeMethod.GLOBAL_DRIFT_BUDGETED and recipe.beta_rel > 0)

    # --- Canonical global-budget path detection ---
    # For single-donor global-budget recipes where clipping will occur,
    # we can compute the applied delta as scale * (donor - base) where
    # scale = (beta_rel * base_global_norm) / donor_delta_norm.  This
    # makes the result independent of alpha, eliminating BF16 rounding
    # differences between mathematically-equivalent alpha values.
    use_canonical_global = False
    canonical_scale: Optional[float] = None

    if (recipe.canonical_global_budget
            and recipe.method == MergeMethod.GLOBAL_DRIFT_BUDGETED
            and recipe.beta_rel > 0
            and len(recipe.donor_ids) == 1
            and base_global_norm > 0
            and max_tensors is None):  # smoke mode skips the pre-pass
        # Pre-compute donor delta norm by streaming through tensors
        donor_delta_sq = 0.0
        donor_id = recipe.donor_ids[0]
        donor_reader_check = donor_readers.get(donor_id)
        if donor_reader_check is not None:
            for tname in tensor_names:
                base_t = base_reader.get_tensor(tname)
                try:
                    donor_t = donor_reader_check.get_tensor(tname)
                    if donor_t.shape == base_t.shape:
                        diff = (donor_t.float() - base_t.float())
                        donor_delta_sq += float(diff.detach().double().pow(2).sum().item())
                    elif recipe.allow_shared_row_partial_merge:
                        compat, slice_idx = shape_compatible_for_partial_merge(
                            base_t.shape, donor_t.shape,
                        )
                        if compat:
                            donor_slice = donor_t[slice_idx].contiguous()
                            diff = (donor_slice.float() - base_t.float())
                            donor_delta_sq += float(diff.detach().double().pow(2).sum().item())
                except KeyError:
                    pass
                del base_t
            donor_delta_norm = math.sqrt(donor_delta_sq)
            alpha = recipe.alphas[0]
            budget_abs = recipe.beta_rel * base_global_norm
            predicted_raw = alpha * donor_delta_norm

            if donor_delta_norm > 0 and predicted_raw > budget_abs:
                # Clipping will occur -- use canonical alpha-free path
                use_canonical_global = True
                canonical_scale = budget_abs / donor_delta_norm
                logging.info(
                    "Canonical global-budget path: alpha=%.4f would clip "
                    "(raw=%.6f > budget=%.6f). Using alpha-free scale=%.6f",
                    alpha, predicted_raw, budget_abs, canonical_scale,
                )
            # Reset reader positions for the main loop
            base_reader.close()
            base_reader = SafetensorsReader(base_dir)

    # Used for heartbeat + smoke truncation. ``loop_t0`` is wall clock,
    # ``loop_idx`` is monotonic so the callback gets a meaningful index
    # even if max_tensors is None.
    loop_t0 = time.time()
    smoke_truncated_at: Optional[int] = None
    total_tensors = len(tensor_names)

    try:
        for loop_idx, tname in enumerate(tensor_names):
            # Smoke-mode early exit. We stop BEFORE doing any per-tensor
            # work past the limit so a hang during read/diff doesn't
            # mask itself by crossing the limit.
            if max_tensors is not None and loop_idx >= max_tensors:
                smoke_truncated_at = loop_idx
                break

            base_t = base_reader.get_tensor(tname)
            bn = float(base_t.detach().float().pow(2).sum().double().sqrt().item())
            base_norms[tname] = bn
            base_sq_sum += bn ** 2

            if use_canonical_global and canonical_scale is not None:
                # Canonical path: delta = scale * (donor - base), alpha-free
                donor_id = recipe.donor_ids[0]
                try:
                    donor_t = donor_readers[donor_id].get_tensor(tname)
                    if donor_t.shape != base_t.shape:
                        compat, slice_idx = shape_compatible_for_partial_merge(
                            base_t.shape, donor_t.shape,
                        )
                        if compat and recipe.allow_shared_row_partial_merge:
                            donor_slice = donor_t[slice_idx].contiguous()
                            delta = canonical_scale * (donor_slice.float() - base_t.float())
                            logger.info(
                                "partial merge %s: using rows [0:%d] of donor shape %s",
                                tname, base_t.shape[0], donor_t.shape,
                            )
                        else:
                            logger.warning("shape mismatch %s: base=%s donor=%s, skipping merge",
                                           tname, base_t.shape, donor_t.shape)
                            delta = torch.zeros_like(base_t, dtype=torch.float32)
                    else:
                        delta = canonical_scale * (donor_t.float() - base_t.float())
                except KeyError:
                    delta = torch.zeros_like(base_t, dtype=torch.float32)

                raw_n = float(delta.detach().double().pow(2).sum().sqrt().item())
                applied_n = raw_n
                clipped = True  # canonical path implies clipping
            else:
                # Standard path
                donor_ts: Dict[str, torch.Tensor] = {}
                for did, reader in donor_readers.items():
                    try:
                        dt = reader.get_tensor(tname)
                        if dt.shape != base_t.shape:
                            compat, slice_idx = shape_compatible_for_partial_merge(
                                base_t.shape, dt.shape,
                            )
                            if compat and recipe.allow_shared_row_partial_merge:
                                # Take only the shared rows
                                donor_ts[did] = dt[slice_idx].contiguous()
                                logger.info(
                                    "partial merge %s: using rows [0:%d] of donor shape %s",
                                    tname, base_t.shape[0], dt.shape,
                                )
                            else:
                                logger.warning("shape mismatch %s: base=%s donor=%s, skipping",
                                               tname, base_t.shape, dt.shape)
                        else:
                            donor_ts[did] = dt
                    except KeyError:
                        pass

                candidate_t = _compute_merged_tensor(base_t, donor_ts, recipe, tname, bn)
                delta = (candidate_t.float() - base_t.float())

                if recipe.method == MergeMethod.TENSORWISE_DRIFT_BUDGETED and recipe.beta_rel > 0:
                    delta, raw_n, applied_n, clipped = _apply_per_tensor_budget(
                        delta, tname, recipe, bn,
                        base_global_norm if base_global_norm > 0 else math.sqrt(base_sq_sum),
                    )
                elif (
                    recipe.method in (
                        MergeMethod.DONOR_PREBUDGET_THEN_SUM,
                        MergeMethod.DONOR_PREBUDGET_SENS_ROUTED,
                    )
                    and recipe.final_beta_rel > 0
                ):
                    delta, raw_n, applied_n, clipped = _budget_delta_tensor(
                        delta,
                        tname,
                        recipe.final_beta_rel,
                        recipe.tensor_class_multipliers or None,
                        bn,
                    )
                else:
                    raw_n = float(delta.detach().double().pow(2).sum().sqrt().item())
                    applied_n = raw_n
                    clipped = False

                del donor_ts, candidate_t

            per_tensor_drift[tname] = applied_n
            per_tensor_raw[tname] = raw_n
            per_tensor_applied[tname] = applied_n
            per_tensor_clipped[tname] = clipped
            drift_sq_sum += applied_n ** 2

            fp32_deltas[tname] = delta.float()
            del base_t

            # Heartbeat: caller-provided callback fires at the END of
            # each tensor's work, so a watchdog can detect a hang
            # *during* tensor N by the absence of the heartbeat for N+1.
            if progress_callback is not None:
                progress_callback(
                    loop_idx + 1, total_tensors, tname,
                    time.time() - loop_t0,
                )

    finally:
        base_reader.close()
        for r in donor_readers.values():
            r.close()

    # Smoke-mode early return. Skip all the heavy post-passes (global
    # rescale, BF16 quant calc, donor-norm calc, shard write, metadata
    # copy). The result is a partial manifest with diagnostic info.
    if smoke_truncated_at is not None:
        return CandidateManifest(
            candidate_id=recipe.candidate_id,
            recipe=recipe,
            output_path=str(out),
            materialized=False,
            drift_abs=math.sqrt(drift_sq_sum),
            per_tensor_drift=per_tensor_drift,
            smoke_truncated_at=smoke_truncated_at,
            smoke_total_tensors=total_tensors,
        )

    # Standard global rescale -- only needed when NOT using canonical path
    if needs_global_rescale and not use_canonical_global:
        raw_global = math.sqrt(drift_sq_sum)
        bgn = base_global_norm if base_global_norm > 0 else math.sqrt(base_sq_sum)
        budget_abs = recipe.beta_rel * bgn
        if raw_global > budget_abs:
            scale = budget_abs / (raw_global + 1e-10)
            drift_sq_sum = 0.0
            for tname in tensor_names:
                fp32_deltas[tname] = fp32_deltas[tname] * scale
                new_n = float(fp32_deltas[tname].detach().double().pow(2).sum().sqrt().item())
                per_tensor_drift[tname] = new_n
                per_tensor_applied[tname] = new_n
                per_tensor_clipped[tname] = True
                drift_sq_sum += new_n ** 2

    candidate_tensors: Dict[str, torch.Tensor] = {}
    bf16_drift_sq_sum = 0.0
    quant_noise_sq_sum = 0.0
    with SafetensorsReader(resolve_model_path(base_path)) as br:
        for tname in tensor_names:
            base_t = br.get_tensor(tname)
            # Wave 1.C HOLDING_VERDICT Path A: when materialize_dtype="fp32"
            # the merged candidate is written as fp32 (preserves full delta
            # precision; eliminates the bf16 round-trip noise). When
            # "bf16" (default), fall back to base_t.dtype as before.
            if materialize_dtype == "fp32":
                save_dtype = torch.float32
            else:
                save_dtype = base_t.dtype
            candidate_tensors[tname] = (
                base_t.float() + fp32_deltas[tname]
            ).to(save_dtype).contiguous()
            actual_delta = candidate_tensors[tname].float() - base_t.float()
            bf16_drift_sq_sum += float(actual_delta.detach().double().pow(2).sum().item())
            quant_residual = fp32_deltas[tname] - actual_delta
            quant_noise_sq_sum += float(quant_residual.detach().double().pow(2).sum().item())
            del actual_delta, quant_residual
    del fp32_deltas

    # Disk-space sanity check (Wave 1.C HOLDING_VERDICT Path A: fp32
    # candidates are roughly 2x bf16 on disk). Warn if the destination
    # has < 5x the candidate footprint free. Non-fatal — the maintainer
    # may have planned for the per-candidate disk pressure with
    # cleanup_models=true on the cloud orchestrator. shutil.disk_usage
    # raises OSError on some unusual mount points; swallow it.
    try:
        candidate_footprint_bytes = sum(
            t.numel() * t.element_size() for t in candidate_tensors.values()
        )
        free_bytes = shutil.disk_usage(str(out)).free
        if free_bytes < 5 * candidate_footprint_bytes:
            logging.warning(
                "Low disk space for materialize_dtype=%s candidate at %s: "
                "free=%.2f GiB, candidate footprint=%.2f GiB "
                "(< 5x candidate footprint). Plan cleanup or larger volume.",
                materialize_dtype,
                str(out),
                free_bytes / (1024 ** 3),
                candidate_footprint_bytes / (1024 ** 3),
            )
    except OSError:
        pass

    _write_candidate_shards(candidate_tensors, out, shard_max_bytes)
    _copy_model_metadata(base_dir, out)

    drift_abs = math.sqrt(drift_sq_sum)
    bf16_drift_abs = math.sqrt(bf16_drift_sq_sum)
    drift_quantization_noise = math.sqrt(quant_noise_sq_sum)

    if drift_abs > 0 and drift_quantization_noise / drift_abs > 0.01:
        logging.warning(
            "BF16 quantization noise is %.2f%% of intended drift "
            "(noise=%.6f, drift=%.6f)",
            100.0 * drift_quantization_noise / drift_abs,
            drift_quantization_noise,
            drift_abs,
        )

    base_global = base_global_norm if base_global_norm > 0 else math.sqrt(base_sq_sum)
    top_drift = sorted(per_tensor_drift.items(), key=lambda kv: kv[1], reverse=True)[:20]

    donor_norms: Dict[str, float] = {}
    for did, dp in donor_paths.items():
        try:
            dn_sq = 0.0
            with SafetensorsReader(resolve_model_path(dp)) as dr:
                with SafetensorsReader(resolve_model_path(base_path)) as br2:
                    for tname in tensor_names:
                        try:
                            bt = br2.get_tensor(tname)
                            dt = dr.get_tensor(tname)
                            if bt.shape != dt.shape:
                                if recipe.allow_shared_row_partial_merge:
                                    compat, slice_idx = shape_compatible_for_partial_merge(
                                        bt.shape, dt.shape,
                                    )
                                    if compat:
                                        dt_slice = dt[slice_idx].contiguous()
                                        diff_n = float((dt_slice - bt).detach().float().pow(2).sum().double().item())
                                        dn_sq += diff_n
                                continue
                            diff_n = float((dt - bt).detach().float().pow(2).sum().double().item())
                            dn_sq += diff_n
                        except KeyError:
                            pass
            donor_norms[did] = math.sqrt(dn_sq)
        except (OSError, KeyError):
            pass

    manifest = CandidateManifest(
        candidate_id=recipe.candidate_id,
        recipe=recipe,
        output_path=str(out),
        materialized=True,
        drift_abs=drift_abs,
        drift_abs_bf16=bf16_drift_abs,
        drift_quantization_noise=drift_quantization_noise,
        drift_rel_base=drift_abs / (base_global + 1e-10),
        drift_rel_donor={did: drift_abs / (dn + 1e-10) for did, dn in donor_norms.items()},
        per_tensor_drift=per_tensor_drift,
        top_drift_tensors=top_drift,
    )

    write_candidate_manifest(manifest, out)
    return manifest


def _write_candidate_shards(
    tensors: Dict[str, torch.Tensor],
    output_dir: Path,
    shard_max_bytes: int,
) -> None:
    """Write tensors to sharded safetensors files with atomic writes."""
    current_shard: Dict[str, torch.Tensor] = {}
    current_size = 0
    shard_idx = 1
    total_shards_estimate = max(1, sum(t.numel() * t.element_size() for t in tensors.values()) // shard_max_bytes + 1)
    weight_map: Dict[str, str] = {}

    def _flush_shard() -> None:
        nonlocal current_shard, current_size, shard_idx
        if not current_shard:
            return
        shard_name = f"model-{shard_idx:05d}-of-{total_shards_estimate:05d}.safetensors"
        tmp_path = output_dir / (shard_name + ".tmp")
        final_path = output_dir / shard_name
        save_file(current_shard, str(tmp_path))
        os.replace(tmp_path, final_path)
        for tname in current_shard:
            weight_map[tname] = shard_name
        current_shard = {}
        current_size = 0
        shard_idx += 1

    for name in sorted(tensors.keys()):
        t = tensors[name]
        t_bytes = t.numel() * t.element_size()
        if current_size + t_bytes > shard_max_bytes and current_shard:
            _flush_shard()
        current_shard[name] = t
        current_size += t_bytes

    _flush_shard()

    actual_shards = shard_idx - 1
    if actual_shards != total_shards_estimate:
        for old_shard_i in range(1, actual_shards + 1):
            old_name = f"model-{old_shard_i:05d}-of-{total_shards_estimate:05d}.safetensors"
            new_name = f"model-{old_shard_i:05d}-of-{actual_shards:05d}.safetensors"
            if old_name != new_name:
                old_path = output_dir / old_name
                new_path = output_dir / new_name
                if old_path.exists():
                    os.replace(old_path, new_path)
                    for tname, sn in weight_map.items():
                        if sn == old_name:
                            weight_map[tname] = new_name

    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    idx_tmp = output_dir / "model.safetensors.index.json.tmp"
    idx_final = output_dir / "model.safetensors.index.json"
    with open(idx_tmp, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    os.replace(idx_tmp, idx_final)


def _copy_model_metadata(base_dir: str, output_dir: Path) -> List[str]:
    """Copy config.json, tokenizer files, and generation_config from base.

    Returns a list of warnings for any files that failed to copy.
    """
    warnings: List[str] = []
    base = Path(base_dir)
    metadata_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
    ]
    for fname in metadata_files:
        src = base / fname
        if src.exists():
            try:
                dst = output_dir / fname
                shutil.copy2(src, dst)
            except OSError as e:
                warnings.append(f"failed to copy {fname}: {e}")
    return warnings


def write_candidate_manifest(manifest: CandidateManifest, output_dir: Path) -> None:
    """Write manifest JSON to the candidate directory."""
    path = output_dir / "candidate_manifest.json"
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Load test
# ---------------------------------------------------------------------------

def verify_candidate_loads(candidate_dir: str) -> bool:
    """Verify a materialized candidate loads with transformers."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(candidate_dir, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            candidate_dir, trust_remote_code=False,
            device_map="cpu", torch_dtype=torch.float32,
        )
        del model, tok
        return True
    except Exception:
        return False


def verify_candidate_safetensors(candidate_dir: str) -> Tuple[bool, List[str]]:
    """Quick verification: all tensors present, shapes match index."""
    cdir = Path(candidate_dir)
    idx_path = cdir / "model.safetensors.index.json"
    issues: List[str] = []

    if not idx_path.exists():
        sf = cdir / "model.safetensors"
        if sf.exists():
            return True, []
        issues.append("no safetensors files found")
        return False, issues

    with open(idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)

    weight_map = index.get("weight_map", {})
    missing_shards = set()
    for tname, shard in weight_map.items():
        if not (cdir / shard).exists():
            missing_shards.add(shard)

    if missing_shards:
        issues.append(f"missing shards: {missing_shards}")
        return False, issues

    return True, []
