"""Delta Distiller — structural compression of donor deltas.

Provides primitives for compressing a donor-minus-base delta and a
registry-based dispatch surface for applying compression methods.

Compression primitives (generate_* functions):
  1. ``generate_topk_tensor_delta``     — keep top-k% of tensors by score
  2. ``generate_svd_truncated_delta``   — SVD truncation to rank r per tensor
  3. ``generate_class_only_delta``      — keep delta only on chosen TensorClasses

Dispatch registry (added 2026-05-06 refactor):
    APPLY_DISTILLER_METHODS -- dict mapping method name to handler callable.
    register_distiller_method(name) -- decorator to register a new handler.
    apply_distiller(state_dict, method, method_kwargs) -- top-level dispatch.

Five registered backends: topk_tensor, svd_truncation, class_only,
tsv_compress, dare. New backends register with a single decorator call --
no edits to apply_distiller needed.

All pipelines share the same flow:
    donor_delta_fp32 -> (compress) -> tensorwise budget -> candidate_bf16

Design choices:
  * No checkpoint write -- candidate is computed in-memory, metrics extracted,
    tensors dropped. Returns a stats dict; caller writes the manifest.
  * GPU when available -- single-tensor-on-device pipeline.
  * BF16-noise gating law benchmarked via drift_quantization_noise metric.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch

from .budgets import get_tensor_budget_multiplier
from .hf_io import SafetensorsReader, load_weight_map, resolve_model_path
from .schemas import TensorClass, classify_tensor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output of every distiller primitive
# ---------------------------------------------------------------------------


def _empty_stats() -> Dict[str, Any]:
    """Default stats dict; fields filled by the primitives."""
    return {
        # Drift bookkeeping (post-budget, intended fp32 norm)
        "drift_abs": 0.0,
        # Realized BF16 candidate drift (||candidate_bf16.float() - base.float()||_F)
        "drift_abs_bf16": 0.0,
        # ||intended_delta_fp32 - realized_bf16_delta||_F
        "drift_quantization_noise": 0.0,
        # Donor delta total norm (computed once)
        "donor_delta_norm": 0.0,
        # The compressed delta's norm BEFORE the tensorwise budget bound
        "compressed_delta_norm_pre_budget": 0.0,
        # Number of tensors kept (non-zero delta after compression)
        "n_tensors_kept": 0,
        "n_tensors_total": 0,
        # Per-tensor intended (fp32, post-budget) drift
        "per_tensor_drift": {},
        # Top-20 tensors by drift
        "top_drift_tensors": [],
        # Predicted recovery from the BF16-noise gating law
        # recovery_pred = max(0, 0.61 - 0.71 * bf16_noise_ratio)
        "predicted_recovery_law": None,
        # bf16_noise_ratio = drift_quantization_noise / drift_abs (== bf16_noise_pct/100)
        "bf16_noise_ratio": None,
        "base_global_norm": 0.0,
        # Compression-specific knob description (filled in by caller into recipe)
    }


def _compute_predicted_recovery(bf16_noise_ratio: Optional[float]) -> Optional[float]:
    """Linear gating law from the donor card (AstroSage, 2026-05-03):

        recovery <= max(0, 0.61 - 0.71 * bf16_noise_ratio)
    """
    if bf16_noise_ratio is None:
        return None
    return max(0.0, 0.61 - 0.71 * bf16_noise_ratio)


# ---------------------------------------------------------------------------
# Sensitivity-map loading
# ---------------------------------------------------------------------------


def load_h_t_map(sensitivity_map_path: str | Path) -> Dict[str, float]:
    """Load per-tensor H_t (sensitivity = A_t / R_t) from the JSON map.

    Returns ``{tensor_name: H_t}``. Tensors absent from the map (e.g. norm
    layers if the map didn't measure them) are treated as H_t = 0 by
    callers.
    """
    p = Path(sensitivity_map_path)
    with open(p, "r", encoding="utf-8") as f:
        sm = json.load(f)
    return dict(sm.get("H_t", {}))


# ---------------------------------------------------------------------------
# Common per-tensor helper
# ---------------------------------------------------------------------------


def _read_pair(reader_base: SafetensorsReader, reader_donor: SafetensorsReader,
               name: str, device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Load (base_fp32_on_device, donor_fp32_on_device) or None if unmergeable."""
    base_t = reader_base.get_tensor(name)
    try:
        donor_t = reader_donor.get_tensor(name)
    except KeyError:
        return None
    if donor_t.shape != base_t.shape:
        return None
    base_fp32 = base_t.to(device=device, dtype=torch.float32)
    donor_fp32 = donor_t.to(device=device, dtype=torch.float32)
    return base_fp32, donor_fp32


def _measure_bf16_drift(base_fp32: torch.Tensor,
                        budgeted_delta_fp32: torch.Tensor,
                        target_dtype: torch.dtype) -> Tuple[float, float, float]:
    """Build candidate, measure (intended_norm, bf16_norm, quant_noise) for one tensor.

    Returns a triple of squared sums (so the caller can accumulate without
    sqrting at every step). Each value is float64 to avoid loss in the sum.
    """
    candidate_dtype_fp32 = (base_fp32 + budgeted_delta_fp32).to(target_dtype).float()
    realized_delta = candidate_dtype_fp32 - base_fp32
    quant_residual = budgeted_delta_fp32 - realized_delta
    intended_sq = float(budgeted_delta_fp32.detach().double().pow(2).sum().item())
    bf16_sq = float(realized_delta.detach().double().pow(2).sum().item())
    quant_sq = float(quant_residual.detach().double().pow(2).sum().item())
    return intended_sq, bf16_sq, quant_sq


def _apply_tensorwise_budget(name: str,
                             delta_fp32: torch.Tensor,
                             base_norm: float,
                             beta_rel: float,
                             tensor_class_multipliers: Dict[str, float],
                             eps: float = 1e-10) -> Tuple[torch.Tensor, float]:
    """Apply gamma_class * beta_rel * ||base|| budget to a delta tensor.

    Returns (budgeted_delta, applied_norm).
    """
    raw_norm = float(delta_fp32.detach().double().pow(2).sum().sqrt().item())
    if beta_rel <= 0 or base_norm <= 0:
        return delta_fp32, raw_norm
    gamma = get_tensor_budget_multiplier(name, tensor_class_multipliers)
    budget_t = gamma * beta_rel * base_norm
    if raw_norm > budget_t and budget_t > 0:
        scale = budget_t / (raw_norm + eps)
        return delta_fp32 * scale, budget_t
    return delta_fp32, raw_norm


# ---------------------------------------------------------------------------
# Experiment 1 — Top-k tensor selection
# ---------------------------------------------------------------------------


def generate_topk_tensor_delta(
    base_path: str,
    donor_path: str,
    h_t_map: Dict[str, float],
    keep_percent: float,
    beta_rel: float,
    tensor_class_multipliers: Dict[str, float],
    target_dtype: torch.dtype = torch.bfloat16,
    base_global_norm: Optional[float] = None,
) -> Dict[str, Any]:
    """Keep top-``keep_percent``% of tensors by score H_t * ||donor_delta_t||.

    Score is per-tensor (one scalar per tensor, ranked across all tensors).
    Tensors below the percentile cutoff are zeroed; survivors get the full
    donor delta, then the standard tensorwise budget.

    Parameters
    ----------
    base_path, donor_path : str
        Local paths or HF repo ids.
    h_t_map : dict
        Per-tensor H_t (from sensitivity map). Missing tensors -> H_t = 0.
    keep_percent : float
        In [0, 100]. 100 means keep all tensors (== real donor at α=1.0
        through the budget).
    beta_rel, tensor_class_multipliers : ...
        Budget recipe — must match the AstroSage P_AstroSage_PD recipe at
        β=0.009 to be comparable to the existing manifests.
    target_dtype : torch.dtype
        Default bfloat16 (matches the AstroSage candidate pipeline).
    base_global_norm : optional float
        Pre-computed base global Frobenius norm. If None, this routine
        computes it as it iterates (one extra pass-through).

    Returns
    -------
    dict
        Stats dict (see ``_empty_stats``) plus
        ``"keep_percent": float``, ``"n_tensors_scored": int``,
        ``"score_threshold": float``, ``"kept_tensor_names": list``.
    """
    if not 0.0 <= keep_percent <= 100.0:
        raise ValueError(f"keep_percent must be in [0, 100]; got {keep_percent}")

    base_dir = resolve_model_path(base_path)
    donor_dir = resolve_model_path(donor_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")

    # --- pass 1: score every tensor (H_t * ||donor_delta_t||) ---
    scores: List[Tuple[str, float, float]] = []  # (name, score, donor_delta_norm)
    base_sq_sum = 0.0
    base_norms: Dict[str, float] = {}
    donor_norms: Dict[str, float] = {}

    with SafetensorsReader(base_dir) as br, SafetensorsReader(donor_dir) as dr:
        for name in tensor_names:
            pair = _read_pair(br, dr, name, device)
            if pair is None:
                # Treat as unmergeable -> not in score pool, score=0
                base_t = br.get_tensor(name)
                base_norm = float(base_t.float().double().pow(2).sum().sqrt().item())
                base_norms[name] = base_norm
                base_sq_sum += base_norm ** 2
                scores.append((name, 0.0, 0.0))
                continue
            base_fp32, donor_fp32 = pair
            base_norm = float(base_fp32.detach().double().pow(2).sum().sqrt().item())
            base_norms[name] = base_norm
            base_sq_sum += base_norm ** 2
            donor_delta = donor_fp32 - base_fp32
            donor_delta_norm = float(donor_delta.detach().double().pow(2).sum().sqrt().item())
            donor_norms[name] = donor_delta_norm
            h_t = float(h_t_map.get(name, 0.0))
            scores.append((name, h_t * donor_delta_norm, donor_delta_norm))
            del base_fp32, donor_fp32, donor_delta
            if cuda_ok:
                torch.cuda.empty_cache()

    if base_global_norm is None:
        base_global_norm = math.sqrt(base_sq_sum)

    # --- selection ---
    # Score across ALL tensors. If H_t is 0 for norm/lm_head, those
    # naturally fall to the bottom regardless of keep_percent (unless
    # H_t was unset for a class, in which case the percentile cutoff
    # may admit them on tie-breaking — that's fine, we just measure).
    scored_only = [(n, s, dn) for n, s, dn in scores]
    scored_only.sort(key=lambda kv: kv[1], reverse=True)

    n_total = len(scored_only)
    n_keep = int(round(n_total * keep_percent / 100.0))
    n_keep = max(1 if keep_percent > 0 else 0, min(n_keep, n_total))
    kept_names = {scored_only[i][0] for i in range(n_keep)}
    score_threshold = scored_only[n_keep - 1][1] if n_keep > 0 else float("inf")

    # --- pass 2: build candidate, measure drift ---
    return _materialise_compressed(
        base_dir=base_dir,
        donor_dir=donor_dir,
        weight_map=weight_map,
        compress_fn=lambda name, donor_delta: (
            donor_delta if name in kept_names else torch.zeros_like(donor_delta)
        ),
        beta_rel=beta_rel,
        tensor_class_multipliers=tensor_class_multipliers,
        base_global_norm=base_global_norm,
        base_norms=base_norms,
        donor_norms=donor_norms,
        target_dtype=target_dtype,
        extra_stats={
            "keep_percent": keep_percent,
            "n_tensors_scored": n_total,
            "score_threshold": score_threshold,
            "kept_tensor_names": sorted(kept_names),
            "n_kept": n_keep,
        },
    )


# ---------------------------------------------------------------------------
# Experiment 2 — SVD truncation
# ---------------------------------------------------------------------------


def generate_svd_truncated_delta(
    base_path: str,
    donor_path: str,
    rank: Optional[int],
    beta_rel: float,
    tensor_class_multipliers: Dict[str, float],
    target_dtype: torch.dtype = torch.bfloat16,
    base_global_norm: Optional[float] = None,
) -> Dict[str, Any]:
    """SVD-truncate the donor delta on every matrix-shaped tensor.

    Parameters
    ----------
    rank : int or None
        Rank to keep. If None, treats every matrix as full-rank
        (no truncation; equivalent to the real donor delta after the
        budget — useful as a sanity-check baseline).
    beta_rel, tensor_class_multipliers, target_dtype : ...
        Same role as in ``generate_topk_tensor_delta``.
    """
    base_dir = resolve_model_path(base_path)
    donor_dir = resolve_model_path(donor_path)
    weight_map = load_weight_map(base_dir)

    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")

    # Pre-compute base norms so we can apply the budget without an extra
    # full pass over the base.
    base_norms: Dict[str, float] = {}
    donor_norms: Dict[str, float] = {}
    base_sq_sum = 0.0
    with SafetensorsReader(base_dir) as br, SafetensorsReader(donor_dir) as dr:
        for name in sorted(weight_map.keys()):
            pair = _read_pair(br, dr, name, device)
            if pair is None:
                base_t = br.get_tensor(name)
                bn = float(base_t.float().double().pow(2).sum().sqrt().item())
                base_norms[name] = bn
                base_sq_sum += bn ** 2
                donor_norms[name] = 0.0
                continue
            base_fp32, donor_fp32 = pair
            bn = float(base_fp32.detach().double().pow(2).sum().sqrt().item())
            dn = float((donor_fp32 - base_fp32).detach().double().pow(2).sum().sqrt().item())
            base_norms[name] = bn
            donor_norms[name] = dn
            base_sq_sum += bn ** 2
            del base_fp32, donor_fp32
            if cuda_ok:
                torch.cuda.empty_cache()

    if base_global_norm is None:
        base_global_norm = math.sqrt(base_sq_sum)

    def compress_fn(name: str, donor_delta: torch.Tensor) -> torch.Tensor:
        # 1D tensors (norm layers, biases) pass through unchanged.
        if donor_delta.dim() <= 1 or rank is None:
            return donor_delta
        # SVD truncation on the matrix-shaped tensor.
        # full_matrices=False keeps the thin SVD: shapes (m,k), (k,), (k,n)
        # where k = min(m,n). torch.linalg.svd is stable on cuda for fp32.
        try:
            U, S, Vh = torch.linalg.svd(donor_delta, full_matrices=False)
        except Exception as exc:
            logger.warning("SVD failed for %s shape=%s: %s — passing through",
                           name, donor_delta.shape, exc)
            return donor_delta
        r = min(rank, S.numel())
        if r >= S.numel():
            return donor_delta
        Ur = U[:, :r]
        Sr = S[:r]
        Vhr = Vh[:r, :]
        # Reconstruct: U[:,:r] * diag(S[:r]) @ Vh[:r,:]
        return (Ur * Sr.unsqueeze(0)) @ Vhr

    return _materialise_compressed(
        base_dir=base_dir,
        donor_dir=donor_dir,
        weight_map=weight_map,
        compress_fn=compress_fn,
        beta_rel=beta_rel,
        tensor_class_multipliers=tensor_class_multipliers,
        base_global_norm=base_global_norm,
        base_norms=base_norms,
        donor_norms=donor_norms,
        target_dtype=target_dtype,
        extra_stats={
            "rank": rank if rank is not None else "full",
        },
    )


# ---------------------------------------------------------------------------
# Experiment 3 — Class-only deltas
# ---------------------------------------------------------------------------


# Map from "class set" key (used in the recipe) to the set of TensorClass
# values it admits. Order doesn't matter; classify_tensor is the source of truth.
CLASS_SETS: Dict[str, Set[TensorClass]] = {
    "lm_head_only": {TensorClass.LM_HEAD},
    "lm_head_and_embed": {TensorClass.LM_HEAD, TensorClass.EMBED_TOKENS},
    "lm_head_and_mlp": {
        TensorClass.LM_HEAD,
        TensorClass.MLP_GATE,
        TensorClass.MLP_UP,
        TensorClass.MLP_DOWN,
    },
    "lm_head_and_attention": {
        TensorClass.LM_HEAD,
        TensorClass.ATTENTION_Q,
        TensorClass.ATTENTION_K,
        TensorClass.ATTENTION_V,
        TensorClass.ATTENTION_O,
    },
    "mlp_only": {
        TensorClass.MLP_GATE,
        TensorClass.MLP_UP,
        TensorClass.MLP_DOWN,
    },
    "attention_only": {
        TensorClass.ATTENTION_Q,
        TensorClass.ATTENTION_K,
        TensorClass.ATTENTION_V,
        TensorClass.ATTENTION_O,
    },
    "all": {
        TensorClass.EMBED_TOKENS,
        TensorClass.LM_HEAD,
        TensorClass.ATTENTION_Q,
        TensorClass.ATTENTION_K,
        TensorClass.ATTENTION_V,
        TensorClass.ATTENTION_O,
        TensorClass.MLP_GATE,
        TensorClass.MLP_UP,
        TensorClass.MLP_DOWN,
        TensorClass.NORM,
    },
    # Wave 1.C / SH-3 / Lane B Distiller per-MLP-projection-class
    # subspace separability test. Added 2026-05-06 per
    # `lane_b_distiller/CONFIG_OPENMATH2_MLP_PROJECTION_SPLIT.yaml`
    # activation gate #2. Three new sets isolate one MLP projection
    # type at a time; complement the existing `mlp_only` (all three
    # projections) for the full-baseline arm in DD-SURF testing.
    "mlp_gate_only": {TensorClass.MLP_GATE},
    "mlp_down_only": {TensorClass.MLP_DOWN},
    "mlp_up_only": {TensorClass.MLP_UP},
}


def generate_class_only_delta(
    base_path: str,
    donor_path: str,
    class_set_name: str,
    beta_rel: float,
    tensor_class_multipliers: Dict[str, float],
    target_dtype: torch.dtype = torch.bfloat16,
    base_global_norm: Optional[float] = None,
) -> Dict[str, Any]:
    """Keep delta only on tensors whose class is in CLASS_SETS[class_set_name]."""
    if class_set_name not in CLASS_SETS:
        raise ValueError(f"Unknown class_set_name {class_set_name!r}; "
                         f"valid: {sorted(CLASS_SETS)}")
    keep = CLASS_SETS[class_set_name]

    base_dir = resolve_model_path(base_path)
    donor_dir = resolve_model_path(donor_path)
    weight_map = load_weight_map(base_dir)

    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")

    # First pass: base norms & donor norms (per tensor, used both for
    # budget and for the donor_delta_norm stat).
    base_norms: Dict[str, float] = {}
    donor_norms: Dict[str, float] = {}
    base_sq_sum = 0.0
    with SafetensorsReader(base_dir) as br, SafetensorsReader(donor_dir) as dr:
        for name in sorted(weight_map.keys()):
            pair = _read_pair(br, dr, name, device)
            if pair is None:
                base_t = br.get_tensor(name)
                bn = float(base_t.float().double().pow(2).sum().sqrt().item())
                base_norms[name] = bn
                base_sq_sum += bn ** 2
                donor_norms[name] = 0.0
                continue
            base_fp32, donor_fp32 = pair
            bn = float(base_fp32.detach().double().pow(2).sum().sqrt().item())
            dn = float((donor_fp32 - base_fp32).detach().double().pow(2).sum().sqrt().item())
            base_norms[name] = bn
            donor_norms[name] = dn
            base_sq_sum += bn ** 2
            del base_fp32, donor_fp32
            if cuda_ok:
                torch.cuda.empty_cache()

    if base_global_norm is None:
        base_global_norm = math.sqrt(base_sq_sum)

    def compress_fn(name: str, donor_delta: torch.Tensor) -> torch.Tensor:
        tc, _ = classify_tensor(name)
        if tc in keep:
            return donor_delta
        return torch.zeros_like(donor_delta)

    return _materialise_compressed(
        base_dir=base_dir,
        donor_dir=donor_dir,
        weight_map=weight_map,
        compress_fn=compress_fn,
        beta_rel=beta_rel,
        tensor_class_multipliers=tensor_class_multipliers,
        base_global_norm=base_global_norm,
        base_norms=base_norms,
        donor_norms=donor_norms,
        target_dtype=target_dtype,
        extra_stats={
            "class_set_name": class_set_name,
            "class_set_members": sorted(c.value for c in keep),
        },
    )


# ---------------------------------------------------------------------------
# Shared materialise+measure loop
# ---------------------------------------------------------------------------


def _materialise_compressed(
    *,
    base_dir: Path,
    donor_dir: Path,
    weight_map: Dict[str, str],
    compress_fn,
    beta_rel: float,
    tensor_class_multipliers: Dict[str, float],
    base_global_norm: float,
    base_norms: Dict[str, float],
    donor_norms: Dict[str, float],
    target_dtype: torch.dtype,
    extra_stats: Dict[str, Any],
) -> Dict[str, Any]:
    """Stream-iterate base+donor, apply ``compress_fn`` on each delta,
    apply tensorwise budget, cast to ``target_dtype``, accumulate stats.

    The candidate tensors are NOT written to disk. Only the per-tensor
    norms / squared sums needed for the manifest survive.
    """
    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")

    stats = _empty_stats()
    stats.update(extra_stats)

    intended_sq_sum = 0.0
    bf16_sq_sum = 0.0
    quant_sq_sum = 0.0
    pre_budget_sq_sum = 0.0
    n_kept = 0
    per_tensor_drift: Dict[str, float] = {}

    with SafetensorsReader(base_dir) as br, SafetensorsReader(donor_dir) as dr:
        for name in sorted(weight_map.keys()):
            pair = _read_pair(br, dr, name, device)
            if pair is None:
                # Tensor unmergeable / shape mismatch: skip; intended drift = 0
                per_tensor_drift[name] = 0.0
                continue
            base_fp32, donor_fp32 = pair
            donor_delta = donor_fp32 - base_fp32
            del donor_fp32

            compressed = compress_fn(name, donor_delta)
            del donor_delta

            # Pre-budget norm of the compressed delta (before any clipping)
            pre_budget_norm = float(compressed.detach().double().pow(2).sum().sqrt().item())
            pre_budget_sq_sum += pre_budget_norm ** 2

            if pre_budget_norm > 0:
                n_kept += 1

            # Apply tensorwise budget (matches the AstroSage candidate pipeline)
            base_norm = base_norms.get(name, 0.0)
            budgeted, applied_norm = _apply_tensorwise_budget(
                name, compressed, base_norm, beta_rel, tensor_class_multipliers,
            )
            del compressed

            # Build candidate, measure intended/bf16/quant noise
            isq, bsq, qsq = _measure_bf16_drift(base_fp32, budgeted, target_dtype)
            intended_sq_sum += isq
            bf16_sq_sum += bsq
            quant_sq_sum += qsq

            per_tensor_drift[name] = math.sqrt(isq)

            del base_fp32, budgeted
            if cuda_ok:
                torch.cuda.empty_cache()

    drift_abs = math.sqrt(intended_sq_sum)
    drift_abs_bf16 = math.sqrt(bf16_sq_sum)
    drift_quantization_noise = math.sqrt(quant_sq_sum)
    bf16_noise_ratio = (drift_quantization_noise / drift_abs) if drift_abs > 0 else None

    stats.update({
        "drift_abs": drift_abs,
        "drift_abs_bf16": drift_abs_bf16,
        "drift_quantization_noise": drift_quantization_noise,
        "donor_delta_norm": math.sqrt(sum(v ** 2 for v in donor_norms.values())),
        "compressed_delta_norm_pre_budget": math.sqrt(pre_budget_sq_sum),
        "n_tensors_kept": n_kept,
        "n_tensors_total": len(weight_map),
        "per_tensor_drift": per_tensor_drift,
        "top_drift_tensors": sorted(per_tensor_drift.items(),
                                    key=lambda kv: kv[1], reverse=True)[:20],
        "bf16_noise_ratio": bf16_noise_ratio,
        "predicted_recovery_law": _compute_predicted_recovery(bf16_noise_ratio),
        "base_global_norm": base_global_norm,
        "drift_rel_base": drift_abs / (base_global_norm + 1e-10) if base_global_norm > 0 else None,
    })

    return stats


# ---------------------------------------------------------------------------
# Top-level dispatch — Distiller actuator surface (R12 v2 §5.1)
# ---------------------------------------------------------------------------


def _topk_tensor_state_dict(
    delta_state_dict: Dict[str, torch.Tensor],
    *,
    keep_percent: float,
    h_t_map: Optional[Dict[str, float]] = None,
) -> tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """State-dict-native top-k tensor selection.

    Score per tensor = ``H_t * ||delta_t||_F``. Tensors with score below
    the percentile cutoff are zeroed; survivors pass through unchanged.

    If ``h_t_map`` is None, falls back to score = ``||delta_t||_F``
    (pure magnitude ranking).
    """
    if not 0.0 <= keep_percent <= 100.0:
        raise ValueError(
            f"keep_percent must be in [0, 100]; got {keep_percent}"
        )
    h_t_map = h_t_map or {}
    scored: list[tuple[str, float]] = []
    for name, t in delta_state_dict.items():
        if not torch.is_floating_point(t):
            continue
        norm = float(torch.norm(t).item())
        h_t = float(h_t_map.get(name, 1.0)) if h_t_map else 1.0
        scored.append((name, h_t * norm))
    scored.sort(key=lambda kv: kv[1], reverse=True)
    n_total = len(scored)
    n_keep = int(round(n_total * keep_percent / 100.0))
    n_keep = max(1 if keep_percent > 0 else 0, min(n_keep, n_total))
    kept_names = {scored[i][0] for i in range(n_keep)}

    new_state: Dict[str, torch.Tensor] = {}
    stats_out: Dict[str, Dict[str, Any]] = {}
    for name, t in delta_state_dict.items():
        if not torch.is_floating_point(t):
            new_state[name] = t
            continue
        if name in kept_names:
            new_state[name] = t
            stats_out[name] = {
                "kept": True,
                "frobenius": float(torch.norm(t).item()),
            }
        else:
            new_state[name] = torch.zeros_like(t)
            stats_out[name] = {
                "kept": False,
                "frobenius": 0.0,
            }
    return new_state, stats_out


def _svd_truncation_state_dict(
    delta_state_dict: Dict[str, torch.Tensor],
    *,
    rank: Optional[int] = None,
    rank_fraction: Optional[float] = None,
) -> tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """State-dict-native SVD rank truncation.

    Either ``rank`` (absolute) or ``rank_fraction`` (in (0, 1]) must be
    supplied.  1D tensors and non-floating-point tensors pass through.
    """
    if (rank is None) == (rank_fraction is None):
        raise ValueError(
            "Exactly one of rank or rank_fraction must be supplied; "
            f"got rank={rank}, rank_fraction={rank_fraction}"
        )
    new_state: Dict[str, torch.Tensor] = {}
    stats_out: Dict[str, Dict[str, Any]] = {}
    for name, t in delta_state_dict.items():
        if not torch.is_floating_point(t):
            new_state[name] = t
            continue
        if t.dim() != 2:
            new_state[name] = t
            continue
        m, n = t.shape
        rank_total = min(m, n)
        if rank_fraction is not None:
            r = max(1, round(rank_total * rank_fraction))
        else:
            r = int(rank)  # type: ignore[arg-type]
        r = min(r, rank_total)
        pre = float(torch.norm(t).item())
        try:
            U, S, Vh = torch.linalg.svd(t.float(), full_matrices=False)
        except Exception:
            new_state[name] = t
            continue
        if r >= S.numel():
            new_state[name] = t.clone()
        else:
            recon = (U[:, :r] * S[:r].unsqueeze(0)) @ Vh[:r, :]
            new_state[name] = recon.to(dtype=t.dtype)
        post = float(torch.norm(new_state[name]).item())
        stats_out[name] = {
            "rank_kept": r,
            "rank_total": rank_total,
            "pre_compress_frobenius": pre,
            "post_compress_frobenius": post,
        }
    return new_state, stats_out


def _class_only_state_dict(
    delta_state_dict: Dict[str, torch.Tensor],
    *,
    class_set_name: str,
) -> tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """State-dict-native class-only filter."""
    if class_set_name not in CLASS_SETS:
        raise ValueError(
            f"Unknown class_set_name {class_set_name!r}; valid: {sorted(CLASS_SETS)}"
        )
    keep = CLASS_SETS[class_set_name]
    new_state: Dict[str, torch.Tensor] = {}
    stats_out: Dict[str, Dict[str, Any]] = {}
    for name, t in delta_state_dict.items():
        if not torch.is_floating_point(t):
            new_state[name] = t
            continue
        tc, _ = classify_tensor(name)
        if tc in keep:
            new_state[name] = t
            stats_out[name] = {
                "tensor_class": tc.value,
                "kept": True,
            }
        else:
            new_state[name] = torch.zeros_like(t)
            stats_out[name] = {
                "tensor_class": tc.value,
                "kept": False,
            }
    return new_state, stats_out


# ---------------------------------------------------------------------------
# apply_distiller method registry (extension point)
# ---------------------------------------------------------------------------
#
# Each backend (topk_tensor / svd_truncation / class_only / tsv_compress /
# dare) is a handler with a uniform signature:
#
#     (delta_state_dict: Dict[str, Tensor],
#      method_kwargs: Dict[str, Any]) -> (new_state, stats)
#
# Handlers register themselves with ``@register_distiller_method(name)``
# at import time. ``apply_distiller`` looks the method up in
# ``APPLY_DISTILLER_METHODS`` and dispatches. Adding a new method
# (e.g. NB-DARE, SignDrop, NB-LoRA delta-only mode) is one handler +
# one decorator — no edits to the dispatcher.
#
# This refactor (2026-05-06) is symmetric with the
# ``run_distiller_eval._make_compress_fn`` registry: any method-string-
# dispatching function in the project now uses the same pattern.

ApplyDistillerHandler = Callable[
    [Dict[str, torch.Tensor], Dict[str, Any]],
    Tuple[Dict[str, torch.Tensor], Dict[str, Any]],
]

APPLY_DISTILLER_METHODS: Dict[str, ApplyDistillerHandler] = {}


def register_distiller_method(method_name: str) -> Callable[
    [ApplyDistillerHandler], ApplyDistillerHandler,
]:
    """Decorator: register a backend under ``method_name``.

    The handler must accept ``(delta_state_dict, method_kwargs)`` and
    return ``(new_state_dict, stats_dict)``. The ``stats_dict`` should
    include at least ``{"method": method_name, "per_tensor": <dict>}``
    by convention; backends with summary statistics also include
    ``"summary"``.

    Re-registering an existing name overwrites — useful for tests that
    monkey-patch a handler's behavior.
    """
    def deco(handler: ApplyDistillerHandler) -> ApplyDistillerHandler:
        APPLY_DISTILLER_METHODS[method_name] = handler
        return handler
    return deco


def _require_method_kwarg(
    method_kwargs: Dict[str, Any],
    kw_name: str,
    method_for_error: str,
) -> Any:
    """Shared required-kwarg check used by every handler.

    Provides a clear, dispatch-aware error instead of a bare KeyError on
    the first ``method_kwargs[...]`` access. Extracted from the original
    ``apply_distiller`` ``_require`` closure so all handlers — including
    user-registered ones — can use the same idiom.
    """
    if kw_name not in method_kwargs:
        raise KeyError(
            f"apply_distiller(method={method_for_error!r}) requires "
            f"method_kwargs[{kw_name!r}]"
        )
    return method_kwargs[kw_name]


@register_distiller_method("topk_tensor")
def _apply_distiller_topk_tensor(
    delta_state_dict: Dict[str, torch.Tensor],
    method_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    new_state, per_tensor = _topk_tensor_state_dict(
        delta_state_dict,
        keep_percent=_require_method_kwarg(
            method_kwargs, "keep_percent", "topk_tensor",
        ),
        h_t_map=method_kwargs.get("h_t_map"),
    )
    return new_state, {"method": "topk_tensor", "per_tensor": per_tensor}


@register_distiller_method("svd_truncation")
def _apply_distiller_svd_truncation(
    delta_state_dict: Dict[str, torch.Tensor],
    method_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    new_state, per_tensor = _svd_truncation_state_dict(
        delta_state_dict,
        rank=method_kwargs.get("rank"),
        rank_fraction=method_kwargs.get("rank_fraction"),
    )
    return new_state, {"method": "svd_truncation", "per_tensor": per_tensor}


@register_distiller_method("class_only")
def _apply_distiller_class_only(
    delta_state_dict: Dict[str, torch.Tensor],
    method_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    new_state, per_tensor = _class_only_state_dict(
        delta_state_dict,
        class_set_name=_require_method_kwarg(
            method_kwargs, "class_set_name", "class_only",
        ),
    )
    return new_state, {"method": "class_only", "per_tensor": per_tensor}


@register_distiller_method("tsv_compress")
def _apply_distiller_tsv_compress(
    delta_state_dict: Dict[str, torch.Tensor],
    method_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    from .tsv_compress import (
        apply_tsv_compress_to_state_dict,
        tsv_compress_summary,
    )
    new_state, per_tensor = apply_tsv_compress_to_state_dict(
        delta_state_dict,
        rank_fraction=_require_method_kwarg(
            method_kwargs, "rank_fraction", "tsv_compress",
        ),
        parameter_filter_fn=method_kwargs.get("parameter_filter_fn"),
    )
    return new_state, {
        "method": "tsv_compress",
        "per_tensor": per_tensor,
        "summary": tsv_compress_summary(per_tensor),
    }


@register_distiller_method("dare")
def _apply_distiller_dare(
    delta_state_dict: Dict[str, torch.Tensor],
    method_kwargs: Dict[str, Any],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    from .dare import apply_dare_to_state_dict, dare_summary
    new_state, per_tensor = apply_dare_to_state_dict(
        delta_state_dict,
        drop_rate=_require_method_kwarg(
            method_kwargs, "drop_rate", "dare",
        ),
        generator=method_kwargs.get("generator"),
        parameter_filter_fn=method_kwargs.get("parameter_filter_fn"),
    )
    return new_state, {
        "method": "dare",
        "per_tensor": per_tensor,
        "summary": dare_summary(per_tensor),
    }


def apply_distiller(
    delta_state_dict: Dict[str, torch.Tensor],
    *,
    method: str,
    method_kwargs: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Distiller dispatch: route a delta state dict through one of N backends.

    This is the actuator side of the Forecast Card's ``delta_distill`` route
    plug-in surface (R12 v2 §5.1). The Forecast Card's route recommendation
    already uses string literals; this dispatch is what an integrator calls
    after the recommendation lands.

    Dispatch is via ``APPLY_DISTILLER_METHODS`` (registry pattern, 2026-05-06
    refactor). New backends register a handler via
    ``@register_distiller_method(name)``; no edits to this function are
    required. The pre-existing 5 backends are preserved with byte-identical
    behavior.

    Parameters
    ----------
    delta_state_dict : dict[str, torch.Tensor]
        Map from parameter name to delta tensor (donor - base).
    method : str
        One of: ``"topk_tensor"``, ``"svd_truncation"``, ``"class_only"``,
        ``"tsv_compress"``, ``"dare"``. New backends added via the registry
        are also accepted.
    method_kwargs : dict, optional
        Method-specific arguments. See per-method specs below.

    Returns
    -------
    compressed_state_dict : dict[str, torch.Tensor]
        Same keys as input; values are method-compressed.
    stats : dict
        Aggregate stats dict. Includes per-tensor stats under
        ``"per_tensor"`` plus a summary block under ``"summary"`` when
        the backend exposes one (TSV / DARE). The legacy three backends
        (topk_tensor / svd_truncation / class_only) include only
        ``"per_tensor"``.

    Method-specific kwargs
    ----------------------
    ``topk_tensor``:
        - ``keep_percent`` (float, required): in [0, 100].
        - ``h_t_map`` (dict[str, float], optional): per-tensor sensitivity.
          Defaults to None (pure magnitude ranking).
    ``svd_truncation``:
        - exactly one of ``rank`` (int) or ``rank_fraction`` (float in (0, 1]).
    ``class_only``:
        - ``class_set_name`` (str, required): one of CLASS_SETS keys.
    ``tsv_compress``:
        - ``rank_fraction`` (float, required): in (0, 1].
        - ``parameter_filter_fn`` (callable, optional).
    ``dare``:
        - ``drop_rate`` (float, required): in [0, 1).
        - ``generator`` (torch.Generator, optional): for reproducibility.
        - ``parameter_filter_fn`` (callable, optional).

    Notes
    -----
    The legacy backends ``generate_topk_tensor_delta`` /
    ``generate_svd_truncated_delta`` / ``generate_class_only_delta`` operate
    on safetensors paths (``base_path``, ``donor_path``) and produce
    BF16-noise-aware drift stats. Those remain the canonical path for
    full-model materialization. ``apply_distiller`` is the in-memory
    state-dict primitive used by the Forecast Card's route plug-in
    surface, which has already computed (donor - base) and just needs the
    compression operator.
    """
    method_kwargs = dict(method_kwargs or {})

    # CODE_AUDIT-001 F2 fix (R12 shore-up): standardise the state-dict
    # mutation contract across all backends. Without this, callers
    # learn "DARE/TSV don't mutate" (because they clone) but then get
    # bitten by topk/svd/class-only return-by-reference behaviour on the
    # pass-through path. Solution: clone the dict (shallow) here so all
    # backends see a private input. Tensor data is not copied at this
    # layer — the backends produce new tensors in place where they
    # operate, and pass-through tensors are shared with the caller's
    # original (which is fine because the caller's input dict reference
    # is no longer the one we hand to the backend). Net effect: the
    # caller's input dict is never mutated by any backend.
    delta_state_dict = dict(delta_state_dict)

    handler = APPLY_DISTILLER_METHODS.get(method)
    if handler is None:
        raise ValueError(
            f"Unknown distiller method {method!r}. Registered: "
            f"{sorted(APPLY_DISTILLER_METHODS.keys())}"
        )
    return handler(delta_state_dict, method_kwargs)


__all__ = [
    "load_h_t_map",
    "generate_topk_tensor_delta",
    "generate_svd_truncated_delta",
    "generate_class_only_delta",
    "CLASS_SETS",
    "apply_distiller",
    "register_distiller_method",
    "APPLY_DISTILLER_METHODS",
]
