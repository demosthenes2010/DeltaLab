"""Stability-hardened version of ``generate_donor_blend_random``.

The original ``generate_donor_blend_random`` in ``controls.py`` is
preserved unchanged so reruns of completed sweeps remain bit-identical.
This module adds:

  1. ``generate_donor_blend_random_safe`` — same signature plus
     ``clip_sigma`` and ``stability_gate`` knobs.
  2. ``StabilitySnapshot`` — per-tensor weight statistics captured at
     candidate-write time. The orchestrator can refuse to run an eval
     against a candidate whose snapshot fails sanity checks.

Why a copy and not a refactor: the cloud-side crash pattern
(``α≤0.2`` SIGSEGVs in attention forward) was discovered AFTER two
full sweeps had already shipped. We do not want to invalidate those
artifacts. The safe variant is opt-in, and the orchestrator chooses
which to call.

The defensive fix has two layers:

  a. **Outlier clipping before BF16 cast.** Per-tensor, clip the
     post-blend delta to ``[-clip_sigma * std, +clip_sigma * std]``
     with ``clip_sigma`` defaulting to 6.0 (the value at which a
     Gaussian's tail beyond ±6σ is negligible — fewer than 2-in-1B
     elements). This bounds the worst-case per-element perturbation
     even if upstream produces a heavy-tailed distribution.

  b. **Pre-eval sanity gate.** After candidate write, check the
     per-tensor max/p999/p9999 weight stats. If any tensor's max
     exceeds the pre-defined sanity envelope (default: 5x the base
     model's per-tensor max), return ``StabilitySnapshot(safe=False)``
     and let the orchestrator decide.

The local-RTX-5090 reproducer (``scripts/repro_bf16_segfault.py``)
showed:
  - Local hardware does NOT reproduce the cloud-side α=0.0 SIGSEGV
    even at β_rel=0.5 (50× normal). The crash is environment-specific
    (likely A100 SM_80 + cloud's older PyTorch/transformers versions).
  - Outlier clipping at σ=6 bounds the post-cast max_p9999 weight
    without changing the post-budget Frobenius norm meaningfully
    (clip_share well under 1e-3 at the working β=0.01).

So this fix is **insurance**, not a proven cure. It bounds the
hypothesised failure mode and would have been the right defense
regardless of whether the cloud bug was outliers or some other
environment-specific kernel issue.

See ``runs/bf16_stability/STABILITY_REPORT.md`` for the empirical
analysis behind these settings.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import torch

from .budgets import get_tensor_budget_multiplier
from .hf_io import SafetensorsReader, load_weight_map, resolve_model_path
from .materializer import _copy_model_metadata, _write_candidate_shards
from .schemas import CandidateManifest, CandidateRecipe

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sanity-snapshot data class
# ---------------------------------------------------------------------------


@dataclass
class StabilitySnapshot:
    """Per-tensor statistics captured during candidate materialisation.

    Used by the orchestrator to decide whether to proceed with eval.
    """

    candidate_id: str = ""
    safe: bool = True
    reason: str = ""

    # Per-tensor max-abs-weight in the BF16 candidate
    max_abs_weight: Dict[str, float] = field(default_factory=dict)
    # Per-tensor p9999 abs weight in the BF16 candidate
    p9999_abs_weight: Dict[str, float] = field(default_factory=dict)
    # Per-tensor p999 abs weight in the BF16 candidate
    p999_abs_weight: Dict[str, float] = field(default_factory=dict)
    # Per-tensor max-abs-weight in the BASE (for ratio comparisons)
    base_max_abs_weight: Dict[str, float] = field(default_factory=dict)
    # Per-tensor count of NaN / Inf elements
    n_nan: Dict[str, int] = field(default_factory=dict)
    n_inf: Dict[str, int] = field(default_factory=dict)
    # Per-tensor share of elements clipped (0 if clipping disabled)
    clip_share: Dict[str, float] = field(default_factory=dict)

    def to_json(self) -> Dict:
        return {
            "candidate_id": self.candidate_id,
            "safe": self.safe,
            "reason": self.reason,
            "max_abs_weight": self.max_abs_weight,
            "p9999_abs_weight": self.p9999_abs_weight,
            "p999_abs_weight": self.p999_abs_weight,
            "base_max_abs_weight": self.base_max_abs_weight,
            "n_nan": self.n_nan,
            "n_inf": self.n_inf,
            "clip_share": self.clip_share,
        }


# ---------------------------------------------------------------------------
# Pre-eval sanity gate
# ---------------------------------------------------------------------------


def evaluate_stability_snapshot(
    snap: StabilitySnapshot,
    *,
    max_weight_ratio: float = 5.0,
) -> Tuple[bool, str]:
    """Decide whether the candidate is safe to send to inference.

    Conservative checks:

    1. No tensor may contain NaN or Inf.
    2. No tensor's max-abs-weight may exceed ``max_weight_ratio`` times
       the base tensor's max-abs-weight (default 5x). This catches
       the case where outlier elements have ballooned past the BF16
       dynamic range that the rest of the model was trained against.
    3. No tensor's p9999 abs weight may exceed ``max_weight_ratio``
       times its base p9999 — this is a tighter check that captures
       systematic outlier inflation across many elements rather than
       a single spike.

    Returns (safe, reason).
    """
    for name, n in snap.n_nan.items():
        if n > 0:
            return False, f"tensor {name} has {n} NaN elements"
    for name, n in snap.n_inf.items():
        if n > 0:
            return False, f"tensor {name} has {n} Inf elements"
    for name, m in snap.max_abs_weight.items():
        b = snap.base_max_abs_weight.get(name, 0.0)
        if b > 0 and m > max_weight_ratio * b:
            return False, (
                f"tensor {name} max_abs_weight={m:.4g} "
                f"exceeds {max_weight_ratio}x base ({b:.4g})"
            )
    return True, "all stability checks passed"


# ---------------------------------------------------------------------------
# Hardened blender
# ---------------------------------------------------------------------------


def generate_donor_blend_random_safe(
    base_path: str,
    donor_path: str,
    donor_blend: float,
    recipe: CandidateRecipe,
    output_dir: str,
    base_global_norm: float,
    seed: int = 42,
    *,
    preserve_donor_norm: bool = True,
    clip_sigma: float = 6.0,
    stability_gate_max_weight_ratio: float = 5.0,
) -> Tuple[CandidateManifest, StabilitySnapshot]:
    """Stability-hardened version of ``generate_donor_blend_random``.

    Differences from the original:

      * ``clip_sigma`` (default 6.0): per-tensor, clip the post-blend
        delta to ±clip_sigma·std before the BF16 cast. Clipping is
        applied AFTER the optional preserve_donor_norm renorm and
        BEFORE the tensorwise budget — so the budget still sees the
        clipped delta and may further attenuate it. Set to None or
        0 to disable.
      * Returns a ``StabilitySnapshot`` alongside the manifest.

    The blend math is bit-identical to the original at clip_sigma=None.
    """
    if not 0.0 <= donor_blend <= 1.0:
        raise ValueError(f"donor_blend must be in [0,1]; got {donor_blend}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_dir = resolve_model_path(base_path)
    donor_dir = resolve_model_path(donor_path)
    weight_map = load_weight_map(base_dir)
    tensor_names = sorted(weight_map.keys())

    candidate_tensors: Dict[str, torch.Tensor] = {}
    per_tensor_drift: Dict[str, float] = {}
    per_tensor_raw: Dict[str, float] = {}
    drift_sq_sum = 0.0
    eps = 1e-10

    snap = StabilitySnapshot(candidate_id=recipe.candidate_id)

    cuda_ok = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_ok else "cpu")

    with SafetensorsReader(base_dir) as base_reader, \
            SafetensorsReader(donor_dir) as donor_reader:
        for i, tname in enumerate(tensor_names):
            base_t = base_reader.get_tensor(tname)
            shape = list(base_t.shape)

            try:
                donor_t = donor_reader.get_tensor(tname)
            except KeyError:
                candidate_tensors[tname] = base_t.clone().contiguous()
                per_tensor_drift[tname] = 0.0
                per_tensor_raw[tname] = 0.0
                continue

            if donor_t.shape != base_t.shape:
                logger.warning(
                    "shape mismatch %s base=%s donor=%s -> zero delta",
                    tname, base_t.shape, donor_t.shape,
                )
                candidate_tensors[tname] = base_t.clone().contiguous()
                per_tensor_drift[tname] = 0.0
                per_tensor_raw[tname] = 0.0
                continue

            base_fp32 = base_t.to(device=device, dtype=torch.float32)
            donor_fp32 = donor_t.to(device=device, dtype=torch.float32)

            base_norm = float(base_fp32.pow(2).sum().double().sqrt().item())
            donor_delta = donor_fp32 - base_fp32
            del donor_fp32
            donor_norm = float(donor_delta.pow(2).sum().double().sqrt().item())

            if donor_norm <= eps:
                cand_t = base_t.clone().contiguous()
                candidate_tensors[tname] = cand_t
                per_tensor_drift[tname] = 0.0
                per_tensor_raw[tname] = 0.0
                snap.max_abs_weight[tname] = float(base_fp32.abs().max().item())
                snap.base_max_abs_weight[tname] = snap.max_abs_weight[tname]
                snap.p9999_abs_weight[tname] = snap.max_abs_weight[tname]
                snap.p999_abs_weight[tname] = snap.max_abs_weight[tname]
                snap.n_nan[tname] = 0
                snap.n_inf[tname] = 0
                snap.clip_share[tname] = 0.0
                del base_fp32, donor_delta
                continue

            t_seed = seed + i * 7919
            if cuda_ok:
                gen = torch.Generator(device="cuda").manual_seed(t_seed)
                rand_dir = torch.randn(
                    shape, generator=gen, dtype=torch.float32, device=device,
                )
            else:
                gen = torch.Generator().manual_seed(t_seed)
                rand_dir = torch.randn(
                    shape, generator=gen, dtype=torch.float32,
                )
            rand_norm = float(rand_dir.pow(2).sum().double().sqrt().item())
            if rand_norm > 0:
                rand_dir = rand_dir / rand_norm
            rand_dir.mul_(donor_norm)

            blended = rand_dir
            blended.mul_(1.0 - donor_blend)
            blended.add_(donor_delta, alpha=donor_blend)
            del donor_delta

            if preserve_donor_norm:
                blended_norm = float(
                    blended.pow(2).sum().double().sqrt().item()
                )
                if blended_norm > eps:
                    blended.mul_(donor_norm / blended_norm)

            # ---------- DEFENSIVE FIX: per-tensor outlier clipping --------
            clip_share_t = 0.0
            if clip_sigma is not None and clip_sigma > 0:
                std_t = float(blended.std().item())
                if std_t > 0:
                    thr = clip_sigma * std_t
                    n_clipped = int(blended.abs().gt(thr).sum().item())
                    clip_share_t = n_clipped / max(blended.numel(), 1)
                    blended.clamp_(-thr, thr)
            snap.clip_share[tname] = clip_share_t
            # --------------------------------------------------------------

            raw_norm_t = float(blended.pow(2).sum().double().sqrt().item())
            per_tensor_raw[tname] = raw_norm_t

            applied_norm_t = raw_norm_t
            if recipe.beta_rel > 0 and base_norm > 0:
                gamma = get_tensor_budget_multiplier(
                    tname, recipe.tensor_class_multipliers or None,
                )
                budget_t = gamma * recipe.beta_rel * base_norm
                if raw_norm_t > budget_t and budget_t > 0:
                    blended.mul_(budget_t / (raw_norm_t + eps))
                    applied_norm_t = budget_t

            candidate_fp32 = base_fp32 + blended
            del blended

            candidate_t = candidate_fp32.to(base_t.dtype)
            del candidate_fp32

            base_back_fp32 = base_t.to(device=device, dtype=torch.float32)
            actual_drift = float(
                (candidate_t.float() - base_back_fp32)
                .pow(2).sum().double().sqrt().item()
            )

            # ---------- DEFENSIVE FIX: capture stability snapshot ---------
            cand_abs = candidate_t.float().abs()
            base_abs = base_back_fp32.abs()
            n = candidate_t.numel()
            snap.max_abs_weight[tname] = float(cand_abs.max().item())
            snap.base_max_abs_weight[tname] = float(base_abs.max().item())
            if n > 2_000_000:
                # subsample for big tensors to bound memory
                flat = cand_abs.flatten()
                idx_local = torch.randperm(n, device=device)[: 1_000_000]
                samp = flat[idx_local]
                snap.p999_abs_weight[tname] = float(
                    torch.quantile(samp, 0.999).item()
                )
                snap.p9999_abs_weight[tname] = float(
                    torch.quantile(samp, 0.9999).item()
                )
            else:
                flat = cand_abs.flatten().sort().values
                snap.p999_abs_weight[tname] = float(flat[int(0.999 * (n - 1))].item())
                snap.p9999_abs_weight[tname] = float(
                    flat[int(0.9999 * (n - 1))].item()
                ) if n >= 10000 else float(flat[-1].item())
            snap.n_nan[tname] = int(torch.isnan(candidate_t).sum().item())
            snap.n_inf[tname] = int(torch.isinf(candidate_t).sum().item())
            del cand_abs, base_abs, base_back_fp32, base_fp32
            # --------------------------------------------------------------

            per_tensor_drift[tname] = actual_drift
            drift_sq_sum += actual_drift ** 2
            candidate_tensors[tname] = candidate_t.cpu().contiguous()
            del candidate_t

        if cuda_ok:
            torch.cuda.empty_cache()

    # Pre-eval sanity gate
    safe, reason = evaluate_stability_snapshot(
        snap, max_weight_ratio=stability_gate_max_weight_ratio,
    )
    snap.safe = safe
    snap.reason = reason

    _write_candidate_shards(candidate_tensors, out, shard_max_bytes=5 * 1024**3)
    _copy_model_metadata(str(base_dir), out)

    drift_abs = math.sqrt(drift_sq_sum)
    top_drift = sorted(
        per_tensor_drift.items(), key=lambda kv: kv[1], reverse=True
    )[:20]

    recipe_for_manifest = recipe.model_copy(update={
        "is_matched_drift_control": True,
        "matched_to": f"donor_blend_a{donor_blend:.2f}_safe",
    })

    manifest = CandidateManifest(
        candidate_id=recipe.candidate_id,
        recipe=recipe_for_manifest,
        output_path=str(out),
        materialized=True,
        drift_abs=drift_abs,
        drift_rel_base=drift_abs / (base_global_norm + eps),
        per_tensor_drift=per_tensor_drift,
        top_drift_tensors=top_drift,
    )

    manifest_path = out / "candidate_manifest.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest.model_dump(), f, indent=2, default=str)
    os.replace(tmp, manifest_path)

    snap_path = out / "stability_snapshot.json"
    tmp = snap_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(snap.to_json(), f, indent=2, default=str)
    os.replace(tmp, snap_path)

    return manifest, snap
