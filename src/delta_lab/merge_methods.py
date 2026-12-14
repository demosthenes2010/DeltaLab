"""Merge methods for combining same-parent model deltas.

All methods operate on per-tensor deltas streamed from donor checkpoints.
They produce a merged delta dict that can be applied as theta_c = theta_0 + Delta_merge.

Methods A-E from the spec:
  A: linear (single donor)
  B: task arithmetic (multi-donor weighted sum)
  C: global drift-budgeted
  D: tensorwise drift-budgeted
  E: sign-consensus masked
  R9: donor pre-budget then sum (streaming materializer only)
  R9S: donor pre-budget plus sensitivity-routed per-donor gamma vectors
       (streaming materializer only)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch

from .budgets import (
    BudgetResult,
    apply_global_budget,
    apply_no_budget,
    apply_tensorwise_budget,
)
from .schemas import CandidateRecipe, MergeMethod


# ---------------------------------------------------------------------------
# Core merge operations (per-tensor, streaming-compatible)
# ---------------------------------------------------------------------------

def linear_delta(
    delta: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Method A: scale a single donor delta."""
    return delta * alpha


def task_arithmetic_delta(
    deltas: List[torch.Tensor],
    alphas: List[float],
) -> torch.Tensor:
    """Method B: weighted sum of donor deltas for one tensor.

    Accumulates in FP32 to avoid precision loss when donor tensors are
    in lower dtypes (FP16/BF16).
    """
    result = torch.zeros(deltas[0].shape, dtype=torch.float32, device=deltas[0].device)
    for d, a in zip(deltas, alphas):
        result.add_(d.float(), alpha=a)
    return result.to(deltas[0].dtype)


def sign_consensus_delta(
    deltas: List[torch.Tensor],
    alphas: List[float],
    threshold: float = 0.5,
    chunk_size: int = 50_000_000,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Method E: sign-consensus masked merge for one tensor.

    Elements where sign agreement across donors < threshold are zeroed.
    Uses chunked processing to avoid full-model-size boolean masks.

    Returns (merged_delta, stats_dict).
    """
    if len(deltas) < 2:
        merged = deltas[0].float() * alphas[0]
        return merged.to(deltas[0].dtype), {"sign_agree_mean": 1.0, "mask_fraction": 1.0}

    flat_deltas = [d.reshape(-1) for d in deltas]
    n_elements = flat_deltas[0].numel()
    n_donors = len(deltas)
    out_dtype = deltas[0].dtype

    merged_flat = torch.zeros(n_elements, dtype=torch.float32, device=deltas[0].device)
    agree_sum = 0
    mask_sum = 0

    for start in range(0, n_elements, chunk_size):
        end = min(start + chunk_size, n_elements)
        chunk_size_actual = end - start

        signs = torch.stack([fd[start:end].sign() for fd in flat_deltas], dim=0)
        positive_count = (signs > 0).sum(dim=0).float()
        negative_count = (signs < 0).sum(dim=0).float()
        nonzero_count = (signs != 0).sum(dim=0).float().clamp(min=1)

        agree_frac = torch.maximum(positive_count, negative_count) / nonzero_count
        if threshold >= 1.0:
            mask = agree_frac >= 1.0
        else:
            mask = agree_frac > threshold

        weighted_sum = torch.zeros(chunk_size_actual, dtype=torch.float32, device=deltas[0].device)
        for fd, a in zip(flat_deltas, alphas):
            weighted_sum.add_(fd[start:end].float(), alpha=a)

        merged_flat[start:end] = weighted_sum * mask.float()

        agree_sum += agree_frac.sum().item()
        mask_sum += mask.sum().item()

    stats = {
        "sign_agree_mean": agree_sum / max(n_elements, 1),
        "mask_fraction": mask_sum / max(n_elements, 1),
    }
    return merged_flat.reshape(deltas[0].shape).to(out_dtype), stats


# ---------------------------------------------------------------------------
# Full merge pipeline (tensor-name-keyed dicts)
# ---------------------------------------------------------------------------

def compute_raw_merge_delta(
    donor_deltas: Dict[str, Dict[str, torch.Tensor]],
    recipe: CandidateRecipe,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Compute the raw (pre-budget) merged delta for a recipe.

    donor_deltas: {donor_id: {tensor_name: delta_tensor}}
    recipe: specifies method, alphas, donors

    Returns (merged_deltas, merge_stats).
    """
    tensor_names = set()
    for dd in donor_deltas.values():
        tensor_names.update(dd.keys())

    merged: Dict[str, torch.Tensor] = {}
    stats: Dict[str, Any] = {"method": recipe.method.value, "sign_consensus_stats": {}}

    for tname in sorted(tensor_names):
        if recipe.method == MergeMethod.LINEAR:
            did = recipe.donor_ids[0]
            d = donor_deltas[did].get(tname)
            if d is None:
                continue
            merged[tname] = linear_delta(d, recipe.alphas[0])

        elif recipe.method in (MergeMethod.TASK_ARITHMETIC,
                               MergeMethod.GLOBAL_DRIFT_BUDGETED,
                               MergeMethod.TENSORWISE_DRIFT_BUDGETED):
            ds = []
            als = []
            for did, alpha in zip(recipe.donor_ids, recipe.alphas):
                d = donor_deltas[did].get(tname)
                if d is not None:
                    ds.append(d)
                    als.append(alpha)
            if not ds:
                continue
            merged[tname] = task_arithmetic_delta(ds, als)

        elif recipe.method == MergeMethod.SIGN_CONSENSUS:
            ds = []
            als = []
            for did, alpha in zip(recipe.donor_ids, recipe.alphas):
                d = donor_deltas[did].get(tname)
                if d is not None:
                    ds.append(d)
                    als.append(alpha)
            if not ds:
                continue
            m, sc_stats = sign_consensus_delta(
                ds, als,
                threshold=recipe.sign_consensus_threshold,
            )
            merged[tname] = m
            stats["sign_consensus_stats"][tname] = sc_stats

        elif recipe.method in (
            MergeMethod.DONOR_PREBUDGET_THEN_SUM,
            MergeMethod.DONOR_PREBUDGET_SENS_ROUTED,
        ):
            raise ValueError(
                f"{recipe.method.value} requires base tensor norms and is "
                "implemented in streaming_materialize, not compute_raw_merge_delta"
            )

    return merged, stats


def apply_budget_to_merge(
    merged_deltas: Dict[str, torch.Tensor],
    recipe: CandidateRecipe,
    base_norms: Dict[str, float],
    base_global_norm: float,
) -> Tuple[Dict[str, torch.Tensor], BudgetResult]:
    """Apply the budget operator specified by the recipe method.

    For LINEAR and TASK_ARITHMETIC: no budget (passthrough).
    For GLOBAL_DRIFT_BUDGETED: global scaling.
    For TENSORWISE_DRIFT_BUDGETED: per-tensor scaling.
    For SIGN_CONSENSUS: no additional budget (masking IS the control).
    """
    if recipe.method == MergeMethod.GLOBAL_DRIFT_BUDGETED:
        budget_abs = recipe.beta_rel * base_global_norm
        return apply_global_budget(merged_deltas, budget_abs)

    if recipe.method == MergeMethod.TENSORWISE_DRIFT_BUDGETED:
        return apply_tensorwise_budget(
            merged_deltas,
            base_norms,
            recipe.beta_rel,
            recipe.tensor_class_multipliers or None,
        )

    return apply_no_budget(merged_deltas)


# ---------------------------------------------------------------------------
# Matched-drift control generation
# ---------------------------------------------------------------------------

def find_matched_drift_alpha(
    donor_global_norm: float,
    target_drift: float,
    n_donors: int = 1,
    eps: float = 1e-10,
) -> float:
    """Find alpha such that ||alpha * Delta||_F ~= target_drift.

    For single donor: alpha = target_drift / donor_norm.
    For multi-donor (upper bound): alpha = target_drift / (n * mean_donor_norm).
    """
    if donor_global_norm < eps:
        return 0.0
    return min(1.0, target_drift / (donor_global_norm + eps))


def generate_matched_drift_baselines(
    budgeted_drift: float,
    donor_norms: Dict[str, float],
    base_global_norm: float,
) -> List[CandidateRecipe]:
    """Generate task-arithmetic baselines matched to a budgeted candidate's drift.

    For each donor: find alpha' such that single-donor linear at alpha' has
    the same global drift as the budgeted candidate.
    """
    baselines: List[CandidateRecipe] = []
    for did, dnorm in donor_norms.items():
        alpha = find_matched_drift_alpha(dnorm, budgeted_drift)
        if alpha > 0:
            baselines.append(CandidateRecipe(
                candidate_id=f"matched_drift_{did}_a{alpha:.4f}",
                method=MergeMethod.LINEAR,
                donor_ids=[did],
                alphas=[alpha],
                is_baseline=True,
                is_matched_drift_control=True,
                matched_to=f"drift={budgeted_drift:.6f}",
                predicted_global_drift=budgeted_drift,
                predicted_relative_drift=budgeted_drift / (base_global_norm + 1e-10),
            ))
    return baselines


# ---------------------------------------------------------------------------
# Drift metric computation (for a candidate = base + merged_delta)
# ---------------------------------------------------------------------------

def compute_candidate_drifts(
    merged_deltas: Dict[str, torch.Tensor],
    base_norms: Dict[str, float],
    donor_norms: Dict[str, float],
    base_global_norm: float,
    raw_recipe_norm: float = 0.0,
    eps: float = 1e-10,
) -> Dict[str, float]:
    """Compute all drift variants for a candidate.

    Returns dict with: drift_abs, drift_rel_base, drift_rel_donor (per donor),
    drift_rel_raw_recipe, per_tensor_drift.
    """
    per_tensor: Dict[str, float] = {}
    sq_sum = 0.0
    for name, d in merged_deltas.items():
        tn = float(d.detach().float().pow(2).sum().double().sqrt().item())
        per_tensor[name] = tn
        sq_sum += tn ** 2

    drift_abs = math.sqrt(sq_sum)

    result: Dict[str, Any] = {
        "drift_abs": drift_abs,
        "drift_rel_base": drift_abs / (base_global_norm + eps),
    }

    for did, dn in donor_norms.items():
        result[f"drift_rel_donor_{did}"] = drift_abs / (dn + eps)

    result["drift_rel_raw_recipe"] = drift_abs / (raw_recipe_norm + eps) if raw_recipe_norm > eps else 1.0
    result["per_tensor_drift"] = per_tensor
    return result
