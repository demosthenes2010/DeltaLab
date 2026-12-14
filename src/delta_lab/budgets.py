"""Budget operators for controlling drift in delta merges.

Global and tensorwise budget enforcement, tensor-class multipliers, and
budget sweep configuration. These are the actuators that prevent donor
deltas from causing unconstrained retention damage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .schemas import TensorClass, classify_tensor


# ---------------------------------------------------------------------------
# Budget results
# ---------------------------------------------------------------------------

@dataclass
class BudgetResult:
    """Result of applying a budget operator to a delta."""
    method: str = ""
    raw_global_norm: float = 0.0
    applied_global_norm: float = 0.0
    global_shrinkage: float = 1.0
    clipped: bool = False
    per_tensor_raw: Dict[str, float] = field(default_factory=dict)
    per_tensor_applied: Dict[str, float] = field(default_factory=dict)
    per_tensor_shrinkage: Dict[str, float] = field(default_factory=dict)
    per_tensor_clipped: Dict[str, bool] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tensor-class multipliers
# ---------------------------------------------------------------------------

DEFAULT_TENSOR_CLASS_MULTIPLIERS: Dict[str, float] = {
    "embed_tokens": 0.25,
    "lm_head": 0.25,
    "attention_o_proj": 0.50,
    "attention_qkv": 0.75,
    "mlp": 1.00,
    "norm": 0.25,
}


def get_tensor_budget_multiplier(
    tensor_name: str,
    multipliers: Optional[Dict[str, float]] = None,
) -> float:
    """Return the budget multiplier for a tensor based on its class."""
    if multipliers is None:
        multipliers = DEFAULT_TENSOR_CLASS_MULTIPLIERS
    tc, _ = classify_tensor(tensor_name)
    if tc == TensorClass.EMBED_TOKENS:
        return multipliers.get("embed_tokens", 0.25)
    if tc == TensorClass.LM_HEAD:
        return multipliers.get("lm_head", 0.25)
    if tc == TensorClass.ATTENTION_O:
        return multipliers.get("attention_o_proj", 0.50)
    if tc in (TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K, TensorClass.ATTENTION_V):
        return multipliers.get("attention_qkv", 0.75)
    if tc in (TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN):
        return multipliers.get("mlp", 1.00)
    if tc == TensorClass.NORM:
        return multipliers.get("norm", 0.25)
    return multipliers.get("other", 1.00)


# ---------------------------------------------------------------------------
# Global budget operator
# ---------------------------------------------------------------------------

def apply_global_budget(
    deltas: Dict[str, torch.Tensor],
    budget_global: float,
    eps: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], BudgetResult]:
    """Apply global drift budget by uniform scaling.

    If ||Delta||_F <= budget_global, returns unchanged.
    Otherwise scales every tensor by (budget_global / ||Delta||_F).
    """
    raw_sq = 0.0
    per_tensor_raw: Dict[str, float] = {}
    for name, d in deltas.items():
        tn = float(d.detach().float().pow(2).sum().double().item())
        raw_sq += tn
        per_tensor_raw[name] = math.sqrt(tn)

    raw_global = math.sqrt(raw_sq)
    result = BudgetResult(
        method="global_drift_budgeted",
        raw_global_norm=raw_global,
        per_tensor_raw=per_tensor_raw,
    )

    if raw_global <= budget_global:
        result.applied_global_norm = raw_global
        result.global_shrinkage = 1.0
        result.clipped = False
        result.per_tensor_applied = dict(per_tensor_raw)
        result.per_tensor_shrinkage = {n: 1.0 for n in deltas}
        result.per_tensor_clipped = {n: False for n in deltas}
        return dict(deltas), result

    scale = budget_global / (raw_global + eps)
    applied: Dict[str, torch.Tensor] = {}
    per_tensor_applied: Dict[str, float] = {}
    per_tensor_shrinkage: Dict[str, float] = {}

    for name, d in deltas.items():
        applied[name] = d * scale
        an = per_tensor_raw[name] * scale
        per_tensor_applied[name] = an
        per_tensor_shrinkage[name] = scale

    result.applied_global_norm = budget_global
    result.global_shrinkage = scale
    result.clipped = True
    result.per_tensor_applied = per_tensor_applied
    result.per_tensor_shrinkage = per_tensor_shrinkage
    result.per_tensor_clipped = {n: True for n in deltas}
    return applied, result


# ---------------------------------------------------------------------------
# Tensorwise budget operator
# ---------------------------------------------------------------------------

def apply_tensorwise_budget(
    deltas: Dict[str, torch.Tensor],
    base_norms: Dict[str, float],
    beta_rel: float,
    tensor_class_multipliers: Optional[Dict[str, float]] = None,
    eps: float = 1e-10,
) -> Tuple[Dict[str, torch.Tensor], BudgetResult]:
    """Apply per-tensor drift budget.

    For each tensor t:
        B_t = gamma_class(t) * beta_rel * ||W_base_t||_F
        if ||Delta_t||_F > B_t: scale Delta_t by B_t / ||Delta_t||_F
    """
    applied: Dict[str, torch.Tensor] = {}
    per_tensor_raw: Dict[str, float] = {}
    per_tensor_applied: Dict[str, float] = {}
    per_tensor_shrinkage: Dict[str, float] = {}
    per_tensor_clipped: Dict[str, bool] = {}

    raw_sq = 0.0
    applied_sq = 0.0

    for name, d in deltas.items():
        raw_norm = float(d.detach().float().pow(2).sum().double().sqrt().item())
        per_tensor_raw[name] = raw_norm
        raw_sq += raw_norm ** 2

        base_norm = base_norms.get(name, 0.0)
        gamma = get_tensor_budget_multiplier(name, tensor_class_multipliers)
        budget_t = gamma * beta_rel * base_norm

        if budget_t <= 0.0:
            applied[name] = torch.zeros_like(d)
            per_tensor_applied[name] = 0.0
            per_tensor_shrinkage[name] = 0.0
            per_tensor_clipped[name] = raw_norm > 0.0
        elif raw_norm <= budget_t:
            applied[name] = d
            per_tensor_applied[name] = raw_norm
            per_tensor_shrinkage[name] = 1.0
            per_tensor_clipped[name] = False
        else:
            scale = budget_t / (raw_norm + eps)
            applied[name] = d * scale
            per_tensor_applied[name] = budget_t
            per_tensor_shrinkage[name] = scale
            per_tensor_clipped[name] = True

        applied_sq += per_tensor_applied[name] ** 2

    return applied, BudgetResult(
        method="tensorwise_drift_budgeted",
        raw_global_norm=math.sqrt(raw_sq),
        applied_global_norm=math.sqrt(applied_sq),
        global_shrinkage=math.sqrt(applied_sq) / (math.sqrt(raw_sq) + eps),
        clipped=any(per_tensor_clipped.values()),
        per_tensor_raw=per_tensor_raw,
        per_tensor_applied=per_tensor_applied,
        per_tensor_shrinkage=per_tensor_shrinkage,
        per_tensor_clipped=per_tensor_clipped,
    )


# ---------------------------------------------------------------------------
# No-budget passthrough (for baselines)
# ---------------------------------------------------------------------------

def apply_no_budget(
    deltas: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], BudgetResult]:
    """Passthrough with instrumentation for baseline comparison."""
    per_tensor_raw: Dict[str, float] = {}
    raw_sq = 0.0
    for name, d in deltas.items():
        tn = float(d.detach().float().pow(2).sum().double().sqrt().item())
        per_tensor_raw[name] = tn
        raw_sq += tn ** 2

    raw_global = math.sqrt(raw_sq)
    return dict(deltas), BudgetResult(
        method="no_budget",
        raw_global_norm=raw_global,
        applied_global_norm=raw_global,
        global_shrinkage=1.0,
        clipped=False,
        per_tensor_raw=per_tensor_raw,
        per_tensor_applied=dict(per_tensor_raw),
        per_tensor_shrinkage={n: 1.0 for n in deltas},
        per_tensor_clipped={n: False for n in deltas},
    )


# ---------------------------------------------------------------------------
# Budget sweep helpers
# ---------------------------------------------------------------------------

def compute_budget_for_matched_drift(
    target_drift: float,
    raw_delta_norm: float,
    eps: float = 1e-10,
) -> float:
    """Find the global budget that produces a candidate with target_drift.

    For global scaling: budget = target_drift (since applied = min(raw, budget)).
    """
    return min(target_drift, raw_delta_norm)


def sweep_global_budgets(
    raw_global_norm: float,
    beta_rel_values: Sequence[float],
    base_global_norm: float,
) -> List[float]:
    """Convert relative beta values to absolute global budgets."""
    return [beta * base_global_norm for beta in beta_rel_values]


def predict_candidate_drift(
    donor_norms: List[float],
    alphas: List[float],
    budget: Optional[float] = None,
    method: str = "task_arithmetic",
) -> float:
    """Quick upper-bound drift prediction without materializing tensors.

    For task arithmetic: ||sum alpha_i Delta_i||_F <= sum |alpha_i| ||Delta_i||_F
    """
    raw_bound = sum(abs(a) * n for a, n in zip(alphas, donor_norms))
    if budget is not None and raw_bound > budget:
        return budget
    return raw_bound


# ---------------------------------------------------------------------------
# Uniformity diagnostic
# ---------------------------------------------------------------------------

def check_wrapper_uniformity(
    per_tensor_shrinkage: Dict[str, float],
    tolerance: float = 0.01,
) -> Tuple[bool, float]:
    """Check whether a budget wrapper applied uniform scaling.

    Returns (is_uniform, std_of_shrinkage_across_nonzero_tensors).
    If the global wrapper applies a uniform scalar, shrinkage should be
    constant across tensors. Non-constant shrinkage means the wrapper
    is doing tensorwise shaping.
    """
    vals = [v for v in per_tensor_shrinkage.values() if v > 0]
    if len(vals) < 2:
        return True, 0.0
    arr = np.array(vals)
    std = float(arr.std(ddof=1))
    return std <= tolerance, std
