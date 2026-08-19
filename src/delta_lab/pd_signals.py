"""Precision Debt signals — first-class diagnostic, candidate actuator.

Computes S_j (per-tensor task sensitivity), PD risk scores, and PD alignment
metrics. These are diagnostic annotations in v0; they do not drive automatic
merge decisions.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .schemas import classify_tensor


def compute_s_j(
    model: nn.Module,
    probe_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    loss_fn: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Compute per-tensor sensitivity S_j from probe loss gradients.

    S_j = E_{(x,y)} || grad_{W_j} L(theta; x, y) ||_F

    Returns {tensor_name: S_j_value}.
    """
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    if device is None:
        device = next(model.parameters()).device

    model.train(False)
    grad_norms: Dict[str, List[float]] = {
        name: [] for name, _ in model.named_parameters() if _.requires_grad
    }

    for x_batch, y_batch in probe_batches:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        model.zero_grad()
        output = model(x_batch)
        if hasattr(output, "logits"):
            output = output.logits
        if output.dim() == 3:
            output = output[:, -1, :]
        loss = loss_fn(output, y_batch)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None and name in grad_norms:
                gn = float(param.grad.detach().float().pow(2).sum().sqrt().item())
                grad_norms[name].append(gn)

    s_j: Dict[str, float] = {}
    for name, norms in grad_norms.items():
        s_j[name] = float(np.mean(norms)) if norms else 0.0

    return s_j


def normalize_s_j(
    s_j: Dict[str, float],
    eps: float = 1e-10,
) -> Dict[str, float]:
    """Normalize S_j by median: S_norm_j = S_j / (median(S) + eps)."""
    vals = list(s_j.values())
    if not vals:
        return {}
    median = float(np.median(vals))
    return {name: val / (median + eps) for name, val in s_j.items()}


def compute_pd_risk(
    s_j_norm: Dict[str, float],
    relative_drift: Dict[str, float],
) -> float:
    """PD risk = sum_t S_norm_t * D_rel_t."""
    risk = 0.0
    for name in s_j_norm:
        if name in relative_drift:
            risk += s_j_norm[name] * relative_drift[name]
    return risk


def compute_pd_alignment(
    s_j: Dict[str, float],
    drift: Dict[str, float],
) -> float:
    """PD alignment = Spearman rank correlation between S_j and D_t."""
    from scipy.stats import spearmanr

    common = sorted(set(s_j.keys()) & set(drift.keys()))
    if len(common) < 3:
        return 0.0
    s_vals = [s_j[k] for k in common]
    d_vals = [drift[k] for k in common]
    rho, _ = spearmanr(s_vals, d_vals)
    return float(rho) if not math.isnan(rho) else 0.0


def flag_high_risk_tensors(
    s_j_norm: Dict[str, float],
    relative_drift: Dict[str, float],
    threshold: float = 2.0,
) -> List[Dict[str, Any]]:
    """Flag tensors where S_norm * D_rel exceeds threshold."""
    flags: List[Dict[str, Any]] = []
    for name in s_j_norm:
        if name in relative_drift:
            risk = s_j_norm[name] * relative_drift[name]
            if risk > threshold:
                tc, layer = classify_tensor(name)
                flags.append({
                    "tensor_name": name,
                    "tensor_class": tc.value,
                    "layer_index": layer,
                    "s_j_norm": s_j_norm[name],
                    "relative_drift": relative_drift[name],
                    "pd_risk": risk,
                })
    flags.sort(key=lambda x: x["pd_risk"], reverse=True)
    return flags


def pd_diagnostic_summary(
    s_j: Dict[str, float],
    drift: Dict[str, float],
    relative_drift: Dict[str, float],
) -> Dict[str, Any]:
    """Full PD diagnostic summary for a donor or candidate."""
    s_norm = normalize_s_j(s_j)
    return {
        "pd_risk": compute_pd_risk(s_norm, relative_drift),
        "pd_alignment": compute_pd_alignment(s_j, drift),
        "high_risk_tensors": flag_high_risk_tensors(s_norm, relative_drift),
        "top_s_j_tensors": sorted(
            s_j.items(), key=lambda kv: kv[1], reverse=True
        )[:10],
        "s_j_median": float(np.median(list(s_j.values()))) if s_j else 0.0,
        "s_j_mean": float(np.mean(list(s_j.values()))) if s_j else 0.0,
    }
