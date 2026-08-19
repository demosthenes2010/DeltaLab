"""P30X reusable Task-Arithmetic / raw-linear-delta BASELINE runner.

This is ladder RUNG 1 of the V4 section 2.7 baseline ladder
("Task Arithmetic / raw linear delta at matched realized drift"). It is a
HARD GATE: per ``P30X_AUTONOMOUS_DECISION_RULES.md`` section 6, no fancy
operator / imported method / receptor-specific surgery gets ``PROMOTE``
unless it BEATS this cheap baseline. A tie with Task-Arithmetic at matched
realized drift is a ``FOLD`` / ``SENSOR_ONLY``, never a method win. Every
operator / merge / surgery cell must produce this baseline so the verdict
can be interpreted against it.

What "matched realized drift" means here
----------------------------------------
The expensive candidate moves the base weights by some Frobenius drift
``||theta_c - theta_0||_F = target_drift``. To make the comparison fair,
the Task-Arithmetic baseline is scaled so its OWN realized global drift
matches ``target_drift``. With a single donor that is exactly a scaled
copy of the donor delta:

    delta        = donor_sd - base_sd                 (per tensor, FP32)
    donor_norm   = ||delta||_F                        (global Frobenius)
    alpha        = find_matched_drift_alpha(donor_norm, target_drift)
                 = min(1.0, target_drift / donor_norm)
    merged_delta = task_arithmetic_delta([delta], [alpha])   ( = alpha * delta )
    merged_sd    = base_sd + merged_delta

Because ``||alpha * delta||_F = alpha * ||delta||_F``, when ``alpha < 1``
the realized drift is exactly ``target_drift``; when the requested
``target_drift`` exceeds the full donor norm, ``alpha`` clamps at 1.0 (we
never extrapolate past the raw donor) and the realized drift is the full
donor norm. This clamp is the same behaviour as the canonical
``find_matched_drift_alpha`` and is reported in the result so a caller can
see whether the match was exact or clamped.

This module is PURE TENSOR OPS. It loads no model and performs no I/O. It
operates on plain ``{name: tensor}`` state-dicts (the same shape the
materializer streams) so it is testable on small synthetic state-dicts.

Reused sources
--------------
- ``delta_lab/merge_methods.py``: ``task_arithmetic_delta`` (Method B,
  FP32-accumulated weighted sum), ``linear_delta`` (Method A), and
  ``find_matched_drift_alpha`` (the single-donor matched-drift alpha).
- ``delta_lab/merge_methods.py``: ``generate_matched_drift_baselines`` is
  the recipe-level analogue; this module is the tensor-level executor that
  actually realizes the merged state-dict for one donor.
- Delta convention (``donor - base``, FP32) matches
  ``delta_lab/materializer.py`` and ``delta_lab/distiller.py``.

# REGISTRATION NEEDED: this baseline runner is NOT auto-registered. To use
# it as a cell's ladder-rung-1 baseline, import
# ``build_task_arithmetic_baseline`` directly. Do NOT edit any dispatcher
# or ``__init__`` in this change.
#   baseline name to register: "task_arithmetic_matched_drift"
#   (ladder rung 1; method == LINEAR / task_arithmetic at matched drift)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from ..merge_methods import (
    find_matched_drift_alpha,
    linear_delta,
    task_arithmetic_delta,
)

_EPS = 1e-10


# ---------------------------------------------------------------------------
# Delta + drift primitives (pure tensor ops on {name: tensor} dicts)
# ---------------------------------------------------------------------------

def compute_delta_sd(
    base_sd: Dict[str, torch.Tensor],
    donor_sd: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Return the per-tensor delta ``donor - base`` over shared keys.

    Only keys present in BOTH state-dicts are differenced (the canonical
    behaviour: a tensor the donor does not touch contributes no delta).
    Differencing is done in FP32 to avoid precision loss on BF16/FP16
    inputs, then cast back to the base tensor's dtype.
    """
    delta: Dict[str, torch.Tensor] = {}
    for name, base_t in base_sd.items():
        donor_t = donor_sd.get(name)
        if donor_t is None:
            continue
        d = donor_t.float() - base_t.float()
        delta[name] = d.to(base_t.dtype)
    return delta


def global_frobenius_norm(delta_sd: Dict[str, torch.Tensor]) -> float:
    """Global Frobenius norm of a delta state-dict (sqrt of sum of squares).

    Computed in double precision per the project's drift-accounting
    convention (matches ``compute_candidate_drifts`` in ``merge_methods``).
    """
    sq_sum = 0.0
    for t in delta_sd.values():
        sq_sum += float(t.detach().float().pow(2).sum().double().item())
    return float(sq_sum ** 0.5)


# ---------------------------------------------------------------------------
# Ladder rung 1: Task-Arithmetic baseline at matched realized drift
# ---------------------------------------------------------------------------

def build_task_arithmetic_baseline(
    base_sd: Dict[str, torch.Tensor],
    donor_sd: Dict[str, torch.Tensor],
    target_drift: float,
    *,
    return_details: bool = False,
) -> Dict[str, torch.Tensor]:
    """Build the single-donor Task-Arithmetic baseline at matched drift.

    Parameters
    ----------
    base_sd, donor_sd:
        ``{name: tensor}`` state-dicts. The delta is ``donor - base`` over
        the shared keys.
    target_drift:
        The realized global Frobenius drift to match (typically the
        expensive candidate's ``||theta_c - theta_0||_F``).
    return_details:
        If True, return ``(merged_sd, details)`` where ``details`` reports
        ``alpha``, ``donor_global_norm``, ``realized_drift``,
        ``matched_exact`` (whether realized == target within tolerance),
        and ``clamped`` (whether alpha hit the 1.0 ceiling).

    Returns
    -------
    ``merged_sd`` = ``base_sd + alpha * (donor_sd - base_sd)`` over the
    shared keys, with every tensor in the base tensor's original dtype.
    Tensors present in ``base_sd`` but absent from the delta (donor did
    not touch them) are copied through unchanged so the merged state-dict
    is a complete, loadable checkpoint.
    """
    delta_sd = compute_delta_sd(base_sd, donor_sd)
    donor_global_norm = global_frobenius_norm(delta_sd)
    alpha = find_matched_drift_alpha(donor_global_norm, target_drift, n_donors=1, eps=_EPS)

    merged_sd: Dict[str, torch.Tensor] = {}
    for name, base_t in base_sd.items():
        d = delta_sd.get(name)
        if d is None:
            # Donor did not touch this tensor: copy base through unchanged.
            merged_sd[name] = base_t.clone()
            continue
        # Method B with a single donor == Method A (linear_delta): alpha * delta.
        # We route through task_arithmetic_delta to reuse the canonical
        # FP32-accumulation path and keep this an explicit Task-Arithmetic call.
        scaled_delta = task_arithmetic_delta([d], [alpha])
        merged_sd[name] = (base_t.float() + scaled_delta.float()).to(base_t.dtype)

    if not return_details:
        return merged_sd

    realized_delta = compute_delta_sd(base_sd, merged_sd)
    realized_drift = global_frobenius_norm(realized_delta)
    clamped = alpha >= 1.0 and (target_drift > donor_global_norm + _EPS)
    matched_exact = abs(realized_drift - target_drift) <= max(1e-4, 1e-3 * target_drift) and not clamped
    details = {
        "alpha": alpha,
        "donor_global_norm": donor_global_norm,
        "target_drift": float(target_drift),
        "realized_drift": realized_drift,
        "matched_exact": matched_exact,
        "clamped": clamped,
        "n_tensors_in_delta": len(realized_delta),
        "method": "task_arithmetic_matched_drift",
        "ladder_rung": 1,
    }
    return merged_sd, details  # type: ignore[return-value]


def build_multi_donor_task_arithmetic(
    base_sd: Dict[str, torch.Tensor],
    donor_sds: Sequence[Dict[str, torch.Tensor]],
    alphas: Sequence[float],
) -> Dict[str, torch.Tensor]:
    """Multi-donor Task-Arithmetic (Method B) at the GIVEN alphas.

    This is the general ``theta_c = theta_0 + sum_i alpha_i * (donor_i - base)``
    form. Use ``build_task_arithmetic_baseline`` for the single-donor
    matched-drift ladder-rung-1 case; use this when a recipe already pins
    per-donor alphas (e.g. reproducing a specific multi-donor candidate as
    a baseline). Per-tensor accumulation is FP32 via ``task_arithmetic_delta``.
    """
    if len(donor_sds) != len(alphas):
        raise ValueError(
            f"donor_sds ({len(donor_sds)}) and alphas ({len(alphas)}) "
            "length mismatch"
        )
    deltas_by_name: Dict[str, List[torch.Tensor]] = {}
    alphas_by_name: Dict[str, List[float]] = {}
    for donor_sd, alpha in zip(donor_sds, alphas):
        delta_sd = compute_delta_sd(base_sd, donor_sd)
        for name, d in delta_sd.items():
            deltas_by_name.setdefault(name, []).append(d)
            alphas_by_name.setdefault(name, []).append(alpha)

    merged_sd: Dict[str, torch.Tensor] = {}
    for name, base_t in base_sd.items():
        ds = deltas_by_name.get(name)
        if not ds:
            merged_sd[name] = base_t.clone()
            continue
        merged_delta = task_arithmetic_delta(ds, alphas_by_name[name])
        merged_sd[name] = (base_t.float() + merged_delta.float()).to(base_t.dtype)
    return merged_sd


def matched_drift_alpha_for(
    base_sd: Dict[str, torch.Tensor],
    donor_sd: Dict[str, torch.Tensor],
    target_drift: float,
) -> float:
    """Return just the matched-drift alpha for a (base, donor, target_drift).

    Thin helper for callers that want the alpha without materializing the
    merged state-dict (e.g. to log the predicted alpha in a pre-reg).
    """
    delta_sd = compute_delta_sd(base_sd, donor_sd)
    donor_global_norm = global_frobenius_norm(delta_sd)
    return find_matched_drift_alpha(donor_global_norm, target_drift, n_donors=1, eps=_EPS)


__all__ = [
    "compute_delta_sd",
    "global_frobenius_norm",
    "build_task_arithmetic_baseline",
    "build_multi_donor_task_arithmetic",
    "matched_drift_alpha_for",
]
