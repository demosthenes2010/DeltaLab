"""Distribution-modality detector via adjacent-quartile log-ratios.

This sensor decides whether a 1D distribution is unimodal or
"bimodal-gapped" using the LARGEST adjacent-quartile ratio. The
operational definition:

    bimodal_log_ratio = max(P50/P25, P75/P50)
    fired              = bimodal_log_ratio > threshold (default 3.0)

Why ``max`` rather than ``min``: the empirically-observed bimodal
patterns in this project are asymmetric across clusters. With OLMo's
H-3 reference shape (8 of 10 classes in the high cluster, 2 in the
low cluster), P25 lands in the low cluster's tail and P50 lands in
the high cluster, so ``P50/P25 ≈ 8×`` while ``P75/P50`` stays small.
The OLD ``min(...)``-based detector would have silently mis-labeled
this as unimodal. The corrected ``max(...)`` detector fires on it.

Cross-architecture validation (n=2; CLAIM_AMENDMENT_QUEUE_R15 A9):

  - **OLMo 3 7B**: bimodal_log_ratio > 3.0 fired correctly under
    ``max(...)``. (P13 T1-OLMO-CLOUD-V2.)
  - **Gemma 4 E4B**: bimodal_log_ratio = 9.91 fired correctly under
    ``max(...)``. P50/P25 = 9.91 vs P75/P50 = 2.26 — the OLD
    ``min(...)``-based detector would have NOT fired (2.26 < 3.0
    threshold). (Wave 1.A 008 fire 2026-05-06.)

This module is the canonical sensor; ``scripts/gemma_e4b_phase05_magnitude.py``
delegates here. Future cross-base fingerprint runs should also import
from this module rather than re-implementing the detector inline.

The decile-range alternative named in pre-reg §3.2 is left as future
work; this is the simpler, robust operationalization the activation
YAML's ``bimodal_log_ratio_threshold: 3.0`` parameterizes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple, Union


def quantiles(
    values: Sequence[float],
    probs: Tuple[float, ...] = (0.25, 0.50, 0.75),
) -> Dict[str, float]:
    """Return ``{f"P{int(p*100)}": value}`` quantiles via Type-7
    linear interpolation.

    Empty input → all NaN. Single-value input → single value at every
    probability. Used as the foundation for ``detect_bimodal``; exposed
    here so callers can compute auxiliary quantiles cheaply.

    Examples
    --------
    >>> q = quantiles([1.0, 2.0, 3.0, 4.0])
    >>> q["P25"], q["P50"], q["P75"]
    (1.75, 2.5, 3.25)
    """
    if not values:
        return {f"P{int(p * 100)}": float("nan") for p in probs}
    if len(values) == 1:
        return {f"P{int(p * 100)}": float(values[0]) for p in probs}
    sv = sorted(values)
    n = len(sv)
    out: Dict[str, float] = {}
    for p in probs:
        # Linear interpolation between order statistics (Type 7).
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            out[f"P{int(p * 100)}"] = float(sv[lo])
        else:
            frac = idx - lo
            out[f"P{int(p * 100)}"] = float(sv[lo] * (1 - frac) + sv[hi] * frac)
    return out


@dataclass(frozen=True)
class BimodalResult:
    """Structured bimodal-detector verdict.

    Both ``ratio_p50_over_p25`` and ``ratio_p75_over_p50`` are
    surfaced separately so a downstream reader can re-classify under
    a different rule (e.g. ``min``-based) without re-running the
    sensor. ``bimodal_log_ratio`` is the dispositional value used to
    decide ``fired``.
    """
    modality: str
    bimodal_log_ratio: float
    method: str
    n_samples: int
    fired: bool
    threshold: float
    ratio_p50_over_p25: float = float("nan")
    ratio_p75_over_p50: float = float("nan")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a plain dict for JSON serialization (matches the
        legacy `_detect_bimodal` return shape exactly)."""
        return {
            "modality": self.modality,
            "bimodal_log_ratio": self.bimodal_log_ratio,
            "ratio_p50_over_p25": self.ratio_p50_over_p25,
            "ratio_p75_over_p50": self.ratio_p75_over_p50,
            "method": self.method,
            "n_samples": self.n_samples,
            "fired": self.fired,
            "threshold": self.threshold,
        }


def detect_bimodal(
    delta_rel_values: Sequence[float],
    log_ratio_threshold: float = 3.0,
    *,
    return_dict: bool = False,
) -> Union[BimodalResult, Dict[str, Any]]:
    """Detect distribution modality via the largest adjacent-quartile ratio.

    Parameters
    ----------
    delta_rel_values : sequence of float
        Per-class (or per-tensor) magnitude values. Typically
        ``delta_rel = ||delta_t||_F^2 / ||base_t||_F^2`` aggregated by
        TensorClass. Negative values are accepted (the function only
        looks at ratios), but the canonical use case is non-negative.
    log_ratio_threshold : float, default 3.0
        The threshold above which ``bimodal_log_ratio`` triggers
        ``fired = True``. The pre-reg §3.2 default is 3.0.
    return_dict : bool, default False
        If True, returns a plain dict (matches the legacy
        ``_detect_bimodal`` return shape used by
        ``scripts/gemma_e4b_phase05_magnitude.py`` JSON output).
        If False, returns a ``BimodalResult`` dataclass.

    Returns
    -------
    BimodalResult | dict
        Structured verdict. See ``BimodalResult`` docstring.

    Edge cases
    ----------
    - Fewer than 4 samples → ``modality="unknown"``, ``fired=False``.
    - P25 = 0 with P50 > 0 → ``ratio_p50_over_p25 = inf`` (handled
      gracefully; tensor distributions don't typically hit this case
      because they're floored above zero).
    - Caller-side: pre-filter zero/near-zero values if a "P25 ratio
      blowup means missing data" interpretation is desired.
    """
    eps = 1e-12
    if len(delta_rel_values) < 4:
        result = BimodalResult(
            modality="unknown",
            bimodal_log_ratio=float("nan"),
            method="quartile_ratio_max",
            n_samples=len(delta_rel_values),
            fired=False,
            threshold=log_ratio_threshold,
        )
        return result.to_dict() if return_dict else result

    qs = quantiles(delta_rel_values, (0.25, 0.50, 0.75))
    p25 = qs["P25"]
    p50 = qs["P50"]
    p75 = qs["P75"]
    ratio_lo = p50 / (p25 + eps) if p25 > 0 else float("inf")
    ratio_hi = p75 / (p50 + eps) if p50 > 0 else float("inf")
    bimodal_ratio = max(ratio_lo, ratio_hi)
    fired = bool(bimodal_ratio > log_ratio_threshold)

    result = BimodalResult(
        modality="bimodal_2cluster" if fired else "unimodal",
        bimodal_log_ratio=float(bimodal_ratio),
        ratio_p50_over_p25=float(ratio_lo),
        ratio_p75_over_p50=float(ratio_hi),
        method="quartile_ratio_max",
        n_samples=len(delta_rel_values),
        fired=fired,
        threshold=log_ratio_threshold,
    )
    return result.to_dict() if return_dict else result


__all__ = [
    "BimodalResult",
    "detect_bimodal",
    "quantiles",
]
