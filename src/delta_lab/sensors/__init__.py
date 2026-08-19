"""Delta Lab shared sensors.

Module-level utilities for cross-script signal detection. Each sensor
lives in its own submodule and is documented + tested independently.

Current sensors:

  - ``bimodal``: distribution-modality detector via adjacent-quartile
    log-ratios. Used by Gemma E4B Phase 0.5 fingerprinting; promoted
    here from ``scripts/gemma_e4b_phase05_magnitude.py`` on
    2026-05-06 per CLAIM_AMENDMENT_QUEUE_R15 A9 after n=2
    cross-architecture validation (OLMo + Gemma).

Future sensors (R16 follow-ups):

  - ``surface_vector``: post-eval rail-vector PCA projection (Lane J
    activation pending).
  - ``per_class_drift``: per-tensor-class Frobenius² drift dump
    (R16 materializer extension).
"""
from __future__ import annotations

from .bimodal import (
    BimodalResult,
    detect_bimodal,
    quantiles,
)

__all__ = [
    "BimodalResult",
    "detect_bimodal",
    "quantiles",
]
