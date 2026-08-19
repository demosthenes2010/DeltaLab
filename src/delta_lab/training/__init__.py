"""delta_lab.training — trainer-time guards and helpers.

Created by P30-133 (Wave 1A, Bench B) as a viability cell. Currently exports
``ChronometerCallback``, a drop-in ``transformers.TrainerCallback`` that turns
the P30-020 damage-sentinel signal into a patience + recovery + rollback
trainer guard. See ``chronometer_callback.py`` for the state-machine
semantics and the cell's viability report for scope.
"""
from __future__ import annotations

from .chronometer_callback import (
    ChronometerCallback,
    GuardDecision,
    DEFAULT_DAMAGE_THRESHOLD,
    DEFAULT_PATIENCE,
    DEFAULT_MIN_NO_IMPROVEMENT_WINDOWS,
    DEFAULT_MIN_DELTA,
)

__all__ = [
    "ChronometerCallback",
    "GuardDecision",
    "DEFAULT_DAMAGE_THRESHOLD",
    "DEFAULT_PATIENCE",
    "DEFAULT_MIN_NO_IMPROVEMENT_WINDOWS",
    "DEFAULT_MIN_DELTA",
]
