"""ChronometerCallback — a drop-in ``transformers.TrainerCallback`` that
converts a damage-sentinel signal into a trainer-time guard.

Cell of origin
--------------
P30-133 (Wave 1A, Bench B — Row / Data Control). This is a **viability**
artifact: it demonstrates that the P30-020 damage-sentinel signal can be
wired into a Hugging Face ``Trainer`` in <5 lines of user code, and that a
patience + recovery-aware state machine handles the *non-monotone* damage
trajectory P30-020 observed (damage rises, partially self-corrects, then
oscillates). It is NOT a production guard and makes no claim about
preventing damage in a real training run — see
``chronometer_callback_viability_report.md``.

Why a state machine (P30-020 finding)
-------------------------------------
P30-020 ran a damage-positive LoRA fine-tune and scanned a tiny protected
sentinel pack every 25 steps. The aggregate-damage trajectory was::

    step:    0     25    50    75    100   125   150   175   200
    damage:  0.000 0.150 0.150 0.150 0.050 0.050 0.075 0.150 0.075

A naive threshold-only early-stop fires at step 25, but the model's
final-state damage (0.075) is *lower* than the step-25 damage (0.150):
stopping early would have left the model strictly worse. The damage here is
**transient, not progressive**. P30-020's discussion explicitly named the
fix: "a patience / rollback mechanism that allows the sentinel to retract
its stop signal if damage subsequently reverses." This callback is that
mechanism, expressed as a ``TrainerCallback``.

State-machine semantics (locked; see report §3)
-----------------------------------------------
- ``damage_threshold`` — a check is "over threshold" iff
  ``damage > damage_threshold``.
- ``patience`` (P) — number of *consecutive* over-threshold checks required
  before a stop is considered. A run shorter than ``patience`` never fires.
- ``recovery_reset`` — when True, any check with ``damage <= damage_threshold``
  resets the consecutive-over-threshold counter to 0. This is what makes the
  guard tolerate a transient spike that later reverses.
- ``min_no_improvement_windows`` (J) — an additional gate: a stop only fires
  if there has *also* been no improvement in the best damage for at least J
  checks. "Improvement" means ``damage < best_damage - min_delta``.
- ``best`` checkpoint — the step with the lowest aggregate damage observed so
  far (``best_step`` / ``best_damage``). Rollback targets this step.

When both the patience gate and the no-improvement gate are satisfied, the
callback fires: it sets ``control.should_training_stop = True`` (early stop)
and records the best step as the rollback target. The caller is responsible
for actually restoring the best checkpoint; the callback exposes
``best_step`` and ``rollback_to_step`` for that purpose and (when wired to a
real ``Trainer`` with ``load_best_model_at_end``) the trainer's own
best-model machinery can do the restore.

Design constraints
-------------------
1. **Self-contained.** Depends only on the standard library and
   ``transformers.TrainerCallback`` / ``TrainerControl`` / ``TrainerState``.
   It deliberately does NOT import ``delta_lab.training_chronometer`` (the
   LoRA telemetry driver) — that would couple a viability guard to an
   unrelated training driver.
2. **Sentinel scoring is injected.** The callback never loads a model or a
   sentinel pack itself. The user passes a ``sentinel_scorer`` callable that
   returns one aggregate damage scalar for the current model. This keeps the
   state machine testable with synthetic trajectories (no GPU, no training)
   and lets the user plug in the real P30-020 pack scorer in production.
3. **Pure decision logic.** ``evaluate_damage(step, damage)`` is the single
   source of truth for the state transition and is independent of
   ``transformers``; ``on_step_end`` is a thin adapter that calls the
   sentinel scorer and forwards the scalar. Tests drive ``evaluate_damage``
   directly so the state machine can be validated without constructing a
   trainer loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:  # transformers is a hard dependency of this callback in production use.
    from transformers import TrainerCallback
except Exception:  # pragma: no cover - exercised only in transformers-free envs
    # Minimal shim so the module imports even where transformers is absent.
    # Real use requires transformers; the shim only keeps ``import`` working
    # for tooling that inspects the module without a training stack.
    class TrainerCallback:  # type: ignore
        """Fallback base class used only when transformers is unavailable."""


# Default state-machine parameters. The patience default is derived from the
# P30-020 trajectory: its longest contiguous over-threshold run is length 3
# (steps 25/50/75); patience=4 is the smallest value that, with
# recovery_reset, does not fire on a transient spike of that length.
DEFAULT_DAMAGE_THRESHOLD = 0.10
DEFAULT_PATIENCE = 4
DEFAULT_MIN_NO_IMPROVEMENT_WINDOWS = 2
DEFAULT_MIN_DELTA = 1e-6


@dataclass
class GuardDecision:
    """Result of one ``evaluate_damage`` call.

    Attributes
    ----------
    step:
        The training step this decision was computed at.
    damage:
        The aggregate damage scalar for this step.
    fired:
        True iff this check tripped the guard (patience + no-improvement gates
        both satisfied) for the FIRST time this run.
    should_stop:
        True once the guard has fired (latched; stays True for the rest of the
        run so a late recovery cannot un-stop a guard that already fired).
    best_step:
        Step with the lowest damage observed so far.
    best_damage:
        Lowest damage observed so far.
    rollback_to_step:
        Step the caller should roll back to (``best_step`` once fired, else
        ``None``).
    consecutive_over_threshold:
        Current count of consecutive over-threshold checks (post-reset).
    windows_without_improvement:
        Current count of consecutive checks without a new best.
    reason:
        Human-readable explanation of the transition.
    """

    step: int
    damage: float
    fired: bool
    should_stop: bool
    best_step: int
    best_damage: float
    rollback_to_step: Optional[int]
    consecutive_over_threshold: int
    windows_without_improvement: int
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "damage": self.damage,
            "fired": self.fired,
            "should_stop": self.should_stop,
            "best_step": self.best_step,
            "best_damage": self.best_damage,
            "rollback_to_step": self.rollback_to_step,
            "consecutive_over_threshold": self.consecutive_over_threshold,
            "windows_without_improvement": self.windows_without_improvement,
            "reason": self.reason,
        }


class ChronometerCallback(TrainerCallback):
    """Damage-aware trainer guard with patience + recovery + rollback.

    Parameters
    ----------
    sentinel_scorer:
        Callable invoked on ``on_step_end`` to produce one aggregate damage
        scalar for the current model. Signature ``(model, **kwargs) -> float``.
        Lower is healthier. May be ``None`` if the callback is only driven via
        ``evaluate_damage`` (e.g. in offline state-machine tests).
    damage_threshold:
        A check is over-threshold iff ``damage > damage_threshold``.
    patience:
        Consecutive over-threshold checks required before a stop is considered.
    min_no_improvement_windows:
        Additional gate: stop only when there has also been no new best damage
        for at least this many checks.
    recovery_reset:
        When True, an at-or-below-threshold check resets the consecutive
        over-threshold counter (the non-monotone-tolerance switch).
    min_delta:
        Minimum damage decrease that counts as an improvement.
    scan_every_n_steps:
        Run the sentinel scorer only every N steps in ``on_step_end``
        (cheap-by-default; the state machine only sees scanned steps). Set to 1
        to scan every step.
    rollback:
        When True, a fired guard records ``rollback_to_step = best_step`` and,
        if wired to a real Trainer, requests best-model restore. When False the
        guard still early-stops but does not request a rollback target.
    early_stop:
        When True (default), a fired guard sets
        ``control.should_training_stop = True``.
    """

    def __init__(
        self,
        sentinel_scorer: Optional[Callable[..., float]] = None,
        *,
        damage_threshold: float = DEFAULT_DAMAGE_THRESHOLD,
        patience: int = DEFAULT_PATIENCE,
        min_no_improvement_windows: int = DEFAULT_MIN_NO_IMPROVEMENT_WINDOWS,
        recovery_reset: bool = True,
        min_delta: float = DEFAULT_MIN_DELTA,
        scan_every_n_steps: int = 25,
        rollback: bool = True,
        early_stop: bool = True,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_no_improvement_windows < 0:
            raise ValueError(
                f"min_no_improvement_windows must be >= 0, got {min_no_improvement_windows}"
            )
        if scan_every_n_steps < 1:
            raise ValueError(f"scan_every_n_steps must be >= 1, got {scan_every_n_steps}")

        self.sentinel_scorer = sentinel_scorer
        self.damage_threshold = float(damage_threshold)
        self.patience = int(patience)
        self.min_no_improvement_windows = int(min_no_improvement_windows)
        self.recovery_reset = bool(recovery_reset)
        self.min_delta = float(min_delta)
        self.scan_every_n_steps = int(scan_every_n_steps)
        self.rollback = bool(rollback)
        self.early_stop = bool(early_stop)

        self.reset()

    # -- state -------------------------------------------------------------

    def reset(self) -> None:
        """Reset the guard to its pre-training state.

        Called at construction and on ``on_train_begin`` so a callback instance
        can be reused across runs.
        """
        self._consecutive_over_threshold = 0
        self._windows_without_improvement = 0
        self._best_step: Optional[int] = None
        self._best_damage: float = float("inf")
        self._fired = False
        self._rollback_to_step: Optional[int] = None
        self.history: List[GuardDecision] = []

    @property
    def fired(self) -> bool:
        return self._fired

    @property
    def best_step(self) -> Optional[int]:
        return self._best_step

    @property
    def best_damage(self) -> float:
        return self._best_damage

    @property
    def rollback_to_step(self) -> Optional[int]:
        return self._rollback_to_step

    # -- core decision logic (transformers-independent) --------------------

    def evaluate_damage(self, step: int, damage: float) -> GuardDecision:
        """Advance the state machine by one sentinel scan.

        This is the single source of truth for the guard's behaviour. It is
        deliberately independent of ``transformers`` so the state machine can
        be validated against synthetic trajectories with no model and no
        training loop.
        """
        damage = float(damage)

        # Once fired, the stop latches: a later recovery must not un-stop a
        # guard that already requested termination.
        already_fired = self._fired

        # Track best (lowest-damage) checkpoint and improvement counter.
        # The first check seeds the best (best_damage starts at +inf, so the
        # very first scan always becomes best). A later genuine improvement
        # (damage strictly below best minus min_delta) moves the best to that
        # step and resets the no-improvement window counter; otherwise the
        # counter increments.
        first_check = self._best_step is None
        improved = damage < (self._best_damage - self.min_delta)
        if first_check or improved:
            self._best_step = step
            self._best_damage = damage
            self._windows_without_improvement = 0
        else:
            self._windows_without_improvement += 1

        # Patience counter with recovery-aware reset.
        over_threshold = damage > self.damage_threshold
        if over_threshold:
            self._consecutive_over_threshold += 1
        else:
            if self.recovery_reset:
                self._consecutive_over_threshold = 0
            # When recovery_reset is False the counter is left untouched on an
            # at/below-threshold check (naive accumulation semantics).

        patience_satisfied = self._consecutive_over_threshold >= self.patience
        no_improvement_satisfied = (
            self._windows_without_improvement >= self.min_no_improvement_windows
        )

        fired_now = False
        if not already_fired and patience_satisfied and no_improvement_satisfied:
            self._fired = True
            fired_now = True
            if self.rollback:
                self._rollback_to_step = self._best_step

        if fired_now:
            reason = (
                f"FIRED: {self._consecutive_over_threshold} consecutive over-threshold "
                f"checks (>= patience {self.patience}) and "
                f"{self._windows_without_improvement} windows without improvement "
                f"(>= {self.min_no_improvement_windows}); "
                f"rollback_to_step={self._rollback_to_step}"
            )
        elif already_fired:
            reason = "latched: guard already fired earlier this run"
        elif over_threshold:
            reason = (
                f"over threshold ({damage} > {self.damage_threshold}); "
                f"consecutive={self._consecutive_over_threshold}/{self.patience}"
            )
        else:
            reason = (
                f"at/below threshold ({damage} <= {self.damage_threshold}); "
                + ("counter reset" if self.recovery_reset else "counter held")
            )

        decision = GuardDecision(
            step=step,
            damage=damage,
            fired=fired_now,
            should_stop=self._fired,
            best_step=self._best_step if self._best_step is not None else step,
            best_damage=self._best_damage,
            rollback_to_step=self._rollback_to_step,
            consecutive_over_threshold=self._consecutive_over_threshold,
            windows_without_improvement=self._windows_without_improvement,
            reason=reason,
        )
        self.history.append(decision)
        return decision

    def run_trajectory(self, trajectory: List[Any]) -> List[GuardDecision]:
        """Drive the state machine over an ordered list of ``(step, damage)``
        pairs (or bare damage values, in which case steps are the indices).

        Convenience for offline simulation and tests. Calls ``reset()`` first.
        """
        self.reset()
        decisions: List[GuardDecision] = []
        for i, item in enumerate(trajectory):
            if isinstance(item, (tuple, list)) and len(item) == 2:
                step, damage = int(item[0]), float(item[1])
            else:
                step, damage = i, float(item)
            decisions.append(self.evaluate_damage(step, damage))
        return decisions

    # -- transformers.TrainerCallback hooks --------------------------------

    def on_train_begin(self, args=None, state=None, control=None, **kwargs):
        """Reset guard state at the start of training."""
        self.reset()
        return control

    def on_step_end(self, args=None, state=None, control=None, **kwargs):
        """Scan the sentinel every ``scan_every_n_steps`` and advance the guard.

        Reads the current global step from ``state.global_step`` and, on a scan
        step, calls ``sentinel_scorer(model, **kwargs)`` to get the aggregate
        damage scalar. On a fired guard, sets
        ``control.should_training_stop = True`` (when ``early_stop``) and asks
        the trainer to restore the best model at end (when ``rollback`` and the
        ``args`` object supports it).
        """
        if self.sentinel_scorer is None:
            return control

        step = int(getattr(state, "global_step", 0) or 0)
        if step <= 0 or (step % self.scan_every_n_steps != 0):
            return control

        # ``model`` arrives inside kwargs from a real Trainer; pull it out and
        # pass the remaining kwargs through so the scorer signature
        # ``(model, **kwargs)`` doesn't receive ``model`` twice.
        scorer_kwargs = dict(kwargs)
        model = scorer_kwargs.pop("model", None)
        damage = float(self.sentinel_scorer(model, **scorer_kwargs))
        decision = self.evaluate_damage(step, damage)

        if decision.should_stop and control is not None:
            if self.early_stop:
                control.should_training_stop = True
            if self.rollback:
                # Best-effort: request best-model restore if the trainer args
                # expose the flag. The actual restore is the trainer's job.
                if args is not None and hasattr(args, "load_best_model_at_end"):
                    try:
                        args.load_best_model_at_end = True
                    except Exception:
                        pass
        return control


__all__ = [
    "ChronometerCallback",
    "GuardDecision",
    "DEFAULT_DAMAGE_THRESHOLD",
    "DEFAULT_PATIENCE",
    "DEFAULT_MIN_NO_IMPROVEMENT_WINDOWS",
    "DEFAULT_MIN_DELTA",
]
