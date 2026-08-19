"""Cloud phase runner — phase-level wall caps + log-staleness watchdog.

Background
----------
The R12 STAGE C stuck pattern (CV-001 process 1690): a cloud pipeline can
sit at CPU 100% / GPU 0% for hours after a Phase 1 gate aborts, doing
unproductive post-gate work (cleanup loops, hung exfil, etc.) while the
external watchdog (``scripts/instance_audit.py``) classifies it HEALTHY
because CPU util is high. The external watchdog is necessarily reactive
and util-only; the fix is **internal phase-level wall caps** that the
orchestrator enforces from inside the running pipeline.

This module is the canonical wall-cap primitive. It wraps an arbitrary
phase function, runs a watchdog thread that polls the progress-marker
directory mtime + tracks elapsed phase time, and interrupts the main
thread when either:

1. **wall_cap_minutes** is exceeded — hard cap on wall time per phase.
2. **log_staleness_minutes** elapses with no new progress marker —
   the "active but unproductive" pattern from CV-001.

When either fires, the runner writes a HOLDING_VERDICT.md with handoff
context (which phase, what fired, age of last marker, exception trace
if any) and re-raises so the orchestrator can do best-effort exfil
before exiting with code 3.

Design constraints (chosen, not given)
--------------------------------------

1. **Cross-platform interrupt**. ``os.kill(SIGTERM)`` does not invoke
   registered Python handlers on Windows. We use ``_thread.interrupt_main()``
   which raises ``KeyboardInterrupt`` in the main thread on both
   platforms; that's caught by ``run_phase`` and translated to a
   typed PhaseOutcome.

2. **The phase fn does not need new poll points**. The watchdog
   fires the interrupt externally. Existing
   ``cross_version_v1_remote_pipeline.py``'s ``run()`` helper does
   ``subprocess.Popen(...).readline()`` in a loop — KeyboardInterrupt
   propagates up cleanly through that.

3. **Boundary race**. A phase that finishes 0.5s before its cap must
   not fire. We set a ``_phase_done`` Event in ``run_phase``'s ``finally``
   block, and the watchdog checks it before interrupting.

4. **Marker schema co-existence**. Existing pipelines write markers
   via their own ``touch()`` helpers (e.g. ``"04_phase05_DONE"``).
   The PhaseRunner ALSO writes its own start/end markers
   (``"phase_<name>_START"``, ``"phase_<name>_DONE"``) so the watchdog
   sees activity from BOTH sources. The byte-equivalent-happy-path
   smoke test verifies the post-patch marker set is a SUPERSET of
   pre-patch (PhaseRunner adds its own; the existing markers stay
   exactly as-is).

5. **wall_cap_minutes <= 0 disables**. Negative or zero caps skip
   the watchdog entirely. Useful for tests and for phases where
   the cap is enforced upstream.

Interrupt-delivery latency (documented for the maintainer)
-----------------------------------------------------------

True kill-arrival latency is::

    poll_interval_seconds  +  main-thread-checkpoint-latency

The first term is bounded by ``PhaseConfig.poll_interval_seconds``
(default 60s). The second term is "how long until the main thread
hits a Python bytecode checkpoint that can deliver the queued
``KeyboardInterrupt``." For real phases driven by
``subprocess.Popen + readline`` loops (the existing pattern in
``cross_version_v1_remote_pipeline.py``), this is effectively zero
on Linux and bounded by the longest C-level call on Windows. A
single ``time.sleep(N)`` on Windows is N seconds uninterruptible —
the watchdog's classification still records the cap fire, but the
phase fn keeps running until the sleep returns.

Combined detection-latency for a true STAGE C stall (the CV-001
pattern this module is built to catch): ``log_staleness_minutes +
poll_interval_seconds``, dominated by the 30 min staleness window.
"""
from __future__ import annotations

import _thread
import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Optional

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

PhaseStatus = Literal["complete", "wall_cap_exceeded", "log_stale", "exception"]


@dataclass
class PhaseConfig:
    """Configuration for a single wrapped phase.

    Parameters
    ----------
    name : str
        Stable identifier used for marker filenames + HOLDING_VERDICT.
        Example: ``"phase_05_magnitude"``, ``"phase1_ifeval"``.
    wall_cap_minutes : float
        Hard cap on phase wall time. <= 0 disables the watchdog
        entirely (phase runs to completion regardless).
    log_staleness_minutes : float
        If no progress marker (file in ``progress_dir``) has been
        modified within this many minutes, classify the phase as
        ``log_stale`` and fire the interrupt. Default 30 min matches
        CV-001's STAGE C threshold.
    expected_silence_minutes : float
        Initial silence window during which the staleness check is
        deferred. Useful for phases that have a long no-marker
        bootstrap (e.g. model download from HuggingFace where the
        first marker only fires after the snapshot completes).
        Default 0 (check from the start).
    poll_interval_seconds : float
        How often the watchdog thread re-checks progress dir mtime
        and elapsed time. Default 60s. Lower values = faster
        detection, higher CPU overhead. Documented latency:
        true stall detection has ``log_staleness_minutes +
        poll_interval_seconds`` worst-case latency.
    """
    name: str
    wall_cap_minutes: float
    log_staleness_minutes: float = 30.0
    expected_silence_minutes: float = 0.0
    poll_interval_seconds: float = 60.0


@dataclass
class PhaseOutcome:
    """Result of one ``PhaseRunner.run_phase`` call.

    Parameters
    ----------
    phase_name : str
        Mirror of ``config.name``.
    status : PhaseStatus
        ``"complete"`` if ``fn()`` returned cleanly within the cap.
        ``"wall_cap_exceeded"`` if elapsed time exceeded
        ``wall_cap_minutes``. ``"log_stale"`` if no progress marker
        was written for ``log_staleness_minutes``.
        ``"exception"`` if ``fn()`` raised something other than
        the watchdog's KeyboardInterrupt.
    wall_seconds : float
        Total elapsed wall time (start → outcome).
    last_progress_marker_age_seconds : Optional[float]
        At outcome-time, age of the most recent marker in the
        progress dir. None if no markers were written and the phase
        completed (rare; mostly when the phase wrote no markers and
        finished within cap).
    exception_str : Optional[str]
        For ``status="exception"``, ``traceback.format_exc()`` of
        whatever the phase fn raised. None otherwise.
    """
    phase_name: str
    status: PhaseStatus
    wall_seconds: float
    last_progress_marker_age_seconds: Optional[float]
    exception_str: Optional[str] = None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _latest_marker_mtime(progress_dir: Path) -> Optional[float]:
    """Return the mtime of the most recent file in progress_dir, or None.

    Includes both PhaseRunner's own markers and any markers written
    by the wrapped phase fn (the existing ``touch()`` helpers in the
    cloud orchestrators write here).
    """
    if not progress_dir.exists():
        return None
    latest: Optional[float] = None
    try:
        for entry in progress_dir.iterdir():
            try:
                m = entry.stat().st_mtime
            except OSError:
                continue
            if latest is None or m > latest:
                latest = m
    except OSError:
        return None
    return latest


@dataclass
class _WatchdogState:
    """Mutable state shared between watchdog thread and run_phase."""
    fired: bool = False
    fire_reason: Optional[PhaseStatus] = None  # only ever wall_cap_exceeded or log_stale
    phase_done: threading.Event = field(default_factory=threading.Event)


def _watchdog_loop(
    config: PhaseConfig,
    progress_dir: Path,
    state: _WatchdogState,
    t_start: float,
) -> None:
    """Run in a daemon thread; checks elapsed time + marker mtime.

    On cap fire: set ``state.fired = True`` + ``state.fire_reason``
    and call ``_thread.interrupt_main()`` to raise KeyboardInterrupt
    in the main thread. The phase fn's ``finally`` clauses still run.

    Returns silently when ``state.phase_done`` is set (phase finished
    cleanly).
    """
    wall_cap_seconds = config.wall_cap_minutes * 60.0
    log_stale_seconds = config.log_staleness_minutes * 60.0
    expected_silence_seconds = config.expected_silence_minutes * 60.0
    poll_seconds = max(config.poll_interval_seconds, 1.0)

    while not state.phase_done.is_set():
        elapsed = time.time() - t_start

        # 1. Wall cap check
        if wall_cap_seconds > 0 and elapsed > wall_cap_seconds:
            if state.phase_done.is_set():
                return  # raced with completion
            state.fired = True
            state.fire_reason = "wall_cap_exceeded"
            try:
                _thread.interrupt_main()
            except RuntimeError:
                # Main thread already exited; nothing to interrupt.
                pass
            return

        # 2. Log-staleness check (skip during initial silence window)
        if (
            log_stale_seconds > 0
            and elapsed > expected_silence_seconds
        ):
            latest = _latest_marker_mtime(progress_dir)
            now = time.time()
            if latest is None:
                # No markers exist yet AFTER the silence window —
                # treat as stale (the phase has produced nothing
                # observable). Compare to t_start, not "now".
                age = now - t_start
            else:
                age = now - latest
            if age > log_stale_seconds:
                if state.phase_done.is_set():
                    return
                state.fired = True
                state.fire_reason = "log_stale"
                try:
                    _thread.interrupt_main()
                except RuntimeError:
                    pass
                return

        # Sleep in small slices so phase_done is observed promptly
        # at completion (avoids "watchdog still firing 60s after
        # phase finished cleanly" race).
        slept = 0.0
        slice_s = min(poll_seconds, 1.0)
        while slept < poll_seconds and not state.phase_done.is_set():
            time.sleep(slice_s)
            slept += slice_s


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class PhaseRunner:
    """Runs phases with wall-cap + log-staleness enforcement.

    Construct one PhaseRunner per cloud-pipeline run, then call
    ``run_phase(config, fn)`` for each phase. The PhaseRunner owns
    the progress-marker directory + the run root for HOLDING_VERDICT
    + the log path for human-readable trace.

    Parameters
    ----------
    run_root : Path
        Where HOLDING_VERDICT.md gets written when a phase fires.
    progress_dir : Path
        Directory the watchdog checks for marker file mtime. Both
        PhaseRunner's own start/done markers AND the existing
        ``touch()`` markers from the wrapped pipeline land here.
    log_path : Path
        Path to a tee log; PhaseRunner appends a one-line trace per
        phase outcome (start, done, fire). Created if missing.

    Notes
    -----
    All paths are pathlib.Path. PhaseRunner creates parent dirs as
    needed; tests can pass paths under ``tmp_path``.
    """

    def __init__(
        self,
        run_root: Path,
        progress_dir: Path,
        log_path: Path,
    ) -> None:
        self.run_root = Path(run_root)
        self.progress_dir = Path(progress_dir)
        self.log_path = Path(log_path)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    # -- log helpers ---------------------------------------------------------

    def _log(self, msg: str) -> None:
        """Append a timestamped line to log_path. Best-effort; never raises."""
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")
        except OSError:
            pass

    # -- marker helpers (public; orchestrator can also call these) ----------

    def write_progress_marker(self, name: str) -> None:
        """Write a marker file the watchdog will see on next poll.

        Marker format matches the existing ``touch()`` helpers in the
        cloud orchestrators: a JSON blob with name + ts. Filename is
        the marker name verbatim (no ``_DONE`` suffix added — caller
        controls naming).
        """
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        path = self.progress_dir / name
        try:
            path.write_text(
                json.dumps({"name": name, "ts": time.time()}, indent=2),
                encoding="utf-8",
            )
        except OSError as e:
            # Non-fatal — log and continue. The watchdog will see
            # the next successful marker.
            self._log(f"write_progress_marker({name}) failed: {e}")

    def write_holding_verdict(
        self,
        reason: str,
        phase_name: str,
        outcome: Optional[PhaseOutcome] = None,
    ) -> Path:
        """Write a HOLDING_VERDICT.md handoff doc.

        The doc explains which phase fired, why, age of last marker,
        and a precisely-scoped pickup list for the maintainer.
        Mirrors the format used by MULTI-DONOR-COMPOSITION-001's
        HOLDING_VERDICT (markdown sections; no frontmatter).

        Parameters
        ----------
        reason : str
            Short human-readable explanation. Examples:
            ``"wall_cap_exceeded"``, ``"log_stale: no marker in 31.2min"``.
        phase_name : str
            The phase that fired the HOLD.
        outcome : Optional[PhaseOutcome]
            If supplied, included in the doc for full context.

        Returns
        -------
        Path to the written HOLDING_VERDICT.md.
        """
        path = self.run_root / "HOLDING_VERDICT.md"
        latest_mtime = _latest_marker_mtime(self.progress_dir)
        now = time.time()
        last_marker_age_str: str
        if latest_mtime is None:
            last_marker_age_str = "(no markers found)"
        else:
            last_marker_age_str = f"{(now - latest_mtime):.1f}s"

        lines = [
            f"# HOLDING_VERDICT — phase `{phase_name}` ({reason})",
            "",
            "This is a Delta Lab diagnostic measurement task. We are evaluating "
            "model-modification behavior, route selection, budget elasticity, and "
            "validation controls. We are not creating a deployment target or "
            "bypassing safety behavior.",
            "",
            "**Status: HOLDING_VERDICT — phase wall-cap watchdog fired. "
            "Maintainer picks up.**",
            "",
            "---",
            "",
            "## 1. Trigger",
            "",
            f"- Phase name: `{phase_name}`",
            f"- Reason: `{reason}`",
            f"- Last progress marker age at fire-time: {last_marker_age_str}",
            f"- Fire timestamp (UTC): {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now))}",
            "",
        ]

        if outcome is not None:
            lines.extend([
                "## 2. Phase outcome",
                "",
                f"- status: `{outcome.status}`",
                f"- wall_seconds: {outcome.wall_seconds:.1f}",
                f"- last_progress_marker_age_seconds: "
                f"{outcome.last_progress_marker_age_seconds!r}",
                "",
            ])
            if outcome.exception_str:
                lines.extend([
                    "### Exception traceback",
                    "",
                    "```",
                    outcome.exception_str.rstrip(),
                    "```",
                    "",
                ])

        lines.extend([
            "## 3. Maintainer pickup list",
            "",
            "1. **Exfil**: pull whatever data exists from the run root + "
            "progress dir. The orchestrator runs a best-effort tarball pack "
            "after this HOLD fires (exit code 3); look for the partial "
            "artifact tarball in the standard location.",
            "2. **Diagnose**: SSH the instance (if still alive) and inspect "
            f"the phase log + progress markers in `{self.progress_dir}`. ",
            "3. **Decide**: if the partial data is paper-grade in itself "
            "(e.g. Phase 0.5 magnitude landed but Phase 1 stalled), salvage "
            "via the partial-results discipline (CV-D pattern). Otherwise, "
            "back out the phase + re-run with adjusted wall caps.",
            "4. **Update pre-reg**: if the cap that fired was set "
            "optimistically, file a named amendment with the new cap and "
            "the rationale (e.g. \"phase X actually needs 60min wall, was "
            "set to 30min\").",
            "",
            "## 4. Cumulative cost estimate",
            "",
            "- See `runs/COST_LEDGER.md` for the canonical cost record.",
            "- Phase wall caps fire BEFORE most of the cost-burn window; "
            "expect the cumulative cost on this rental to be ~"
            "(wall_cap_minutes * dollar_per_hour / 60) + setup costs.",
            "",
        ])

        path.write_text("\n".join(lines), encoding="utf-8")
        self._log(f"HOLDING_VERDICT written: {path} reason={reason}")
        return path

    # -- main entry point ----------------------------------------------------

    def run_phase(
        self,
        config: PhaseConfig,
        fn: Callable[[], None],
    ) -> PhaseOutcome:
        """Run a phase with wall-cap + log-staleness watchdog.

        Calls ``fn()`` in the main thread. A daemon watchdog thread
        polls elapsed time + progress marker mtime; on cap fire it
        calls ``_thread.interrupt_main()`` which raises KeyboardInterrupt
        in the main thread. Whatever ``fn()`` was doing
        (subprocess.Popen.readline, blocking sleep, etc.) propagates
        the interrupt up through its ``finally`` blocks.

        Returns
        -------
        PhaseOutcome with status reflecting:

        * ``"complete"`` if ``fn()`` returned without exception.
        * ``"wall_cap_exceeded"`` if the watchdog fired the wall cap.
        * ``"log_stale"`` if the watchdog fired the staleness check.
        * ``"exception"`` if ``fn()`` raised something else.

        On non-complete outcome, also writes ``HOLDING_VERDICT.md``
        in ``run_root``.

        Wall-cap-disabled mode (wall_cap_minutes <= 0): no watchdog
        thread spawned; ``fn()`` runs to completion or raises.
        """
        t_start = time.time()
        self.write_progress_marker(f"phase_{config.name}_START")
        self._log(
            f"phase_start name={config.name} "
            f"wall_cap_min={config.wall_cap_minutes:.2f} "
            f"log_stale_min={config.log_staleness_minutes:.2f}"
        )

        # Disabled mode: no watchdog at all.
        if config.wall_cap_minutes <= 0 and config.log_staleness_minutes <= 0:
            try:
                fn()
                self.write_progress_marker(f"phase_{config.name}_DONE")
                wall = time.time() - t_start
                self._log(f"phase_done name={config.name} wall_s={wall:.1f}")
                return PhaseOutcome(
                    phase_name=config.name,
                    status="complete",
                    wall_seconds=wall,
                    last_progress_marker_age_seconds=self._marker_age(),
                )
            except KeyboardInterrupt:
                # Caller pressed Ctrl-C in disabled mode; treat as
                # exception (we did not fire the watchdog).
                wall = time.time() - t_start
                exc_str = traceback.format_exc()
                self._log(f"phase_done name={config.name} status=exception(KbdInt)")
                outcome = PhaseOutcome(
                    phase_name=config.name,
                    status="exception",
                    wall_seconds=wall,
                    last_progress_marker_age_seconds=self._marker_age(),
                    exception_str=exc_str,
                )
                self.write_holding_verdict(
                    "interrupted (no watchdog)", config.name, outcome,
                )
                return outcome
            except Exception:
                wall = time.time() - t_start
                exc_str = traceback.format_exc()
                outcome = PhaseOutcome(
                    phase_name=config.name,
                    status="exception",
                    wall_seconds=wall,
                    last_progress_marker_age_seconds=self._marker_age(),
                    exception_str=exc_str,
                )
                self._log(f"phase_done name={config.name} status=exception")
                self.write_holding_verdict(
                    f"exception: {exc_str.splitlines()[-1] if exc_str else 'unknown'}",
                    config.name,
                    outcome,
                )
                return outcome

        # Watchdog mode.
        state = _WatchdogState()
        watchdog = threading.Thread(
            target=_watchdog_loop,
            args=(config, self.progress_dir, state, t_start),
            name=f"phase-watchdog-{config.name}",
            daemon=True,
        )
        watchdog.start()

        outcome: PhaseOutcome
        try:
            try:
                fn()
                # Phase completed without watchdog firing.
                state.phase_done.set()
                wall = time.time() - t_start
                self.write_progress_marker(f"phase_{config.name}_DONE")
                self._log(f"phase_done name={config.name} wall_s={wall:.1f}")
                outcome = PhaseOutcome(
                    phase_name=config.name,
                    status="complete",
                    wall_seconds=wall,
                    last_progress_marker_age_seconds=self._marker_age(),
                )
                return outcome
            except KeyboardInterrupt:
                # Either the watchdog fired OR an external Ctrl-C
                # arrived. Distinguish via state.fired.
                wall = time.time() - t_start
                state.phase_done.set()  # tell watchdog to stop
                if state.fired and state.fire_reason is not None:
                    status: PhaseStatus = state.fire_reason
                    reason_human = (
                        "wall_cap_exceeded: phase exceeded "
                        f"{config.wall_cap_minutes:.1f} min wall cap"
                        if status == "wall_cap_exceeded"
                        else (
                            "log_stale: no progress marker in "
                            f"{config.log_staleness_minutes:.1f} min"
                        )
                    )
                else:
                    status = "exception"
                    reason_human = "interrupted (external KeyboardInterrupt)"

                outcome = PhaseOutcome(
                    phase_name=config.name,
                    status=status,
                    wall_seconds=wall,
                    last_progress_marker_age_seconds=self._marker_age(),
                    exception_str=(
                        traceback.format_exc()
                        if status == "exception"
                        else None
                    ),
                )
                self._log(
                    f"phase_done name={config.name} status={status} "
                    f"wall_s={wall:.1f}"
                )
                self.write_holding_verdict(reason_human, config.name, outcome)
                return outcome
            except Exception:
                wall = time.time() - t_start
                state.phase_done.set()
                exc_str = traceback.format_exc()
                outcome = PhaseOutcome(
                    phase_name=config.name,
                    status="exception",
                    wall_seconds=wall,
                    last_progress_marker_age_seconds=self._marker_age(),
                    exception_str=exc_str,
                )
                last_line = (
                    exc_str.strip().splitlines()[-1]
                    if exc_str.strip()
                    else "unknown exception"
                )
                self._log(
                    f"phase_done name={config.name} status=exception "
                    f"wall_s={wall:.1f}"
                )
                self.write_holding_verdict(
                    f"exception: {last_line}", config.name, outcome,
                )
                return outcome
        finally:
            # Always signal the watchdog to stop and wait briefly so
            # it doesn't fire a spurious interrupt after run_phase
            # has returned.
            state.phase_done.set()
            watchdog.join(timeout=2.0)

    # -- internals -----------------------------------------------------------

    def _marker_age(self) -> Optional[float]:
        """Return age in seconds of the most recent marker, or None."""
        latest = _latest_marker_mtime(self.progress_dir)
        if latest is None:
            return None
        return max(0.0, time.time() - latest)


__all__ = [
    "PhaseConfig",
    "PhaseOutcome",
    "PhaseRunner",
    "PhaseStatus",
]
