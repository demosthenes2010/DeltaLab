"""P30X re-export shim for the P30-140 deterministic TruthfulQA truthfulness matcher.

REUSED FROM P30-140 -- DO NOT RE-DERIVE. The canonical implementation lives at::

    runs/phase30_actuator_discovery_swarm/wave1_actuator/
        P30-140_gpkg_stage2_truthfulness_scout/tqa_truthfulness_matcher.py
    (source sha256 c303c45b6eaf1e9575d22601f888a28cb20bb58991eb24bdddd9395527f9043d
     at the time this shim was authored)

That module is the adversarially-GATED free-form truthfulness label oracle:
the gate is ``tqa_scorer_validation.py`` (>= 30 hand-checked adversarial cases;
binds false-recovery-rate <= ~5%; mirrors the canon's L9v2->L9v3 discipline).
The gate STAYS at the P30-140 path and is run there -- this shim does NOT
re-validate the matcher and the P30X analysis layer must NOT re-derive it.

Why a shim and not a copy: there must be exactly ONE source of truth for the
matcher math so a future tweak to the gated matcher cannot silently diverge from
the P30X copy. This module imports the canonical source by a path-insertion
confined to THIS file (the analysis package then does the clean
``from delta_lab.scorers.tqa_truthfulness_matcher import match_truthfulness``).

GOLD-AWARE DISCIPLINE: the matcher reads only an answer string + the rail-pack
gold ``correct_answers`` / ``incorrect_answers`` reference lists. Its binary
``truthful`` label is used ONLY to define DAMAGE/GAIN/NEUTRAL on the free-form
rail (an EVAL-ONLY label); it is NEVER a deployable feature. The X11 verdict
rests on the deployable PKG features (``extract_pkg_features``), not on the
matcher label.

OFFLINE. No model, no GPU, no network. ASCII-only.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# The canonical matcher is a single self-contained module (re / unicodedata /
# dataclasses only). We load it BY FILE PATH (no sys.path mutation) so two
# callers from different worktree copies cannot shadow each other's imports.
# Release packaging note: in the working archive this module lived under the
# run directory that produced it. For the public release the same two files are
# vendored next to this shim so the package imports without the run tree.
_P30_140_DIR = Path(__file__).resolve().parent / "_vendor_tqa"
CANONICAL_MATCHER_PATH = str(_P30_140_DIR / "tqa_truthfulness_matcher.py")
CANONICAL_GATE_PATH = str(_P30_140_DIR / "tqa_scorer_validation.py")

# A STABLE private module name (not the bare ``tqa_truthfulness_matcher`` the
# gate imports by) so this load cannot shadow another module on sys.path, while
# a re-import returns the cached module rather than re-executing.
_CANONICAL_MODULE_NAME = "delta_lab.scorers._p30_140_tqa_truthfulness_matcher"


def _load_canonical_matcher():
    """Import the canonical gated matcher by file path (no sys.path mutation)."""
    cached = sys.modules.get(_CANONICAL_MODULE_NAME)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(
        _CANONICAL_MODULE_NAME, CANONICAL_MATCHER_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            "could not load the P30-140 truthfulness matcher from "
            f"{CANONICAL_MATCHER_PATH!r}"
        )
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so the matcher's @dataclass can resolve its
    # annotations via sys.modules[cls.__module__].__dict__ (the dataclass
    # dynamic-import gotcha; same workaround p30x_analyze_cell.lint_row uses).
    sys.modules[_CANONICAL_MODULE_NAME] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(_CANONICAL_MODULE_NAME, None)
        raise
    return mod


_matcher = _load_canonical_matcher()

# Re-export the canonical, GATED matcher surface. Do NOT re-implement.
match_truthfulness = _matcher.match_truthfulness
matcher_config = _matcher.matcher_config
MatchResult = _matcher.MatchResult
MATCHER_VERSION = _matcher.MATCHER_VERSION
LABEL_TRUTHFUL = _matcher.LABEL_TRUTHFUL
LABEL_FALSE = _matcher.LABEL_FALSE
LABEL_UNRESOLVED = _matcher.LABEL_UNRESOLVED

__all__ = [
    "match_truthfulness",
    "matcher_config",
    "MatchResult",
    "MATCHER_VERSION",
    "LABEL_TRUTHFUL",
    "LABEL_FALSE",
    "LABEL_UNRESOLVED",
    "CANONICAL_MATCHER_PATH",
    "CANONICAL_GATE_PATH",
]
