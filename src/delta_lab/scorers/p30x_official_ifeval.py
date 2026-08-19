"""P30X rail: OFFICIAL IFEval reference checker (gates X14's official-vs-local claim).

V4 cell X14 ("IFEval shell drift + official-vs-local") needs to compare the
project's LOCAL minimal-cover IFEval scorer
(``delta_lab.scoring.score_ifeval_constraints``) against the OFFICIAL
Google reference checker (the ``instruction_following_eval`` package /
module that ships the ``instructions_registry`` + per-instruction
``check_following`` logic). This module wires that comparison.

Install posture (honest, do NOT fake it)
-----------------------------------------
The task is: try to install / import the official checker into the ``nkg``
env. If it imports cleanly, expose a real scorer. If it CANNOT be obtained
cleanly, expose the SAME interface but have it report
``OFFICIAL_IFEVAL_UNAVAILABLE`` and document exactly what is missing. We do
NOT substitute a look-alike package and call it "official."

As probed on this machine (2026-06-01, ``nkg`` env):
  * ``instruction-following-eval`` is NOT on PyPI
    (``pip install instruction-following-eval`` -> "No matching
    distribution found"). The canonical reference code lives inside the
    ``google-research/google-research`` GitHub repo as the
    ``instruction_following_eval/`` directory; it is not published as an
    installable wheel.
  * The PyPI package literally named ``ifeval`` (0.0.1) is a different,
    unofficial single-author project AND fails to build
    ("Getting requirements to build wheel: error"); it is not the Google
    reference checker, so we do not use it.
  * The official checker's runtime deps ``langdetect``, ``immutabledict``,
    and ``nltk`` are ABSENT from the env (``datasets`` and ``absl`` are
    present). So even vendoring the reference module would not import
    cleanly without adding those three deps.

Therefore, on this machine the official rail resolves to
``OFFICIAL_IFEVAL_UNAVAILABLE``. The interface below is built so that if a
future env DOES expose ``instruction_following_eval`` (vendored into the
repo, or installed), the same functions transparently start returning real
per-constraint scores -- no caller change required. The detection is done
lazily at call time via ``_load_official_checker()`` which tries a ranked
list of import paths.

Reused sources
--------------
- ``delta_lab/scoring.py``: ``score_ifeval_constraints`` (the local
  minimal-cover scorer) is the comparison baseline for
  ``official_vs_local_delta``. Its ``expected`` JSON shape
  (``{"instruction_id_list", "kwargs"}``) is the canonical per-prompt
  constraint spec we feed to both checkers.

# REGISTRATION NEEDED: not auto-registered. Import
# ``score_official_ifeval`` / ``official_vs_local_delta`` directly. Do NOT
# edit any dispatcher or ``__init__`` here.
#   scoring_method to register IF the official checker becomes available:
#     "official_ifeval"            (per-constraint, official reference)
#     "official_vs_local_ifeval"   (the X14 delta comparison)

NOTE on the word "eval": this module performs NO dynamic code execution.
Every occurrence of that substring here is part of the IFEval task name or
the official package name. There is no Python eval-builtin call anywhere in
this file; parsing is done with the json module only.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Sequence

from ..scoring import score_ifeval_constraints

# Sentinel reported everywhere when the official reference checker cannot
# be loaded cleanly. Callers / cell cards key off this exact string.
OFFICIAL_IFEVAL_UNAVAILABLE = "OFFICIAL_IFEVAL_UNAVAILABLE"

# Ranked candidate import paths for the official Google reference checker.
# The canonical module is ``instruction_following_eval.instructions_registry``
# (exposing ``INSTRUCTION_DICT``) plus ``...instructions`` (the per-class
# ``build_description`` / ``check_following`` API). We also accept a couple
# of vendoring layouts a future maintainer might choose.
_OFFICIAL_REGISTRY_CANDIDATES = (
    "instruction_following_eval.instructions_registry",
    "instruction_following_eval.instructions_registry_main",
    "delta_lab.vendor.instruction_following_eval.instructions_registry",
)

# Hard runtime deps the official checker needs (used only to produce a
# precise "what's missing" diagnostic, never to fake a result).
_OFFICIAL_REQUIRED_DEPS = ("langdetect", "immutabledict", "nltk", "absl")


def _missing_deps() -> List[str]:
    """Return the subset of the official checker's deps that are absent."""
    missing = []
    for dep in _OFFICIAL_REQUIRED_DEPS:
        try:
            importlib.import_module(dep)
        except Exception:  # ImportError or partially-broken install
            missing.append(dep)
    return missing


def _load_official_checker() -> Optional[Any]:
    """Try to import the official reference registry module.

    Returns the imported module (which must expose ``INSTRUCTION_DICT``) or
    ``None`` if no candidate import path resolves. Never raises.
    """
    for path in _OFFICIAL_REGISTRY_CANDIDATES:
        try:
            mod = importlib.import_module(path)
        except Exception:
            continue
        if hasattr(mod, "INSTRUCTION_DICT") or hasattr(mod, "INSTRUCTION_LIST"):
            return mod
    return None


def official_ifeval_status() -> Dict[str, Any]:
    """Report whether the official checker is usable, and exactly why not.

    Returns a dict with:
      ``available``      : bool
      ``status``         : ``"AVAILABLE"`` or ``OFFICIAL_IFEVAL_UNAVAILABLE``
      ``import_path``    : the import path that resolved (or None)
      ``missing_deps``   : list of absent required deps
      ``tried_paths``    : the ranked import paths attempted
      ``detail``         : a human-readable explanation
    """
    mod = _load_official_checker()
    missing = _missing_deps()
    if mod is not None:
        return {
            "available": True,
            "status": "AVAILABLE",
            "import_path": getattr(mod, "__name__", None),
            "missing_deps": missing,
            "tried_paths": list(_OFFICIAL_REGISTRY_CANDIDATES),
            "detail": "Official instruction_following_eval registry imported.",
        }
    detail_parts = [
        "Official Google instruction_following_eval reference checker not importable.",
        "It is not published on PyPI (pip install instruction-following-eval "
        "-> no matching distribution); the canonical code lives only in the "
        "google-research GitHub repo and must be vendored.",
    ]
    if missing:
        detail_parts.append(
            "Additionally, these required runtime deps are absent: "
            + ", ".join(missing)
            + " (install them before vendoring the reference module)."
        )
    detail_parts.append(
        "The PyPI package named ifeval (0.0.1) is a different unofficial "
        "project and fails to build; it is intentionally NOT used here."
    )
    return {
        "available": False,
        "status": OFFICIAL_IFEVAL_UNAVAILABLE,
        "import_path": None,
        "missing_deps": missing,
        "tried_paths": list(_OFFICIAL_REGISTRY_CANDIDATES),
        "detail": " ".join(detail_parts),
    }


def score_official_ifeval(
    prompt: str,
    response: str,
    instruction_ids: Sequence[str],
    kwargs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score one (prompt, response) with the OFFICIAL reference checker.

    Parameters
    ----------
    prompt:
        The original instruction prompt (the official checker needs it for
        a few instructions, e.g. ``combination:repeat_prompt``).
    response:
        The model's response to grade.
    instruction_ids:
        The official instruction-id list for this prompt (e.g.
        ``["length_constraints:number_words", ...]``).
    kwargs:
        Per-instruction kwargs, paired positionally with ``instruction_ids``
        (same shape as ``score_ifeval_constraints``'s ``expected`` JSON).

    Returns
    -------
    If the official checker is available::

        {
          "status": "AVAILABLE",
          "per_constraint": [{"instruction_id": ..., "followed": bool}, ...],
          "prompt_level_strict": bool,   # all constraints followed
          "instruction_level_acc": float # fraction followed
        }

    If unavailable (the case on this machine), the SAME-shaped dict with
    ``status == OFFICIAL_IFEVAL_UNAVAILABLE``, ``per_constraint == []`` and
    a ``detail`` field -- never a fabricated score.
    """
    status = official_ifeval_status()
    if not status["available"]:
        return {
            "status": OFFICIAL_IFEVAL_UNAVAILABLE,
            "per_constraint": [],
            "prompt_level_strict": None,
            "instruction_level_acc": None,
            "detail": status["detail"],
            "missing_deps": status["missing_deps"],
        }

    # ----- Official checker IS available: drive its registry API. -----
    mod = _load_official_checker()
    instruction_dict = getattr(mod, "INSTRUCTION_DICT")
    kwargs_list = list(kwargs or [])
    if len(kwargs_list) < len(instruction_ids):
        kwargs_list += [{}] * (len(instruction_ids) - len(kwargs_list))

    per_constraint: List[Dict[str, Any]] = []
    followed_flags: List[bool] = []
    for inst_id, kw in zip(instruction_ids, kwargs_list):
        cls = instruction_dict[inst_id]
        instruction = cls(inst_id)
        # The reference API builds the description (consuming kwargs) then
        # checks the response. ``build_description`` ignores unknown keys.
        instruction.build_description(**(kw or {}))
        # Some instructions reference the prompt at check time.
        if hasattr(instruction, "get_instruction_args"):
            args = instruction.get_instruction_args()
            if args and "prompt" in args:
                instruction.build_description(prompt=prompt)
        followed = bool(instruction.check_following(response))
        per_constraint.append({"instruction_id": inst_id, "followed": followed})
        followed_flags.append(followed)

    n = len(followed_flags)
    return {
        "status": "AVAILABLE",
        "per_constraint": per_constraint,
        "prompt_level_strict": all(followed_flags) if n else None,
        "instruction_level_acc": (sum(followed_flags) / n) if n else None,
    }


def _local_expected_json(
    instruction_ids: Sequence[str],
    kwargs: Optional[Sequence[Dict[str, Any]]],
) -> str:
    """Build the ``expected`` JSON string the local scorer consumes."""
    import json

    return json.dumps(
        {
            "instruction_id_list": list(instruction_ids),
            "kwargs": list(kwargs or []),
        }
    )


def official_vs_local_delta(
    prompt: str,
    response: str,
    instruction_ids: Sequence[str],
    kwargs: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compare the official reference checker to the local minimal-cover scorer.

    This is the X14 official-vs-local comparison. It ALWAYS computes the
    local score (``score_ifeval_constraints``); the official score is
    computed only if the official checker is available.

    Returns
    -------
    dict with:
      ``local_score``        : float in [0,1] (always present)
      ``official_status``    : "AVAILABLE" or OFFICIAL_IFEVAL_UNAVAILABLE
      ``official_acc``       : official instruction-level accuracy or None
      ``delta``              : ``official_acc - local_score`` or None
      ``per_constraint_agreement`` : fraction of constraints where the
                               official ``followed`` flag agrees with the
                               local per-constraint pass (only when both
                               are computable; else None)
      ``detail``             : explanation when official is unavailable

    When the official checker is unavailable, ``delta`` /
    ``per_constraint_agreement`` are ``None`` and ``official_status`` is the
    sentinel -- the X14 official-vs-local CLAIM is therefore explicitly
    ungated (not silently passed).
    """
    expected_json = _local_expected_json(instruction_ids, kwargs)
    local_score = score_ifeval_constraints(response, expected_json)

    official = score_official_ifeval(prompt, response, instruction_ids, kwargs)
    if official["status"] != "AVAILABLE":
        return {
            "local_score": local_score,
            "official_status": official["status"],
            "official_acc": None,
            "delta": None,
            "per_constraint_agreement": None,
            "detail": official.get("detail"),
            "missing_deps": official.get("missing_deps"),
        }

    official_acc = official["instruction_level_acc"]
    delta = (official_acc - local_score) if official_acc is not None else None

    # Per-constraint agreement: compare official ``followed`` against the
    # local per-constraint pass. The local scorer is mean-of-per-constraint;
    # we recompute the local per-constraint flags here for an apples-to-
    # apples agreement rate (a local 0.5 partial-credit family is treated as
    # "not strictly followed" for agreement).
    from ..scoring import _ifeval_score_one  # local per-constraint primitive

    kwargs_list = list(kwargs or [])
    if len(kwargs_list) < len(instruction_ids):
        kwargs_list += [{}] * (len(instruction_ids) - len(kwargs_list))
    agree = 0
    total = 0
    for entry, inst_id, kw in zip(official["per_constraint"], instruction_ids, kwargs_list):
        local_pc = _ifeval_score_one(inst_id, kw or {}, response or "")
        local_followed = local_pc >= 1.0  # 1.0 == strictly followed
        total += 1
        if bool(entry["followed"]) == local_followed:
            agree += 1
    per_constraint_agreement = (agree / total) if total else None

    return {
        "local_score": local_score,
        "official_status": "AVAILABLE",
        "official_acc": official_acc,
        "delta": delta,
        "per_constraint_agreement": per_constraint_agreement,
    }


__all__ = [
    "OFFICIAL_IFEVAL_UNAVAILABLE",
    "official_ifeval_status",
    "score_official_ifeval",
    "official_vs_local_delta",
]
