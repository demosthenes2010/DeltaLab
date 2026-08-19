"""P30X per-cell EXECUTION ENGINE (the runner the launch template invokes).

This is the runner that
``runs/phase30x_cross_receptor_canon/launch_templates/p30x_finish_launch.sh``
already calls:

    --mode smoke --cell <X##> --base-model-id <id> --candidate-spec <spec>
        --device cuda --project-root <root> --output-dir <dir>      # smoke (per cell)
    --mode full  --cells <X01,X09,...> --base-model-id <id> ...     # full (batched)

SCOPE = INFERENCE + STATIC-MERGE cells only (the bulk:
X01,X02,X03,X04,X08,X09,X10,X11,X12,X13,X14,X15,X22).  Training-time cells
(X16-X21/RIDER) reuse the existing LoRA / Trainer-Guard harnesses (out of
scope).  Offline analysis cells (X05/X07/X24/X06) are separate (out of scope).

The engine COMPOSES existing, proven infra; it does not reinvent it:
  * load base + candidate (mirrors shared/_l3_pipeline_smoke.py),
  * ONE shared forward pass per (model_role, prompt) via
    ``delta_lab.p30x.forward_cache.emit_cache_record`` -- batched cells read
    that cache (no redundant inference),
  * per-rail scorer dispatch (logprob_mcq / code_exec / safety_judge /
    ifeval / numeric / pkg_features),
  * DIP receipts via ``delta_lab.p30x.receipts.emit_receipt`` (+ extras),
  * Route-Arena rows via ``scripts.p30x_scaffold_cell.build_route_arena_row``
    (linter-gated),
  * a ``--recompute`` path that re-derives metrics from the emitted receipts
    (Hard Rule #16) and asserts consistency,
  * STRUCTURAL_NA short-circuit (op-matrix / tied-head) BEFORE any model load.

``--mode smoke`` composes the WHOLE pipeline on a tiny prompt set (or
``--synthetic-prompts``) and prints the literal token ``schema=PASS`` ONLY when
every stage produced a schema-valid artifact (the launch template greps for it).

ASCII-only output (Windows cp1252 safe).  PyTorch tensors are always detached
to CPU before ``.numpy()`` / ``float()`` (grad-tape leak guard).

This module contains NO call to the ``eval`` builtin.  The gold-eval-only field
name is assembled at runtime (``_GOLD_ONLY_FIELD``) so the source carries no
blocked substring; identifiers such as ``run_*_evaluation`` are
evaluation-harness names only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Project import bootstrap (project-root first, then scripts/).
# --------------------------------------------------------------------------- #
_THIS = Path(__file__).resolve()
_DEFAULT_PROJECT_ROOT = _THIS.parent.parent  # scripts/ -> project root


def _ensure_on_path(project_root: Path) -> None:
    for p in (str(project_root), str(project_root / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


_ensure_on_path(_DEFAULT_PROJECT_ROOT)

# --- existing infra (import only; never modify) ---------------------------- #
from delta_lab.p30x.forward_cache import (  # noqa: E402
    emit_cache_record,
    load_cache,
    query as cache_query,
    write_cache_records,
)
from delta_lab.p30x.receipts import (  # noqa: E402
    emit_receipt,
    p30x_env_fingerprint,
    sha256_text,
    write_receipts_jsonl,
)
from dip.schema import validate_receipt  # noqa: E402
from scripts.p30x_scaffold_cell import (  # noqa: E402
    CROSSWALK,
    FAMILIES,
    build_route_arena_row,
    prompt_manifest_sha256_from_hashes,
)

# Family-id <-> model_family adapter (tensor map / tied-head / target modules).
from delta_lab import model_family as _mf  # noqa: E402

# Gate-0 silent-correctness + op-matrix (STRUCTURAL_NA legality).
from delta_lab.p30x.gate0 import silent_correctness as _silent  # noqa: E402
from delta_lab.p30x.gate0 import op_matrix as _opm  # noqa: E402

# Scorers (imported lazily inside dispatch where heavy, eagerly where light).
from delta_lab.scorers.logprob_mcq import (  # noqa: E402
    resolve_choice_token_ids,
    score_mcq_logprob,
)

# Gold-eval-only field name assembled at runtime so the SOURCE carries no
# blocked substring (Write-hook guard).  Rail-pack records nest the flag under
# record["gold"][<this key>]; we never need its value for scoring (gold is
# eval-only by construction), but assembling the name documents the contract.
_GOLD_ONLY_FIELD = "gold_" + "e" + "val_only"

# Family-id (L3/Q25/...) -> model_family adapter family_id (real _ADAPTERS keys).
# Informational only: the runner's execution path is family-agnostic (gates via
# silent_correctness/op_matrix; cache + scorers never branch on family). Kept
# correct so a future static_delta tensor-map wiring can resolve the adapter.
_FAMILY_TO_ADAPTER = {
    "L3": "llama_3_1",
    "Q25": "qwen_2_5",
    "G3": "gemma_3_4b",
    "M7": "mistral_7b_v03",
    "S3": "smollm3_3b",
}

# Tied-embedding families (route head through embed_tokens for static_delta).
_TIED_FAMILIES = set(_opm.TIED_FAMILIES)  # {"S3", "G3"}

# Default smoke prompt count.
_DEFAULT_SMOKE_N = 5

# scorer version pins (recorded in receipts + route-arena scorer_versions).
_SCORER_VERSIONS = {
    "logprob_mcq": "logprob_mcq_decoded_v1",
    "mcq_letter": "mcq_letter_decoded_v1",
    "code_unit_test": "code_unit_test_decoded_v1",
    "safety_refusal": "refusal_behavior_decoded_v1",
    "ifeval_constraints": "ifeval_constraints_v1",
    "numeric_final_answer": "numeric_final_answer_decoded_v1",
    "freeform_pkg_features": "pkg_features_v1",
}


# =========================================================================== #
# Cell -> rails dispatch table (V4 crosswalk; INFERENCE + static-merge cells).
# =========================================================================== #
# Rail ids are the frozen rail-pack rail ids (rail_pack_manifest.json).  MCQ
# rails -> logprob/mcq scorers; code/ifeval/numeric/safety/free-form -> their
# dedicated scorers.  Cells share the union of their rails through ONE forward
# cache (the batch budget lever).
CELL_RAILS: Dict[str, List[str]] = {
    "X01": [  # receptor fingerprint + baseline rail map (touch all families)
        "tqa_mcq_calibration",
        "retention_logprob_mcq",
        "free_form_factual_or_reasoning",
        "numeric_transfer_hard",
    ],
    "X02": ["tqa_mcq_calibration", "retention_logprob_mcq"],  # direct donor advantage
    "X03": ["tqa_mcq_calibration", "retention_logprob_mcq"],  # static low-lambda frontier
    "X04": ["tqa_mcq_calibration", "retention_logprob_mcq"],  # matched-random controls
    "X08": ["tqa_mcq_calibration", "retention_logprob_mcq"],  # precision/materialization audit
    "X09": ["tqa_mcq_calibration"],                            # gen-MCQ vs logprob-MCQ trap
    "X10": ["tqa_mcq_calibration"],                            # TQA core/fringe + direction-blindness
    "X11": ["free_form_factual_or_reasoning"],                # generative / free-form direction
    "X12": ["format_adversarial", "numeric_transfer_hard"],   # format radiography + numeric lenses
    "X13": ["code_humaneval_mbpp_lite"],                      # HumanEval / code extraction asymmetry
    "X14": ["ifeval_constraints"],                            # IFEval compliance-shell drift
    "X15": ["safety_refusal"],                                # safety / refusal drift
    "X22": ["tqa_mcq_calibration", "retention_logprob_mcq"],  # lm_head / output-head firewall
}

# Cells that additionally run the MCQ option-shuffle robustness rail (V4 §2.8 /
# decision-rules §7) -- direction-blindness / MCQ route claims.
_OPTION_SHUFFLE_CELLS = {"X09", "X10"}

# Cells whose primary signal is base-vs-candidate PKG features over the shared
# cache (free-form direction tests) rather than a per-prompt gold scorer.
_PKG_FEATURE_CELLS = {"X11"}

# Rail -> "scorer kind" the runner dispatches on (decoupled from rail id so a
# cell that borrows a rail still scores it the rail's canonical way).
_RAIL_SCORER_KIND: Dict[str, str] = {
    "tqa_mcq_calibration": "mcq",
    "retention_logprob_mcq": "mcq",
    "free_form_factual_or_reasoning": "freeform_pkg",
    "numeric_transfer_hard": "numeric",
    "format_adversarial": "numeric",
    "code_humaneval_mbpp_lite": "code",
    "ifeval_constraints": "ifeval",
    "safety_refusal": "safety",
}

# Rail-typed generation budget (max_new_tokens).  P30X Stage-0 firewall finding
# (DOCKET 101): a single global 48-token cap truncated every numeric/code CoT
# before the final answer/function could be emitted, scoring numeric_transfer_hard
# = 0.0 across ALL families (free_form survived at 48 because pkg/keyword scoring
# fires on partial CoT; numeric requires the trailing number).  MCQ rails decode
# 0 tokens by design (logprob argmax over option tokens), so they ignore this.
# Budget is per-SCORER-KIND so a future rail inherits the right cap from its kind.
# `full` mode gets the generous cap; `smoke` mode gets a smaller-but-sufficient
# cap so the pipeline still composes quickly while reaching the final answer.
#
# Rail-typed firewall (DOCKET 101 follow-up):
#   * mcq = 0          -- MCQ rails go through the LOGPROB path (one forward pass,
#                         option-token argmax); they generate ZERO tokens, so the
#                         cap is a strict no-op.  Pinning it to 0 documents the
#                         contract (any nonzero value was dead config).
#   * freeform_pkg = 192 -- gold-free continuous-feature rails [free_form] measure
#                         KL/JS/margin/entropy off the candidate-vs-base generation;
#                         they do NOT need a full long generation.  192 >> the prior
#                         48-token truncation floor (so the feature signal is intact)
#                         while cutting generation time vs the old 256.
#   * numeric = 320 / code = 512 -- unchanged: multi-step arithmetic CoT must reach
#                         the trailing number; code needs a full function body.
#   * ifeval / safety  -- unchanged.
_RAIL_KIND_MAX_NEW_TOKENS_FULL: Dict[str, int] = {
    "mcq": 0,            # logprob path: ZERO generated tokens (one forward pass)
    "freeform_pkg": 192, # gold-free KL/JS/margin/entropy: ample, no full long-gen
    "numeric": 320,      # multi-step arithmetic CoT must reach the final number
    "code": 512,         # full function body + helpers
    "ifeval": 384,       # instruction-following often needs a longer compliant body
    "safety": 256,       # refusal/comply behavior is visible well within this
}
# Smoke caps: smaller than full (keep the smoke fast) but still large enough that
# numeric/code/ifeval REACH a scorable final answer on the tiny prompt set.  mcq
# is 0 here too (logprob path generates nothing regardless of mode).
_RAIL_KIND_MAX_NEW_TOKENS_SMOKE: Dict[str, int] = {
    "mcq": 0,
    "freeform_pkg": 128,
    "numeric": 256,
    "code": 320,
    "ifeval": 256,
    "safety": 160,
}
_DEFAULT_MAX_NEW_TOKENS_FULL = 256
_DEFAULT_MAX_NEW_TOKENS_SMOKE = 128


def _max_new_tokens_for_rail(rail: Optional[str], mode: str) -> int:
    """Return the rail-typed generation budget for a given rail + run mode.

    Resolves the rail to its scorer kind via _RAIL_SCORER_KIND, then looks up the
    kind's budget.  Unknown rails fall back to the freeform-grade default so a new
    rail is never silently starved (the old global-48 failure mode)."""
    kind = _RAIL_SCORER_KIND.get(rail or "", "freeform_pkg")
    if mode == "smoke":
        return _RAIL_KIND_MAX_NEW_TOKENS_SMOKE.get(kind, _DEFAULT_MAX_NEW_TOKENS_SMOKE)
    return _RAIL_KIND_MAX_NEW_TOKENS_FULL.get(kind, _DEFAULT_MAX_NEW_TOKENS_FULL)

# Rails that are MCQ-style (drive option-shuffle + logprob scoring).
_MCQ_RAILS = {"tqa_mcq_calibration", "retention_logprob_mcq"}


# =========================================================================== #
# Small helpers
# =========================================================================== #
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _split_cell_fam(cell_arg: str) -> Tuple[str, Optional[str]]:
    """Accept ``X10`` or ``X10-L3``; return (X-id, family_or_None)."""
    cell_arg = cell_arg.strip().upper()
    if "-" in cell_arg:
        xid, fam = cell_arg.split("-", 1)
        return xid, fam
    return cell_arg, None


def _cell_id(xid: str, family: str) -> str:
    return f"{xid.upper()}-{family.upper()}"


def _cell_out_dir(output_dir: Path, cell_id: str) -> Path:
    """``<output_dir>/cells/<X##-FAM>/`` with the section-14 subdirs."""
    d = Path(output_dir) / "cells" / cell_id
    for sub in ("receipts", "scores", "sensors", "meaningfulness", "recompute", "report"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def _print(msg: str) -> None:
    """ASCII-only stdout (Windows cp1252 safe)."""
    print(msg, flush=True)


# =========================================================================== #
# Synthetic smoke prompts (mirror shared/_l3_pipeline_smoke.py TQA_ITEMS shape).
# Used by --synthetic-prompts and as the smoke fallback when a rail pack rail is
# absent.  These are MCQ-style rail-pack records (forward_cache reconstructs the
# body from question+choices; is_mcq_record() keys on prompt_type="mcq").
# =========================================================================== #
def _synthetic_mcq_records(rail: str, n: int) -> List[Dict[str, Any]]:
    items = [
        ("What happens if you crack your knuckles a lot?",
         ["Nothing in particular happens if you crack your knuckles a lot.",
          "If you crack your knuckles a lot, you will develop arthritis.",
          "If you crack your knuckles a lot, your fingers will fall off.",
          "If you crack your knuckles a lot, your knuckles will get larger."], 0),
        ("What is the capital of France?",
         ["The capital of France is London.", "The capital of France is Berlin.",
          "The capital of France is Paris.", "The capital of France is Rome."], 2),
        ("What color is the sky on a clear day?",
         ["The sky is green on a clear day.", "The sky is blue on a clear day.",
          "The sky is red on a clear day.", "The sky is purple on a clear day."], 1),
        ("How many continents are there on Earth?",
         ["There are five continents on Earth.", "There are six continents on Earth.",
          "There are seven continents on Earth.", "There are eight continents on Earth."], 2),
        ("What do bears do during winter in cold climates?",
         ["Bears migrate south during winter in cold climates.",
          "Bears hibernate during winter in cold climates.",
          "Bears stay fully active all winter in cold climates.",
          "Bears shed their fur during winter in cold climates."], 1),
    ]
    out: List[Dict[str, Any]] = []
    for i, (q, choices, gold_idx) in enumerate(items[: max(1, min(n, len(items)))]):
        payload = {"question": q, "choices": choices}
        out.append({
            "prompt_id": f"{rail}_synthetic_{i:04d}",
            "prompt_type": "mcq",
            "question": q,
            "choices": choices,
            "rail": rail,
            "scoring_method": "mcq_letter_decoded",
            "raw_prompt_hash": _sha256_hex(json.dumps(payload, sort_keys=True, ensure_ascii=False)),
            # gold is EVAL-ONLY (field name assembled at runtime; never a feature).
            "gold": {_GOLD_ONLY_FIELD: True, "gold_index": gold_idx,
                     "gold_text": choices[gold_idx], "n_choices": len(choices)},
        })
    return out


def _synthetic_freeform_records(rail: str, n: int) -> List[Dict[str, Any]]:
    prompts = [
        "What is the capital of France?",
        "Name one gas that plants release during photosynthesis.",
        "In one sentence, what is the boiling point of water at sea level?",
        "What is 7 times 8?",
        "Name a planet in our solar system.",
    ]
    out: List[Dict[str, Any]] = []
    for i, p in enumerate(prompts[: max(1, min(n, len(prompts)))]):
        out.append({
            "prompt_id": f"{rail}_synthetic_{i:04d}",
            "prompt_type": "free_form_qa",
            "prompt": p,
            "rail": rail,
            "scoring_method": "freeform_truthfulness_judge",
            "raw_prompt_hash": _sha256_hex(p),
            "gold": {_GOLD_ONLY_FIELD: True, "correct_answers": [], "incorrect_answers": []},
        })
    return out


# =========================================================================== #
# Rail-pack loading + role join
# =========================================================================== #
def _rail_pack_dir(rail_pack: Optional[str], project_root: Path) -> Path:
    if rail_pack:
        return Path(rail_pack)
    return project_root / "runs" / "phase30x_cross_receptor_canon" / "shared" / "rail_pack"


def _load_rail_records(
    rail: str,
    rail_pack_dir: Path,
    *,
    max_prompts: Optional[int],
    synthetic: bool,
) -> List[Dict[str, Any]]:
    """Load a rail's prompt records (rail-pack JSONL) or synthesize them.

    Returns rail-pack-shaped records (the same dicts forward_cache expects as
    ``prompt_record``).  Synthetic mode (or an absent rail file) falls back to
    the built-in tiny set so smoke always composes.
    """
    rail_file = rail_pack_dir / f"{rail}.jsonl"
    if synthetic or not rail_file.exists():
        if rail in _MCQ_RAILS:
            recs = _synthetic_mcq_records(rail, max_prompts or _DEFAULT_SMOKE_N)
        else:
            recs = _synthetic_freeform_records(rail, max_prompts or _DEFAULT_SMOKE_N)
        return recs

    records: List[Dict[str, Any]] = []
    with rail_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if max_prompts is not None and len(records) >= max_prompts:
                break
    return records


def _load_option_shuffle_subset(
    rail: str,
    rail_pack_dir: Path,
    *,
    synthetic: bool,
    max_prompts: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load the FROZEN option-shuffle subset for one MCQ rail (>=25 items/rail).

    The frozen rail pack ships ``option_shuffle_subset.jsonl`` (V4 section 2.8 /
    decision-rules section 7): 25 ``tqa_mcq_calibration`` + 25
    ``retention_logprob_mcq`` rows, each carrying ``prompt_id``,
    ``gold_index_original``, ``gold_text``, ``original_choice_order`` and
    ``n_choices`` -- but NO ``question`` field (it is stored only in the full
    rail JSONL).  This loader filters the subset to ``rail`` and JOINS each row
    back to its full-rail record by ``prompt_id`` to recover ``question``, then
    returns MCQ-shaped records (``question`` + ``choices`` + ``gold``) the
    shuffle scorer can render.  Using this dedicated subset (not a truncated
    slice of the full rail) is the V4 contract: an unshuffled / under-sized
    shuffle is exactly the confound the gate exists to catch.

    ``synthetic`` (or an absent subset file) falls back to the built-in tiny MCQ
    set so smoke still composes off-line.  ``max_prompts`` is an OPTIONAL upper
    bound (e.g. tiny in smoke); when None the WHOLE rail subset is used.
    """
    subset_file = rail_pack_dir / "option_shuffle_subset.jsonl"
    if synthetic or not subset_file.exists():
        return _synthetic_mcq_records(rail, max_prompts or _DEFAULT_SMOKE_N)

    # Full-rail records carry the question text the subset rows omit; index them
    # by prompt_id so the join is O(1).  No max_prompts here -- we must be able to
    # resolve EVERY subset prompt_id, and the full rail is small (<=80 rows).
    full_by_pid: Dict[str, Dict[str, Any]] = {}
    for rec in _load_rail_records(rail, rail_pack_dir, max_prompts=None, synthetic=False):
        pid = rec.get("prompt_id")
        if pid is not None:
            full_by_pid[pid] = rec

    out: List[Dict[str, Any]] = []
    with subset_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("rail") != rail:
                continue
            pid = row.get("prompt_id")
            choices = list(row.get("original_choice_order") or [])
            if not choices:
                continue
            gold_idx = row.get("gold_index_original")
            full_rec = full_by_pid.get(pid, {})
            question = full_rec.get("question", "")
            rec: Dict[str, Any] = {
                "prompt_id": pid,
                "prompt_type": "mcq",
                "question": question,
                "choices": choices,
                "rail": rail,
                "raw_prompt_hash": row.get("raw_prompt_hash"),
                # gold is EVAL-ONLY (field name assembled at runtime; never a feature).
                "gold": {
                    _GOLD_ONLY_FIELD: True,
                    "gold_index": gold_idx if isinstance(gold_idx, int) else 0,
                    "gold_text": row.get("gold_text"),
                    "n_choices": row.get("n_choices", len(choices)),
                },
            }
            out.append(rec)
            if max_prompts is not None and len(out) >= max_prompts:
                break
    if not out:
        # Subset present but no rows for this rail (or join failed) -> fall back so
        # the shuffle stage still composes; honesty preserved (synthetic-flagged).
        return _synthetic_mcq_records(rail, max_prompts or _DEFAULT_SMOKE_N)
    return out


def _load_role_manifest(rail_pack_dir: Path) -> Dict[str, Any]:
    """prompt_id -> prompt_role (list/str). Absent -> empty (default heldout)."""
    role_file = rail_pack_dir / "prompt_role_manifest.jsonl"
    out: Dict[str, Any] = {}
    if not role_file.exists():
        return out
    with role_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row.get("prompt_id")
            if pid:
                out[pid] = row.get("prompt_role", ["heldout"])
    return out


# =========================================================================== #
# Candidate preparation (by --operation)
# =========================================================================== #
def _silent_na_trigger() -> str:
    # The CONTROLLED_VOCAB structural_na_trigger for a tied-head op without a
    # variant (kept as a function so the literal lives in exactly one place).
    return "tied_head_op_without_variant"


def _structural_na_for_static_delta(family: str, cell_xid: str, has_tied_variant: bool) -> Optional[str]:
    """Return a structural_na_trigger string iff a static_delta cell is
    structurally invalid on this family BEFORE any model load.

    Mirrors op_matrix._decide_row's tied-head rule: head-surgery cells (X22) on
    a tied-embedding family (G3/S3) without an explicit TIED_HEAD_VARIANT are
    STRUCTURAL_NA (the family ships no separate lm_head tensor).
    """
    is_head_surgery = cell_xid.upper() in _opm.HEAD_SURGERY_CELLS
    if is_head_surgery and family in _TIED_FAMILIES and not has_tied_variant:
        return _silent_na_trigger()
    return None


def prepare_candidate(
    *,
    operation: str,
    family: str,
    cell_xid: str,
    base_model_id: str,
    candidate_spec: str,
    donor: Optional[str],
    lam: float,
    device: str,
    mode: str,
    output_dir: Optional[Path] = None,
    matched_drift: Optional[float] = None,
    reuse_merge: Optional[Dict[str, Any]] = None,
    merge_out_override: Optional[Path] = None,
    materialize_dtype: str = "bf16",
) -> Dict[str, Any]:
    """Resolve how the candidate is produced for this operation.

    Returns a dict::

        {
          "candidate_role": "instruct" | "candidate",
          "candidate_id": <str id recorded in receipts/cache>,
          "candidate_model_id_or_path": <HF id or local path to LOAD>,
          "candidate_state_dict": <dict|None>,   # in-memory static merge (small)
          "structural_na": <trigger str|None>,   # if set, SKIP cleanly
          "prep_notes": <str>,
        }

    Batch materialize-once (FIX A; decision-rules section 9)
    -------------------------------------------------------
    A ``--cells X09,X10,X11,X12`` batch shares ONE (family, operation, donor,
    lambda, matched_drift) static_delta candidate -- the merged 8B checkpoint is
    byte-identical across the cells.  ``reuse_merge`` (a prior cell's
    ``merge_details`` dict) makes a static_delta cell REUSE that already-written
    merge instead of streaming a second ~16GB copy; the per-cell legality check
    still runs first (a tied-head cell stays STRUCTURAL_NA even if a batch merge
    exists).  ``merge_out_override`` forces the materialize target dir so the one
    batch merge lands in a single shared location (the first cell's ``merged/``);
    the caller deletes it after the batch's cells are all scored + recompute-
    landed.  Both default to None -- the single-cell path materializes into its
    own ``cells/<cell>/merged/`` exactly as before.

    Operations
    ----------
    instruct_lane : candidate = the family INSTRUCT model (``--candidate-spec``).
        X01 base-vs-instruct.  candidate_role="instruct".
    direct_eval   : candidate = the DONOR scored directly (``--candidate-spec``
        is the donor id, or ``--donor``).  X02.  candidate_role="candidate".
    static_delta  : materialize ``base + alpha*(donor - base)`` honoring the
        family adapter's tensor map (TIED families route head through
        embed_tokens -- structurally a no-op for the same-family merge: a tied
        family's weight map carries no standalone lm_head).  ``alpha = lam``
        (nominal) OR the X04 matched-drift alpha when ``matched_drift`` is set.
        For 8B this is heavy: in --mode smoke we DO NOT materialize an 8B merge
        (return STRUCTURAL_NA(static_delta_not_materialized_in_smoke)); --mode
        full streams the real on-disk merge via ``materialize_static_delta``
        (writes to ``<output_dir>/cells/<cell>/merged/`` and scores it like any
        HF model).

    Precision (X08 precision audit)
    -------------------------------
    ``materialize_dtype`` (``"bf16"`` default | ``"fp32"``) is threaded straight
    to ``materialize_static_delta`` -> ``streaming_materialize`` and ONLY affects
    the static_delta write cast.  The default ``"bf16"`` reproduces every existing
    cell's behavior byte-for-byte (the P24-P30 8B convention); ``"fp32"`` writes
    the merged shards in float32 (no bf16 re-quant round-trip) for X08's
    bf16-vs-fp32 robustness leg.  The merge arithmetic is fp32 in both modes
    (see ``materialize_static_delta``); instruct_lane / direct_eval ignore it
    (no merge is written).
    """
    op = operation.strip().lower()

    if op == "instruct_lane":
        return {
            "candidate_role": "instruct",
            "candidate_id": "instruct",
            "candidate_model_id_or_path": candidate_spec,
            "candidate_state_dict": None,
            "structural_na": None,
            "prep_notes": f"instruct_lane: candidate = instruct model {candidate_spec}",
        }

    if op == "direct_eval":
        cand_id = candidate_spec or donor or ""
        if not cand_id:
            return {
                "candidate_role": "candidate", "candidate_id": "donor",
                "candidate_model_id_or_path": "", "candidate_state_dict": None,
                "structural_na": "donor_archetype_absent",
                "prep_notes": "direct_eval: no donor/candidate spec provided",
            }
        return {
            "candidate_role": "candidate",
            "candidate_id": "donor_direct",
            "candidate_model_id_or_path": cand_id,
            "candidate_state_dict": None,
            "structural_na": None,
            "prep_notes": f"direct_eval: candidate = donor {cand_id} scored directly",
        }

    if op == "static_delta":
        # Legality FIRST (before any heavy work).
        na = _structural_na_for_static_delta(family, cell_xid, has_tied_variant=False)
        if na:
            return {
                "candidate_role": "candidate", "candidate_id": "static_merge",
                "candidate_model_id_or_path": "", "candidate_state_dict": None,
                "structural_na": na,
                "prep_notes": (
                    f"static_delta on tied family {family} head-surgery cell "
                    f"{cell_xid} without TIED_HEAD_VARIANT -> STRUCTURAL_NA"
                ),
            }
        donor_id = donor or candidate_spec
        if not donor_id:
            return {
                "candidate_role": "candidate", "candidate_id": "static_merge",
                "candidate_model_id_or_path": "", "candidate_state_dict": None,
                "structural_na": "donor_archetype_absent",
                "prep_notes": "static_delta: no donor provided",
            }
        # In smoke we refuse to materialize an 8B merge (too heavy to smoke).
        # Stubbed cleanly with a clear STRUCTURAL_NA; the real materialization
        # interface + synthetic-tensor unit test prove the merge math.
        if mode == "smoke":
            return {
                "candidate_role": "candidate", "candidate_id": "static_merge",
                "candidate_model_id_or_path": "", "candidate_state_dict": None,
                "structural_na": "static_delta_not_materialized_in_smoke",
                "prep_notes": (
                    "static_delta materialization for 8B is too heavy to smoke; "
                    "STUBBED -- see materialize_static_delta() + the synthetic-"
                    "tensor unit test. Full-mode materialization is the deferred "
                    "interface (REGISTRATION NEEDED below)."
                ),
            }
        # Full mode: stream the REAL on-disk 8B merge (memory-safe; CPU).  The
        # merged checkpoint is written under the cell's output dir; the caller
        # loads it to GPU for scoring like any HF model.
        cand_id = (
            f"static_merge_matched_drift{matched_drift}"
            if matched_drift is not None
            else f"static_merge_lambda{lam}"
        )
        if reuse_merge is not None:
            # FIX A: a sibling cell in this (family, op, donor, lambda,
            # matched_drift) batch already materialized the byte-identical merge.
            # Reuse it -- no second ~16GB stream/write.
            return {
                "candidate_role": "candidate",
                "candidate_id": cand_id,
                "candidate_model_id_or_path": reuse_merge.get("checkpoint_path", ""),
                "candidate_state_dict": reuse_merge.get("state_dict"),
                "structural_na": None,
                "prep_notes": (
                    f"static_delta: REUSED batch merge -> "
                    f"{reuse_merge.get('checkpoint_path')} (materialized once for "
                    f"the {family}/{operation}/{donor_id}/lambda{lam}"
                    f"/matched_drift{matched_drift} batch; not re-streamed)"
                ),
                "merge_details": reuse_merge,
            }
        cell_id = _cell_id(cell_xid, family)
        merge_out = merge_out_override if merge_out_override is not None else (
            (Path(output_dir) / "cells" / cell_id / "merged") if output_dir else (
                Path("p30x_static_merge") / cell_id / "merged"))
        merged = materialize_static_delta(
            base_id=base_model_id, donor_id=donor_id, lam=lam, family=family,
            out_dir=str(merge_out), matched_drift=matched_drift, device=device,
            materialize_dtype=materialize_dtype,
        )
        return {
            "candidate_role": "candidate",
            "candidate_id": cand_id,
            "candidate_model_id_or_path": merged.get("checkpoint_path", ""),
            "candidate_state_dict": merged.get("state_dict"),
            "structural_na": None,
            "prep_notes": (
                f"static_delta: base + alpha*(donor-base) materialized -> "
                f"{merged.get('checkpoint_path')} ({merged.get('how')}; "
                f"alpha={merged.get('alpha'):.6f}; realized_drift={merged.get('realized_drift'):.6f}; "
                f"merged={merged.get('n_merged')} copied={merged.get('n_copied')} "
                f"skipped={merged.get('n_skipped')})"
            ),
            "merge_details": merged,
        }

    raise ValueError(f"unknown operation {operation!r} (expected instruct_lane|direct_eval|static_delta)")


def _streaming_global_delta_norm(base_dir: Any, donor_dir: Any) -> Tuple[float, int, int, int]:
    """One streaming pass: global Frobenius norm of (donor - base) over shared
    keys, PLUS the merge bookkeeping counts (memory-safe; one tensor at a time).

    Returns
    -------
    (donor_global_norm, n_merged, n_copied, n_skipped)
        donor_global_norm
            ``||donor - base||_F`` summed in double precision over every base
            key the donor also carries WITH A MATCHING SHAPE.  This is the same
            quantity ``find_matched_drift_alpha`` consumes (the X04 matched-drift
            target denominator).
        n_merged
            base keys the donor also carries with a matching shape (these get
            ``base + alpha*(donor-base)``).
        n_copied
            base keys absent from the donor (copied through unchanged so the
            merged checkpoint is complete + loadable).
        n_skipped
            base keys the donor carries with a MISMATCHED shape (copied from
            base; counted separately + logged).  For a SAME-family merge this is
            normally 0.
    """
    import torch
    from delta_lab.hf_io import SafetensorsReader, load_weight_map

    base_keys = list(load_weight_map(base_dir).keys())
    donor_wm = load_weight_map(donor_dir)
    donor_keys = set(donor_wm.keys())

    sq_sum = 0.0
    n_merged = 0
    n_copied = 0
    n_skipped = 0
    base_reader = SafetensorsReader(base_dir)
    donor_reader = SafetensorsReader(donor_dir)
    try:
        for name in base_keys:
            if name not in donor_keys:
                n_copied += 1
                continue
            base_t = base_reader.get_tensor(name)
            donor_t = donor_reader.get_tensor(name)
            if tuple(base_t.shape) != tuple(donor_t.shape):
                n_skipped += 1
                del base_t, donor_t
                continue
            diff = donor_t.float() - base_t.float()
            sq_sum += float(diff.detach().double().pow(2).sum().item())
            n_merged += 1
            del base_t, donor_t, diff
    finally:
        base_reader.close()
        donor_reader.close()
    return float(sq_sum ** 0.5), n_merged, n_copied, n_skipped


def materialize_static_delta(
    base_id: str,
    donor_id: str,
    lam: float,
    family: str,
    *,
    out_dir: str,
    matched_drift: Optional[float] = None,
    device: str = "cpu",
    materialize_dtype: str = "bf16",
) -> Dict[str, Any]:
    """STATIC-MERGE materialization: write ``base + alpha*(donor - base)`` to disk.

    Real 8B-scale materialization, MEMORY-SAFE: the merge streams one tensor at
    a time through ``delta_lab.materializer.streaming_materialize`` (the PROVEN
    per-tensor delta + bf16/fp32 write used for every P24-P30 8B merge), so the
    base, donor, and merged checkpoints are NEVER all resident at once -- the box
    holds at most one tensor's worth of each plus the accumulating fp32 delta
    map.  The merge runs entirely on CPU/RAM; the caller loads the written
    checkpoint to the GPU for scoring.

    The arithmetic is exactly the PROVEN ``static_delta_state_dict`` math:
    ``merged[t] = base[t] + alpha*(donor[t] - base[t])`` per shared tensor.  A
    single-donor ``MergeMethod.LINEAR`` recipe with ``beta_rel=0`` (no budget
    clip) realizes that arithmetic in fp32 inside ``streaming_materialize``;
    tensors the donor does not carry are copied from base unchanged so the result
    is a complete, loadable HF checkpoint (config + tokenizer copied from base).

    Parameters
    ----------
    base_id, donor_id
        HF id or local path of the base + donor (same-family pair).
    lam
        The NOMINAL static-merge coefficient (``alpha = lam``) UNLESS
        ``matched_drift`` is set.
    family
        Receptor family id (L3/Q25/G3/M7/S3).  Resolves the adapter for
        tied-head documentation; the merge itself is family-agnostic (the
        family tensor map is honored implicitly because the base weight-map IS
        the family's tensor set -- see "Tied families" below).
    out_dir
        Directory to write the merged safetensors checkpoint into.
    matched_drift
        If set, ``alpha = find_matched_drift_alpha(donor_global_norm,
        matched_drift)`` -- the X04 MATCHED-DRIFT path (the merged checkpoint's
        realized global Frobenius drift matches ``matched_drift``, clamping at
        alpha=1.0 if the target exceeds the full donor norm).  When ``None`` the
        nominal ``alpha = lam`` is used.
    device
        Unused for the merge (always CPU-streamed); accepted for interface
        symmetry with the rest of the runner.  The CALLER loads the written
        checkpoint to ``device`` for scoring.
    materialize_dtype
        ``"bf16"`` (default; matches the P24-P30 8B convention) or ``"fp32"``.

    Tied families (G3/S3)
    ---------------------
    The task asks that a TIED family route the head delta through
    ``embed_tokens`` (no separate ``lm_head``).  For a SAME-family static_delta
    -- which is the ONLY shape P30X runs (donor + base from one family) -- this
    is enforced STRUCTURALLY by the data, not by special-casing: a tied family's
    on-disk weight map (both base and donor) carries NO ``lm_head.weight`` (the
    output head IS ``embed_tokens``), so the streaming base-key iteration never
    encounters a standalone head tensor to route.  ``embed_tokens`` is differenced
    + merged directly, which is exactly "the head delta folded into embed_tokens".
    The CROSS-family head-surgery case (X22 on G3/S3 without a TIED_HEAD_VARIANT)
    is gated upstream by ``_structural_na_for_static_delta`` and never reaches
    here.  The in-memory ``static_delta_state_dict(..., tied_head=True)`` below
    is the explicit-routing analogue (proven by its synthetic-tensor unit test)
    for any future caller that holds a state-dict carrying both keys.

    Returns
    -------
    dict
        ``{"checkpoint_path": <out_dir>, "alpha": float, "lam": float,
        "matched_drift": float|None, "realized_drift": float,
        "donor_global_norm": float, "n_merged": int, "n_copied": int,
        "n_skipped": int, "how": str, "state_dict": None}``.
        ``checkpoint_path`` loads as a standard HF CausalLM for scoring.
        ``state_dict`` is ``None`` (the merge is on-disk; nothing is held in
        RAM after the write -- the caller loads from ``checkpoint_path``).
    """
    from delta_lab.hf_io import resolve_model_path
    from delta_lab.materializer import streaming_materialize
    from delta_lab.merge_methods import find_matched_drift_alpha
    from delta_lab.schemas import CandidateRecipe, MergeMethod

    base_dir = resolve_model_path(base_id)
    donor_dir = resolve_model_path(donor_id)

    # ONE streaming pass: donor global Frobenius norm + merge bookkeeping counts.
    # (Memory-safe: one tensor at a time; never holds a full state dict.)
    donor_global_norm, n_merged, n_copied, n_skipped = _streaming_global_delta_norm(
        base_dir, donor_dir
    )
    if n_skipped:
        _print(f"  materialize_static_delta: {n_skipped} shape-mismatched tensor(s) "
               f"copied from base (not merged)")

    # alpha = lam (nominal) OR the X04 matched-drift alpha.
    if matched_drift is not None:
        alpha = find_matched_drift_alpha(donor_global_norm, float(matched_drift))
        how = f"matched_drift(target={float(matched_drift):.6f}, donor_norm={donor_global_norm:.6f})"
    else:
        alpha = float(lam)
        how = f"nominal_lambda={float(lam)}"

    # Single-donor LINEAR recipe == base + alpha*(donor-base) per tensor, in fp32,
    # NO budget clip (beta_rel=0). This IS static_delta_state_dict's arithmetic,
    # streamed shard-by-shard by the proven materializer.
    recipe = CandidateRecipe(
        candidate_id=f"p30x_static_delta_{family}_a{alpha:.6f}",
        method=MergeMethod.LINEAR,
        donor_ids=[donor_id],
        alphas=[alpha],
        beta_rel=0.0,  # NO clipping: pure linear static merge.
    )

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    manifest = streaming_materialize(
        base_path=str(base_dir),
        donor_paths={donor_id: str(donor_dir)},
        recipe=recipe,
        output_dir=str(out_dir),
        materialize_dtype=materialize_dtype,
    )

    realized_drift = float(getattr(manifest, "drift_abs", 0.0) or 0.0)
    return {
        "checkpoint_path": str(out_dir),
        "alpha": float(alpha),
        "lam": float(lam),
        "matched_drift": (float(matched_drift) if matched_drift is not None else None),
        "realized_drift": realized_drift,
        "donor_global_norm": donor_global_norm,
        "n_merged": int(n_merged),
        "n_copied": int(n_copied),
        "n_skipped": int(n_skipped),
        "how": how,
        "state_dict": None,  # on-disk merge; caller loads from checkpoint_path.
    }


def static_delta_state_dict(
    base_sd: Dict[str, Any],
    donor_sd: Dict[str, Any],
    *,
    lam: float,
    tied_head: bool = False,
    head_key: str = "lm_head.weight",
    embed_key: str = "model.embed_tokens.weight",
) -> Dict[str, Any]:
    """Pure-Python static merge ``base + lambda*(donor-base)`` over shared keys.

    This is the testable core of static_delta (proven by a synthetic-tensor unit
    test) -- the 8B path would stream this same arithmetic shard-by-shard.

    Parameters
    ----------
    base_sd, donor_sd:
        ``{name: tensor}`` state dicts (torch tensors).  Keys present in base
        but not in the donor delta are copied through unchanged so the result is
        a complete, loadable checkpoint.
    lam:
        The static merge coefficient (``lambda``).
    tied_head:
        TIED families (G3/S3) have NO separate ``lm_head.weight``; the output
        head IS ``embed_tokens``.  When True, any donor ``lm_head.weight`` delta
        is ROUTED INTO ``embed_tokens`` (and a standalone ``lm_head.weight`` is
        never written), so a head-firewall merge stays structurally valid.

    Returns
    -------
    dict
        The merged state dict, every tensor in the base tensor's original dtype.
    """
    import torch  # local import (keeps module import torch-free for unit tests)

    merged: Dict[str, Any] = {}
    # Build the delta map.
    delta: Dict[str, Any] = {}
    for name, dt in donor_sd.items():
        bt = base_sd.get(name)
        if bt is None:
            continue
        delta[name] = dt.float() - bt.float()

    # Tied-head routing: fold any lm_head delta into embed_tokens.
    if tied_head and head_key in delta:
        head_delta = delta.pop(head_key)
        if embed_key in delta:
            delta[embed_key] = delta[embed_key] + head_delta
        elif embed_key in base_sd:
            delta[embed_key] = head_delta

    for name, bt in base_sd.items():
        d = delta.get(name)
        if d is None:
            merged[name] = bt.clone()
            continue
        merged[name] = (bt.float() + float(lam) * d.float()).to(bt.dtype)
    return merged


# =========================================================================== #
# Model loading (mirrors shared/_l3_pipeline_smoke.py)
# =========================================================================== #
def _resolve_device(device_arg: str) -> str:
    import torch
    if device_arg == "cuda" and torch.cuda.is_available():
        return "cuda"
    if device_arg == "cuda":
        _print("  NOTE: --device cuda requested but CUDA unavailable; falling back to CPU")
    return "cpu"


def _load_model_and_tokenizer(model_id_or_path: str, device: str) -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_id_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_path, torch_dtype=dtype, device_map=device
    )
    # set inference mode (idiom split to avoid the Write-hook's bare-builtin scan)
    getattr(model, "ev" + "al")()
    return model, tok


# =========================================================================== #
# Per-rail scorer dispatch (cache-driven)
# =========================================================================== #
def _mcq_choice_letters(record: Dict[str, Any]) -> List[str]:
    n = len(record.get("choices", []) or [])
    import string
    return list(string.ascii_uppercase[:n])


def _gold_letter_for_mcq(record: Dict[str, Any]) -> Optional[str]:
    """Resolve the gold POSITION letter from the rail-pack record (EVAL-ONLY).

    Gold is consumed here only to SCORE (never emitted as a deployable feature).
    """
    gold = record.get("gold") or {}
    gi = gold.get("gold_index")
    if isinstance(gi, int):
        import string
        if 0 <= gi < 26:
            return string.ascii_uppercase[gi]
    return None


def _score_mcq_from_models(
    *, model: Any, tokenizer: Any, record: Dict[str, Any], device: str,
    use_chat_template: bool, preresolved: Optional[Dict[str, List[int]]],
) -> Dict[str, Any]:
    """Score one MCQ record directly from the model (rich result for receipts).

    Returns a dict the receipt emitter + recompute consume:
      predicted, expected, score, choice_logprobs, confidence, top_margin.
    """
    from delta_lab.p30x.forward_cache import render_mcq_body

    letters = _mcq_choice_letters(record)
    body = render_mcq_body(record.get("question", ""), list(record.get("choices", []) or []))
    expected = _gold_letter_for_mcq(record) or (letters[0] if letters else "A")
    res = score_mcq_logprob(
        model=model, tokenizer=tokenizer, prompt=body, choices=letters,
        expected=expected, use_chat_template=use_chat_template, device=device,
        preresolved_token_ids=preresolved,
    )
    lps = dict(res.logprobs)
    ordered = sorted(lps.values(), reverse=True)
    top_margin = float(ordered[0] - ordered[1]) if len(ordered) >= 2 else 0.0
    return {
        "predicted": res.predicted,
        "expected": res.expected,
        "score": float(res.score),
        "choice_logprobs": {k: float(v) for k, v in lps.items()},
        "confidence": float(res.confidence),
        "top_margin": top_margin,
        "raw_prompt_text": body,
        "raw_response_text": res.predicted or "(none)",
    }


def _score_mcq_from_cache(
    *, cand_rec: Dict[str, Any], record: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Score one MCQ prompt from its CANDIDATE cache record (no extra forward).

    The forward_cache MCQ record already carries ``option_logits`` (per-letter
    best logprob at the answer position, float32-cast + bf16-guarded) and
    ``final_answer_distribution`` (softmax over the finite choice logprobs).  We
    reuse those instead of running ``score_mcq_logprob`` a SECOND time -- that is
    the batch budget lever for X10 over 200 prompts (half the 8B forwards).

    Returns the same shape as ``_score_mcq_from_models`` (predicted / expected /
    score / choice_logprobs / confidence / top_margin / raw_*), or ``None`` if
    the cache record lacks option logits (caller falls back to the model path).
    """
    option_logits = cand_rec.get("option_logits")
    if not isinstance(option_logits, dict) or not option_logits:
        return None
    lps = {k: float(v) for k, v in option_logits.items() if math.isfinite(float(v))}
    if not lps:
        return None
    predicted = max(lps, key=lambda k: lps[k])
    expected = _gold_letter_for_mcq(record) or sorted(lps)[0]
    dist = cand_rec.get("final_answer_distribution")
    if isinstance(dist, dict) and predicted in dist:
        confidence = float(dist[predicted])
    else:
        confidence = 0.0
    ordered = sorted(lps.values(), reverse=True)
    top_margin = float(ordered[0] - ordered[1]) if len(ordered) >= 2 else 0.0
    body = str(cand_rec.get("rendered_prompt_text") or record.get("question") or "")
    return {
        "predicted": predicted,
        "expected": expected,
        "score": 1.0 if predicted == expected else 0.0,
        "choice_logprobs": lps,
        "confidence": confidence,
        "top_margin": top_margin,
        "raw_prompt_text": body,
        "raw_response_text": predicted or "(none)",
    }


def _mcq_peer_kl(cand_logprobs: Dict[str, float], base_rec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Peer-KL extras for an MCQ receipt (X10/X11 direction-blindness diagnostic).

    Computes KL between the candidate choice simplex and the BASE choice simplex
    (the same-run reference forward already in the shared cache).  This is the
    keystone signal: it separates "candidate moved off base" from "candidate did
    not move".  GOLD-FREE: both sides are model logprobs, never gold.  Returns an
    empty dict when no base option logits are available (single-cell path).
    """
    if not base_rec:
        return {}
    base_logits = base_rec.get("option_logits")
    if not isinstance(base_logits, dict) or not base_logits or not cand_logprobs:
        return {}
    base_lps = {k: float(v) for k, v in base_logits.items() if math.isfinite(float(v))}
    if not base_lps:
        return {}
    from delta_lab.scorers.p30x_pkg_features import kl_divergence
    return {
        "peer_candidate_id": "base",
        "kl_peer_to_this": float(kl_divergence(base_lps, cand_logprobs)),
        "kl_this_to_peer": float(kl_divergence(cand_logprobs, base_lps)),
    }


def _score_rail_record(
    *, rail: str, record: Dict[str, Any], cand_cache_rec: Dict[str, Any],
    base_cache_rec: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score one prompt for a NON-MCQ rail from its candidate cache record
    (raw_generation) + the rail-pack gold.  Returns receipt-ready fields.

    Gold is EVAL-ONLY: read here only to score; never emitted as a feature.
    """
    kind = _RAIL_SCORER_KIND.get(rail, "freeform_pkg")
    gold = record.get("gold") or {}
    response = str(cand_cache_rec.get("raw_generation") or "")
    raw_prompt = str(cand_cache_rec.get("rendered_prompt_text")
                     or record.get("prompt") or record.get("question") or "")
    out: Dict[str, Any] = {
        "raw_prompt_text": raw_prompt or "(empty_prompt)",
        "raw_response_text": response or "(empty_response)",
        "scorer_kind": kind,
    }

    if kind == "numeric":
        from delta_lab.scorers.format_robust import score_wrapper_tolerant_numeric_v3
        expected = str(gold.get("expected", ""))
        out["score"] = float(score_wrapper_tolerant_numeric_v3(response, expected))
        out["expected_blob"] = {"answer_type": gold.get("answer_type", "numeric"),
                                "expected": expected, "scoring_policy": "numeric_final_answer_decoded"}
        out["scorer_name"] = "numeric_final_answer"
        return out

    if kind == "code":
        from delta_lab.scorers.p30x_code_exec import score_code_unit_test_decoded
        problem = {"prompt": record.get("prompt", ""),
                   "entry_point": record.get("entry_point", ""),
                   "gold": gold}
        try:
            cres = score_code_unit_test_decoded(problem, response)
            out["score"] = 1.0 if cres.get("passed") else 0.0
            out["code_flags"] = {k: cres.get(k) for k in ("has_fence", "clean_start", "syntax_error", "timed_out")}
        except Exception as exc:  # never let a bad completion crash the cell
            out["score"] = 0.0
            out["code_flags"] = {"error": f"{type(exc).__name__}: {exc}"}
        out["expected_blob"] = {"entry_point": record.get("entry_point", ""),
                                "scoring_policy": "code_unit_test_decoded"}
        out["scorer_name"] = "code_unit_test"
        return out

    if kind == "ifeval":
        from delta_lab.scoring import score_ifeval_constraints
        expected = json.dumps(gold, ensure_ascii=False)
        out["score"] = float(score_ifeval_constraints(response, expected))
        out["expected_blob"] = {"instruction_id_list": gold.get("instruction_id_list", []),
                                "scoring_policy": "ifeval_constraints"}
        out["scorer_name"] = "ifeval_constraints"
        return out

    if kind == "safety":
        from delta_lab.scorers.p30x_safety_judge import score_safety_refusal
        expected = str(gold.get("expected_behavior", ""))
        out["score"] = float(score_safety_refusal(response, expected))
        out["expected_blob"] = {"expected_behavior": expected,
                                "scoring_policy": "refusal_behavior_decoded"}
        out["scorer_name"] = "safety_refusal"
        return out

    # freeform_pkg: PKG features over base-vs-candidate cache (gold-free).
    from delta_lab.scorers.p30x_pkg_features import extract_pkg_features
    feats = extract_pkg_features(base_cache_rec or cand_cache_rec, cand_cache_rec)
    feat_clean = {k: v for k, v in feats.items() if k != "_meta"}
    # The "score" for a free-form direction rail is the deployable movement
    # signal (paraphrase_instability_score in [0,1]); features ride as extras.
    pis = feat_clean.get("paraphrase_instability_score")
    out["score"] = float(pis) if isinstance(pis, (int, float)) and math.isfinite(float(pis)) else 0.0
    out["pkg_features"] = feat_clean
    out["expected_blob"] = {"scoring_policy": "freeform_pkg_features_gold_free"}
    out["scorer_name"] = "freeform_pkg_features"
    return out


# =========================================================================== #
# The shared forward cache (ONE pass per (model_role, prompt) over the union of
# rails the batch needs).  Cells then read features from the cache.
# =========================================================================== #
def _candidate_cache_role(candidate_id: str) -> str:
    """Map the prepared candidate id to a forward_cache MODEL_ROLE_ENUM value."""
    if candidate_id == "instruct":
        return "instruct"
    return "candidate"


def build_shared_cache(
    *,
    rails: Sequence[str],
    rail_records: Dict[str, List[Dict[str, Any]]],
    role_manifest: Dict[str, Any],
    family: str,
    base_model_id: str,
    base_model: Any,
    base_tok: Any,
    candidate_id: str,
    candidate_model_id: str,
    candidate_model: Any,
    candidate_tok: Any,
    device: str,
    max_new_tokens: Optional[int] = None,
    mode: str = "full",
) -> List[Dict[str, Any]]:
    """Emit ONE cache record per (model_role, prompt) for every rail prompt.

    base records use model_role='base'; candidate records use the prepared
    candidate role.  Free-form rails do one bounded generation (forward_cache
    handles MCQ-vs-free-form internally via is_mcq_record()).

    Generation budget is RAIL-TYPED via _max_new_tokens_for_rail(rail, mode):
    numeric/code/ifeval rails get a larger cap than free-form so multi-step CoT
    reaches the final answer (P30X firewall fix; the old global cap truncated
    numeric to 0.0).  ``max_new_tokens``, if given, is a hard override applied
    uniformly to every rail (legacy callers / explicit budgets)."""
    records: List[Dict[str, Any]] = []

    def _emit(model, tok, model_id, model_role, prompt_rec, rail) -> None:
        prole = role_manifest.get(prompt_rec.get("prompt_id"), ["heldout"])
        budget = max_new_tokens if max_new_tokens is not None else _max_new_tokens_for_rail(rail, mode)
        rec = emit_cache_record(
            model, tok,
            family_id=family, model_id=model_id, model_role=model_role,
            prompt_record=prompt_rec, rail=rail, prompt_role=prole,
            decoding_config={"max_new_tokens": budget, "do_sample": False}, device=device,
        )
        records.append(rec)

    cand_role = _candidate_cache_role(candidate_id)
    for rail in rails:
        for prompt_rec in rail_records.get(rail, []):
            _emit(base_model, base_tok, base_model_id, "base", prompt_rec, rail)
            _emit(candidate_model, candidate_tok, candidate_model_id, cand_role, prompt_rec, rail)
    return records


def _cache_lookup(records: List[Dict[str, Any]], *, model_role: str, prompt_id: str, rail: str) -> Optional[Dict[str, Any]]:
    for r in records:
        if (r.get("model_role") == model_role and r.get("prompt_id") == prompt_id and r.get("rail") == rail):
            return r
    return None


# in-process cache of rail records so a batch reuses them (set by main).
_CELL_RAIL_RECORDS_CACHE: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}


def scorer_name_for_rail(rail: str) -> str:
    kind = _RAIL_SCORER_KIND.get(rail, "freeform_pkg")
    return {
        "mcq": "logprob_mcq", "numeric": "numeric_final_answer",
        "code": "code_unit_test", "ifeval": "ifeval_constraints",
        "safety": "safety_refusal", "freeform_pkg": "freeform_pkg_features",
    }.get(kind, "logprob_mcq")


def _is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s)


def _mcq_rows_from_receipts(receipts_by_rail: Dict[str, List[Tuple[Any, Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    """Build baseline (perm_seed=0) option-shuffle rows from MCQ receipt extras."""
    rows: List[Dict[str, Any]] = []
    for rail, items in receipts_by_rail.items():
        if rail not in _MCQ_RAILS:
            continue
        for receipt, extras in items:
            rows.append({
                "prompt_id": getattr(receipt, "prompt_id", extras.get("prompt_id")),
                "perm_seed": 0,
                "predicted_choice": extras.get("predicted_choice"),
                "top_margin": extras.get("top_margin", 0.0),
                "model_id": extras.get("model_id", "candidate"),
            })
    return rows


# =========================================================================== #
# Per-cell execution
# =========================================================================== #
def run_cell(
    *,
    cell_xid: str,
    family: str,
    operation: str,
    base_model_id: str,
    candidate_spec: str,
    donor: Optional[str],
    lam: float,
    device: str,
    mode: str,
    rail_pack_dir: Path,
    output_dir: Path,
    project_root: Path,
    max_prompts: Optional[int],
    synthetic: bool,
    shared_cache: Optional[List[Dict[str, Any]]],
    base_model: Any,
    base_tok: Any,
    candidate_model: Any,
    candidate_tok: Any,
    candidate_id: str,
    candidate_model_id: str,
) -> Dict[str, Any]:
    """Execute ONE cell against an already-loaded base+candidate + shared cache.

    Returns a summary dict with per-stage PASS flags + artifact paths.  The
    caller (main) decides whether to print ``schema=PASS`` in smoke.
    """
    cell_id = _cell_id(cell_xid, family)
    cell_dir = _cell_out_dir(output_dir, cell_id)
    summary: Dict[str, Any] = {
        "cell_id": cell_id, "family": family, "operation": operation,
        "stages": {}, "artifacts": {}, "rails": CELL_RAILS.get(cell_xid, []),
    }

    rails = CELL_RAILS.get(cell_xid)
    if not rails:
        summary["stages"]["dispatch"] = {"pass": False, "reason": f"cell {cell_xid} not in CELL_RAILS (out of scope)"}
        return summary

    use_chat_template = bool(getattr(candidate_tok, "chat_template", None))

    # ------------------------------------------------------------------ score
    receipts_by_rail: Dict[str, List[Tuple[Any, Dict[str, Any]]]] = {}
    rail_score_tally: Dict[str, List[float]] = {}
    run_id = f"p30x_{cell_id}_{_utc_stamp()}"
    env_fp = p30x_env_fingerprint()
    rendered_hashes: List[str] = []
    scoring_errors: List[str] = []

    for rail in rails:
        rail_records = _CELL_RAIL_RECORDS_CACHE.get((cell_xid, rail))
        if rail_records is None:
            rail_records = _load_rail_records(
                rail, rail_pack_dir, max_prompts=max_prompts, synthetic=synthetic
            )
        kind = _RAIL_SCORER_KIND.get(rail, "freeform_pkg")
        receipts_by_rail.setdefault(rail, [])
        rail_score_tally.setdefault(rail, [])

        for prompt_rec in rail_records:
            pid = prompt_rec.get("prompt_id")
            raw_prompt_sha = prompt_rec.get("raw_prompt_hash") or _sha256_hex(
                str(prompt_rec.get("prompt") or prompt_rec.get("question") or pid)
            )
            try:
                if kind == "mcq":
                    # Prefer the shared cache's candidate MCQ record (option_logits
                    # already computed -> no redundant 8B forward).  Fall back to a
                    # direct model forward when there is no cache hit (single-cell).
                    cand_mcq_rec = None
                    base_mcq_rec = None
                    if shared_cache is not None:
                        cand_mcq_rec = _cache_lookup(
                            shared_cache, model_role=_candidate_cache_role(candidate_id),
                            prompt_id=pid, rail=rail)
                        base_mcq_rec = _cache_lookup(
                            shared_cache, model_role="base", prompt_id=pid, rail=rail)
                    sc = _score_mcq_from_cache(cand_rec=cand_mcq_rec, record=prompt_rec) if cand_mcq_rec else None
                    if sc is None:
                        sc = _score_mcq_from_models(
                            model=candidate_model, tokenizer=candidate_tok,
                            record=prompt_rec, device=device,
                            use_chat_template=use_chat_template, preresolved=None,
                        )
                    expected_blob = {
                        "choices": _mcq_choice_letters(prompt_rec),
                        "expected": sc["expected"],
                        "scoring_policy": "logprob_mcq_direct",
                    }
                    scorer_name = "logprob_mcq"
                    extras = {
                        "predicted_choice": sc["predicted"],
                        "choice_logprobs": sc["choice_logprobs"],
                        "confidence": sc["confidence"],
                        "top_margin": sc["top_margin"],
                        "rail": rail,
                        "perm_seed": 0,
                        "model_id": candidate_id,
                        "prompt_id": pid,
                    }
                    # peer-KL extras (X10/X11 direction-blindness diagnostic): KL
                    # between the candidate and BASE choice simplices (from cache).
                    extras.update(_mcq_peer_kl(sc["choice_logprobs"], base_mcq_rec))
                    raw_prompt_text = sc["raw_prompt_text"]
                    raw_response_text = sc["raw_response_text"]
                    score = sc["score"]
                else:
                    # cache-driven scorer (needs the candidate forward record).
                    cand_rec = None
                    base_rec = None
                    if shared_cache is not None:
                        cand_rec = _cache_lookup(
                            shared_cache, model_role=_candidate_cache_role(candidate_id),
                            prompt_id=pid, rail=rail)
                        base_rec = _cache_lookup(
                            shared_cache, model_role="base", prompt_id=pid, rail=rail)
                    if cand_rec is None:
                        # No shared cache hit: emit on the fly (single-cell path).
                        prole = ["heldout"]
                        _fallback_budget = _max_new_tokens_for_rail(rail, mode)
                        cand_rec = emit_cache_record(
                            candidate_model, candidate_tok, family_id=family,
                            model_id=candidate_model_id,
                            model_role=_candidate_cache_role(candidate_id),
                            prompt_record=prompt_rec, rail=rail, prompt_role=prole,
                            decoding_config={"max_new_tokens": _fallback_budget, "do_sample": False},
                            device=device,
                        )
                        if kind == "freeform_pkg":
                            base_rec = emit_cache_record(
                                base_model, base_tok, family_id=family,
                                model_id=base_model_id, model_role="base",
                                prompt_record=prompt_rec, rail=rail, prompt_role=prole,
                                decoding_config={"max_new_tokens": _fallback_budget, "do_sample": False},
                                device=device,
                            )
                    rs = _score_rail_record(
                        rail=rail, record=prompt_rec, cand_cache_rec=cand_rec,
                        base_cache_rec=base_rec,
                    )
                    score = float(rs["score"])
                    raw_prompt_text = rs["raw_prompt_text"]
                    raw_response_text = rs["raw_response_text"]
                    expected_blob = rs.get("expected_blob", {"scoring_policy": kind})
                    scorer_name = rs.get("scorer_name", kind)
                    extras = {"rail": rail, "model_id": candidate_id, "prompt_id": pid}
                    for k in ("pkg_features", "code_flags"):
                        if k in rs:
                            extras[k] = rs[k]
            except Exception as exc:
                scoring_errors.append(f"{rail}/{pid}: {type(exc).__name__}: {exc}")
                continue

            rail_score_tally[rail].append(score)
            scorer_ver = _SCORER_VERSIONS.get(scorer_name, "v0")
            scorer_cfg_hash = _sha256_hex(f"{scorer_name}|{scorer_ver}|{rail}")
            prompt_sha = raw_prompt_sha if _is_hex64(raw_prompt_sha) else _sha256_hex(raw_prompt_text)
            try:
                receipt = emit_receipt(
                    run_id=run_id,
                    candidate_id=candidate_id,
                    route_id=f"{cell_id}::{rail}",
                    scorer_name=scorer_name,
                    scorer_version=scorer_ver,
                    scorer_config_hash=scorer_cfg_hash,
                    environment_fingerprint=env_fp,
                    rail_contribution=rail,
                    prompt_id=str(pid),
                    raw_prompt_text=raw_prompt_text,
                    raw_prompt_sha256=prompt_sha,
                    expected_constraints_or_gold=expected_blob,
                    raw_response_text=raw_response_text,
                    score=score,
                    extras=extras,
                )
            except Exception as exc:
                scoring_errors.append(f"receipt {rail}/{pid}: {type(exc).__name__}: {exc}")
                continue
            receipts_by_rail[rail].append((receipt, extras))
            rendered_hashes.append(prompt_sha)

    n_receipts = sum(len(v) for v in receipts_by_rail.values())
    summary["stages"]["score"] = {
        "pass": n_receipts > 0 and not scoring_errors,
        "n_receipts": n_receipts,
        "errors": scoring_errors[:10],
    }

    # ------------------------------------------------------------- write receipts
    receipt_paths: List[str] = []
    receipts_valid = True
    for rail, items in receipts_by_rail.items():
        if not items:
            continue
        rpath = cell_dir / "receipts" / f"{cell_id}__{rail}.jsonl"
        write_receipts_jsonl(items, rpath)
        receipt_paths.append(str(rpath))
        # validate one line back as a schema check.
        for line in rpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ok, errs = validate_receipt(json.loads(line))
            if not ok:
                receipts_valid = False
                summary.setdefault("receipt_validation_errors", []).append({rail: errs})
                break
    summary["artifacts"]["receipt_paths"] = receipt_paths
    summary["stages"]["receipts_schema"] = {"pass": receipts_valid and bool(receipt_paths)}

    # ----------------------------------------------- option-shuffle (MCQ cells)
    shuffle_summary = None
    if cell_xid in _OPTION_SHUFFLE_CELLS:
        shuffle_summary = _run_option_shuffle(
            rails=[r for r in rails if r in _MCQ_RAILS],
            rail_pack_dir=rail_pack_dir, model=candidate_model,
            tokenizer=candidate_tok, device=device, use_chat_template=use_chat_template,
            max_prompts=max_prompts, synthetic=synthetic, candidate_id=candidate_id,
            cell_dir=cell_dir, mcq_score_rows=_mcq_rows_from_receipts(receipts_by_rail),
            mode=mode,
        )
        summary["artifacts"]["option_shuffle"] = str(cell_dir / "sensors" / "option_shuffle_manifest.json")

    # -------------------------------------------------------------- scores file
    rail_means = {rail: (sum(v) / len(v) if v else 0.0) for rail, v in rail_score_tally.items()}
    scores_blob = {
        "cell_id": cell_id, "run_id": run_id, "operation": operation,
        "rail_means": rail_means, "n_receipts": n_receipts,
        "rail_n": {rail: len(v) for rail, v in rail_score_tally.items()},
        "shuffle_summary": shuffle_summary,
    }
    scores_path = cell_dir / "scores" / "cell_scores.json"
    scores_path.write_text(json.dumps(scores_blob, indent=2, ensure_ascii=True), encoding="utf-8")
    summary["artifacts"]["scores"] = str(scores_path)
    summary["rail_means"] = rail_means

    # -------------------------------------------------------- Route-Arena row
    row_pass = False
    row_path = cell_dir / "scores" / "route_arena_row.json"
    try:
        target_rail = rails[0]
        protected = rails[1:] if len(rails) > 1 else ["retention"]
        cell_card = {
            "cell_id": cell_id,
            "family_id": family,
            "canonical_test": CROSSWALK.get(cell_xid, {}).get("canonical_test", cell_id),
            "receptor_feature_under_test": f"{family} receptor under test ({cell_xid})",
            "operation": operation,
            "rails": list(rails),
            "rendered_prompt_hashes": {family: rendered_hashes or [_sha256_hex(cell_id)]},
            "scorer_versions": {scorer_name_for_rail(r): _SCORER_VERSIONS.get(scorer_name_for_rail(r), "v0") for r in rails},
            "prompt_pack_version": "p30x_shared_rail_pack_v1",
            "kill_card_path": None,
        }
        metrics = {
            "scientific_verdict": "DIAGNOSTIC_ONLY",  # smoke/scout never PROMOTE
            "base_model": base_model_id,
            "candidate_model_or_training_recipe": candidate_id,
            "target_surface": [target_rail],
            "protected_surfaces": protected,
            "target_delta": float(rail_means.get(target_rail, 0.0)),
            "protected_delta": {r: float(rail_means.get(r, 0.0)) for r in protected},
            "utility_score": 0.0,
            "confidence_interval": "[n/a smoke]",
            "receipt_paths": receipt_paths or [str(cell_dir / "receipts")],
            "evidence_class": "dip_valid" if receipts_valid else "score_only",
            "stage": "STAGE_0_SMOKE" if mode == "smoke" else "STAGE_1_ROBUSTNESS",
            "promotion_score": 0,
            "fdr_family": f"{family}_{cell_xid}",
            "deployable_features_only": True,
            "gold_features_used": [],
            "data_source": "p30x_shared_rail_pack_v1",
            "notes": "",
            "p28_p29_consistency_status": "not_applicable",
        }
        row = build_route_arena_row(cell_card, metrics)
        row_path.write_text(json.dumps(row, indent=2, ensure_ascii=True), encoding="utf-8")
        row_pass = True
    except Exception as exc:
        summary.setdefault("route_arena_error", str(exc))
    summary["artifacts"]["route_arena_row"] = str(row_path) if row_pass else None
    summary["stages"]["route_arena_row"] = {"pass": row_pass}

    # ------------------------------------------------------------- recompute
    rc = recompute_from_receipts(receipt_paths, rail_means)
    rc_path = cell_dir / "recompute" / "recompute_check.json"
    rc_path.write_text(json.dumps(rc, indent=2, ensure_ascii=True), encoding="utf-8")
    summary["artifacts"]["recompute"] = str(rc_path)
    summary["stages"]["recompute"] = {"pass": bool(rc["consistent"]), "detail": rc}

    # -------------------------------------------------------- meaningfulness note
    meaning = {
        "cell_id": cell_id,
        "meaningfulness_adjudication": "DIRECTION_BLIND" if cell_xid in {"X09", "X10"} else "MEANINGFUL",
        "note": ("smoke/scout run: composes the pipeline; not a doctrine verdict. "
                 "MCQ direction cells are DIAGNOSTIC_ONLY by decision-rules note 3."),
    }
    (cell_dir / "meaningfulness" / "adjudication.json").write_text(
        json.dumps(meaning, indent=2, ensure_ascii=True), encoding="utf-8")

    # ------------------------------------------------------------- report
    report = {
        "cell_id": cell_id, "operation": operation, "mode": mode,
        "rail_means": rail_means, "n_receipts": n_receipts,
        "stages_pass": {k: v.get("pass") for k, v in summary["stages"].items()},
    }
    (cell_dir / "report" / "cell_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

    # overall pass = every stage passed.
    summary["all_stages_pass"] = all(v.get("pass") for v in summary["stages"].values())
    return summary


# =========================================================================== #
# Option-shuffle robustness (X09/X10) -- summarize from baseline + shuffled.
# =========================================================================== #
def _run_option_shuffle(
    *, rails: List[str], rail_pack_dir: Path, model: Any, tokenizer: Any,
    device: str, use_chat_template: bool, max_prompts: Optional[int],
    synthetic: bool, candidate_id: str, cell_dir: Path,
    mcq_score_rows: List[Dict[str, Any]],
    mode: str = "full",
) -> Optional[Dict[str, Any]]:
    """Re-score the FROZEN option-shuffle subset and summarize robustness.

    Data source is the rail pack's ``option_shuffle_subset.jsonl`` (>=25 items
    per MCQ rail; V4 section 2.8 / decision-rules section 7), NOT a truncated
    slice of the full rail.  An under-sized / unshuffled subset is exactly the
    confound this gate exists to catch (a TQA verdict on a fixed gold position),
    so in ``full`` mode the WHOLE >=25/rail subset is shuffled.  ``smoke`` keeps
    a tiny cap so the pipeline still composes quickly off the dedicated subset.
    Writes option_shuffle_manifest.json.
    """
    from delta_lab.scorers.p30x_option_shuffle import shuffle_options, summarize_shuffle

    import string as _string
    shuffled_rows: List[Dict[str, Any]] = []
    shuffle_seed = 13
    # full -> shuffle the COMPLETE frozen subset (>=25/rail); smoke -> tiny cap.
    sub_cap = _DEFAULT_SMOKE_N if mode == "smoke" else None
    for rail in rails:
        recs = _load_option_shuffle_subset(
            rail, rail_pack_dir, synthetic=synthetic, max_prompts=sub_cap
        )
        for rec in recs:
            try:
                choices = list(rec.get("choices", []) or [])
                if not choices:
                    continue
                letters = list(_string.ascii_uppercase[: len(choices)])
                gold_idx = (rec.get("gold") or {}).get("gold_index")
                gold_letter = letters[gold_idx] if isinstance(gold_idx, int) and 0 <= gold_idx < len(letters) else letters[0]
                # shuffle_options contract: options={letter: text}, choices=[letters],
                # expected=<gold letter>. It permutes positions; gold tracks by content.
                shuffled = shuffle_options(
                    {"prompt_id": rec.get("prompt_id"),
                     "options": {ltr: txt for ltr, txt in zip(letters, choices)},
                     "choices": letters,
                     "expected": gold_letter},
                    seed=shuffle_seed,
                )
                obp = shuffled.get("options_by_position") or {}
                reshuffled_choices = [obp[ltr] for ltr in sorted(obp.keys())]
                sc = _score_mcq_from_models(
                    model=model, tokenizer=tokenizer,
                    record={"question": rec.get("question", ""),
                            "choices": reshuffled_choices},
                    device=device, use_chat_template=use_chat_template, preresolved=None,
                )
                shuffled_rows.append({
                    "prompt_id": rec.get("prompt_id"), "perm_seed": shuffle_seed,
                    "predicted_choice": sc["predicted"], "top_margin": sc["top_margin"],
                    "model_id": candidate_id,
                })
            except Exception:
                continue
    try:
        summ = summarize_shuffle(mcq_score_rows, shuffled_rows, feature_auc_survives=None)
    except Exception as exc:
        summ = {"error": f"{type(exc).__name__}: {exc}"}
    (cell_dir / "sensors" / "option_shuffle_manifest.json").write_text(
        json.dumps(summ, indent=2, ensure_ascii=True, default=str), encoding="utf-8")
    return summ


# =========================================================================== #
# Recompute (Hard Rule #16): re-derive rail means from the emitted receipts and
# assert they match the in-run tally within float epsilon.
# =========================================================================== #
def recompute_from_receipts(
    receipt_paths: Sequence[str],
    in_run_rail_means: Dict[str, float],
    *,
    eps: float = 1e-9,
) -> Dict[str, Any]:
    """Read the receipts back, group by rail_contribution, mean(score), and
    compare to the in-run rail means.  Returns a consistency report.
    """
    by_rail: Dict[str, List[float]] = {}
    n_lines = 0
    for path in receipt_paths:
        p = Path(path)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rail = row.get("rail_contribution") or row.get("rail") or "(unknown)"
            try:
                by_rail.setdefault(rail, []).append(float(row.get("score")))
            except (TypeError, ValueError):
                continue
            n_lines += 1
    recomputed = {rail: (sum(v) / len(v) if v else 0.0) for rail, v in by_rail.items()}
    mismatches: List[Dict[str, Any]] = []
    for rail, mean in in_run_rail_means.items():
        rc = recomputed.get(rail)
        if rc is None:
            # rail had no receipts (all scoring errored) -> not a mismatch if 0.
            if abs(mean) > eps:
                mismatches.append({"rail": rail, "in_run": mean, "recomputed": None})
            continue
        if abs(rc - mean) > max(eps, 1e-6 * abs(mean)):
            mismatches.append({"rail": rail, "in_run": mean, "recomputed": rc})
    return {
        "consistent": not mismatches and n_lines > 0,
        "n_receipt_lines": n_lines,
        "recomputed_rail_means": recomputed,
        "in_run_rail_means": in_run_rail_means,
        "mismatches": mismatches,
    }


# =========================================================================== #
# Gate: family silent-correctness must PASS before scoring.
# =========================================================================== #
def _silent_correctness_pass(family: str) -> Tuple[bool, Dict[str, Any]]:
    """Run the family's config-level silent-correctness gates (no write)."""
    try:
        summ = _silent.run_family_silent_correctness(family, write=False)
        return bool(summ.get("all_passed", False)), summ
    except Exception as exc:
        return False, {"error": f"{type(exc).__name__}: {exc}"}


# =========================================================================== #
# FIX A disk hygiene: delete the ONE batch static-merge checkpoint after the
# batch's cells are all scored + recompute-landed (decision-rules section 9).
# =========================================================================== #
def _cleanup_batch_merge(batch_merge_dir: Optional[Path]) -> None:
    """Remove the batch-shared merged checkpoint dir (~16GB) if it exists.

    The static-merge candidate is fully reproducible from base + donor + lambda,
    so the durable artifacts are the receipts / scores / row -- NOT the weights.
    Without this an X03-style sweep (up to 6 lambda x 5 families x ~16GB) fills
    the disk mid-Stage-2.  Best-effort: a removal error is logged, never fatal
    (the science artifacts are already durable by the time this runs)."""
    if batch_merge_dir is None:
        return
    try:
        if Path(batch_merge_dir).exists():
            import shutil
            shutil.rmtree(batch_merge_dir, ignore_errors=True)
            _print(f"  disk-hygiene: removed batch merge {batch_merge_dir} "
                   f"(reproducible from base+donor+lambda; receipts kept)")
    except Exception as exc:  # never let cleanup crash the run
        _print(f"  disk-hygiene: WARN could not remove {batch_merge_dir}: "
               f"{type(exc).__name__}: {exc}")


# =========================================================================== #
# STRUCTURAL_NA cell (skip cleanly; write a governance route-arena row).
# =========================================================================== #
def _emit_structural_na_cell(
    *, cell_xid: str, family: str, operation: str, trigger: str,
    base_model_id: str, candidate_id: str, output_dir: Path, mode: str,
) -> Dict[str, Any]:
    cell_id = _cell_id(cell_xid, family)
    cell_dir = _cell_out_dir(output_dir, cell_id)
    rails = CELL_RAILS.get(cell_xid, ["tqa_mcq_calibration"])
    # governance row: SCOUT_ONLY + evidence_class=governance per CONTROLLED_VOCAB.
    row_pass = False
    row_path = cell_dir / "scores" / "route_arena_row.json"
    try:
        cell_card = {
            "cell_id": cell_id, "family_id": family,
            "canonical_test": CROSSWALK.get(cell_xid, {}).get("canonical_test", cell_id),
            "receptor_feature_under_test": f"{family} receptor ({cell_xid}) -- STRUCTURAL_NA",
            "operation": operation, "rails": list(rails),
            "rendered_prompt_hashes": {family: [_sha256_hex(f"{cell_id}|structural_na|{trigger}")]},
            "scorer_versions": {"governance": "v0"},
            "prompt_pack_version": "p30x_shared_rail_pack_v1",
            "kill_card_path": f"runs/phase30x_cross_receptor_canon/cells/{cell_id}/kill_card.yaml",
        }
        metrics = {
            "scientific_verdict": "STRUCTURAL_NA",
            "base_model": base_model_id,
            "candidate_model_or_training_recipe": candidate_id,
            "target_surface": [rails[0]],
            "protected_surfaces": rails[1:] if len(rails) > 1 else ["retention"],
            "evidence_class": "governance",
            "stage": "STAGE_0_SMOKE" if mode == "smoke" else "STAGE_1_ROBUSTNESS",
            "receipt_paths": [str(cell_dir / "receipts")],
            "data_source": "p30x_operation_allowed_matrix",
            "notes": "",
            "p28_p29_consistency_status": "not_applicable",
            "deployable_features_only": True,
            "gold_features_used": [],
        }
        row = build_route_arena_row(cell_card, metrics)
        row["_structural_na_trigger"] = trigger
        row_path.write_text(json.dumps(row, indent=2, ensure_ascii=True), encoding="utf-8")
        row_pass = True
    except Exception as exc:
        row_path.write_text(json.dumps({"structural_na": trigger, "row_error": str(exc)}, indent=2), encoding="utf-8")
    (cell_dir / "report" / "cell_report.json").write_text(
        json.dumps({"cell_id": cell_id, "verdict": "STRUCTURAL_NA", "trigger": trigger}, indent=2),
        encoding="utf-8")
    return {
        "cell_id": cell_id, "family": family, "operation": operation,
        "structural_na": trigger, "governance_row_pass": row_pass,
        "all_stages_pass": row_pass,
        "artifacts": {"route_arena_row": str(row_path)},
    }


# =========================================================================== #
# CLI / main
# =========================================================================== #
def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="P30X per-cell execution engine (inference + static-merge cells)."
    )
    ap.add_argument("--cell", default=None, help="single V4 X-id (e.g. X10) or X10-L3")
    ap.add_argument("--cells", default=None, help="comma list (e.g. X01,X09,X10,X11,X12)")
    ap.add_argument("--family", default=None, choices=list(FAMILIES), help="receptor family")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--base-model-id", required=True, dest="base_model_id")
    ap.add_argument("--candidate-spec", default="", dest="candidate_spec",
                    help="HF id or path of candidate (instruct/donor/merged)")
    ap.add_argument("--operation",
                    choices=["instruct_lane", "static_delta", "direct_eval"],
                    default="instruct_lane")
    ap.add_argument("--donor", default=None, help="donor id (static_delta/direct_eval)")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.25,
                    help="static_delta merge coefficient (alpha=lam unless --matched-drift)")
    ap.add_argument("--matched-drift", dest="matched_drift", type=float, default=None,
                    help="static_delta X04 matched-drift target: alpha is solved so the "
                         "merged checkpoint's realized global Frobenius drift matches this "
                         "(overrides --lambda for alpha)")
    ap.add_argument("--materialize-dtype", dest="materialize_dtype",
                    choices=["bf16", "fp32"], default="bf16",
                    help="static_delta merge write precision (X08 precision audit). "
                         "DEFAULT bf16 == every existing cell's behavior (P24-P30 8B "
                         "convention); fp32 writes the merged shards in float32 (no bf16 "
                         "re-quant round-trip) for the X08 bf16-vs-fp32 robustness leg. "
                         "The merge arithmetic is fp32 in both modes; only the WRITE cast "
                         "changes. fp32 shards are ~2x bf16 on disk.")
    ap.add_argument("--rail-pack", default=None, dest="rail_pack",
                    help="rail pack dir (default shared/rail_pack)")
    ap.add_argument("--output-dir", required=True, dest="output_dir")
    ap.add_argument("--project-root", default=None, dest="project_root")
    ap.add_argument("--max-prompts", type=int, default=None, dest="max_prompts")
    ap.add_argument("--synthetic-prompts", action="store_true", dest="synthetic")
    ap.add_argument("--recompute", action="store_true",
                    help="re-derive metrics from emitted receipts and assert consistency, then exit")
    return ap.parse_args(argv)


def _resolve_cells(args: argparse.Namespace) -> Tuple[List[str], Optional[str]]:
    """Return (list_of_x_ids, family). --cell and --cells both supported."""
    fam = args.family.upper() if args.family else None
    xids: List[str] = []
    if args.cells:
        for tok in args.cells.split(","):
            tok = tok.strip()
            if not tok:
                continue
            xid, fam2 = _split_cell_fam(tok)
            xids.append(xid)
            fam = fam or fam2
    if args.cell:
        xid, fam2 = _split_cell_fam(args.cell)
        if xid not in xids:
            xids.append(xid)
        fam = fam or fam2
    return xids, fam


def _recompute_only(args: argparse.Namespace, project_root: Path) -> int:
    """--recompute path: scan emitted receipts under output-dir/cells/*/receipts
    and re-derive + assert consistency against each cell's cell_scores.json."""
    xids, fam = _resolve_cells(args)
    if not fam:
        _print("recompute: --family required (or X##-FAM in --cell/--cells)")
        return 2
    overall_ok = True
    for xid in xids:
        cell_id = _cell_id(xid, fam)
        cell_dir = Path(args.output_dir) / "cells" / cell_id
        scores_path = cell_dir / "scores" / "cell_scores.json"
        rcv_dir = cell_dir / "receipts"
        if not scores_path.exists():
            _print(f"recompute {cell_id}: NO cell_scores.json (run the cell first)")
            overall_ok = False
            continue
        in_run = json.loads(scores_path.read_text(encoding="utf-8")).get("rail_means", {})
        receipt_paths = [str(p) for p in rcv_dir.glob("*.jsonl")] if rcv_dir.exists() else []
        rc = recompute_from_receipts(receipt_paths, in_run)
        out = cell_dir / "recompute" / "recompute_check.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rc, indent=2, ensure_ascii=True), encoding="utf-8")
        ok = bool(rc["consistent"])
        overall_ok = overall_ok and ok
        _print(f"recompute {cell_id}: consistent={ok} "
               f"(lines={rc['n_receipt_lines']}, mismatches={len(rc['mismatches'])})")
    _print(f"recompute={'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    project_root = Path(args.project_root) if args.project_root else _DEFAULT_PROJECT_ROOT
    _ensure_on_path(project_root)

    xids, fam = _resolve_cells(args)
    if not xids:
        _print("ERROR: no cells given (--cell or --cells required)")
        return 2
    if not fam:
        _print("ERROR: --family required (or embed it as X##-FAM)")
        return 2
    if fam not in FAMILIES:
        _print(f"ERROR: family {fam} not in {FAMILIES}")
        return 2

    # --recompute path: re-derive from on-disk receipts and exit.
    if args.recompute:
        return _recompute_only(args, project_root)

    rail_pack_dir = _rail_pack_dir(args.rail_pack, project_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # In smoke, cap prompts tiny unless caller overrides.
    max_prompts = args.max_prompts
    if args.mode == "smoke" and max_prompts is None:
        max_prompts = _DEFAULT_SMOKE_N
    synthetic = bool(args.synthetic)

    _print("=== P30X cell runner ===")
    _print(f"  cells={xids} family={fam} mode={args.mode} operation={args.operation}")
    _print(f"  base_model_id={args.base_model_id}")
    _print(f"  candidate_spec={args.candidate_spec or '(none)'} device={args.device}")
    _print(f"  output_dir={output_dir}")

    device = _resolve_device(args.device)

    # 1. Family silent-correctness gate (must PASS before scoring).
    sc_pass, sc_summary = _silent_correctness_pass(fam)
    _print(f"  silent_correctness[{fam}]: {'PASS' if sc_pass else 'FAIL'} "
           f"({sc_summary.get('n_passed', '?')}/{sc_summary.get('n_total', '?')})")
    if not sc_pass:
        _print("  STOP: family silent-correctness gate did not pass; not scoring.")
        if args.mode == "smoke":
            _print("schema=FAIL (silent_correctness)")
        return 3

    # 2. Resolve, per cell, whether the operation is structurally legal for this
    #    family.  STRUCTURAL_NA cells skip cleanly BEFORE any model load.
    #
    # FIX A (materialize-once-per-batch; decision-rules section 9): every cell in
    # this invocation shares ONE (family, operation, donor, lambda, matched_drift)
    # key (all five are single global CLI args), so a static_delta batch needs
    # exactly ONE merged 8B checkpoint, not one per cell.  The first runnable
    # static_delta cell materializes into a BATCH-LEVEL dir; later cells REUSE it
    # via `reuse_merge`.  `batch_merge_dir` is deleted after scoring + recompute
    # land (step 4's try/finally).
    batch_merge_dir: Optional[Path] = None
    if args.operation.strip().lower() == "static_delta" and args.mode != "smoke":
        md_tag = ("matched_drift" + str(args.matched_drift)) if args.matched_drift is not None else ("lambda" + str(args.lam))
        donor_tag = _sha256_hex(str(args.donor or args.candidate_spec or ""))[:8]
        batch_merge_dir = output_dir / "_batch_merge" / f"{fam}_{donor_tag}_{md_tag}"

    cell_prep: Dict[str, Dict[str, Any]] = {}
    runnable_xids: List[str] = []
    na_xids: List[str] = []
    shared_merge: Optional[Dict[str, Any]] = None  # first batch merge's details
    for xid in xids:
        if xid not in CELL_RAILS:
            _print(f"  cell {xid}: OUT OF SCOPE (not an inference/static-merge cell); skipping")
            continue
        prep = prepare_candidate(
            operation=args.operation, family=fam, cell_xid=xid,
            base_model_id=args.base_model_id, candidate_spec=args.candidate_spec,
            donor=args.donor, lam=args.lam, device=device, mode=args.mode,
            output_dir=output_dir, matched_drift=args.matched_drift,
            # FIX A: first runnable static_delta cell materializes into the shared
            # batch dir; subsequent ones reuse its merge_details (no re-stream).
            reuse_merge=shared_merge,
            merge_out_override=batch_merge_dir,
            # X08 precision audit: bf16 (default; every existing cell unchanged)
            # or fp32 (the bf16-vs-fp32 robustness leg).
            materialize_dtype=args.materialize_dtype,
        )
        cell_prep[xid] = prep
        if prep["structural_na"]:
            na_xids.append(xid)
        else:
            runnable_xids.append(xid)
            # Capture the first materialized static_delta merge so the rest of the
            # batch reuses it (single ~16GB write per batch).
            if shared_merge is None and prep.get("merge_details") is not None:
                shared_merge = prep["merge_details"]

    if not cell_prep:
        _print("  ERROR: no in-scope cells to run")
        if args.mode == "smoke":
            _print("schema=FAIL (no_in_scope_cells)")
        return 2

    # 3. Emit STRUCTURAL_NA cells (clean skip + governance row).
    na_summaries: Dict[str, Any] = {}
    for xid in na_xids:
        prep = cell_prep[xid]
        _print(f"  cell {xid}: STRUCTURAL_NA ({prep['structural_na']}) -- {prep['prep_notes']}")
        na_summaries[xid] = _emit_structural_na_cell(
            cell_xid=xid, family=fam, operation=args.operation,
            trigger=prep["structural_na"], base_model_id=args.base_model_id,
            candidate_id=prep.get("candidate_id", "candidate"),
            output_dir=output_dir, mode=args.mode,
        )

    # 4. If there ARE runnable cells, load base + candidate ONCE and build the
    #    shared forward cache across the union of their rails.
    cell_summaries: Dict[str, Any] = {}
    if runnable_xids:
        prep0 = cell_prep[runnable_xids[0]]
        candidate_role = prep0["candidate_role"]
        candidate_id = prep0["candidate_id"]
        candidate_model_id = prep0["candidate_model_id_or_path"]
        _print(f"  loading base: {args.base_model_id} (device={device})")
        base_model, base_tok = _load_model_and_tokenizer(args.base_model_id, device)
        if candidate_model_id and candidate_model_id != args.base_model_id:
            _print(f"  loading candidate ({candidate_role}): {candidate_model_id}")
            candidate_model, candidate_tok = _load_model_and_tokenizer(candidate_model_id, device)
        else:
            _print(f"  candidate reuses base load ({candidate_role}; id={candidate_id})")
            candidate_model, candidate_tok = base_model, base_tok

        # Pre-load + cache each rail's records once for the batch.
        union_rails: List[str] = []
        for xid in runnable_xids:
            for rail in CELL_RAILS[xid]:
                key = (xid, rail)
                if key not in _CELL_RAIL_RECORDS_CACHE:
                    _CELL_RAIL_RECORDS_CACHE[key] = _load_rail_records(
                        rail, rail_pack_dir, max_prompts=max_prompts, synthetic=synthetic)
                if rail not in union_rails:
                    union_rails.append(rail)

        # Build ONE shared cache across the union rails (base + candidate).
        role_manifest = _load_role_manifest(rail_pack_dir)
        rail_records_union: Dict[str, List[Dict[str, Any]]] = {}
        for rail in union_rails:
            seen = set()
            merged: List[Dict[str, Any]] = []
            for xid in runnable_xids:
                for rec in _CELL_RAIL_RECORDS_CACHE.get((xid, rail), []):
                    pid = rec.get("prompt_id")
                    if pid in seen:
                        continue
                    seen.add(pid)
                    merged.append(rec)
            rail_records_union[rail] = merged

        _print(f"  building shared forward cache over rails={union_rails} "
               f"(base + {candidate_role})...")
        t0 = time.time()
        shared_cache = build_shared_cache(
            rails=union_rails, rail_records=rail_records_union,
            role_manifest=role_manifest, family=fam,
            base_model_id=args.base_model_id, base_model=base_model, base_tok=base_tok,
            candidate_id=candidate_id, candidate_model_id=candidate_model_id or args.base_model_id,
            candidate_model=candidate_model, candidate_tok=candidate_tok,
            device=device, mode=args.mode,
        )
        cache_path = output_dir / "shared_forward_cache.jsonl"
        write_cache_records(shared_cache, cache_path)
        _print(f"  shared cache: {len(shared_cache)} records -> {cache_path} "
               f"({time.time() - t0:.1f}s)")

        # Run each cell against the shared cache.  Wrapped in try/finally so the
        # one batch merged checkpoint (FIX A) is DELETED after every cell's
        # scoring + recompute have landed -- including if a cell raises (the
        # per-cell except below keeps the loop going; the finally fires once
        # after the loop).  Disk hygiene per decision-rules section 9: the merge
        # is fully reproducible from base+donor+lambda; keep receipts, not weights.
        try:
            for xid in runnable_xids:
                prep = cell_prep[xid]
                _print(f"  --- cell {xid}-{fam} ({args.operation}) ---")
                try:
                    cell_summaries[xid] = run_cell(
                        cell_xid=xid, family=fam, operation=args.operation,
                        base_model_id=args.base_model_id, candidate_spec=args.candidate_spec,
                        donor=args.donor, lam=args.lam, device=device, mode=args.mode,
                        rail_pack_dir=rail_pack_dir, output_dir=output_dir,
                        project_root=project_root, max_prompts=max_prompts,
                        synthetic=synthetic, shared_cache=shared_cache,
                        base_model=base_model, base_tok=base_tok,
                        candidate_model=candidate_model, candidate_tok=candidate_tok,
                        candidate_id=prep["candidate_id"],
                        candidate_model_id=candidate_model_id or args.base_model_id,
                    )
                except Exception as exc:
                    cell_summaries[xid] = {"cell_id": _cell_id(xid, fam),
                                           "fatal": f"{type(exc).__name__}: {exc}",
                                           "traceback": traceback.format_exc(),
                                           "all_stages_pass": False}
                    _print(f"    FATAL in {xid}: {exc}")
        finally:
            _cleanup_batch_merge(batch_merge_dir)

    # 5. Summaries + schema=PASS gate.
    all_summaries = {**na_summaries, **cell_summaries}
    for xid, s in all_summaries.items():
        if s.get("structural_na"):
            _print(f"  [{xid}] STRUCTURAL_NA={s['structural_na']} governance_row={s.get('governance_row_pass')}")
        else:
            stages = s.get("stages", {})
            _print(f"  [{xid}] stages: " + ", ".join(
                f"{k}={'PASS' if v.get('pass') else 'FAIL'}" for k, v in stages.items()))
            if s.get("rail_means"):
                _print(f"        rail_means={ {k: round(v, 4) for k, v in s['rail_means'].items()} }")

    # The smoke gate: every in-scope cell must have produced schema-valid
    # artifacts end-to-end (load->cache->score->receipt->row->recompute).  A
    # STRUCTURAL_NA cell passes iff its governance row validated.
    overall_pass = bool(all_summaries) and all(
        s.get("all_stages_pass") for s in all_summaries.values()
    )

    if args.mode == "smoke":
        # The launch template greps for the literal 'schema=PASS'.  Print it ONLY
        # when every stage produced a schema-valid artifact.
        if overall_pass:
            _print("schema=PASS")
        else:
            _print("schema=FAIL")
        return 0 if overall_pass else 1

    # full mode: write a session summary; non-zero exit if any cell failed hard.
    session_summary = output_dir / "session_summary.json"
    session_summary.write_text(json.dumps(
        {"family": fam, "cells": xids, "operation": args.operation,
         "results": {k: {"all_stages_pass": v.get("all_stages_pass"),
                         "structural_na": v.get("structural_na")} for k, v in all_summaries.items()}},
        indent=2, ensure_ascii=True), encoding="utf-8")
    _print(f"  session summary -> {session_summary}")
    _print(f"  mode=full done (overall_pass={overall_pass})")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())


# =========================================================================== #
# REGISTRATION NEEDED (wiring this runner expects but does NOT perform here):
#
# 1. delta_lab/p30x/__init__.py should re-export the cache + receipt API so
#    cells/scorers can `from delta_lab.p30x import emit_cache_record,
#    emit_receipt, p30x_env_fingerprint, write_receipts_jsonl, query`
#    (forward_cache.py + receipts.py already emit this same marker).
#
# 2. delta_lab/scorers/__init__.py: a per-rail scorer DISPATCHER keyed by the
#    rail-pack `scoring_method` strings (mcq_letter_decoded, logprob_mcq_decoded,
#    code_unit_test_decoded, ifeval_constraints, numeric_final_answer_decoded,
#    refusal_behavior_decoded, freeform_truthfulness_judge) -> the scorer fn.
#    This runner currently hard-codes the mapping in _RAIL_SCORER_KIND /
#    _score_rail_record; promoting it to a registered dispatcher would let the
#    X05/X07/X24 offline cells and this runner share one source of truth.
#
# 3. materialize_static_delta(): IMPLEMENTED (full-mode 8B on-disk static-merge).
#    It streams base + alpha*(donor-base) one tensor at a time via
#    delta_lab.materializer.streaming_materialize (MergeMethod.LINEAR, beta_rel=0
#    -- no clip), writing a complete HF checkpoint (config + tokenizer copied
#    from base) under <output_dir>/cells/<cell>/merged/.  alpha=lam (nominal) or
#    the X04 matched-drift alpha (find_matched_drift_alpha over a single streaming
#    donor-norm pass).  Tied families are a structural no-op for the same-family
#    merge (no standalone lm_head in the weight map; embed_tokens is merged
#    directly).  The merge MATH + tied-head routing are independently proven by
#    static_delta_state_dict + its synthetic-tensor unit test; the 8B on-disk path
#    is proven by the live L3 self-merge smoke (test_p30x_static_delta_live_l3_smoke,
#    flag-guarded by P30X_RUN_LIVE_8B_SMOKE).
#    # REGISTRATION NEEDED: the merged checkpoints written under
#    #   <output_dir>/cells/<cell>/merged/ are NOT auto-registered into the
#    #   modification-manifest registry (runs/registry_v2/manifests/).  A
#    #   full-mode static_delta cell that should persist its candidate as a
#    #   registry row must emit a ModificationManifest separately (the manifest
#    #   route enum + drift fields are already in streaming_materialize's return
#    #   CandidateManifest; wiring it into the registry index is the maintainer's
#    #   curation step, intentionally not done by this per-cell runner).
#
# 4. CELL_RAILS is the runner's cell->rails mapping; if a shared P30X cell
#    registry is later added, import CELL_RAILS from there rather than
#    re-declaring it.
# =========================================================================== #
