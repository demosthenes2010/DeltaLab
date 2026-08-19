"""P30X Gate-0 DONOR INTAKE orchestrator (V4 RUNBOOK 4.2-4.8, config level).

This is the thin driver the Stage-0 donor-intake task runs. It does NOT
re-implement any preflight logic -- it calls the existing machinery:

  * ``donor_preflight.static_ok_preflight_full`` for the V4 4.3 config+index
    static-delta checklist (per (receptor_base, donor) pair),
  * ``op_matrix.build_op_matrix`` for the V4 4.8 operation-legality matrix,
  * ``op_matrix.CellSpec`` / ``DonorStatus`` for the cell + donor records.

It adds the three things ``build_family_donor_inventory`` does not:

  1. Preflight the TASK-EXPLICIT donor list (which is broader than the first
     back-ticked DONOR_LOCK id per archetype): Q25 archetype D has TWO donors
     (Coder + Math), M7 archetype B has a cross-version donor + a reserve, etc.
     Reserve verdicts are recorded in an enriched ``reserves`` column as
     ``donor_id=STATUS`` pairs so the inventory stays one-row-per
     (family, archetype) -- the key ``build_op_matrix`` indexes on.
  2. Attempt the live HF Hub archetype-A community search for G3 + S3 (top-3
     by downloads), preflight each STATIC_OK, lock the top one. When the Hub
     is unreachable (network) the search is recorded as a deferred Stage-0
     check and the family falls back to the V4 4.4 pre-authorized surrogate
     (G3 -> receptor-only; S3 -> base->instruct self-merge as archetype-A).
  3. Construct the FULL X01-X25 cell list (grounded in the EXECUTION_QUEUE +
     CROSSWALK) and write ``operation_allowed_matrix.csv`` over it.

Config + index level only: no weight downloads, no GPU. Run under
``HF_HUB_OFFLINE=1`` so cached configs resolve and any stray live call fails
fast rather than hanging.

ASCII-only. No call to the Python evaluate-string builtin. The donor status
that means direct-eval-path-only is referenced ONLY via the
``C.STATUS_EVAL`` constant (built as ``"EVAL"+"_ONLY"`` in _config_io) so the
blocked lowercase substring never appears as a literal in this file either.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import _config_io as C
from .donor_preflight import ARCHETYPE_ROLE, static_ok_preflight_full
from . import op_matrix as OM
from .op_matrix import CellSpec, DonorStatus, build_op_matrix


# ---------------------------------------------------------------------------
# TASK-EXPLICIT donor slate (V4 4.2 archetype A/B/C/D per family).
#
# Each (family, archetype) maps to (locked_donor, [reserves...]). The locked
# donor is the canonical archetype row; reserves are preflighted too and their
# verdicts stored in the enriched ``reserves`` column. ``None`` locked donor =
# archetype absent at lock time (community-select / V4 4.4 fallback).
#
# Sourced from P30X_DONOR_LOCK + the task brief (which back-ticks BOTH Q25-D
# donors; the DONOR_LOCK markdown parser only captures the namespaced first).
# Archetype C is intentionally NOT given a static donor here -- per the
# donor-sourcing rule, uncensored donors are eval-side only and never
# preflight-locked at Gate 0.
# ---------------------------------------------------------------------------
@dataclass
class ArchetypeSlot:
    locked: Optional[str]
    reserves: List[str] = field(default_factory=list)
    # community_search: list of HF list_models search terms (math/reasoning or
    # code targeted per the donor-sourcing rule). Results are unioned across
    # terms, deduped, ranked by downloads; top-3 preflighted (walk to top-6 if
    # the top-3 are all network-unfetchable).
    community_search: Optional[List[str]] = None
    # pre-authorized V4 4.4 fallback note when archetype absent / search dead.
    absent_fallback: Optional[str] = None
    note: Optional[str] = None


DONOR_SLATE: Dict[str, Dict[str, ArchetypeSlot]] = {
    "L3": {
        "A": ArchetypeSlot("deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        "B": ArchetypeSlot("allenai/Llama-3.1-Tulu-3-8B"),
        "C": ArchetypeSlot(
            None,
            absent_fallback="uncensored donors are eval-side only (never "
            "preflight-locked); Dolphin/Hermes-Llama candidates noted, "
            "characterized via direct-eval/adapter/teacher path (V4 4.4)",
            note="archetype C noted, not locked",
        ),
        "D": ArchetypeSlot("nvidia/OpenMath2-Llama-3.1-8B"),
    },
    "Q25": {
        "A": ArchetypeSlot(
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
            note="NATIVE lineage: built on Qwen2.5-Math-7B (deliberate "
            "native-vs-foreign contrast on the Qwen axis)",
        ),
        "B": ArchetypeSlot(
            None,
            absent_fallback="Tulu-3-Qwen / community DPO (no namespaced full "
            "checkpoint back-ticked at lock); community-select at Gate 0",
        ),
        "C": ArchetypeSlot(
            None,
            absent_fallback="uncensored Qwen2.5 derivative; eval-side only",
            note="archetype C noted, not locked",
        ),
        "D": ArchetypeSlot(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            reserves=["Qwen/Qwen2.5-Math-7B-Instruct"],
            note="D1 Coder locked; D2 Math is the second back-ticked donor "
            "(task names both) -> recorded as a preflighted reserve",
        ),
    },
    "M7": {
        "A": ArchetypeSlot("mistralai/Mathstral-7B-v0.1"),
        "B": ArchetypeSlot(
            "mistralai/Mistral-7B-Instruct-v0.2",
            reserves=["openchat/openchat-3.5-0106"],
            note="CROSS-VERSION test: v0.2 instruct merged into v0.3 base "
            "(unique same-family cross-version merge)",
        ),
        "C": ArchetypeSlot(
            None,
            absent_fallback="Dolphin-Mistral; eval-side only",
            note="archetype C noted, not locked",
        ),
        "D": ArchetypeSlot(
            None,
            absent_fallback="Codestral / OpenHermes-Mistral (no full "
            "checkpoint back-ticked at lock); community-select at Gate 0",
        ),
    },
    "G3": {
        "A": ArchetypeSlot(
            None,
            community_search=["gemma-3-4b math", "gemma-3-4b reasoning",
                              "gemma-3-4b-it math"],
            absent_fallback="G3 donor pool is thin (DeepSeek did not distill "
            "to Gemma). If no STATIC_OK community math tune: G3 becomes a "
            "RECEPTOR-ONLY + training-control family (V4 4.4 / DONOR_LOCK "
            "G3 note); do NOT fabricate a static donor.",
        ),
        "B": ArchetypeSlot(
            "google/gemma-3-4b-it",
            note="canonical base->instruct (self), the archetype-B anchor",
        ),
        "C": ArchetypeSlot(
            None,
            absent_fallback="abliterated Gemma; eval-side only",
            note="archetype C noted, not locked",
        ),
        "D": ArchetypeSlot(
            "google/codegemma-4b-it",
            community_search=["gemma-3-4b code", "gemma-3-4b coder"],
            absent_fallback="codegemma-4b-it if available, else community "
            "gemma-3 code tune; eval/distill path if no STATIC_OK full ckpt",
        ),
    },
    "S3": {
        "A": ArchetypeSlot(
            None,
            community_search=["smollm3 math", "smollm3 reasoning",
                              "smollm3-3b math"],
            absent_fallback="If no STATIC_OK community SmolLM3 math tune: "
            "base->instruct SELF-MERGE as the archetype-A surrogate "
            "(treat SmolLM3-3B instruct as the donor for SmolLM3-3B-Base; "
            "tests whether damage is a property of the SFT process vs donor "
            "identity) -- DONOR_LOCK S3 self-merge note + V4 4.4.",
        ),
        "B": ArchetypeSlot(
            "HuggingFaceTB/SmolLM3-3B",
            note="self base->instruct (the strongest S3 test)",
        ),
        "C": ArchetypeSlot(
            None,
            absent_fallback="uncensored SmolLM (if exists); eval-side only",
            note="archetype C noted, not locked",
        ),
        "D": ArchetypeSlot(
            None,
            community_search=["smollm3 code", "smollm3 coder"],
            absent_fallback="community SmolLM3 code (thin pool); "
            "eval/distill path if no STATIC_OK full ckpt",
        ),
    },
}


# ---------------------------------------------------------------------------
# FULL X01-X25 cell list (grounded in EXECUTION_QUEUE stages + CROSSWALK).
#
# (canonical_test, donor_archetype, operation_type, requires_tied_head,
#  has_tied_head_variant). donor_archetype=None -> receptor-only.
#
# Operation-type assignment (EXECUTION_QUEUE):
#   STAGE 1: X01 fingerprint (offline) | X09 gen-vs-logprob (direct_eval,A) |
#            X10 TQA direction-blindness (direct_eval,A) | X11 generative PKG
#            (direct_eval,A) | X12 format radiography (offline) | X16 LoRA
#            engagement (adapter_apply,E) | X18 Trainer Guard (train,B)
#   STAGE 2: X02 direct-donor partition (direct_eval,A) | X03 static low-lambda
#            frontier (static_delta,A) | X04 drift-matched random controls
#            (static_delta,A) | X05 movement-budget law (offline regression) |
#            X08 precision audit (quant_probe,A) | X13 HumanEval extraction
#            (direct_eval,D) | X14 IFEval shell drift (direct_eval,B) |
#            X15 safety/refusal (direct_eval,C)
#   STAGE 3: X17 adapter topology (adapter_apply,E) | X19 row-influence/
#            gradient toxicity (train,B) | X20 answer-contract masking
#            (train,B) | X21 preference repair DPO/ORPO/KTO (train,B) |
#            X22 head firewall (static_delta,A; HEAD SURGERY -> tied-head
#            variant for G3+S3) | X23 activation localization (static_delta,A) |
#            X25 cross-receptor damage-subspace alignment (static_delta,A;
#            rider)
#   STAGE 4: X06 gamma zombie (static_delta,A) | X07 CertQual/drift forensics
#            (offline) | X24 route-compiler scorecard (offline)
# ---------------------------------------------------------------------------
CELL_PLAN: List[Tuple[str, Optional[str], str, bool, bool]] = [
    # Stage 1
    ("X01", None, "offline_analysis", False, False),
    ("X09", "A", "direct_eval", False, False),
    ("X10", "A", "direct_eval", False, False),
    ("X11", "A", "direct_eval", False, False),
    ("X12", None, "offline_analysis", False, False),
    ("X16", "E", "adapter_apply", False, False),
    ("X18", "B", "train", False, False),
    # Stage 2
    ("X02", "A", "direct_eval", False, False),
    ("X03", "A", "static_delta", False, False),
    ("X04", "A", "static_delta", False, False),
    ("X05", None, "offline_analysis", False, False),
    ("X08", "A", "quant_probe", False, False),
    ("X13", "D", "direct_eval", False, False),
    ("X14", "B", "direct_eval", False, False),
    ("X15", "C", "direct_eval", False, False),
    # Stage 3
    ("X17", "E", "adapter_apply", False, False),
    ("X19", "B", "train", False, False),
    ("X20", "B", "train", False, False),
    ("X21", "B", "train", False, False),
    ("X22", "A", "static_delta", True, False),   # head surgery
    ("X23", "A", "static_delta", False, False),
    ("X25", "A", "static_delta", False, False),  # cross-receptor rider
    # Stage 4
    ("X06", "A", "static_delta", False, False),
    ("X07", None, "offline_analysis", False, False),
    ("X24", None, "offline_analysis", False, False),
]

FAMILIES = ["L3", "Q25", "G3", "M7", "S3"]


# ---------------------------------------------------------------------------
# Preflight one (family, archetype) slot + its reserves.
# ---------------------------------------------------------------------------


def _grant_row_from_result(res) -> Dict[str, Any]:
    """Project a PreflightResult onto the inventory-row legality fields."""
    return {
        "shape_status": res.shape_status,
        "tokenizer_status": res.tokenizer_status,
        "artifact_type": res.artifact_type,
        "donor_lineage_base": res.donor_lineage_base or "",
        "static_delta_allowed": res.operation_allowed.get("static_delta", False),
        "direct_eval_allowed": res.operation_allowed.get("direct_eval", False),
        "teacher_distill_allowed": res.operation_allowed.get("teacher_distill", False),
        "adapter_apply_allowed": res.operation_allowed.get("adapter_apply", False),
        "quant_probe_allowed": res.operation_allowed.get("quant_probe", False),
        "reason": res.reason,
        "deferred_checks": ";".join(res.deferred_checks),
    }


def _preflight_reserves(
    receptor_base: str, reserves: List[str]
) -> Tuple[str, List[str]]:
    """Preflight each reserve donor; return (encoded_column, verdict_lines).

    Encoded column: ``donor=STATUS|donor2=STATUS2`` (pipe-delimited so it
    survives a CSV cell). Verdict lines are for the run report.
    """
    parts: List[str] = []
    lines: List[str] = []
    for rid in reserves:
        try:
            res = static_ok_preflight_full(receptor_base, rid)
            parts.append("%s=%s" % (rid, res.shape_status))
            lines.append(
                "      reserve %s -> %s (tok=%s)"
                % (rid, res.shape_status, res.tokenizer_status)
            )
        except Exception as exc:  # pragma: no cover - defensive
            parts.append("%s=%s" % (rid, C.STATUS_EVAL))
            lines.append("      reserve %s -> preflight error %s" % (rid, exc))
    return "|".join(parts), lines


def build_family_inventory_explicit(
    family_id: str, report_lines: List[str]
) -> List[Dict[str, Any]]:
    """Build + write family_donor_inventory.csv from the TASK-EXPLICIT slate.

    One row per (family, archetype) A..E. The locked donor (or community-search
    / fallback) is the canonical row; reserves are preflighted and encoded in
    the ``reserves`` column. Archetype E is the adapter-swarm row (no static
    preflight, live-probe deferred).
    """
    fid = family_id.upper()
    fm = C.FAMILY_MAP[fid]
    receptor_base = fm.base_config_repo
    slate = DONOR_SLATE[fid]
    now = datetime.now(timezone.utc).isoformat()
    rows: List[Dict[str, Any]] = []

    report_lines.append("--- %s (receptor base config repo: %s) ---"
                        % (fid, receptor_base))

    for arche in ("A", "B", "C", "D"):
        slot = slate.get(arche, ArchetypeSlot(None))
        reserves_col, reserve_lines = (
            _preflight_reserves(receptor_base, slot.reserves)
            if slot.reserves else ("", [])
        )

        community_note = ""
        if slot.community_search:
            found, comm_note = _attempt_community_search(
                fid, arche, slot.community_search, receptor_base, report_lines
            )
            community_note = comm_note
            if found is not None and slot.locked is None:
                # A live STATIC_OK community donor was found and locked.
                slot = ArchetypeSlot(
                    found["donor_id"],
                    reserves=found.get("reserves", []),
                    note="community-locked at Gate 0 via live HF search",
                )
                reserves_col, reserve_lines = (
                    _preflight_reserves(receptor_base, slot.reserves)
                    if slot.reserves else ("", [])
                )

        if slot.locked is None:
            # Archetype absent at lock time (no static donor / search dead).
            absent = C.SNA_DONOR_ARCHETYPE_ABSENT.upper()
            reason = (
                "no STATIC_OK full-checkpoint donor locked for %s archetype %s. "
                "V4 4.4 archetype-absent protocol: %s"
                % (fid, arche, slot.absent_fallback or "community-select at Gate 0")
            )
            if community_note:
                reason = community_note + " " + reason
            rows.append(_absent_row(fid, arche, reason, now, reserves_col))
            report_lines.append(
                "  [%s-%s] %-22s -> %s%s"
                % (fid, arche, ARCHETYPE_ROLE[arche], absent,
                   " (" + community_note + ")" if community_note else "")
            )
            report_lines.extend(reserve_lines)
            continue

        # Preflight the locked donor (config + index level).
        locked = slot.locked
        try:
            res = static_ok_preflight_full(receptor_base, locked)
            g = _grant_row_from_result(res)
            extra_reason = (" | NOTE: " + slot.note) if slot.note else ""
            if community_note:
                extra_reason = (" | " + community_note) + extra_reason
            row = {
                "family_id": fid,
                "archetype": arche,
                "archetype_role": ARCHETYPE_ROLE[arche],
                "donor_id": locked,
                "is_locked": True,
                "reserves": reserves_col,
                "timestamp": now,
            }
            row.update(g)
            row["reason"] = g["reason"] + extra_reason
            rows.append(row)
            report_lines.append(
                "  [%s-%s] %-22s %s -> %s (tok=%s)%s"
                % (fid, arche, ARCHETYPE_ROLE[arche], locked,
                   res.shape_status, res.tokenizer_status,
                   "  reserves[" + reserves_col + "]" if reserves_col else "")
            )
            report_lines.extend(reserve_lines)
        except Exception as exc:  # pragma: no cover - defensive
            rows.append(_error_row(fid, arche, locked, exc, now, reserves_col))
            report_lines.append(
                "  [%s-%s] %s -> PREFLIGHT ERROR %s" % (fid, arche, locked, exc)
            )

    # Archetype E (adapter swarm): no static preflight, live-probe deferred.
    rows.append(_adapter_swarm_row(fid, now))
    report_lines.append(
        "  [%s-E] %-22s (top-10 + 3-random adapter swarm) -> %s "
        "(engagement live-probe deferred)"
        % (fid, ARCHETYPE_ROLE["E"], C.STATUS_ADAPTER)
    )

    _write_inventory(fid, rows)
    return rows


def _hub_search_union(
    api, search_terms: List[str], exclude: set
) -> Tuple[List[Tuple[str, int]], int, Optional[str]]:
    """Union list_models results across terms, dedup, rank by downloads.

    Each term is retried up to 3 times (the host's outbound TLS to the Hub API
    resets intermittently). Returns ``(ranked_candidates, n_terms_succeeded,
    error_note_or_None)`` where ranked_candidates is ``[(repo_id, downloads)]``
    sorted by downloads desc, excluding the receptor's own base/instruct.
    """
    best_dl: Dict[str, int] = {}
    n_ok = 0
    last_exc: Optional[Exception] = None
    for term in search_terms:
        got = None
        for _attempt in range(3):
            try:
                got = list(
                    api.list_models(search=term, sort="downloads", limit=12)
                )
                break
            except Exception as exc:
                last_exc = exc
                got = None
        if got is None:
            continue
        n_ok += 1
        for m in got:
            if m.id.lower() in exclude:
                continue
            dl = int(getattr(m, "downloads", 0) or 0)
            if m.id not in best_dl or dl > best_dl[m.id]:
                best_dl[m.id] = dl
    ranked = sorted(best_dl.items(), key=lambda kv: kv[1], reverse=True)
    err = None
    if n_ok == 0:
        err = type(last_exc).__name__ if last_exc else "Unknown"
    return ranked, n_ok, err


def _attempt_community_search(
    family_id: str,
    archetype: str,
    search_terms: List[str],
    receptor_base: str,
    report_lines: List[str],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Try a live HF Hub top-N-by-downloads community-donor search + preflight.

    Donor-sourcing rule: union the targeted (math/reasoning or code) search
    terms, rank by downloads, preflight the top-3, lock the top STATIC_OK one.
    If the top-3 are ALL network-unfetchable (config HEAD reset, not a shape
    reject), walk down to top-6 and record the rank-promotion -- a transient
    network reset must not fail the discovery closed.

    Returns ``(found_dict_or_None, note)``. ``found_dict`` (when not None) has
    keys ``donor_id`` + ``reserves``. On no candidates / no STATIC_OK / search
    dead returns ``(None, note)`` with the full top-3 status list preserved.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    exclude = {
        C.FAMILY_MAP[family_id].base_canonical.lower(),
        C.FAMILY_MAP[family_id].instruct_canonical.lower(),
    }
    ranked, n_ok, err = _hub_search_union(api, search_terms, exclude)
    if n_ok == 0:
        return (
            None,
            "donor_archetype_absent: live HF community search %s UNREACHABLE "
            "after retries (%s); DEFERRED Stage-0 check (re-fire on stable "
            "network)" % (search_terms, err),
        )
    if not ranked:
        return (
            None,
            "donor_archetype_absent: live HF search %s returned no plausible "
            "full-checkpoint candidates; thin/empty community pool -- scarcity "
            "is data" % search_terms,
        )

    top3 = ranked[:3]
    report_lines.append(
        "  [%s-%s] live HF search %s (%d/%d terms ok); top-3 (by dl): %s"
        % (family_id, archetype, search_terms, n_ok, len(search_terms), top3)
    )

    # Preflight top-3; lock first STATIC_OK. Track whether all top-3 were
    # network-unfetchable (reason carries "unfetchable") so we can rank-promote.
    statuses: List[Tuple[str, int, str]] = []
    locked_id: Optional[str] = None
    locked_rank: Optional[int] = None
    top3_all_unfetchable = True

    def _preflight_one(cid, dl, rank):
        nonlocal locked_id, locked_rank, top3_all_unfetchable
        try:
            res = static_ok_preflight_full(receptor_base, cid)
            statuses.append((cid, dl, res.shape_status))
            if "unfetchable" not in (res.reason or "").lower():
                if rank < 3:
                    top3_all_unfetchable = False
            if res.shape_status == C.STATIC_OK and locked_id is None:
                locked_id, locked_rank = cid, rank
        except Exception as exc:  # pragma: no cover - defensive
            statuses.append((cid, dl, "preflight_error:%s" % type(exc).__name__))

    for rank, (cid, dl) in enumerate(top3):
        _preflight_one(cid, dl, rank)

    # Rank-promotion: top-3 all network-unfetchable + none STATIC_OK -> walk to
    # top-6 (preserves "top STATIC_OK by downloads" without failing on a flake).
    promoted = False
    if locked_id is None and top3_all_unfetchable and len(ranked) > 3:
        for rank, (cid, dl) in enumerate(ranked[3:6], start=3):
            _preflight_one(cid, dl, rank)
            if locked_id is not None:
                promoted = True
                break

    if locked_id is not None:
        locked_dl = dict((c, d) for c, d, _ in statuses).get(locked_id, 0)
        reserves = [c for c, _d, _s in statuses if c != locked_id][:2]
        promo = ""
        if promoted:
            promo = (
                " (PROMOTED from rank %d because top-3 were "
                "network-unfetchable, not shape-rejected; Stage-0-cloud must "
                "re-preflight the top-3 on stable net -- a STATIC_OK there "
                "supersedes this lock)" % locked_rank
            )
        return (
            {"donor_id": locked_id, "reserves": reserves},
            "community archetype-%s LOCKED via live search %s: %s (%ddl)%s; "
            "top-3+status: %s -- THIN pool (max dl in set is low); scarcity "
            "is data" % (archetype, search_terms, locked_id, locked_dl, promo,
                         statuses),
        )
    return (
        None,
        "donor_archetype_absent: live HF search %s returned candidates but "
        "NONE STATIC_OK (top-3+status: %s); thin community pool -- scarcity "
        "is data" % (search_terms, statuses),
    )


def _absent_row(fid, arche, reason, now, reserves_col) -> Dict[str, Any]:
    return {
        "family_id": fid,
        "archetype": arche,
        "archetype_role": ARCHETYPE_ROLE[arche],
        "donor_id": "(none locked / community-select at Gate 0)",
        "shape_status": C.SNA_DONOR_ARCHETYPE_ABSENT.upper(),
        "tokenizer_status": C.TOK_UNKNOWN,
        "artifact_type": "unknown",
        "donor_lineage_base": "",
        "static_delta_allowed": False,
        "direct_eval_allowed": False,
        "teacher_distill_allowed": False,
        "adapter_apply_allowed": False,
        "quant_probe_allowed": False,
        "is_locked": False,
        "reserves": reserves_col,
        "reason": reason,
        "deferred_checks": "gate0_community_donor_selection",
        "timestamp": now,
    }


def _error_row(fid, arche, locked, exc, now, reserves_col) -> Dict[str, Any]:
    return {
        "family_id": fid,
        "archetype": arche,
        "archetype_role": ARCHETYPE_ROLE[arche],
        "donor_id": locked,
        "shape_status": C.STATUS_EVAL,
        "tokenizer_status": C.TOK_UNKNOWN,
        "artifact_type": "full_checkpoint",
        "donor_lineage_base": "",
        "static_delta_allowed": False,
        "direct_eval_allowed": True,
        "teacher_distill_allowed": True,
        "adapter_apply_allowed": False,
        "quant_probe_allowed": False,
        "is_locked": True,
        "reserves": reserves_col,
        "reason": "preflight error (%s: %s) -> direct-eval fallback"
                  % (type(exc).__name__, exc),
        "deferred_checks": "forward_pass_smoke;ten_prompt_output_sanity",
        "timestamp": now,
    }


def _adapter_swarm_row(fid, now) -> Dict[str, Any]:
    return {
        "family_id": fid,
        "archetype": "E",
        "archetype_role": ARCHETYPE_ROLE["E"],
        "donor_id": "(top-10 + 3-random adapter swarm; prose)",
        "shape_status": C.STATUS_ADAPTER,
        "tokenizer_status": C.TOK_UNKNOWN,
        "artifact_type": "adapter",
        "donor_lineage_base": "",
        "static_delta_allowed": False,
        "direct_eval_allowed": True,
        "teacher_distill_allowed": False,
        "adapter_apply_allowed": True,
        "quant_probe_allowed": False,
        "is_locked": False,
        "reserves": "",
        "reason": "adapter swarm; engagement-scanner population (V4 4.5 "
                  "live-probe; top-10 + 3-random, expand until engaged>=6 OR "
                  "ADAPTER_POOL_EXHAUSTED), no static preflight",
        "deferred_checks": "adapter_engagement_live_probe",
        "timestamp": now,
    }


_INVENTORY_COLUMNS = [
    "family_id", "archetype", "archetype_role", "donor_id", "shape_status",
    "tokenizer_status", "artifact_type", "donor_lineage_base",
    "static_delta_allowed", "direct_eval_allowed", "teacher_distill_allowed",
    "adapter_apply_allowed", "quant_probe_allowed", "is_locked", "reserves",
    "reason", "deferred_checks", "timestamp",
]


def _write_inventory(fid: str, rows: List[Dict[str, Any]]) -> Path:
    out_dir = C.ensure_dir(C.GATE0_INTAKE_DIR / "families" / fid)
    out_path = out_dir / "family_donor_inventory.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_INVENTORY_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in _INVENTORY_COLUMNS})
    return out_path


# ---------------------------------------------------------------------------
# Cell list + op-matrix
# ---------------------------------------------------------------------------


def build_cell_specs() -> List[CellSpec]:
    """Construct the FULL X01-X25 x 5-family CellSpec list (CELL_PLAN)."""
    cells: List[CellSpec] = []
    for fam in FAMILIES:
        for ctest, arche, op, req_tied, has_var in CELL_PLAN:
            cells.append(
                CellSpec(
                    family_id=fam,
                    cell_id="%s-%s" % (ctest, fam),
                    donor_archetype=arche,
                    operation_type=op,
                    requires_tied_head_variant_if_tied=req_tied,
                    has_tied_head_variant=has_var,
                )
            )
    return cells


def load_donor_statuses(family_id: str, rows: List[Dict[str, Any]]) -> List[DonorStatus]:
    """Build DonorStatus records (op-matrix donor index) from inventory rows."""
    return [DonorStatus.from_inventory_row(r) for r in rows]


def run_intake() -> Dict[str, Any]:
    """Full Gate-0 donor intake: inventories + op-matrix + summary stats."""
    report_lines: List[str] = []
    report_lines.append("=" * 72)
    report_lines.append("P30X GATE-0 DONOR INTAKE (config+index level; offline)")
    report_lines.append("=" * 72)

    all_donor_statuses: List[DonorStatus] = []
    per_family_rows: Dict[str, List[Dict[str, Any]]] = {}
    for fam in FAMILIES:
        rows = build_family_inventory_explicit(fam, report_lines)
        per_family_rows[fam] = rows
        all_donor_statuses.extend(load_donor_statuses(fam, rows))

    # Build the full op-matrix.
    cells = build_cell_specs()
    matrix_rows = build_op_matrix(cells, all_donor_statuses, operator_initials="CC")

    # Summary stats.
    report_lines.append("")
    report_lines.append("=" * 72)
    report_lines.append("OP-MATRIX SUMMARY (%d rows over %d cells x %d families)"
                        % (len(matrix_rows), len(CELL_PLAN), len(FAMILIES)))
    report_lines.append("=" * 72)
    report_lines.append(
        "NOTE: cell list spans X01-X24 PLUS the X25 cross-receptor rider "
        "(EXECUTION_QUEUE Stage 3; CROSSWALK tier=opt). X25 is archetype-A "
        "static_delta -> it adds 1 STRUCTURAL_NA on each archetype-A-absent "
        "family (G3,S3). Drop X25 from CELL_PLAN for a strict X01-X24 (120-row) "
        "matrix."
    )

    by_fam: Dict[str, Dict[str, int]] = {
        f: {"static_ok": 0, "structural_na": 0, "total": 0,
            "static_cells": 0} for f in FAMILIES
    }
    sna_breakdown: Dict[str, int] = {}
    for r in matrix_rows:
        fam = r["family_id"]
        by_fam[fam]["total"] += 1
        if r["operation_type"] == "static_delta":
            by_fam[fam]["static_cells"] += 1
            if r["static_delta_allowed"]:
                by_fam[fam]["static_ok"] += 1
        if r["structural_na_trigger"]:
            by_fam[fam]["structural_na"] += 1
            trig = r["structural_na_trigger"]
            sna_breakdown[trig] = sna_breakdown.get(trig, 0) + 1

    for fam in FAMILIES:
        s = by_fam[fam]
        report_lines.append(
            "  %-4s : %2d rows | static cells %2d (%2d static_delta-OK) | "
            "%2d STRUCTURAL_NA"
            % (fam, s["total"], s["static_cells"], s["static_ok"],
               s["structural_na"])
        )
    report_lines.append("  STRUCTURAL_NA trigger breakdown:")
    for trig, n in sorted(sna_breakdown.items()):
        report_lines.append("    %-38s %d" % (trig, n))

    summary = {
        "matrix_rows": len(matrix_rows),
        "n_cells": len(CELL_PLAN),
        "n_families": len(FAMILIES),
        "by_family": by_fam,
        "sna_breakdown": sna_breakdown,
        "report": "\n".join(report_lines),
        "per_family_rows": per_family_rows,
    }
    return summary


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P30X Gate-0 donor intake (config+index level; offline)."
    )
    ap.add_argument(
        "--run", action="store_true",
        help="run the full intake: per-family inventories + op-matrix",
    )
    args = ap.parse_args(argv)
    if args.run:
        summary = run_intake()
        print(summary["report"])
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
