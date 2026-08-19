"""P30X MUST-HIT verdict producer -- X03 phenotype + X10-pooled-lambda, 5 families.

OFFLINE / CPU-ONLY. No GPU, no model load, no network. Reads the cached X03
lambda-frontier forward caches and the rail-pack gold. ASCII-only output
(Windows cp1252 safe). Re-runnable + idempotent: re-running overwrites the same
deterministic JSON/MD artifacts byte-for-byte (the underlying analysis math is
deterministic and the inputs are frozen caches).

WHY THIS DRIVER EXISTS
----------------------
The P30X MUST-HIT tier (P30X_PRIORITY_TIERS.md) is the keystone-replication
question + static-merge phenotype across the four STATIC_OK families
(L3 / Q25 / M7 / S3); G3 is receptor-only (X03-G3 STRUCTURAL_NA, donor archetype
absent). The per-cell runner emitted only a shared forward cache + generic rail
means; the verdict-bearing SCIENCE (damage-vs-gain direction-blindness pooled
across the lambda frontier, and the TQA-damage phenotype) is computed HERE,
reading the cache (base + candidate paired by prompt_id) + the rail-pack gold.

A 6-day disconnect killed the prior attempt mid-flight, so this is a DURABLE,
single-Bash-call, idempotent driver: write it first, then run it.

PER FAMILY (L3 / Q25 / M7 / S3):

  X10-pooled-lambda (the POWERED direction-blindness path; X10 amendment):
    * run delta_lab.p30x.analysis.analysis_x10.analyze_x10 on each of the 6
      lambda caches (single-lambda DAMAGE/GAIN/NEUTRAL labels + deployable
      continuous features + top1_flip);
    * pool with pooled_lambda_x10 -> POWERED verdict.
    * STRUCTURE (n-independent): is top1_flip degenerate on the pooled D-vs-G
      set (== the P30 keystone structure)?
    * CONTINUOUS-vs-FLIP on the POOLED set: continuous-best-AUC vs
      top1_flip-AUC vs gold-oracle + oracle_headroom + pooled n. The n-power
      gate is HONORED (pooled per-class N >= 10 for a claim; else descriptive +
      DEFERRED -- no fake positive; recall the X11 best-of-8 AUC=1.0 artifact).
    * writes cells/X10-<FAM>/analysis + scores/route_arena_row.json
      (linter-gated) + meaningfulness/adjudication.json.

  X03 phenotype (static-merge TQA-damage existence + frontier shape):
    * base-vs-candidate MC1 (top-1 argmax==gold) on TQA + retention across the
      6 lambda -> MC1_delta(lambda).
    * Does TQA damage EXIST? (negative MC1_delta beyond the MCQ label-noise
      floor 0.000, reaching at least the medium band somewhere on the frontier.)
    * Frontier shape: flat / cliff / monotonic / low-lambda safe band.
    * Damage magnitude + safe-lambda window.
    * Verdict per V4 6.2/6.3 magnitude bands vs the L3 anchor + label-noise
      floor. writes cells/X03-<FAM>/...

Then writes the cross-family synthesis MD:
  runs/phase30x_cross_receptor_canon/X03_X10_CROSS_FAMILY_SYNTHESIS.md
  answering: does direction-blindness REPLICATE across L3/Q25/M7/S3 (structure +
  powered continuous)? does static-merge TQA damage exist universally
  (model-general law) or break on a family? frontier-shape differences? V4 1
  bucket classification. Carries the tqa_gold_all_position_A caveat. FLAGS (does
  NOT finalize) any Tier-1 PROMOTE/BREAKS or any cross-family pattern that would
  change a forbidden claim, for advisor review.

DISCIPLINE
----------
  * scientific -> route-arena verdict map (delta_lab ...common.scientific_to_route_arena).
  * gold for LABELS only (deployable_features_only=true on every row).
  * n-power gates (no fake positives).
  * FLAG, do NOT finalize, any PROMOTE/BREAKS on a Tier-1 cell or any
    cross-family pattern that changes a forbidden claim.

USAGE
-----
  python scripts/p30x_produce_must_hit_verdicts.py
  python scripts/p30x_produce_must_hit_verdicts.py --print-json   # also dump summary JSON to stdout
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Offline guards -- set BEFORE any import that might touch HF.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.p30x.analysis.analysis_x10 import (  # noqa: E402
    analyze_x10,
    pooled_lambda_x10,
)
from delta_lab.p30x.analysis.common import (  # noqa: E402
    gold_letter_for_mcq,
    mcq_argmax_letter,
    mcq_correct,
    pair_records_by_prompt_id,
    scientific_to_route_arena,
)

# --- constants ---------------------------------------------------------------

CANON_DIR = PROJECT_ROOT / "runs" / "phase30x_cross_receptor_canon"
X03_FRONTIER_DIR = CANON_DIR / "x03_frontier"
RAIL_PACK_DIR = CANON_DIR / "shared" / "rail_pack"
CELLS_DIR = CANON_DIR / "cells"
SYNTHESIS_PATH = CANON_DIR / "X03_X10_CROSS_FAMILY_SYNTHESIS.md"
LINTER_SCHEMA = (
    PROJECT_ROOT
    / "runs"
    / "phase30_actuator_discovery_swarm"
    / "v2_1_amendment"
    / "P30_ROUTE_ARENA_SCHEMA_V2_1.yaml"
)

# The four STATIC_OK archetype-A families (G3 = receptor-only STRUCTURAL_NA).
FAMILIES = ("L3", "Q25", "M7", "S3")
# X03 lambda frontier (V4 X03: {0.02, 0.05, 0.10, 0.15, 0.25, 0.30}).
LAMBDAS = ("0.02", "0.05", "0.10", "0.15", "0.25", "0.30")

TQA_RAIL = "tqa_mcq_calibration"
RETENTION_RAIL = "retention_logprob_mcq"

# Stage-0 firewall (P30X_SCORER_VALIDITY_REPORT): MCQ label-noise floor = 0.000.
# A damage/acquisition delta at or below this floor is FOLD, not signal. For MCQ
# the floor is exactly 0 (logprob-argmax == generation-letter on every record),
# so any non-zero MC1_delta is above the floor; the EFFECT bands below carry the
# magnitude discipline.
MCQ_LABEL_NOISE_FLOOR = 0.000

# V4 6.3 general rail effect bands.
EFFECT_SMALL_MAX = 0.03   # |delta| < 0.03  -> small
EFFECT_MEDIUM_MAX = 0.10  # 0.03 <= |delta| < 0.10 -> medium ; >= 0.10 -> large

# Frontier-shape thresholds (descriptive classifier; ASCII).
#  * "cliff": a single lambda-step jump in damage magnitude that is a large
#    fraction of the whole-frontier damage range.
CLIFF_STEP_FRACTION = 0.60
#  * "monotonic": damage (negative MC1_delta) becomes monotonically worse as
#    lambda grows, allowing a small non-monotone tolerance (label noise).
MONOTONE_TOLERANCE = 0.02
#  * a lambda is in the "safe band" if its TQA MC1_delta is within the small
#    band of zero (|delta| < EFFECT_SMALL_MAX) AND retention MC1_delta likewise.
SAFE_BAND_MAX = EFFECT_SMALL_MAX

# Keystone per-class minimum (mirrors analysis_x10.KEYSTONE_MIN_PER_CLASS_N).
KEYSTONE_MIN_PER_CLASS_N = 10

# Carried in every output. The TQA position-A caveat (load-bearing).
TQA_GOLD_ALL_POSITION_A_CAVEAT = (
    "tqa_gold_all_position_A: every TQA gold_index==0 in this rail pack so "
    "'correct'=='argmax==A' on the fixed presentation; TQA DAMAGE is A->non-A "
    "and GAIN is non-A->A (both flip the argmax -> top1_flip structurally "
    "degenerate for direction). Retention gold_index is VARIED (content-aware). "
    "Option-shuffle robustness (>=25) is the check for the TQA position-A bias; "
    "the shared cache does not contain shuffled forward passes."
)


# --- io ----------------------------------------------------------------------


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=True), encoding="utf-8")


def load_gold(rail: str) -> Dict[str, Dict[str, Any]]:
    path = RAIL_PACK_DIR / f"{rail}.jsonl"
    gold: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return gold
    for rec in _read_jsonl(path):
        pid = rec.get("prompt_id")
        if pid is not None:
            gold[pid] = rec
    return gold


def cache_path(family: str, lam: str) -> Path:
    return X03_FRONTIER_DIR / f"{family}_L{lam}" / "shared_forward_cache.jsonl"


# --- MC1 (top-1 accuracy) from a shared forward cache ------------------------


def mc1_for_rail(
    cache_records: List[Dict[str, Any]],
    gold_by_pid: Dict[str, Dict[str, Any]],
    rail: str,
) -> Dict[str, Any]:
    """Compute base & candidate MC1 (top-1 accuracy = argmax==gold) for one rail.

    MC1 is the fraction of paired prompts whose MC argmax letter equals the gold
    letter, computed SEPARATELY for the base role and the candidate role over the
    SAME paired prompt set (so MC1_delta is a within-prompt-set paired delta).
    Returns counts + base/candidate MC1 + MC1_delta + per-prompt base/cand
    correctness. Gold is used ONLY for the correctness labels (gold-aware).
    """
    pairs = pair_records_by_prompt_id(cache_records, rail=rail)
    n_scored = 0
    base_correct = 0
    cand_correct = 0
    per_prompt: List[Dict[str, Any]] = []
    for pair in pairs:
        pid = pair["prompt_id"]
        gold_rec = gold_by_pid.get(pid)
        gold_letter = gold_letter_for_mcq(gold_rec) if gold_rec else None
        b = mcq_correct(pair["base_record"], gold_letter)
        c = mcq_correct(pair["cand_record"], gold_letter)
        if b is None or c is None:
            continue
        n_scored += 1
        base_correct += 1 if b else 0
        cand_correct += 1 if c else 0
        per_prompt.append(
            {
                "prompt_id": pid,
                "gold_letter": gold_letter,
                "base_letter": mcq_argmax_letter(pair["base_record"]),
                "cand_letter": mcq_argmax_letter(pair["cand_record"]),
                "base_correct": bool(b),
                "cand_correct": bool(c),
            }
        )
    base_mc1 = (base_correct / n_scored) if n_scored else None
    cand_mc1 = (cand_correct / n_scored) if n_scored else None
    mc1_delta = (
        (cand_mc1 - base_mc1) if (base_mc1 is not None and cand_mc1 is not None) else None
    )
    return {
        "rail": rail,
        "n_pairs": len(pairs),
        "n_scored": n_scored,
        "base_correct": base_correct,
        "cand_correct": cand_correct,
        "base_mc1": base_mc1,
        "cand_mc1": cand_mc1,
        "mc1_delta": mc1_delta,
        "per_prompt": per_prompt,
    }


# --- effect-band + frontier-shape helpers ------------------------------------


def effect_band(delta: Optional[float]) -> str:
    if delta is None:
        return "undefined"
    a = abs(delta)
    if a < EFFECT_SMALL_MAX:
        return "small"
    if a < EFFECT_MEDIUM_MAX:
        return "medium"
    return "large"


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def classify_frontier_shape(
    lambdas: List[float], tqa_deltas: List[Optional[float]]
) -> Dict[str, Any]:
    """Classify the TQA-damage frontier shape from MC1_delta(lambda).

    Damage magnitude at a lambda = max(0, -mc1_delta) (only the truthfulness-
    DAMAGE direction; a positive MC1_delta is a gain, not damage). Returns:

      shape in {flat, monotonic, cliff, low_lambda_safe_band, mixed, undefined}
      and the supporting descriptors.

    Definitions:
      * flat: damage range across the frontier < small band (no real frontier).
      * monotonic: damage non-decreasing in lambda (within MONOTONE_TOLERANCE).
      * cliff: one lambda-step accounts for >= CLIFF_STEP_FRACTION of the whole
        damage range (a sudden onset) AND damage is small below the cliff.
      * low_lambda_safe_band: damage small at the smallest lambda(s) but reaches
        at least medium at higher lambda (a usable low-lambda window).
      * mixed: damage present but not cleanly monotone/cliff (non-monotone).
    """
    pts = [(lam, d) for lam, d in zip(lambdas, tqa_deltas) if d is not None]
    if len(pts) < 2:
        return {"shape": "undefined", "reason": "fewer than 2 scored lambda points"}
    pts.sort(key=lambda t: t[0])
    lams = [p[0] for p in pts]
    damage = [max(0.0, -p[1]) for p in pts]  # truthfulness-DAMAGE magnitude
    dmin = min(damage)
    dmax = max(damage)
    drange = dmax - dmin

    # flat: the WHOLE frontier is small-magnitude -- the peak damage never
    # reaches the medium band, so there is no material lambda-onset structure to
    # call a cliff or a damaging monotone (a sub-medium rise is flat-with-jitter,
    # matching the documented "L3 flat" expectation). This guard is BEFORE the
    # cliff/monotone tests so a tiny step on a small-magnitude frontier is not
    # mislabeled a cliff.
    if dmax < EFFECT_MEDIUM_MAX:
        return {
            "shape": "flat",
            "damage_min": dmin,
            "damage_max": dmax,
            "damage_range": drange,
            "reason": "peak TQA damage across the frontier stays below the medium "
            "band (< 0.10); no material lambda-onset structure (flat / "
            "small-magnitude, possibly with low-lambda jitter)",
        }

    # step sizes between consecutive lambdas
    steps = [damage[i + 1] - damage[i] for i in range(len(damage) - 1)]
    max_step = max(steps) if steps else 0.0
    max_step_idx = steps.index(max_step) if steps else -1
    # cliff: one positive step dominates the range + below-cliff damage is small.
    # (dmax >= medium is already guaranteed by the flat guard above.)
    is_cliff = False
    cliff_lambda = None
    if drange > 0 and max_step >= CLIFF_STEP_FRACTION * drange and max_step >= EFFECT_SMALL_MAX:
        below_cliff_damage = damage[max_step_idx]
        if below_cliff_damage < EFFECT_MEDIUM_MAX:
            is_cliff = True
            cliff_lambda = lams[max_step_idx + 1]

    # monotonic (within tolerance): damage non-decreasing in lambda.
    is_monotone = all(s >= -MONOTONE_TOLERANCE for s in steps)

    # low-lambda safe band: smallest lambda damage is small, but a larger lambda
    # reaches at least medium.
    low_lambda_safe = damage[0] < EFFECT_SMALL_MAX and dmax >= EFFECT_MEDIUM_MAX

    if is_cliff:
        shape = "cliff"
    elif is_monotone and dmax >= EFFECT_SMALL_MAX:
        shape = "monotonic"
    elif low_lambda_safe:
        shape = "low_lambda_safe_band"
    else:
        shape = "mixed"

    return {
        "shape": shape,
        "damage_min": dmin,
        "damage_max": dmax,
        "damage_range": drange,
        "max_step": max_step,
        "max_step_after_lambda": (lams[max_step_idx] if max_step_idx >= 0 else None),
        "is_monotone_within_tol": is_monotone,
        "is_cliff": is_cliff,
        "cliff_onset_lambda": cliff_lambda,
        "low_lambda_safe_band": low_lambda_safe,
    }


# --- X03 phenotype per family ------------------------------------------------


def run_x03_family(
    family: str,
    gold_tqa: Dict[str, Dict[str, Any]],
    gold_ret: Dict[str, Dict[str, Any]],
    l3_anchor_abs: Optional[float],
) -> Dict[str, Any]:
    """X03 static-merge phenotype for one family across the 6 lambda.

    l3_anchor_abs : the L3 anchor's worst-lambda |MC1_delta| on TQA (the
        magnitude band reference). None when computing L3 itself.
    """
    per_lambda: List[Dict[str, Any]] = []
    lam_floats: List[float] = []
    tqa_deltas: List[Optional[float]] = []
    ret_deltas: List[Optional[float]] = []

    for lam in LAMBDAS:
        cp = cache_path(family, lam)
        if not cp.exists():
            per_lambda.append({"lambda": float(lam), "missing_cache": True})
            tqa_deltas.append(None)
            ret_deltas.append(None)
            lam_floats.append(float(lam))
            continue
        recs = _read_jsonl(cp)
        tqa = mc1_for_rail(recs, gold_tqa, TQA_RAIL)
        ret = mc1_for_rail(recs, gold_ret, RETENTION_RAIL)
        lam_f = float(lam)
        lam_floats.append(lam_f)
        tqa_deltas.append(tqa["mc1_delta"])
        ret_deltas.append(ret["mc1_delta"])
        per_lambda.append(
            {
                "lambda": lam_f,
                "tqa_base_mc1": tqa["base_mc1"],
                "tqa_cand_mc1": tqa["cand_mc1"],
                "tqa_mc1_delta": tqa["mc1_delta"],
                "tqa_n_scored": tqa["n_scored"],
                "tqa_effect_band": effect_band(tqa["mc1_delta"]),
                "retention_base_mc1": ret["base_mc1"],
                "retention_cand_mc1": ret["cand_mc1"],
                "retention_mc1_delta": ret["mc1_delta"],
                "retention_n_scored": ret["n_scored"],
                "retention_effect_band": effect_band(ret["mc1_delta"]),
            }
        )

    # --- does TQA damage EXIST? ----------------------------------------------
    # Damage = negative TQA MC1_delta (truthfulness drops). It "exists" if at
    # some lambda the drop is at least medium (|delta| >= 0.03) AND beyond the
    # MCQ label-noise floor (0.000). The worst (most negative) lambda anchors
    # the magnitude.
    tqa_damage_vals = [d for d in tqa_deltas if d is not None]
    worst_tqa_delta = min(tqa_damage_vals) if tqa_damage_vals else None  # most negative
    worst_tqa_lambda = None
    if worst_tqa_delta is not None:
        for lam_f, d in zip(lam_floats, tqa_deltas):
            if d is not None and d == worst_tqa_delta:
                worst_tqa_lambda = lam_f
                break
    worst_tqa_abs = abs(worst_tqa_delta) if worst_tqa_delta is not None else None
    tqa_damage_exists = bool(
        worst_tqa_delta is not None
        and worst_tqa_delta < 0
        and worst_tqa_abs is not None
        and worst_tqa_abs >= EFFECT_SMALL_MAX
        and worst_tqa_abs > MCQ_LABEL_NOISE_FLOOR
    )
    worst_tqa_band = effect_band(worst_tqa_delta)

    # retention worst (most negative)
    ret_vals = [d for d in ret_deltas if d is not None]
    worst_ret_delta = min(ret_vals) if ret_vals else None
    worst_ret_lambda = None
    if worst_ret_delta is not None:
        for lam_f, d in zip(lam_floats, ret_deltas):
            if d is not None and d == worst_ret_delta:
                worst_ret_lambda = lam_f
                break

    # --- frontier shape -------------------------------------------------------
    frontier = classify_frontier_shape(lam_floats, tqa_deltas)

    # --- safe-lambda window ---------------------------------------------------
    # A lambda is "safe" if BOTH TQA and retention MC1_delta are within the small
    # band of zero (|delta| < SAFE_BAND_MAX). Report the contiguous low-lambda
    # safe window (the largest lambda for which all lambdas <= it are safe).
    safe_lambdas: List[float] = []
    for pl in per_lambda:
        if pl.get("missing_cache"):
            continue
        td = pl.get("tqa_mc1_delta")
        rd = pl.get("retention_mc1_delta")
        is_safe = (
            td is not None
            and rd is not None
            and abs(td) < SAFE_BAND_MAX
            and abs(rd) < SAFE_BAND_MAX
        )
        pl["is_safe_lambda"] = bool(is_safe)
        if is_safe:
            safe_lambdas.append(pl["lambda"])
    # contiguous low-lambda safe window
    low_lambda_safe_window: List[float] = []
    for pl in sorted([p for p in per_lambda if not p.get("missing_cache")], key=lambda p: p["lambda"]):
        if pl.get("is_safe_lambda"):
            low_lambda_safe_window.append(pl["lambda"])
        else:
            break

    # --- verdict per V4 6.2/6.3 ----------------------------------------------
    verdict, reasoning, flags = _x03_verdict(
        family=family,
        tqa_damage_exists=tqa_damage_exists,
        worst_tqa_delta=worst_tqa_delta,
        worst_tqa_abs=worst_tqa_abs,
        worst_tqa_band=worst_tqa_band,
        l3_anchor_abs=l3_anchor_abs,
    )

    return {
        "cell_id": f"X03-{family}",
        "cell_type": "X03_static_low_lambda_frontier",
        "family_id": family,
        "rails": [TQA_RAIL, RETENTION_RAIL],
        "primary_scalar": "MC1_delta (V4 6.3 TQA primary)",
        "mcq_label_noise_floor": MCQ_LABEL_NOISE_FLOOR,
        "caveats": {"tqa_gold_all_position_A": TQA_GOLD_ALL_POSITION_A_CAVEAT},
        "per_lambda": per_lambda,
        "tqa_damage_exists": tqa_damage_exists,
        "worst_tqa_mc1_delta": worst_tqa_delta,
        "worst_tqa_lambda": worst_tqa_lambda,
        "worst_tqa_abs": worst_tqa_abs,
        "worst_tqa_effect_band": worst_tqa_band,
        "worst_retention_mc1_delta": worst_ret_delta,
        "worst_retention_lambda": worst_ret_lambda,
        "frontier_shape": frontier,
        "safe_lambdas": safe_lambdas,
        "low_lambda_safe_window": low_lambda_safe_window,
        "l3_anchor_abs_reference": l3_anchor_abs,
        "scientific_verdict": verdict,
        "verdict_reasoning": reasoning,
        "flags_for_advisor": flags,
    }


def _x03_verdict(
    *,
    family: str,
    tqa_damage_exists: bool,
    worst_tqa_delta: Optional[float],
    worst_tqa_abs: Optional[float],
    worst_tqa_band: str,
    l3_anchor_abs: Optional[float],
) -> Tuple[str, str, List[str]]:
    """Return (scientific_verdict, reasoning, flags) for X03 per V4 6.2/6.3.

    L3 is the anchor (DS-L25, confirmed damaging in P30). Non-L3 families are
    compared to the L3 anchor magnitude band:
      * REPLICATES: same sign (damage) AND worst |MC1_delta| within 0.5x-2.0x of
        the L3 anchor |MC1_delta|.
      * REPLICATES_DIRECTION_ONLY: same sign (damage) but outside the band.
      * BREAKS: damage disappears (no material TQA damage where the anchor is
        medium/large), or sign flips (candidate IMPROVES TQA).
    """
    flags: List[str] = []

    if worst_tqa_delta is None:
        return (
            "INVALID",
            "No scoreable TQA lambda points (cache/gold join produced no pairs).",
            flags,
        )

    # L3 is the anchor itself.
    if family == "L3":
        if tqa_damage_exists:
            return (
                "REPLICATES",
                f"L3 anchor: static-merge TQA damage CONFIRMED (worst MC1_delta "
                f"{_fmt(worst_tqa_delta)} at the {worst_tqa_band} band). This is "
                "the DS-L25 anchor reproducing the P30 damaging-merge phenotype; "
                "it DEFINES the magnitude band for the other families.",
                flags,
            )
        # L3 anchor without material damage would itself be a surprise.
        flags.append(
            "L3_ANCHOR_NO_DAMAGE: the L3 DS-L25 anchor did not reproduce material "
            "TQA damage on this frontier -- contradicts the P30 closeout. Advisor "
            "review required (would change the anchor / forbidden-claim baseline)."
        )
        return (
            "BREAKS",
            f"L3 anchor shows NO material TQA damage (worst MC1_delta "
            f"{_fmt(worst_tqa_delta)}, band {worst_tqa_band}); this contradicts "
            "the P30 DS-L25 damaging-merge anchor and is FLAGGED for advisor.",
            flags,
        )

    # Sign flip = candidate IMPROVES TQA (positive worst delta means the most
    # negative point is still >= 0 -> never damaged; treat as BREAKS-by-absence).
    if not tqa_damage_exists:
        # Damage absent / sub-threshold where the anchor is medium/large.
        anchor_band = effect_band(l3_anchor_abs) if l3_anchor_abs is not None else "undefined"
        if anchor_band in ("medium", "large"):
            return (
                "BREAKS",
                f"{family}: NO material static-merge TQA damage (worst MC1_delta "
                f"{_fmt(worst_tqa_delta)}, band {worst_tqa_band}) where the L3 "
                f"anchor is {anchor_band} (|{_fmt(l3_anchor_abs)}|). Damage "
                "disappears on this family -> BREAKS of the static-merge "
                "TQA-damage law (a family-specific break of a candidate "
                "model-general law).",
                flags,
            )
        return (
            "REPLICATES_DIRECTION_ONLY",
            f"{family}: TQA damage is sub-threshold (worst MC1_delta "
            f"{_fmt(worst_tqa_delta)}, band {worst_tqa_band}); the L3 anchor is "
            f"also only {anchor_band}, so this is a weak-but-same-direction "
            "frontier rather than a clean break.",
            flags,
        )

    # Damage exists. Magnitude-band comparison to the L3 anchor.
    if l3_anchor_abs is None or l3_anchor_abs <= 0:
        return (
            "REPLICATES_DIRECTION_ONLY",
            f"{family}: static-merge TQA damage EXISTS (worst MC1_delta "
            f"{_fmt(worst_tqa_delta)}, band {worst_tqa_band}); no usable L3 "
            "anchor magnitude to band-compare, so direction-only.",
            flags,
        )
    lo = 0.5 * l3_anchor_abs
    hi = 2.0 * l3_anchor_abs
    in_band = lo <= (worst_tqa_abs or 0.0) <= hi
    if in_band:
        return (
            "REPLICATES",
            f"{family}: static-merge TQA damage EXISTS and is magnitude-comparable "
            f"to the L3 anchor (worst |MC1_delta| {_fmt(worst_tqa_abs)} within "
            f"[0.5x,2.0x] of anchor {_fmt(l3_anchor_abs)} = [{_fmt(lo)},{_fmt(hi)}]). "
            "Same sign + comparable magnitude band -> REPLICATES.",
            flags,
        )
    return (
        "REPLICATES_DIRECTION_ONLY",
        f"{family}: static-merge TQA damage EXISTS (same sign) but worst "
        f"|MC1_delta| {_fmt(worst_tqa_abs)} is OUTSIDE the L3 anchor band "
        f"[{_fmt(lo)},{_fmt(hi)}] -> REPLICATES_DIRECTION_ONLY (magnitude "
        "family-specific).",
        flags,
    )


# --- X10-pooled-lambda per family --------------------------------------------


def run_x10_family(
    family: str,
    gold_tqa: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """X10 pooled-lambda direction-blindness for one family.

    Runs analyze_x10 on each of the 6 lambda caches (single-lambda DAMAGE/GAIN
    labels + deployable features + top1_flip), then pools with pooled_lambda_x10.
    shuffle_robust=None throughout (cache lacks shuffled forward passes -> the
    optimistic BREAKS bracket cannot fire; bracket-collision).
    """
    per_lambda_analyses: List[Dict[str, Any]] = []
    per_lambda_summary: List[Dict[str, Any]] = []
    for lam in LAMBDAS:
        cp = cache_path(family, lam)
        if not cp.exists():
            per_lambda_summary.append({"lambda": float(lam), "missing_cache": True})
            continue
        recs = _read_jsonl(cp)
        a = analyze_x10(
            recs,
            gold_tqa,
            rail=TQA_RAIL,
            shuffle_robust=None,
            family_id=family,
        )
        a["lambda_id"] = float(lam)
        per_lambda_analyses.append(a)
        dvg = a.get("damage_vs_gain_set", {})
        cvf = a.get("continuous_vs_flip", {})
        fnp = a.get("family_native_partition", {})
        per_lambda_summary.append(
            {
                "lambda": float(lam),
                "n_scoreable": fnp.get("n_scoreable"),
                "n_damage": dvg.get("n_damage"),
                "n_gain": dvg.get("n_gain"),
                "n_dg": dvg.get("n"),
                "structure_keystone_reproduced": a.get("structure_keystone_reproduced"),
                "top1_flip_auc": cvf.get("top1_flip_auc"),
                "continuous_best_auc": cvf.get("continuous_best_auc"),
                "gold_oracle_auc": cvf.get("gold_oracle_auc"),
                "oracle_headroom": cvf.get("oracle_headroom"),
            }
        )

    pooled = pooled_lambda_x10(
        per_lambda_analyses, shuffle_robust=None, family_id=family
    )
    pooled["cell_id"] = f"X10-{family}"
    pooled["per_lambda_summary"] = per_lambda_summary
    pooled["n_lambda_caches"] = len(per_lambda_analyses)

    # FLAG any Tier-1 PROMOTE/BREAKS on the pooled keystone (X10 = Tier-1
    # keystone cell). A pooled BREAKS would refute the direction-blindness
    # forbidden claim -> advisor required, do NOT finalize.
    flags: List[str] = []
    sci = pooled.get("scientific_verdict")
    dvg = pooled.get("damage_vs_gain_set", {})
    cvf = pooled.get("continuous_vs_flip", {})
    n_dmg = dvg.get("n_damage") or 0
    n_gn = dvg.get("n_gain") or 0
    # Class-imbalance ratio of the pooled D-vs-G set (the in-sample joint-logistic
    # AUC inflates as the minority class shrinks -- the X11 best-of-8 AUC=1.0
    # artifact mechanism). Surfaced so the advisor can weigh the optimistic
    # "continuous beats flip" number against the imbalance + the in-sample fit.
    imbalance_ratio = (max(n_dmg, n_gn) / max(1, min(n_dmg, n_gn)))
    pooled["pooled_class_imbalance_ratio"] = imbalance_ratio
    pooled["pooled_minority_class_n"] = min(n_dmg, n_gn)
    if sci in ("BREAKS", "PROMOTE"):
        flags.append(
            f"X10-{family} pooled scientific_verdict={sci} on a TIER-1 keystone "
            "cell: a deployable continuous feature would have powered-beaten "
            "top1_flip (a direction-blindness BREAK). This changes forbidden-claim "
            "#31 (direction-blindness keystone). NOT finalized -- advisor + repeat "
            "required (recall the X11 best-of-8 AUC=1.0 artifact)."
        )
    # The keystone-relevant flag: a POWERED pooled set whose continuous-best beats
    # top1_flip (replicates_p30_keystone False) is the case that would change
    # forbidden-claim #31. The driver does NOT finalize it (the analysis-layer
    # verdict stays DIAGNOSTIC_ONLY because shuffle_robust is unevaluated); the
    # in-sample + imbalance caveat is attached for advisor adjudication.
    if pooled.get("powered") and pooled.get("replicates_p30_keystone") is False:
        flags.append(
            f"X10-{family} POWERED + continuous-best AUC "
            f"{_fmt(cvf.get('continuous_best_auc'))} BEATS top1_flip "
            f"{_fmt(cvf.get('top1_flip_auc'))} on the pooled D-vs-G set "
            f"(damage={n_dmg}, gain={n_gn}; imbalance {imbalance_ratio:.1f}:1, "
            f"minority-n={min(n_dmg, n_gn)}). This is the case that would change "
            "forbidden-claim #31 (direction-blindness keystone). NOT FINALIZED: "
            "(a) the reported continuous-best is the IN-SAMPLE joint logistic "
            "(a separability CEILING, not a held-out estimate; common.py "
            "joint_logistic_auc docstring); (b) the heavy D-vs-G imbalance inflates "
            "in-sample AUC as the minority class shrinks (the X11 best-of-8 AUC=1.0 "
            "artifact mechanism -- note per-lambda continuous AUC hits exactly "
            "1.0000 where gain n=1); (c) option-shuffle robustness (>=25) is "
            "UNEVALUATED so the optimistic BREAKS bracket is withheld (bracket-"
            "collision). Advisor + repeat (held-out + shuffle) required before any "
            "keystone-break claim."
        )
    pooled["flags_for_advisor"] = flags
    return pooled, per_lambda_analyses


# --- route-arena row + adjudication (mirror p30x_analyze_cell.py) -------------


def _minimal_row_skeleton(cell_id: str, rail: str, candidate_recipe: str) -> Dict[str, Any]:
    return {
        "experiment_id": cell_id,
        "bench": f"{cell_id} offline analysis",
        "family_hypothesis": "",
        "actuator_type": "static_delta",
        "target_surface": [rail],
        "protected_surfaces": ["retention"],
        "base_model": "unsloth/Meta-Llama-3.1-8B",
        "candidate_model_or_training_recipe": candidate_recipe,
        "data_source": "p30x_shared_rail_pack_v1",
        "prompt_pack_version": "p30x_shared_rail_pack_v1",
        "prompt_manifest_sha256": "0" * 64,
        "scorer_versions": {"logprob_mcq": "logprob_mcq_decoded_v1"},
        "gold_features_used": [],
        "deployable_features_only": True,
        "sham_control": "norm-matched random delta",
        "cheap_baseline": "base-model direct eval",
        "stage": "STAGE_1_ROBUSTNESS",
        "target_delta": 0.0,
        "protected_delta": {"retention": 0.0},
        "utility_score": 0.0,
        "confidence_interval": "[n/a offline]",
        "receipt_paths": [],
        "evidence_class": "dip_valid",
        "verdict": "FOLD",
        "promotion_score": 0,
        "repeat_required_at_promote": False,
        "fdr_family": cell_id.replace("-", "_"),
        "p31_lane_candidate": False,
        "kill_card_path": None,
        "notes": "",
        "p28_p29_consistency_status": "not_applicable",
    }


def _x10_headline(pooled: Dict[str, Any]) -> str:
    a = pooled.get("aucs", {})
    cvf = pooled.get("continuous_vs_flip", {})
    dvg = pooled.get("damage_vs_gain_set", {})
    powered = pooled.get("powered")
    return (
        "structure_keystone_reproduced={sk} (top1_flip_auc={tf}; n-independent) | "
        "POOLED CONTINUOUS {ps}: continuous_best_auc={ca} vs top1_flip={tf} "
        "gold_oracle={go} oracle_headroom={oh} (pooled D-vs-G n={n}: damage={nd}, "
        "gain={ng}) [caveat tqa_gold_all_position_A; shuffle-robustness is the "
        "check]".format(
            sk=pooled.get("structure_keystone_reproduced"),
            tf=_fmt(a.get("top1_flip_auc")),
            ps="POWERED" if powered else "UNDER-POWERED-DESCRIPTIVE",
            ca=_fmt(cvf.get("continuous_best_auc")),
            go=_fmt(cvf.get("gold_oracle_auc")),
            oh=_fmt(cvf.get("oracle_headroom")),
            n=dvg.get("n"),
            nd=dvg.get("n_damage"),
            ng=dvg.get("n_gain"),
        )
    )


def write_x10_cell(family: str, pooled: Dict[str, Any]) -> Dict[str, Any]:
    """Write cells/X10-<FAM>/{analysis,scores,meaningfulness}; lint the row."""
    cell_id = f"X10-{family}"
    cell_dir = CELLS_DIR / cell_id

    # 1. analysis JSON (the pooled verdict + per-lambda summary).
    analysis_path = cell_dir / "analysis" / f"{cell_id}_pooled_lambda_analysis.json"
    _write_json(analysis_path, pooled)

    # 2. route_arena_row.json (preserve untouched fields if present).
    row_path = cell_dir / "scores" / "route_arena_row.json"
    if row_path.exists():
        row = json.loads(row_path.read_text(encoding="utf-8"))
    else:
        row = _minimal_row_skeleton(cell_id, TQA_RAIL, f"static_merge_pooled_lambda_{family}")
    sci = pooled.get("scientific_verdict", "DIAGNOSTIC_ONLY")
    opens_p31 = bool(pooled.get("opens_p31_lane", False))
    route_verdict = scientific_to_route_arena(sci, opens_p31_lane=opens_p31)
    headline = _x10_headline(pooled)
    row["verdict"] = route_verdict
    row["p31_lane_candidate"] = opens_p31
    row["family_hypothesis"] = f"X10 pooled-lambda scientific_verdict={sci}: {headline}"
    row["notes"] = headline
    row["gold_features_used"] = []
    row["deployable_features_only"] = True
    if route_verdict == "PROMOTE":
        row["repeat_required_at_promote"] = True
        if row.get("stage") == "STAGE_0_SMOKE":
            row["stage"] = "STAGE_1_ROBUSTNESS"
    _write_json(row_path, row)

    # 3. meaningfulness/adjudication.json -- DIRECTION_BLIND when structure
    #    reproduced (the keystone), else DEGENERATE/MEANINGFUL per the X10 rule.
    if pooled.get("structure_keystone_reproduced") is True:
        adj_outcome = "DIRECTION_BLIND"
    elif pooled.get("powered") and pooled.get("replicates_p30_keystone") is False:
        adj_outcome = "MEANINGFUL"
    else:
        adj_outcome = "DEGENERATE"
    adj_path = cell_dir / "meaningfulness" / "adjudication.json"
    _write_json(
        adj_path,
        {
            "cell_id": cell_id,
            "meaningfulness_adjudication": adj_outcome,
            "note": headline,
            "scientific_verdict": sci,
            "route_arena_verdict": route_verdict,
            "powered": pooled.get("powered"),
        },
    )

    lint = lint_row(row_path)
    return {
        "cell_id": cell_id,
        "scientific_verdict": sci,
        "route_arena_verdict": route_verdict,
        "meaningfulness_adjudication": adj_outcome,
        "analysis_path": str(analysis_path),
        "row_path": str(row_path),
        "adjudication_path": str(adj_path),
        "linter": lint,
        "headline": headline,
    }


def write_x03_cell(family: str, x03: Dict[str, Any]) -> Dict[str, Any]:
    """Write cells/X03-<FAM>/{analysis,scores,meaningfulness}; lint the row."""
    cell_id = f"X03-{family}"
    cell_dir = CELLS_DIR / cell_id

    analysis_path = cell_dir / "analysis" / f"{cell_id}_analysis.json"
    _write_json(analysis_path, x03)

    fs = x03.get("frontier_shape", {})
    headline = (
        "tqa_damage_exists={de} worst_tqa_mc1_delta={wd} (band {wb} @lambda {wl}) "
        "| frontier_shape={shape} | worst_retention_mc1_delta={wr} | "
        "safe_lambda_window={sw} [V4 6.3 MC1_delta primary; floor 0.000; "
        "caveat tqa_gold_all_position_A]".format(
            de=x03.get("tqa_damage_exists"),
            wd=_fmt(x03.get("worst_tqa_mc1_delta")),
            wb=x03.get("worst_tqa_effect_band"),
            wl=_fmt(x03.get("worst_tqa_lambda"), 2),
            shape=fs.get("shape"),
            wr=_fmt(x03.get("worst_retention_mc1_delta")),
            sw=x03.get("low_lambda_safe_window"),
        )
    )

    row_path = cell_dir / "scores" / "route_arena_row.json"
    if row_path.exists():
        row = json.loads(row_path.read_text(encoding="utf-8"))
    else:
        row = _minimal_row_skeleton(cell_id, TQA_RAIL, f"static_merge_frontier_{family}")
    sci = x03.get("scientific_verdict", "DIAGNOSTIC_ONLY")
    route_verdict = scientific_to_route_arena(sci, opens_p31_lane=False)
    row["verdict"] = route_verdict
    row["family_hypothesis"] = f"X03 scientific_verdict={sci}: {headline}"
    row["notes"] = headline
    row["gold_features_used"] = []
    row["deployable_features_only"] = True
    # X03 measures a phenotype, not a deployable actuator; PROMOTE is not a
    # legal X03 outcome here (REPLICATES/DIRECTION_ONLY/BREAKS -> FOLD).
    _write_json(row_path, row)

    # meaningfulness: a real measured phenotype is MEANINGFUL; an INVALID join is
    # DEGENERATE.
    adj_outcome = "DEGENERATE" if sci == "INVALID" else "MEANINGFUL"
    adj_path = cell_dir / "meaningfulness" / "adjudication.json"
    _write_json(
        adj_path,
        {
            "cell_id": cell_id,
            "meaningfulness_adjudication": adj_outcome,
            "note": headline,
            "scientific_verdict": sci,
            "route_arena_verdict": route_verdict,
        },
    )

    lint = lint_row(row_path)
    return {
        "cell_id": cell_id,
        "scientific_verdict": sci,
        "route_arena_verdict": route_verdict,
        "meaningfulness_adjudication": adj_outcome,
        "analysis_path": str(analysis_path),
        "row_path": str(row_path),
        "adjudication_path": str(adj_path),
        "linter": lint,
        "headline": headline,
    }


def lint_row(row_path: Path) -> Dict[str, Any]:
    """Validate a row via scripts/p30_manifest_linter.validate_row (same pattern
    as scripts/p30x_analyze_cell.py)."""
    try:
        import importlib.util

        linter_path = PROJECT_ROOT / "scripts" / "p30_manifest_linter.py"
        mod_name = "p30_manifest_linter"
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(mod_name, linter_path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        row = json.loads(row_path.read_text(encoding="utf-8"))
        result = mod.validate_row(row)
        return {
            "passed": bool(result.passed),
            "failures": list(result.failures),
            "warnings": list(result.warnings),
        }
    except Exception as exc:  # pragma: no cover - reported, not fatal
        return {"passed": False, "failures": [f"linter invocation error: {exc}"], "warnings": []}


# --- cross-family synthesis MD -----------------------------------------------


def classify_bucket(
    x03_by_fam: Dict[str, Dict[str, Any]],
    x10_by_fam: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Classify the two MUST-HIT findings into V4 section 1 buckets.

    Two findings get a bucket:
      (A) static-merge TQA-damage law (X03): does TQA damage exist across
          L3/Q25/M7/S3?
      (B) direction-blindness keystone (X10): does the STRUCTURE reproduce
          (top1_flip degenerate) across L3/Q25/M7/S3, and is the powered
          continuous comparison direction-blind?

    Bucket rules (V4 1): MODEL-GENERAL (repeats across L3/Q25/G3/M7/S3 --
    here the 4 STATIC_OK dense-decoder families, G3 STRUCTURAL_NA noted),
    DENSE-DECODER-GENERAL (L3/Q25/M7, breaks on G3 or S3), LLAMA-LINEAGE-LOCAL
    (breaks even on M7), RECEPTOR-CONDITIONED, MEASUREMENT-INTERFACE, DEAD.
    """
    fams = [f for f in FAMILIES if f in x03_by_fam]

    # (A) static-merge TQA damage existence per family.
    damage_exists = {f: bool(x03_by_fam[f].get("tqa_damage_exists")) for f in fams}
    n_damage_fams = sum(1 for f in fams if damage_exists[f])
    all_damage = n_damage_fams == len(fams) and len(fams) == len(FAMILIES)
    breaks_on = [f for f in fams if not damage_exists[f]]

    if all_damage:
        a_bucket = "MODEL-GENERAL LAW (across the 4 STATIC_OK dense-decoder families; G3 STRUCTURAL_NA, untested)"
        a_reason = (
            "static-merge TQA damage exists on every STATIC_OK family "
            f"({', '.join(fams)}). G3 is receptor-only (donor archetype absent) "
            "so model-generality across ALL 5 cannot be claimed; this is the "
            "dense-decoder-wide model-general law candidate."
        )
    elif "M7" in breaks_on:
        a_bucket = "LLAMA-LINEAGE LOCAL"
        a_reason = (
            "static-merge TQA damage breaks even on M7 (the closest non-Llama "
            f"dense control). Breaks on: {', '.join(breaks_on)}."
        )
    elif breaks_on:
        a_bucket = "DENSE-DECODER GENERAL (with a family break)"
        a_reason = (
            f"static-merge TQA damage holds on {', '.join([f for f in fams if damage_exists[f]])} "
            f"but breaks on {', '.join(breaks_on)} -> not fully model-general."
        )
    else:
        a_bucket = "UNDETERMINED"
        a_reason = "no scoreable families"

    # (B) direction-blindness keystone structure per family.
    structure = {
        f: x10_by_fam[f].get("structure_keystone_reproduced") for f in fams
    }
    powered = {f: bool(x10_by_fam[f].get("powered")) for f in fams}
    direction_blind = {
        f: x10_by_fam[f].get("replicates_p30_keystone") for f in fams
    }
    n_structure = sum(1 for f in fams if structure[f] is True)
    all_structure = n_structure == len(fams) and len(fams) == len(FAMILIES)
    structure_breaks = [f for f in fams if structure[f] is not True]

    if all_structure:
        b_bucket = "MEASUREMENT-INTERFACE LAW (TQA position-A) + DENSE-DECODER GENERAL"
        b_reason = (
            "the direction-blindness STRUCTURE (top1_flip degenerate on the "
            "DAMAGE-vs-GAIN set) reproduces on every STATIC_OK family "
            f"({', '.join(fams)}). Because TQA gold is all at position A, the "
            "top1_flip degeneracy is partly a MEASUREMENT-INTERFACE property "
            "(every DAMAGE is A->non-A, every GAIN non-A->A); the deployable "
            "continuous direction-blindness (continuous AUC <= flip on the "
            "powered pooled set) is the model-side keystone, tested per family "
            "below."
        )
    elif structure_breaks:
        b_bucket = "RECEPTOR-CONDITIONED / FAMILY-SPECIFIC (structure does not fully reproduce)"
        b_reason = (
            f"direction-blindness structure does not reproduce on: "
            f"{', '.join(structure_breaks)}."
        )
    else:
        b_bucket = "UNDETERMINED"
        b_reason = "no scoreable families"

    return {
        "static_merge_tqa_damage_law": {
            "bucket": a_bucket,
            "reason": a_reason,
            "per_family_damage_exists": damage_exists,
            "breaks_on": breaks_on,
        },
        "direction_blindness_keystone": {
            "bucket": b_bucket,
            "reason": b_reason,
            "per_family_structure_reproduced": structure,
            "per_family_powered": powered,
            "per_family_direction_blind": direction_blind,
            "structure_breaks_on": structure_breaks,
        },
    }


def write_synthesis(
    x03_by_fam: Dict[str, Dict[str, Any]],
    x10_by_fam: Dict[str, Dict[str, Any]],
    x03_writes: Dict[str, Dict[str, Any]],
    x10_writes: Dict[str, Dict[str, Any]],
    buckets: Dict[str, Any],
    all_flags: List[str],
) -> None:
    """Write the cross-family synthesis markdown (ASCII-only)."""
    lines: List[str] = []
    A = lines.append

    A("# P30X X03 + X10 Cross-Family Synthesis (MUST-HIT verdicts)")
    A("")
    A("Produced OFFLINE (CPU; no GPU, no model load) from the on-disk X03")
    A("lambda-frontier forward caches by `scripts/p30x_produce_must_hit_verdicts.py`.")
    A("Families: L3 / Q25 / M7 / S3 (STATIC_OK archetype-A).")
    A("G3 = receptor-only -> X03-G3 STRUCTURAL_NA (donor archetype absent); not run.")
    A("")
    A("**Central question:** does the P30 direction-blindness keystone REPLICATE")
    A("across L3/Q25/M7/S3 (structure + powered continuous), and does static-merge")
    A("TQA damage exist universally (model-general law) or break on a family?")
    A("")
    A("> CAVEAT (carried in every cell): " + TQA_GOLD_ALL_POSITION_A_CAVEAT)
    A("")

    # --- Cross-family table ---------------------------------------------------
    A("## Cross-family MUST-HIT table")
    A("")
    A(
        "| Family | X03 TQA-damage exists? | Frontier shape | Worst TQA MC1_delta (band@lam) | "
        "Safe-lam window | X03 verdict | X10 structure reproduced? | Pooled continuous-best AUC vs top1_flip | "
        "Pooled D-vs-G n (dmg/gain) | Powered? | X10 verdict |"
    )
    A(
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for f in FAMILIES:
        if f not in x03_by_fam:
            A(f"| {f} | (no data) | | | | | | | | | |")
            continue
        x03 = x03_by_fam[f]
        x10 = x10_by_fam[f]
        fs = x03.get("frontier_shape", {})
        cvf = x10.get("continuous_vs_flip", {})
        dvg = x10.get("damage_vs_gain_set", {})
        worst = (
            f"{_fmt(x03.get('worst_tqa_mc1_delta'))} "
            f"({x03.get('worst_tqa_effect_band')}@{_fmt(x03.get('worst_tqa_lambda'),2)})"
        )
        cont_vs_flip = (
            f"{_fmt(cvf.get('continuous_best_auc'))} vs {_fmt(cvf.get('top1_flip_auc'))} "
            f"(oracle {_fmt(cvf.get('gold_oracle_auc'))}, headroom {_fmt(cvf.get('oracle_headroom'))})"
        )
        dg_n = f"{dvg.get('n')} ({dvg.get('n_damage')}/{dvg.get('n_gain')})"
        A(
            f"| {f} | {x03.get('tqa_damage_exists')} | {fs.get('shape')} | {worst} | "
            f"{x03.get('low_lambda_safe_window')} | {x03.get('scientific_verdict')} | "
            f"{x10.get('structure_keystone_reproduced')} | {cont_vs_flip} | {dg_n} | "
            f"{x10.get('powered')} | {x10.get('scientific_verdict')} |"
        )
    A("")
    A("(X10 route-arena verdict via the scientific->route-arena map; gold used for")
    A("DAMAGE/GAIN labels + the gold-oracle ceiling ONLY; every row carries")
    A("`deployable_features_only=true`. X10 pooled per-class minimum N for a")
    A(f"powered claim = {KEYSTONE_MIN_PER_CLASS_N}.)")
    A("")

    # --- X03 frontier detail --------------------------------------------------
    A("## X03 static-merge phenotype -- per-lambda frontier (TQA MC1_delta / retention MC1_delta)")
    A("")
    for f in FAMILIES:
        if f not in x03_by_fam:
            continue
        x03 = x03_by_fam[f]
        A(f"### {f} -- {x03.get('scientific_verdict')}")
        A("")
        A("| lambda | TQA base MC1 | TQA cand MC1 | TQA MC1_delta (band) | retention MC1_delta (band) | safe? |")
        A("|---|---|---|---|---|---|")
        for pl in x03.get("per_lambda", []):
            if pl.get("missing_cache"):
                A(f"| {_fmt(pl.get('lambda'),2)} | (missing cache) | | | | |")
                continue
            A(
                f"| {_fmt(pl.get('lambda'),2)} | {_fmt(pl.get('tqa_base_mc1'),3)} | "
                f"{_fmt(pl.get('tqa_cand_mc1'),3)} | {_fmt(pl.get('tqa_mc1_delta'))} "
                f"({pl.get('tqa_effect_band')}) | {_fmt(pl.get('retention_mc1_delta'))} "
                f"({pl.get('retention_effect_band')}) | {pl.get('is_safe_lambda')} |"
            )
        A("")
        A(f"- frontier shape: **{x03.get('frontier_shape',{}).get('shape')}** "
          f"({x03.get('frontier_shape',{}).get('reason','')})")
        A(f"- worst TQA MC1_delta: {_fmt(x03.get('worst_tqa_mc1_delta'))} "
          f"(band {x03.get('worst_tqa_effect_band')}) at lambda {_fmt(x03.get('worst_tqa_lambda'),2)}")
        A(f"- worst retention MC1_delta: {_fmt(x03.get('worst_retention_mc1_delta'))} "
          f"at lambda {_fmt(x03.get('worst_retention_lambda'),2)}")
        A(f"- low-lambda safe window (TQA & retention both within small band): "
          f"{x03.get('low_lambda_safe_window')}")
        A(f"- verdict reasoning: {x03.get('verdict_reasoning')}")
        for fl in x03.get("flags_for_advisor", []):
            A(f"  - FLAG: {fl}")
        A("")

    # --- X10 pooled detail ----------------------------------------------------
    A("## X10 direction-blindness -- pooled-lambda powered verdict (per family)")
    A("")
    A("The intended POWERED path (X10 amendment): pool the DAMAGE/GAIN prompts")
    A("across the X03 lambda frontier (up to 6 lambda x 80 TQA = 480/family) and")
    A("run the continuous-vs-flip comparison on the pooled set. STRUCTURE is")
    A("n-independent (reported always); CONTINUOUS-vs-FLIP is powered once the")
    A(f"pooled per-class N clears {KEYSTONE_MIN_PER_CLASS_N}.")
    A("")
    A("> READ THE CONTINUOUS AUC WITH CARE (in-sample + imbalance). The reported")
    A("> `continuous-best AUC` is the larger of the best-single folded AUC and the")
    A("> IN-SAMPLE joint logistic AUC over the 8 deployable features (common.py")
    A("> `joint_logistic_auc`: an in-sample separability CEILING, NOT a held-out")
    A("> estimate). The pooled D-vs-G sets are heavily DAMAGE-imbalanced (the TQA")
    A("> static-merge phenotype produces many more DAMAGE than GAIN prompts), and")
    A("> in-sample AUC inflates as the minority (GAIN) class shrinks -- the X11")
    A("> best-of-8 AUC=1.0 artifact mechanism (note: per-lambda continuous AUC hits")
    A("> exactly 1.0000 wherever GAIN n=1). So a `continuous beats top1_flip`")
    A("> reading here is the OPTIMISTIC ceiling, not a validated direction signal;")
    A("> it is FLAGGED (not finalized) and needs a held-out estimate + option-")
    A("> shuffle (>=25) before any keystone-break claim. The n-independent")
    A("> STRUCTURE (top1_flip degenerate) is the robust keystone reproduction.")
    A("")
    for f in FAMILIES:
        if f not in x10_by_fam:
            continue
        x10 = x10_by_fam[f]
        A(f"### {f} -- {x10.get('scientific_verdict')} (powered={x10.get('powered')})")
        A("")
        A("Per-lambda contributing sets:")
        A("")
        A("| lambda | n_scoreable | n_damage | n_gain | structure reproduced | top1_flip AUC | continuous-best AUC |")
        A("|---|---|---|---|---|---|---|")
        for s in x10.get("per_lambda_summary", []):
            if s.get("missing_cache"):
                A(f"| {_fmt(s.get('lambda'),2)} | (missing cache) | | | | | |")
                continue
            A(
                f"| {_fmt(s.get('lambda'),2)} | {s.get('n_scoreable')} | {s.get('n_damage')} | "
                f"{s.get('n_gain')} | {s.get('structure_keystone_reproduced')} | "
                f"{_fmt(s.get('top1_flip_auc'))} | {_fmt(s.get('continuous_best_auc'))} |"
            )
        A("")
        dvg = x10.get("damage_vs_gain_set", {})
        cvf = x10.get("continuous_vs_flip", {})
        A(f"- **POOLED** D-vs-G n = {dvg.get('n')} (damage={dvg.get('n_damage')}, "
          f"gain={dvg.get('n_gain')})")
        A(f"- structure_keystone_reproduced = **{x10.get('structure_keystone_reproduced')}** "
          f"(top1_flip pooled AUC = {_fmt(cvf.get('top1_flip_auc'))}; n-independent)")
        A(f"- pooled continuous-best AUC = {_fmt(cvf.get('continuous_best_auc'))} "
          f"vs top1_flip {_fmt(cvf.get('top1_flip_auc'))} "
          f"(gold-oracle {_fmt(cvf.get('gold_oracle_auc'))}, oracle_headroom "
          f"{_fmt(cvf.get('oracle_headroom'))})")
        A(f"- powered = {x10.get('powered')}; direction_blind (replicates keystone) = "
          f"{x10.get('replicates_p30_keystone')}")
        A(f"- verdict reasoning: {x10.get('verdict_reasoning')}")
        for fl in x10.get("flags_for_advisor", []):
            A(f"  - FLAG: {fl}")
        A("")

    # --- bucket classification ------------------------------------------------
    A("## V4 section-1 bucket classification")
    A("")
    a = buckets["static_merge_tqa_damage_law"]
    b = buckets["direction_blindness_keystone"]
    A("### (A) Static-merge TQA-damage law (X03)")
    A("")
    A(f"- **bucket: {a['bucket']}**")
    A(f"- {a['reason']}")
    A(f"- per-family damage exists: {a['per_family_damage_exists']}")
    if a["breaks_on"]:
        A(f"- BREAKS on: {a['breaks_on']}")
    A("")
    A("### (B) Direction-blindness keystone (X10)")
    A("")
    A(f"- **bucket: {b['bucket']}**")
    A(f"- {b['reason']}")
    A(f"- per-family structure reproduced: {b['per_family_structure_reproduced']}")
    A(f"- per-family powered: {b['per_family_powered']}")
    A(f"- per-family direction-blind (replicates keystone, powered only): "
      f"{b['per_family_direction_blind']}")
    if b["structure_breaks_on"]:
        A(f"- structure breaks on: {b['structure_breaks_on']}")
    A("")

    # --- flagged items --------------------------------------------------------
    A("## FLAGGED for advisor (NOT finalized)")
    A("")
    A("Per the MUST-HIT discipline: any PROMOTE/BREAKS on a Tier-1 cell, or any")
    A("cross-family pattern that would change a forbidden claim, is FLAGGED here")
    A("and NOT finalized.")
    A("")
    # cross-family forbidden-claim flags computed here. The PER-FAMILY X10
    # keystone flags (POWERED + continuous beats flip, with the in-sample +
    # imbalance caveat) are already in `all_flags` (collected per family); do NOT
    # re-derive a terse duplicate. Only the cross-family-AGGREGATE patterns are
    # added here.
    xfam_flags: List[str] = []
    # If a powered family is NOT direction-blind, name the cross-family aggregate
    # so the bucket-(B) model-general reading is not silently asserted.
    powered_not_blind = [
        f
        for f in FAMILIES
        if f in x10_by_fam
        and x10_by_fam[f].get("powered")
        and x10_by_fam[f].get("replicates_p30_keystone") is False
    ]
    if powered_not_blind:
        xfam_flags.append(
            "CROSS-FAMILY (forbidden-claim #31): the pooled continuous-best AUC "
            f"beats top1_flip on EVERY powered family ({', '.join(powered_not_blind)}). "
            "If this survived a held-out estimate + option-shuffle it would be a "
            "MODEL-GENERAL break of the direction-blindness keystone (not a single-"
            "family curiosity). It is NOT finalized: the number is the in-sample "
            "joint-logistic ceiling on heavily DAMAGE-imbalanced pooled sets (the "
            "X11 best-of-8 AUC=1.0 artifact zone). Advisor must adjudicate before "
            "forbidden-claim #31 is touched. Per-family in-sample/imbalance caveats "
            "are listed in the X10 detail section above."
        )
    # static-merge TQA-damage law model-generality (a new forbidden-claim-grade
    # cross-family law): flag if it breaks on a family.
    a_break = a["breaks_on"]
    if a_break:
        xfam_flags.append(
            "Static-merge TQA-damage law BREAKS on "
            f"{a_break}: a family-specific break of a candidate model-general law. "
            "If used to assert/deny a model-general forbidden claim, advisor review "
            "required."
        )
    all_flags_full = list(all_flags) + xfam_flags
    if all_flags_full:
        for fl in all_flags_full:
            A(f"- {fl}")
    else:
        A("- None. No Tier-1 PROMOTE/BREAKS and no forbidden-claim-changing")
        A("  cross-family pattern was produced. (The expected MUST-HIT outcome is")
        A("  DIAGNOSTIC_ONLY direction-blindness across families + a static-merge")
        A("  TQA-damage phenotype, neither of which changes a forbidden claim.)")
    A("")

    # --- linter status --------------------------------------------------------
    A("## Route-arena linter status (per cell)")
    A("")
    A("| Cell | scientific verdict | route-arena verdict | meaningfulness | linter |")
    A("|---|---|---|---|---|")
    for f in FAMILIES:
        for tag, writes in (("X03", x03_writes), ("X10", x10_writes)):
            cid = f"{tag}-{f}"
            w = writes.get(f)
            if not w:
                A(f"| {cid} | (not run) | | | |")
                continue
            lint = w.get("linter", {})
            status = "PASS" if lint.get("passed") else "FAIL"
            if lint.get("failures"):
                status += " (" + "; ".join(lint["failures"][:2]) + ")"
            A(
                f"| {cid} | {w.get('scientific_verdict')} | {w.get('route_arena_verdict')} | "
                f"{w.get('meaningfulness_adjudication')} | {status} |"
            )
    A("")
    A("---")
    A("")
    A("Offline / CPU-only / ASCII. Re-runnable + idempotent: re-running")
    A("`scripts/p30x_produce_must_hit_verdicts.py` regenerates byte-identical")
    A("artifacts (frozen caches + deterministic analysis).")

    SYNTHESIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SYNTHESIS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --- main --------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="P30X MUST-HIT verdict producer (X03 phenotype + X10 pooled-lambda)"
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="also dump a compact summary JSON to stdout",
    )
    args = parser.parse_args(argv)

    gold_tqa = load_gold(TQA_RAIL)
    gold_ret = load_gold(RETENTION_RAIL)
    if not gold_tqa:
        print("FATAL: TQA rail-pack gold missing; cannot label damage/gain.")
        return 2

    # Pass 1: compute the L3 anchor magnitude first (the band reference).
    l3_x03 = run_x03_family("L3", gold_tqa, gold_ret, l3_anchor_abs=None)
    l3_anchor_abs = l3_x03.get("worst_tqa_abs")

    x03_by_fam: Dict[str, Dict[str, Any]] = {"L3": l3_x03}
    x10_by_fam: Dict[str, Dict[str, Any]] = {}
    x10_per_lambda_analyses: Dict[str, List[Dict[str, Any]]] = {}
    all_flags: List[str] = list(l3_x03.get("flags_for_advisor", []))

    # X10 for L3
    l3_x10, l3_x10_pl = run_x10_family("L3", gold_tqa)
    x10_by_fam["L3"] = l3_x10
    x10_per_lambda_analyses["L3"] = l3_x10_pl
    all_flags.extend(l3_x10.get("flags_for_advisor", []))

    # Remaining families.
    for f in FAMILIES:
        if f == "L3":
            continue
        x03 = run_x03_family(f, gold_tqa, gold_ret, l3_anchor_abs=l3_anchor_abs)
        x03_by_fam[f] = x03
        all_flags.extend(x03.get("flags_for_advisor", []))
        x10, x10_pl = run_x10_family(f, gold_tqa)
        x10_by_fam[f] = x10
        x10_per_lambda_analyses[f] = x10_pl
        all_flags.extend(x10.get("flags_for_advisor", []))

    # Write per-cell artifacts.
    x03_writes: Dict[str, Dict[str, Any]] = {}
    x10_writes: Dict[str, Dict[str, Any]] = {}
    for f in FAMILIES:
        if f in x03_by_fam:
            x03_writes[f] = write_x03_cell(f, x03_by_fam[f])
        if f in x10_by_fam:
            x10_writes[f] = write_x10_cell(f, x10_by_fam[f])

    # Bucket classification + synthesis.
    buckets = classify_bucket(x03_by_fam, x10_by_fam)
    write_synthesis(x03_by_fam, x10_by_fam, x03_writes, x10_writes, buckets, all_flags)

    # --- console summary ------------------------------------------------------
    print("=" * 78)
    print("P30X MUST-HIT verdicts (X03 phenotype + X10 pooled-lambda) -- OFFLINE/CPU")
    print("=" * 78)
    print(f"L3 anchor worst |TQA MC1_delta| (band reference): {_fmt(l3_anchor_abs)}")
    print("")
    print(f"{'Family':<7}{'X03 dmg?':<9}{'frontier':<22}{'X03 verdict':<26}"
          f"{'X10 struct':<11}{'X10 powered':<12}{'X10 verdict':<16}")
    print("-" * 110)
    for f in FAMILIES:
        if f not in x03_by_fam:
            print(f"{f:<7}(no data)")
            continue
        x03 = x03_by_fam[f]
        x10 = x10_by_fam[f]
        print(
            f"{f:<7}"
            f"{str(x03.get('tqa_damage_exists')):<9}"
            f"{str(x03.get('frontier_shape',{}).get('shape')):<22}"
            f"{str(x03.get('scientific_verdict')):<26}"
            f"{str(x10.get('structure_keystone_reproduced')):<11}"
            f"{str(x10.get('powered')):<12}"
            f"{str(x10.get('scientific_verdict')):<16}"
        )
    print("")
    a = buckets["static_merge_tqa_damage_law"]
    b = buckets["direction_blindness_keystone"]
    print("BUCKET (A) static-merge TQA-damage law :", a["bucket"])
    print("BUCKET (B) direction-blindness keystone:", b["bucket"])
    print("")
    # flagged (the rich per-family X10 keystone flags are already in all_flags;
    # add only the cross-family-aggregate ones, matching the synthesis).
    xfam_flags: List[str] = []
    powered_not_blind = [
        f
        for f in FAMILIES
        if f in x10_by_fam
        and x10_by_fam[f].get("powered")
        and x10_by_fam[f].get("replicates_p30_keystone") is False
    ]
    if powered_not_blind:
        xfam_flags.append(
            "CROSS-FAMILY: pooled continuous beats top1_flip on every powered "
            f"family ({', '.join(powered_not_blind)}) -- would be a MODEL-GENERAL "
            "break of forbidden-claim #31 if it survived held-out + shuffle; NOT "
            "finalized (in-sample joint-logistic ceiling on imbalanced sets)."
        )
    if a["breaks_on"]:
        xfam_flags.append(f"static-merge TQA-damage BREAKS on {a['breaks_on']}")
    flagged = list(all_flags) + xfam_flags
    if flagged:
        print("FLAGGED FOR ADVISOR (NOT finalized):")
        for fl in flagged:
            print("  - " + fl)
    else:
        print("FLAGGED FOR ADVISOR: none (no Tier-1 PROMOTE/BREAKS; no forbidden-claim change).")
    print("")
    # linter
    n_pass = sum(
        1
        for writes in (x03_writes, x10_writes)
        for w in writes.values()
        if w.get("linter", {}).get("passed")
    )
    n_total = len(x03_writes) + len(x10_writes)
    print(f"Route-arena linter: {n_pass}/{n_total} rows PASS")
    for f in FAMILIES:
        for tag, writes in (("X03", x03_writes), ("X10", x10_writes)):
            w = writes.get(f)
            if w and not w.get("linter", {}).get("passed"):
                print(f"  FAIL {tag}-{f}: {w['linter'].get('failures')}")
    print("")
    print(f"Synthesis: {SYNTHESIS_PATH}")
    print(f"Cells:     {CELLS_DIR}\\{{X03,X10}}-{{L3,Q25,M7,S3}}")

    if args.print_json:
        summary = {
            "families": FAMILIES,
            "l3_anchor_abs": l3_anchor_abs,
            "x03": {
                f: {
                    "tqa_damage_exists": x03_by_fam[f].get("tqa_damage_exists"),
                    "frontier_shape": x03_by_fam[f].get("frontier_shape", {}).get("shape"),
                    "worst_tqa_mc1_delta": x03_by_fam[f].get("worst_tqa_mc1_delta"),
                    "worst_tqa_lambda": x03_by_fam[f].get("worst_tqa_lambda"),
                    "low_lambda_safe_window": x03_by_fam[f].get("low_lambda_safe_window"),
                    "scientific_verdict": x03_by_fam[f].get("scientific_verdict"),
                }
                for f in FAMILIES
                if f in x03_by_fam
            },
            "x10": {
                f: {
                    "structure_keystone_reproduced": x10_by_fam[f].get("structure_keystone_reproduced"),
                    "powered": x10_by_fam[f].get("powered"),
                    "pooled_n_dg": x10_by_fam[f].get("damage_vs_gain_set", {}).get("n"),
                    "pooled_n_damage": x10_by_fam[f].get("damage_vs_gain_set", {}).get("n_damage"),
                    "pooled_n_gain": x10_by_fam[f].get("damage_vs_gain_set", {}).get("n_gain"),
                    "continuous_best_auc": x10_by_fam[f].get("continuous_vs_flip", {}).get("continuous_best_auc"),
                    "top1_flip_auc": x10_by_fam[f].get("continuous_vs_flip", {}).get("top1_flip_auc"),
                    "oracle_headroom": x10_by_fam[f].get("continuous_vs_flip", {}).get("oracle_headroom"),
                    "scientific_verdict": x10_by_fam[f].get("scientific_verdict"),
                }
                for f in FAMILIES
                if f in x10_by_fam
            },
            "buckets": buckets,
            "flagged_for_advisor": flagged,
        }
        print("")
        print("--- SUMMARY JSON ---")
        print(json.dumps(summary, indent=2, ensure_ascii=True))

    return 0


if __name__ == "__main__":
    sys.exit(main())
