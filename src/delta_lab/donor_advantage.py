"""Donor-advantage set extraction for the Delta Lab Front C cartography layer.

Implements the "Donor-advantage set extraction" section of the v3 research
program (R7_THREE_FRONT_PROGRAM_V3.md).

When base accuracy is already near ceiling, donor uplift on the *composite*
score is small or invisible. The donor-advantage decomposition partitions the
prompt set into four regions:

    D_plus  = base FAILS, donor PASSES   (donor's advantage zone)
    D_minus = base PASSES, donor FAILS   (donor's damage zone)
    B_plus  = both PASS                  (shared competence)
    B_minus = both FAIL                  (shared blind spot)

For a *candidate* (the merged model) we then score:

    D_plus_recovery     = candidate passes / |D_plus|
        Did the candidate inherit the donor's advantage?
    D_minus_inheritance = candidate fails  / |D_minus|
        Did the candidate inherit the donor's damage?
    B_plus_preservation = candidate passes / |B_plus|
        Did the candidate keep the shared competence?
    B_minus_change      = candidate passes / |B_minus|
        Did the candidate gain anything on the hard prompts both failed?

These four numbers tell a much richer story than a single composite delta.

Input contract
==============

Each `*_per_item` argument is a list of dicts, one per evaluation prompt:

    {
        "prompt_id": str,        # required, unique within the suite
        "score":     float,      # required, in [0, 1] typically
        "category":  str | None, # optional, used for by_category breakdown
    }

The three lists (base, donor, candidate) MUST be alignable on `prompt_id`. We
align by prompt_id rather than by index -- order is not assumed.

A prompt is considered to have "passed" iff `score >= threshold` (default 0.5).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _index_by_prompt_id(items: Sequence[Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    """Index a per-item list by prompt_id. Last-write-wins on duplicate ids
    (callers should not pass duplicates; we don't fail loudly because some
    eval pipelines retry and re-emit)."""
    out: Dict[str, Mapping[str, Any]] = {}
    for it in items:
        pid = it.get("prompt_id")
        if pid is None:
            continue
        out[str(pid)] = it
    return out


def _passed(item: Optional[Mapping[str, Any]], threshold: float) -> bool:
    """True iff item's score is >= threshold. Missing item -> False."""
    if item is None:
        return False
    score = item.get("score")
    if score is None:
        return False
    try:
        return float(score) >= threshold
    except (TypeError, ValueError):
        return False


def _category(item: Optional[Mapping[str, Any]]) -> str:
    """Return the item's category or 'uncategorized'."""
    if item is None:
        return "uncategorized"
    cat = item.get("category")
    return str(cat) if cat else "uncategorized"


def _empty_category_record() -> Dict[str, int]:
    return {"D_plus": 0, "D_minus": 0, "B_plus": 0, "B_minus": 0}


# ---------------------------------------------------------------------------
# Cleanliness scalar
# ---------------------------------------------------------------------------

def compute_cleanliness(
    n_d_plus: int,
    n_d_minus: int,
) -> Optional[float]:
    """Return the donor cleanliness scalar C = 1 - |D-|/|D+| in [0, 1].

    Cleanliness is defined only when the donor uplift is non-negative,
    i.e. when |D-| <= |D+|. For negative-uplift donors (|D-| > |D+|) the
    formula returns a value < 0 with no statistical meaning -- the donor
    is *damaging* the base on a majority of evaluation prompts. In that
    regime, callers should treat cleanliness as undefined and report
    n_d_plus + n_d_minus explicitly.

    The convention here, surfaced by CORE_RUN-003 (donor #4 OpenMath2,
    2026-05-04, |D-|=29 > |D+|=8 -> formula naively returns -2.625):

        |D+| = 0  -> None  (donor produced no advantage zone)
        |D-| > |D+|  -> None  (negative-uplift donor; cleanliness undefined)
        otherwise -> 1.0 - |D-|/|D+|, in [0, 1]

    Parameters
    ----------
    n_d_plus : int
        |D+|: prompts where base fails and donor passes.
    n_d_minus : int
        |D-|: prompts where base passes and donor fails.

    Returns
    -------
    Optional[float]
        Cleanliness in [0, 1], or None when undefined.
    """
    if n_d_plus <= 0:
        return None
    if n_d_minus > n_d_plus:
        return None
    return 1.0 - (n_d_minus / n_d_plus)


# ---------------------------------------------------------------------------
# Donor-advantage set extraction
# ---------------------------------------------------------------------------

def extract_donor_advantage(
    base_per_item: Sequence[Mapping[str, Any]],
    donor_per_item: Sequence[Mapping[str, Any]],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Partition a prompt set into D_plus / D_minus / B_plus / B_minus regions.

    Parameters
    ----------
    base_per_item, donor_per_item : list of dicts
        Each item has `prompt_id`, `score`, and optional `category`.
    threshold : float
        A prompt is considered passed iff `score >= threshold`. Default 0.5.

    Returns
    -------
    dict with keys:
        D_plus       : list of {"prompt_id", "category"} where base fail,
                       donor pass.
        D_minus      : list where base pass, donor fail.
        B_plus       : list where both pass.
        B_minus      : list where both fail.
        by_category  : {category: {"D_plus": n, "D_minus": n, "B_plus": n,
                       "B_minus": n}}.
        threshold    : threshold echoed back, for downstream consumers.
        n_aligned    : number of prompts that aligned across base and donor.

    Notes
    -----
    Prompts present only in base or only in donor are ignored; the alignment
    is the intersection of prompt_ids. This keeps the regions well-defined.
    """
    base_idx = _index_by_prompt_id(base_per_item)
    donor_idx = _index_by_prompt_id(donor_per_item)

    common_ids = sorted(set(base_idx.keys()) & set(donor_idx.keys()))

    D_plus: List[Dict[str, str]] = []
    D_minus: List[Dict[str, str]] = []
    B_plus: List[Dict[str, str]] = []
    B_minus: List[Dict[str, str]] = []

    by_category: Dict[str, Dict[str, int]] = {}

    for pid in common_ids:
        b_item = base_idx[pid]
        d_item = donor_idx[pid]
        base_pass = _passed(b_item, threshold)
        donor_pass = _passed(d_item, threshold)
        # Prefer base's category if available; else donor's.
        cat = _category(b_item)
        if cat == "uncategorized":
            cat = _category(d_item)

        record = {"prompt_id": pid, "category": cat}
        if not base_pass and donor_pass:
            D_plus.append(record)
            bucket = "D_plus"
        elif base_pass and not donor_pass:
            D_minus.append(record)
            bucket = "D_minus"
        elif base_pass and donor_pass:
            B_plus.append(record)
            bucket = "B_plus"
        else:
            B_minus.append(record)
            bucket = "B_minus"

        if cat not in by_category:
            by_category[cat] = _empty_category_record()
        by_category[cat][bucket] += 1

    return {
        "D_plus": D_plus,
        "D_minus": D_minus,
        "B_plus": B_plus,
        "B_minus": B_minus,
        "by_category": by_category,
        "threshold": threshold,
        "n_aligned": len(common_ids),
    }


# ---------------------------------------------------------------------------
# Candidate scoring against pre-extracted advantage sets
# ---------------------------------------------------------------------------

def candidate_advantage_metrics(
    candidate_per_item: Sequence[Mapping[str, Any]],
    advantage_sets: Mapping[str, Any],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Score a candidate against pre-extracted donor-advantage sets.

    Parameters
    ----------
    candidate_per_item : list of dicts
        Each item has `prompt_id` and `score`.
    advantage_sets : dict
        Output of `extract_donor_advantage`. Must contain D_plus, D_minus,
        B_plus, B_minus lists.
    threshold : float
        Pass/fail threshold for the candidate. Default 0.5.

    Returns
    -------
    dict with keys:
        D_plus_recovery     : float in [0, 1] or 0.0 if |D_plus| == 0
        D_minus_inheritance : float in [0, 1] or 0.0 if |D_minus| == 0
        B_plus_preservation : float in [0, 1] or 0.0 if |B_plus| == 0
        B_minus_change      : float in [0, 1] or 0.0 if |B_minus| == 0
        n_D_plus, n_D_minus, n_B_plus, n_B_minus : ints
        by_category         : {cat: {recovery, inheritance, preservation,
                                     change, n_D_plus, n_D_minus, ...}}

    Empty-set handling
    ------------------
    If any of D_plus / D_minus / B_plus / B_minus has zero prompts, the
    corresponding metric is 0.0 (not NaN). Downstream consumers should
    inspect the n_* counts to distinguish "0.0 because empty" from
    "0.0 because zero passes".
    """
    cand_idx = _index_by_prompt_id(candidate_per_item)

    def _frac(prompts: Sequence[Mapping[str, Any]], want_pass: bool) -> Tuple[int, int, float]:
        total = len(prompts)
        if total == 0:
            return 0, 0, 0.0
        n_match = 0
        for p in prompts:
            pid = p.get("prompt_id")
            if pid is None:
                continue
            cand_item = cand_idx.get(str(pid))
            cand_pass = _passed(cand_item, threshold)
            if cand_pass == want_pass:
                n_match += 1
        return n_match, total, n_match / total if total > 0 else 0.0

    d_plus = list(advantage_sets.get("D_plus", []))
    d_minus = list(advantage_sets.get("D_minus", []))
    b_plus = list(advantage_sets.get("B_plus", []))
    b_minus = list(advantage_sets.get("B_minus", []))

    # D_plus_recovery = candidate passes on D_plus / |D_plus|
    n_dplus_pass, n_dplus, dplus_rec = _frac(d_plus, want_pass=True)
    # D_minus_inheritance = candidate fails on D_minus / |D_minus|
    n_dminus_fail, n_dminus, dminus_inh = _frac(d_minus, want_pass=False)
    # B_plus_preservation = candidate passes on B_plus / |B_plus|
    n_bplus_pass, n_bplus, bplus_pres = _frac(b_plus, want_pass=True)
    # B_minus_change = candidate passes on B_minus / |B_minus|
    n_bminus_pass, n_bminus, bminus_chg = _frac(b_minus, want_pass=True)

    # Per-category breakdown
    by_category: Dict[str, Dict[str, Any]] = {}
    all_prompts_with_cat: List[Tuple[str, str, str]] = []
    for region_name, region_items in (
        ("D_plus", d_plus),
        ("D_minus", d_minus),
        ("B_plus", b_plus),
        ("B_minus", b_minus),
    ):
        for it in region_items:
            cat = it.get("category", "uncategorized")
            pid = it.get("prompt_id", "")
            all_prompts_with_cat.append((str(cat), region_name, str(pid)))

    cats = sorted({c for c, _r, _p in all_prompts_with_cat})
    for cat in cats:
        # For each region, count prompts and matches in this category
        region_counts = {"D_plus": 0, "D_minus": 0, "B_plus": 0, "B_minus": 0}
        region_matches = {"D_plus": 0, "D_minus": 0, "B_plus": 0, "B_minus": 0}
        for c, r, pid in all_prompts_with_cat:
            if c != cat:
                continue
            region_counts[r] += 1
            cand_item = cand_idx.get(pid)
            cand_pass = _passed(cand_item, threshold)
            if r == "D_plus" and cand_pass:
                region_matches["D_plus"] += 1
            elif r == "D_minus" and not cand_pass:
                region_matches["D_minus"] += 1
            elif r == "B_plus" and cand_pass:
                region_matches["B_plus"] += 1
            elif r == "B_minus" and cand_pass:
                region_matches["B_minus"] += 1

        def _safe_div(num: int, den: int) -> float:
            return num / den if den > 0 else 0.0

        by_category[cat] = {
            "n_D_plus": region_counts["D_plus"],
            "n_D_minus": region_counts["D_minus"],
            "n_B_plus": region_counts["B_plus"],
            "n_B_minus": region_counts["B_minus"],
            "D_plus_recovery": _safe_div(region_matches["D_plus"], region_counts["D_plus"]),
            "D_minus_inheritance": _safe_div(region_matches["D_minus"], region_counts["D_minus"]),
            "B_plus_preservation": _safe_div(region_matches["B_plus"], region_counts["B_plus"]),
            "B_minus_change": _safe_div(region_matches["B_minus"], region_counts["B_minus"]),
        }

    return {
        "D_plus_recovery": dplus_rec,
        "D_minus_inheritance": dminus_inh,
        "B_plus_preservation": bplus_pres,
        "B_minus_change": bminus_chg,
        "n_D_plus": n_dplus,
        "n_D_minus": n_dminus,
        "n_B_plus": n_bplus,
        "n_B_minus": n_bminus,
        "n_D_plus_pass": n_dplus_pass,
        "n_D_minus_fail": n_dminus_fail,
        "n_B_plus_pass": n_bplus_pass,
        "n_B_minus_pass": n_bminus_pass,
        "by_category": by_category,
    }


# ---------------------------------------------------------------------------
# Convenience: full extract-and-score in one call
# ---------------------------------------------------------------------------

def score_candidate_against_donor(
    base_per_item: Sequence[Mapping[str, Any]],
    donor_per_item: Sequence[Mapping[str, Any]],
    candidate_per_item: Sequence[Mapping[str, Any]],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Convenience wrapper: extract advantage sets and score candidate.

    Returns a dict with keys 'advantage_sets' and 'metrics'.
    """
    sets = extract_donor_advantage(base_per_item, donor_per_item, threshold=threshold)
    metrics = candidate_advantage_metrics(candidate_per_item, sets, threshold=threshold)
    return {"advantage_sets": sets, "metrics": metrics}
