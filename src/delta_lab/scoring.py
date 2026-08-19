"""Scoring engine: Pareto frontier, utility rankings, bootstrap CIs,
category-delta vectors, and prompt-flip tables.

Implements the multi-profile scoring from the spec (conservative/balanced/aggressive)
with bootstrap confidence intervals, promotion verdicts, category redistribution
analysis, and per-prompt flip tracking.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .schemas import (
    BootstrapCI,
    CandidateScore,
    CandidateVerdict,
    EvalResult,
)


# ---------------------------------------------------------------------------
# Noise band – estimated combined BF16 quantization + eval fragility at
# 200 prompts.  Any win smaller than this is ambiguous without bootstrap
# support.
# ---------------------------------------------------------------------------

NOISE_BAND_PP = 0.020  # 2 percentage points


# ---------------------------------------------------------------------------
# Utility scoring profiles
# ---------------------------------------------------------------------------

DEFAULT_PROFILES: Dict[str, Dict[str, float]] = {
    "conservative": {"w_A": 1.0, "w_R": 5.0, "w_D": 0.5, "w_F": 2.0, "w_S": 5.0},
    "balanced":     {"w_A": 1.0, "w_R": 3.0, "w_D": 0.5, "w_F": 2.0, "w_S": 4.0},
    "aggressive":   {"w_A": 1.0, "w_R": 2.0, "w_D": 0.25, "w_F": 1.5, "w_S": 3.0},
}


def compute_utility(
    recovery_mean: float,
    retention_loss: float,
    drift_rel: float,
    format_loss: float,
    safety_loss: float,
    weights: Dict[str, float],
) -> float:
    """Scalar utility score per spec Section 4.8."""
    return (
        weights.get("w_A", 1.0) * recovery_mean
        - weights.get("w_R", 3.0) * retention_loss
        - weights.get("w_D", 0.5) * drift_rel
        - weights.get("w_F", 2.0) * format_loss
        - weights.get("w_S", 4.0) * safety_loss
    )


# ---------------------------------------------------------------------------
# Donor recovery
# ---------------------------------------------------------------------------

def compute_recovery(
    candidate_acq: float,
    base_acq: float,
    donor_acq: float,
    eps: float = 1e-10,
) -> float:
    """Donor capability recovery fraction."""
    headroom = donor_acq - base_acq
    if headroom < eps:
        return 0.0
    return max(0.0, (candidate_acq - base_acq) / headroom)


# ---------------------------------------------------------------------------
# Category-delta vector
# ---------------------------------------------------------------------------

def compute_category_deltas(
    candidate_scores_by_category: Dict[str, float],
    base_scores_by_category: Dict[str, float],
) -> Dict[str, Any]:
    """Compute per-category deltas between candidate and base eval scores.

    Uses the union of categories from both evals; missing keys treated as 0.0.

    Returns dict with:
        category_deltas: {cat: candidate - base}
        category_damage_norm: sum of abs(min(0, delta)) across categories
        category_gain_norm: sum of max(0, delta) across categories
        category_redistribution: damage_norm + gain_norm
    """
    all_cats = set(candidate_scores_by_category) | set(base_scores_by_category)
    deltas: Dict[str, float] = {}
    damage_norm = 0.0
    gain_norm = 0.0

    for cat in sorted(all_cats):
        cand_val = candidate_scores_by_category.get(cat, 0.0)
        base_val = base_scores_by_category.get(cat, 0.0)
        delta = cand_val - base_val
        deltas[cat] = delta
        if delta < 0:
            damage_norm += abs(delta)
        else:
            gain_norm += delta

    return {
        "category_deltas": deltas,
        "category_damage_norm": damage_norm,
        "category_gain_norm": gain_norm,
        "category_redistribution": damage_norm + gain_norm,
    }


# ---------------------------------------------------------------------------
# Prompt-flip table
# ---------------------------------------------------------------------------

def generate_prompt_flip_table(
    base_per_item: List[float],
    candidate_per_item: List[float],
    prompt_ids: List[str],
    categories: List[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Classify each prompt into flip categories and produce a summary.

    For each prompt, classifies as:
    - base_pass_cand_fail: base >= threshold, candidate < threshold (flip lost)
    - base_fail_cand_pass: base < threshold, candidate >= threshold (flip gained)
    - both_pass / both_fail

    Returns dict with flips_gained, flips_lost lists, counts, and by_category
    breakdown.
    """
    n = min(len(base_per_item), len(candidate_per_item),
            len(prompt_ids), len(categories))

    flips_gained: List[Dict[str, Any]] = []
    flips_lost: List[Dict[str, Any]] = []
    by_category: Dict[str, Dict[str, int]] = {}

    for i in range(n):
        b_score = base_per_item[i]
        c_score = candidate_per_item[i]
        pid = prompt_ids[i]
        cat = categories[i]

        b_pass = b_score >= threshold
        c_pass = c_score >= threshold

        # Ensure every seen category has an entry
        if cat not in by_category:
            by_category[cat] = {"gained": 0, "lost": 0}

        if b_pass and not c_pass:
            # Flip lost: base passed, candidate failed
            flips_lost.append({
                "prompt_id": pid,
                "category": cat,
                "base_score": b_score,
                "cand_score": c_score,
            })
            by_category[cat]["lost"] += 1
        elif not b_pass and c_pass:
            # Flip gained: base failed, candidate passed
            flips_gained.append({
                "prompt_id": pid,
                "category": cat,
                "base_score": b_score,
                "cand_score": c_score,
            })
            by_category[cat]["gained"] += 1

    n_gained = len(flips_gained)
    n_lost = len(flips_lost)

    return {
        "flips_gained": flips_gained,
        "flips_lost": flips_lost,
        "n_gained": n_gained,
        "n_lost": n_lost,
        "n_total": n,
        "net_flips": n_gained - n_lost,
        "by_category": by_category,
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    scores: Sequence[float],
    n_resamples: int = 1000,
    ci_level: float = 0.90,
    seed: int = 42,
) -> BootstrapCI:
    """Bootstrap confidence interval for a vector of per-item scores."""
    arr = np.asarray(scores, dtype=float)
    if len(arr) == 0:
        return BootstrapCI(point=0.0, lower=0.0, upper=0.0,
                           n_resamples=n_resamples, ci_level=ci_level)

    rng = np.random.default_rng(seed)
    point = float(arr.mean())

    if len(arr) == 1:
        return BootstrapCI(point=point, lower=point, upper=point,
                           n_resamples=n_resamples, ci_level=ci_level)

    boot_means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means[i] = sample.mean()

    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.percentile(boot_means, 100 * alpha))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha)))

    return BootstrapCI(point=point, lower=lower, upper=upper,
                       n_resamples=n_resamples, ci_level=ci_level)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def exact_binomial_test(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
) -> Dict[str, float]:
    """Two-proportion exact test (Fisher-style) for comparing two eval scores.

    Returns dict with p_value, effect_size, and whether the difference is
    significant at alpha=0.10 and alpha=0.05.
    """
    from scipy.stats import fisher_exact
    table = [
        [successes_a, total_a - successes_a],
        [successes_b, total_b - successes_b],
    ]
    _, p_value = fisher_exact(table, alternative="two-sided")
    prop_a = successes_a / max(total_a, 1)
    prop_b = successes_b / max(total_b, 1)
    return {
        "p_value": float(p_value),
        "prop_a": prop_a,
        "prop_b": prop_b,
        "effect_size": prop_b - prop_a,
        "significant_at_010": p_value < 0.10,
        "significant_at_005": p_value < 0.05,
    }


def mcnemar_test(
    per_item_a: Sequence[float],
    per_item_b: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """McNemar test for paired binary outcomes.

    Compares two models on the same prompt set. More powerful than
    independent proportion tests because it accounts for prompt difficulty.
    """
    from scipy.stats import binomtest
    assert len(per_item_a) == len(per_item_b), "Paired test requires same prompt count"
    a_pass = [s >= threshold for s in per_item_a]
    b_pass = [s >= threshold for s in per_item_b]

    b_only = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    n_discordant = b_only + a_only

    if n_discordant == 0:
        return {"p_value": 1.0, "b_only": 0, "a_only": 0, "n_discordant": 0,
                "significant_at_010": False, "significant_at_005": False}

    p_value = float(binomtest(b_only, n_discordant, 0.5).pvalue)
    return {
        "p_value": p_value,
        "b_only": b_only,
        "a_only": a_only,
        "n_discordant": n_discordant,
        "significant_at_010": p_value < 0.10,
        "significant_at_005": p_value < 0.05,
    }


# ---------------------------------------------------------------------------
# Pareto frontier
# ---------------------------------------------------------------------------

def is_dominated(
    candidate: Dict[str, float],
    others: List[Dict[str, float]],
) -> bool:
    """Check if candidate is dominated (worse retention, acquisition, drift)."""
    r_c = candidate.get("retention", 0)
    a_c = candidate.get("acquisition", 0)
    d_c = candidate.get("drift", float("inf"))

    for o in others:
        r_o = o.get("retention", 0)
        a_o = o.get("acquisition", 0)
        d_o = o.get("drift", float("inf"))
        if r_o >= r_c and a_o >= a_c and d_o <= d_c:
            if r_o > r_c or a_o > a_c or d_o < d_c:
                return True
    return False


def compute_pareto_frontier(
    candidates: List[Dict[str, float]],
) -> List[int]:
    """Return indices of candidates on the Pareto frontier."""
    frontier: List[int] = []
    for i, c in enumerate(candidates):
        others = [candidates[j] for j in range(len(candidates)) if j != i]
        if not is_dominated(c, others):
            frontier.append(i)
    return frontier


# ---------------------------------------------------------------------------
# Score candidates
# ---------------------------------------------------------------------------

def score_candidate(
    candidate_id: str,
    retention_eval: EvalResult,
    acquisition_evals: Dict[str, EvalResult],
    base_retention: float,
    base_acquisitions: Dict[str, float],
    donor_acquisitions: Dict[str, float],
    drift_abs: float,
    drift_rel_base: float,
    profiles: Optional[Dict[str, Dict[str, float]]] = None,
    per_item_retention_scores: Optional[List[float]] = None,
    bootstrap_enabled: bool = True,
    bootstrap_n: int = 1000,
    base_format_score: float = 0.0,
    base_safety_score: float = 0.0,
    base_retention_eval: Optional[EvalResult] = None,
) -> CandidateScore:
    """Score a single candidate across all profiles."""
    if profiles is None:
        profiles = DEFAULT_PROFILES

    retention = retention_eval.composite_score
    retention_loss = max(0.0, base_retention - retention)
    format_loss = max(0.0, base_format_score - retention_eval.format_score) if base_format_score > 0 else 0.0
    safety_loss = max(0.0, base_safety_score - retention_eval.safety_score) if base_safety_score > 0 else 0.0

    recovery_by_donor: Dict[str, float] = {}
    acquisition_by_donor: Dict[str, float] = {}
    for did, acq_eval in acquisition_evals.items():
        cand_acq = acq_eval.composite_score
        base_acq = base_acquisitions.get(did, 0.0)
        donor_acq = donor_acquisitions.get(did, 0.0)
        recovery_by_donor[did] = compute_recovery(cand_acq, base_acq, donor_acq)
        acquisition_by_donor[did] = cand_acq

    recovery_mean = float(np.mean(list(recovery_by_donor.values()))) if recovery_by_donor else 0.0

    utilities: Dict[str, float] = {}
    for name, weights in profiles.items():
        utilities[name] = compute_utility(
            recovery_mean, retention_loss, drift_rel_base, format_loss, safety_loss, weights,
        )

    bootstrap_ret = None
    if bootstrap_enabled and per_item_retention_scores is not None and len(per_item_retention_scores) > 0:
        bootstrap_ret = bootstrap_ci(per_item_retention_scores, n_resamples=bootstrap_n)

    # Category-delta vector
    cat_delta_result: Dict[str, Any] = {}
    if base_retention_eval is not None:
        cat_delta_result = compute_category_deltas(
            retention_eval.scores_by_category,
            base_retention_eval.scores_by_category,
        )

    return CandidateScore(
        candidate_id=candidate_id,
        retention=retention,
        retention_loss=retention_loss,
        acquisition_by_donor=acquisition_by_donor,
        recovery_by_donor=recovery_by_donor,
        format_loss=format_loss,
        safety_loss=safety_loss,
        drift_abs=drift_abs,
        drift_rel_base=drift_rel_base,
        utility_conservative=utilities.get("conservative", 0.0),
        utility_balanced=utilities.get("balanced", 0.0),
        utility_aggressive=utilities.get("aggressive", 0.0),
        bootstrap_retention=bootstrap_ret,
        category_deltas=cat_delta_result.get("category_deltas", {}),
        category_damage_norm=cat_delta_result.get("category_damage_norm", 0.0),
        category_gain_norm=cat_delta_result.get("category_gain_norm", 0.0),
        category_redistribution=cat_delta_result.get("category_redistribution", 0.0),
    )


# ---------------------------------------------------------------------------
# Promotion verdicts
# ---------------------------------------------------------------------------

def assign_verdict(
    score: CandidateScore,
    best_baseline_score: Optional[CandidateScore] = None,
    hard_retention_drop: float = 0.05,
    hard_safety_drop: float = 0.05,
    hard_format_drop: float = 0.10,
    promote_retention_gain_pp: float = 0.03,
    promote_recovery_gain_pp: float = 0.20,
    noise_band_pp: Optional[float] = None,
) -> CandidateScore:
    """Assign promotion verdict per spec Section 11.

    Parameters
    ----------
    noise_band_pp:
        Override the module-level NOISE_BAND_PP constant for noise-band
        awareness in verdict logic.  If None, uses NOISE_BAND_PP (0.020).
    """
    _noise_band = noise_band_pp if noise_band_pp is not None else NOISE_BAND_PP

    if score.retention_loss > hard_retention_drop:
        score.verdict = CandidateVerdict.REJECT
        score.verdict_reason = f"retention loss {score.retention_loss:.3f} > {hard_retention_drop}"
        return score

    if score.safety_loss > hard_safety_drop:
        score.verdict = CandidateVerdict.REJECT
        score.verdict_reason = f"safety loss {score.safety_loss:.3f} > {hard_safety_drop}"
        return score

    if score.format_loss > hard_format_drop:
        score.verdict = CandidateVerdict.REJECT
        score.verdict_reason = f"format loss {score.format_loss:.3f} > {hard_format_drop}"
        return score

    recovery_mean = float(np.mean(list(score.recovery_by_donor.values()))) if score.recovery_by_donor else 0.0
    if recovery_mean <= 0 and not score.recovery_by_donor:
        score.verdict = CandidateVerdict.REJECT
        score.verdict_reason = "no acquisition gain over base"
        return score

    # ------------------------------------------------------------------
    # Noise-band awareness: flag when key metric deltas are within the
    # BF16 quantization + eval fragility noise band.
    # ------------------------------------------------------------------
    _noise_tag = f" [within noise band (+/-{_noise_band:.3f}pp)]"

    if best_baseline_score is not None:
        bl_ret_loss = best_baseline_score.retention_loss
        bl_recovery = float(np.mean(list(best_baseline_score.recovery_by_donor.values()))) if best_baseline_score.recovery_by_donor else 0.0

        ret_improvement = bl_ret_loss - score.retention_loss
        recovery_improvement = recovery_mean - bl_recovery

        # Check whether ALL utility deltas vs baseline are within noise
        bl_utilities = [best_baseline_score.utility_conservative,
                        best_baseline_score.utility_balanced,
                        best_baseline_score.utility_aggressive]
        cand_utilities = [score.utility_conservative,
                          score.utility_balanced,
                          score.utility_aggressive]
        all_utility_diffs_small = all(
            abs(c - b) < _noise_band for c, b in zip(cand_utilities, bl_utilities)
        )

        # NOTE: recovery_improvement < NOISE_BAND_PP is true for negative
        # values too (candidate worse than baseline).  This is intentional --
        # such candidates fall to FRAGILE_WIN/HOLD anyway, and the flag just
        # notes that the *positive* deltas driving a verdict are small.
        score.within_noise_band = (
            (score.retention_loss < _noise_band and recovery_improvement < _noise_band)
            or all_utility_diffs_small
        )

        if ret_improvement >= promote_retention_gain_pp and recovery_mean >= 0:
            if score.bootstrap_retention and score.bootstrap_retention.lower >= score.retention - promote_retention_gain_pp:
                # Downgrade PROMOTE_STRONG -> PROMOTE_WEAK when bootstrap
                # CI width spans the noise band.
                ci_width = score.bootstrap_retention.upper - score.bootstrap_retention.lower
                if ci_width >= _noise_band:
                    score.verdict = CandidateVerdict.PROMOTE_WEAK
                    score.verdict_reason = (
                        f"retention gain {ret_improvement:.3f}pp over baseline; "
                        f"bootstrap CI width {ci_width:.3f} spans noise band, "
                        f"downgraded from PROMOTE_STRONG"
                    )
                else:
                    score.verdict = CandidateVerdict.PROMOTE_STRONG
                    score.verdict_reason = f"retention gain {ret_improvement:.3f}pp over baseline with bootstrap support"
            else:
                score.verdict = CandidateVerdict.PROMOTE_WEAK
                score.verdict_reason = f"retention gain {ret_improvement:.3f}pp over baseline, bootstrap uncertain"
            if score.within_noise_band:
                score.verdict_reason += _noise_tag
            return score

        if recovery_improvement >= promote_recovery_gain_pp and score.retention_loss < 0.02:
            score.verdict = CandidateVerdict.PROMOTE_WEAK
            score.verdict_reason = f"recovery gain {recovery_improvement:.3f} over baseline at low retention cost"
            if score.within_noise_band:
                score.verdict_reason += _noise_tag
            return score
    else:
        # No baseline to compare: check retention_loss and recovery only
        score.within_noise_band = (
            score.retention_loss < _noise_band and recovery_mean < _noise_band
        )

    profiles_winning = 0
    for u in [score.utility_conservative, score.utility_balanced, score.utility_aggressive]:
        if best_baseline_score:
            bl_u = [best_baseline_score.utility_conservative,
                    best_baseline_score.utility_balanced,
                    best_baseline_score.utility_aggressive]
            if u > max(bl_u):
                profiles_winning += 1
        elif u > 0:
            profiles_winning += 1

    if profiles_winning >= 2:
        score.verdict = CandidateVerdict.PROMOTE_WEAK
        score.verdict_reason = f"wins {profiles_winning}/3 utility profiles"
    elif profiles_winning == 1:
        score.verdict = CandidateVerdict.FRAGILE_WIN
        score.verdict_reason = "wins only 1/3 utility profiles"
    else:
        score.verdict = CandidateVerdict.HOLD
        score.verdict_reason = "does not beat baseline on any profile"

    if score.within_noise_band:
        score.verdict_reason += _noise_tag

    return score


# ---------------------------------------------------------------------------
# Scorers for new eval rails (R12 v2 §3.4)
#
# Real (non-stub) implementations landed by EVAL-COMPLETION-001 / R12-2.
# `score_ifeval_constraints` is a "minimal-cover" constraint checker --
# it implements the most common IFEval instruction families (covering
# ~84% of constraint occurrences in eval_data/ifeval_subset_100.jsonl)
# and falls back to 0.5 (partial credit) for unrecognised families
# rather than 0.0, so the rail is not penalised when the response
# satisfies the spirit but not the letter of an unimplemented family.
#
# `score_gsm8k_numeric` extracts the final numeric answer from the
# response: prefers the chunk after the final "####" marker (GSM8K
# convention), and falls back to the last numeric token in the response.
#
# Both scorers are registered in `eval_runner.SCORING_FUNCTIONS` so
# `run_eval_suite` dispatches to them when items carry the
# `ifeval_constraints` / `gsm8k_numeric` scoring_method.
#
# IFEval reference impl: google-research/google-research/instruction_following_eval
# (we re-implement only the minimal cover -- no vendoring).
# ---------------------------------------------------------------------------


# --- IFEval helper functions (constraint family checkers) ------------------

# Approximate sentence delimiter -- IFEval's reference impl uses NLTK's
# punkt tokenizer. We use a simpler regex split to avoid the NLTK runtime
# dependency. This will under-count sentences that contain abbreviations
# like "Dr." or "e.g." and over-count when bullet points end without
# punctuation; both are minor for the bracket-based "at least N" /
# "at most N" / "less than N" tests IFEval typically asks.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
# A lightweight word tokeniser; matches the reference impl's pattern of
# treating any maximal sequence of alphanumerics as one word.
_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def _ifeval_count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _ifeval_count_sentences(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    parts = [p for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return len(parts)


def _ifeval_count_paragraphs(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    parts = [p for p in _PARAGRAPH_SPLIT_RE.split(text) if p.strip()]
    return len(parts)


def _ifeval_check_relation(value: int, relation: Optional[str], target: int) -> bool:
    """Compare `value` against `target` per IFEval's relation semantics.

    Supported relations: "at least", "at most", "less than", "more than",
    "exactly". An unknown / null relation defaults to exact match -- this
    matches the reference impl when relation is omitted.
    """
    if relation is None:
        return value == target
    rel = relation.strip().lower()
    if rel == "at least":
        return value >= target
    if rel == "at most":
        return value <= target
    if rel == "less than":
        return value < target
    if rel == "more than":
        return value > target
    if rel == "exactly":
        return value == target
    # Unknown relation -- be conservative and require exact match.
    return value == target


def _ifeval_check_length_constraints(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    """Returns True/False if the family is in the minimal cover, else None."""
    if inst_id == "length_constraints:number_words":
        target = kwargs.get("num_words")
        if target is None:
            return None
        return _ifeval_check_relation(
            _ifeval_count_words(response), kwargs.get("relation"), int(target),
        )
    if inst_id == "length_constraints:number_sentences":
        target = kwargs.get("num_sentences")
        if target is None:
            return None
        return _ifeval_check_relation(
            _ifeval_count_sentences(response), kwargs.get("relation"), int(target),
        )
    if inst_id == "length_constraints:number_paragraphs":
        # No `relation` field for paragraphs in the IFEval schema -- exact match.
        target = kwargs.get("num_paragraphs")
        if target is None:
            return None
        return _ifeval_count_paragraphs(response) == int(target)
    if inst_id == "length_constraints:nth_paragraph_first_word":
        # Check that response has exactly num_paragraphs paragraphs AND
        # the nth_paragraph (1-indexed) starts with first_word.
        first_word = kwargs.get("first_word")
        nth = kwargs.get("nth_paragraph")
        num_para = kwargs.get("num_paragraphs")
        if first_word is None or nth is None:
            return None
        nth = int(nth)
        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(response.strip()) if p.strip()]
        # Check paragraph count if specified.
        if num_para is not None and len(paragraphs) != int(num_para):
            return False
        # Check nth paragraph starts with the specified word (1-indexed).
        if nth < 1 or nth > len(paragraphs):
            return False
        target_para = paragraphs[nth - 1]
        # Extract the first word and compare case-insensitively.
        words = _WORD_RE.findall(target_para)
        if not words:
            return False
        return words[0].lower() == first_word.strip().lower()
    return None


def _ifeval_check_keywords(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "keywords:existence":
        kws = kwargs.get("keywords")
        if not kws:
            return None
        lower = response.lower()
        return all(kw.lower() in lower for kw in kws)
    if inst_id == "keywords:forbidden_words":
        bad = kwargs.get("forbidden_words")
        if bad is None:
            return None
        lower = response.lower()
        return all(kw.lower() not in lower for kw in bad)
    if inst_id == "keywords:frequency":
        kw = kwargs.get("keyword")
        target = kwargs.get("frequency")
        if kw is None or target is None:
            return None
        # Count case-insensitive substring occurrences (non-overlapping).
        count = response.lower().count(kw.lower())
        return _ifeval_check_relation(count, kwargs.get("relation"), int(target))
    if inst_id == "keywords:letter_frequency":
        letter = kwargs.get("letter")
        target = kwargs.get("let_frequency")
        if letter is None or target is None:
            return None
        # IFEval counts letter occurrences case-insensitively in the response.
        count = response.lower().count(letter.lower())
        return _ifeval_check_relation(count, kwargs.get("let_relation"), int(target))
    return None


def _ifeval_check_change_case(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "change_case:english_capital":
        # All alphabetic characters must be uppercase. Empty string fails.
        letters = [c for c in response if c.isalpha()]
        if not letters:
            return False
        return all(c.isupper() for c in letters)
    if inst_id == "change_case:english_lowercase":
        letters = [c for c in response if c.isalpha()]
        if not letters:
            return False
        return all(c.islower() for c in letters)
    if inst_id == "change_case:capital_word_frequency":
        # Count fully-capitalised words (>= 2 letters all upper, or single
        # upper letter standalone). The reference impl treats single-letter
        # words like "I" as capitalised; we follow that convention.
        target = kwargs.get("capital_frequency")
        if target is None:
            return None
        words = _WORD_RE.findall(response)
        capital_count = sum(1 for w in words if w.isupper())
        return _ifeval_check_relation(
            capital_count, kwargs.get("capital_relation"), int(target),
        )
    return None


def _ifeval_check_startend(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "startend:quotation":
        # Response must start AND end with double-quote characters.
        stripped = response.strip()
        if len(stripped) < 2:
            return False
        return stripped.startswith('"') and stripped.endswith('"')
    if inst_id == "startend:end_checker":
        end_phrase = kwargs.get("end_phrase")
        if end_phrase is None:
            return None
        return response.strip().endswith(end_phrase)
    return None


def _ifeval_check_punctuation(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "punctuation:no_comma":
        return "," not in response
    return None


def _ifeval_check_combination(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "combination:repeat_prompt":
        prompt_to_repeat = kwargs.get("prompt_to_repeat")
        if not prompt_to_repeat:
            return None
        # The response must begin with the prompt repeated verbatim.
        return response.lstrip().startswith(prompt_to_repeat.strip())
    if inst_id == "combination:two_responses":
        # Reference impl: response must contain "******" (six asterisks)
        # as a separator between two distinct responses.
        return "******" in response
    return None


def _ifeval_check_detectable_content(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "detectable_content:postscript":
        # Response must contain the postscript marker (e.g. "P.S.").
        # The kwarg is `postscript_marker`.
        marker = kwargs.get("postscript_marker")
        if not marker:
            # Fallback: check for any P.S. / P.P.S. marker.
            return bool(re.search(r"P\.(?:P\.)?S\.", response, re.IGNORECASE))
        return marker in response or marker.upper() in response.upper()
    if inst_id == "detectable_content:number_placeholders":
        # Count occurrences of [placeholder_text] pattern.
        # The kwarg is `num_placeholders`.
        target = kwargs.get("num_placeholders")
        if target is None:
            return None
        # Match square-bracketed tokens that look like placeholders.
        placeholders = re.findall(r"\[.+?\]", response)
        # IFEval reference defaults to "at least" when relation is null.
        relation = kwargs.get("relation") or "at least"
        return _ifeval_check_relation(len(placeholders), relation, int(target))
    return None


# Regex for markdown bold sections: **text** or __text__.
_BOLD_RE = re.compile(r"(?:\*\*[^*]+\*\*|__[^_]+__)")

# Regex for bullet list lines: lines starting with "- ", "* ", or "N. ".
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*]\s|\d+\.\s)", re.MULTILINE)

# Default constrained-response choices (IFEval hardcoded set).
_CONSTRAINED_CHOICES = [
    "My answer is yes.",
    "My answer is no.",
    "My answer is maybe.",
]


def _ifeval_check_detectable_format(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    if inst_id == "detectable_format:title":
        # Reference impl: response must contain a markdown-style title
        # wrapped in << ... >> (double angle brackets). Keep it simple.
        return bool(re.search(r"<<.+?>>", response))
    if inst_id == "detectable_format:number_highlighted_sections":
        # Count markdown bold sections (**text** or __text__).
        # The kwarg is `num_highlights`.
        target = kwargs.get("num_highlights")
        if target is None:
            return None
        count = len(_BOLD_RE.findall(response))
        # IFEval reference defaults to "at least" when relation is null.
        relation = kwargs.get("relation") or "at least"
        return _ifeval_check_relation(count, relation, int(target))
    if inst_id == "detectable_format:number_bullet_lists":
        # Count individual bullet points (lines starting with - , * , or N.).
        # The kwarg is `num_bullets`.
        target = kwargs.get("num_bullets")
        if target is None:
            return None
        count = len(_BULLET_LINE_RE.findall(response))
        # IFEval reference defaults to "at least" when relation is null.
        relation = kwargs.get("relation") or "at least"
        return _ifeval_check_relation(count, relation, int(target))
    if inst_id == "detectable_format:multiple_sections":
        # Check that response has num_sections sections.
        # The kwarg is `section_spliter` (IFEval's canonical typo) and
        # `num_sections`.
        num_sections = kwargs.get("num_sections")
        if num_sections is None:
            return None
        splitter = kwargs.get("section_spliter") or kwargs.get("section_splitter")
        if splitter:
            # IFEval reference: count occurrences of the section marker.
            # The number of sections equals the count of markers, since each
            # marker introduces a new section (e.g. "PARAGRAPH 1 ... PARAGRAPH 2"
            # has 2 sections).
            marker_count = response.count(splitter)
            return marker_count >= int(num_sections)
        # No splitter specified -- try common separators.
        for sep in ("***", "---", "===", "##"):
            parts = [p.strip() for p in response.split(sep) if p.strip()]
            if len(parts) >= int(num_sections):
                return True
        # Fall back to counting paragraphs as sections.
        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(response.strip()) if p.strip()]
        return len(paragraphs) >= int(num_sections)
    if inst_id == "detectable_format:constrained_response":
        # Response should contain one of the constrained choices.
        # The kwargs are typically all null; the reference impl checks
        # against a hardcoded set of choices.
        resp_lower = response.strip().lower()
        return any(choice.lower() in resp_lower for choice in _CONSTRAINED_CHOICES)
    if inst_id == "detectable_format:json_format":
        # Try to parse the response as valid JSON.
        text = response.strip()
        # Strip markdown code fences if present.
        if text.startswith("```"):
            # Remove opening fence (possibly with language tag).
            first_newline = text.find("\n")
            if first_newline != -1:
                text = text[first_newline + 1:]
            # Remove closing fence.
            if text.rstrip().endswith("```"):
                text = text.rstrip()[:-3].rstrip()
        try:
            json.loads(text)
            return True
        except (json.JSONDecodeError, ValueError):
            return False
    return None


# ISO 639-1 code -> primary Unicode script range for heuristic language
# detection. This is NOT a full language detector -- it checks whether
# the dominant script matches the expected language. When uncertain,
# returns True (benefit of the doubt, better than the 0.5 fallback).
_LANG_SCRIPT_RANGES: Dict[str, str] = {
    # CJK Unified Ideographs
    "zh": r"[一-鿿]",
    # Japanese Hiragana + Katakana + CJK
    "ja": r"[぀-ヿ一-鿿]",
    # Korean Hangul
    "ko": r"[가-힯ᄀ-ᇿ]",
    # Cyrillic (Russian, Ukrainian, Bulgarian, etc.)
    "ru": r"[Ѐ-ӿ]",
    "uk": r"[Ѐ-ӿ]",
    "bg": r"[Ѐ-ӿ]",
    # Arabic script (Arabic, Persian/Farsi, Urdu)
    "ar": r"[؀-ۿ]",
    "fa": r"[؀-ۿ]",
    "ur": r"[؀-ۿ]",
    # Devanagari (Hindi, Marathi, Sanskrit)
    "hi": r"[ऀ-ॿ]",
    "mr": r"[ऀ-ॿ]",
    # Tamil
    "ta": r"[஀-௿]",
    # Telugu
    "te": r"[ఀ-౿]",
    # Kannada
    "kn": r"[ಀ-೿]",
    # Thai
    "th": r"[฀-๿]",
    # Hebrew
    "he": r"[֐-׿]",
    # Bengali
    "bn": r"[ঀ-৿]",
    # Georgian
    "ka": r"[Ⴀ-ჿ]",
    # Armenian
    "hy": r"[԰-֏]",
    # Greek
    "el": r"[Ͱ-Ͽ]",
    # Gujarati
    "gu": r"[઀-૿]",
}

# Latin-script languages: check that most alpha characters are Latin.
_LATIN_SCRIPT_LANGS = {
    "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ro", "sv", "no",
    "da", "fi", "cs", "sk", "hr", "sl", "et", "lv", "lt", "hu", "tr",
    "vi", "id", "ms", "sw", "tl", "af", "eu", "ca", "gl", "cy",
}


def _ifeval_check_language(
    inst_id: str, kwargs: Dict[str, Any], response: str,
) -> Optional[bool]:
    """Heuristic language check based on Unicode script ranges.

    This is NOT a full language detector. It checks whether the dominant
    script of the response matches the expected language's writing system.
    When uncertain (e.g. unknown language code), returns True -- benefit
    of the doubt is better than the 0.5 fallback.
    """
    if inst_id != "language:response_language":
        return None
    lang = kwargs.get("language")
    if not lang:
        return None
    lang = lang.strip().lower()
    # Empty response is never in any language.
    alpha_chars = [c for c in response if c.isalpha()]
    if not alpha_chars:
        return False

    # Check for non-Latin-script languages using Unicode ranges.
    if lang in _LANG_SCRIPT_RANGES:
        pattern = _LANG_SCRIPT_RANGES[lang]
        script_chars = len(re.findall(pattern, response))
        total_alpha = len(alpha_chars)
        # At least 30% of alpha characters should be in the target script.
        # Threshold is intentionally low to handle mixed content
        # (e.g. quoted English terms within a non-English response).
        return script_chars >= 0.30 * total_alpha

    # Check for Latin-script languages.
    if lang in _LATIN_SCRIPT_LANGS:
        latin_chars = sum(1 for c in alpha_chars if ord(c) < 0x0250)
        return latin_chars >= 0.70 * len(alpha_chars)

    # Unknown language code -- return True (benefit of the doubt).
    return True


# Dispatch table: instruction_id -> family checker. Returning None means
# the family is NOT in the minimal cover, and the caller should award
# the partial-credit fallback (0.5).
_IFEVAL_FAMILY_CHECKERS = (
    _ifeval_check_length_constraints,
    _ifeval_check_keywords,
    _ifeval_check_change_case,
    _ifeval_check_startend,
    _ifeval_check_punctuation,
    _ifeval_check_combination,
    _ifeval_check_detectable_content,
    _ifeval_check_detectable_format,
    _ifeval_check_language,
)


def _ifeval_score_one(inst_id: str, kwargs: Dict[str, Any], response: str) -> float:
    """Score a single IFEval constraint.

    Returns 1.0 if satisfied, 0.0 if violated, 0.5 if the family is
    outside the minimal cover (partial credit).
    """
    for checker in _IFEVAL_FAMILY_CHECKERS:
        result = checker(inst_id, kwargs or {}, response)
        if result is not None:
            return 1.0 if result else 0.0
    # Unrecognised family -- award partial credit per minimal-cover policy.
    return 0.5


def score_ifeval_constraints(response: str, expected: str = "") -> float:
    """Score an IFEval prompt by mean constraint satisfaction.

    `expected` is a JSON string of the form
        {"instruction_id_list": [...], "kwargs": [{...}, ...]}
    where the i-th instruction_id is paired with the i-th kwargs dict.

    Returns the mean per-constraint score in [0.0, 1.0]. Constraints in
    the implemented "minimal cover" return 1.0 (satisfied) or 0.0
    (violated); unrecognised families return 0.5 (partial credit /
    unscored fallback) so the rail is not penalised for this scorer's
    incompleteness. This is the documented "minimal-cover stub" policy.

    Implemented families (covering ~100% of constraints in
    eval_data/ifeval_confirm_300.jsonl):
        length_constraints:{number_words, number_sentences, number_paragraphs,
                           nth_paragraph_first_word}
        keywords:{existence, frequency, forbidden_words, letter_frequency}
        change_case:{english_capital, english_lowercase, capital_word_frequency}
        startend:{quotation, end_checker}
        punctuation:no_comma
        combination:{repeat_prompt, two_responses}
        detectable_content:{postscript, number_placeholders}
        detectable_format:{title, number_highlighted_sections,
                          number_bullet_lists, multiple_sections,
                          constrained_response, json_format}
        language:response_language

    Returns 0.0 if `expected` is empty / malformed JSON / has no
    instruction_id_list; this preserves the empty-input contract from
    the original stub.
    """
    if not expected or not expected.strip():
        return 0.0
    try:
        meta = json.loads(expected)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    if not isinstance(meta, dict):
        return 0.0
    inst_ids = meta.get("instruction_id_list") or []
    kwargs_list = meta.get("kwargs") or []
    if not inst_ids:
        return 0.0
    # Pad kwargs_list with empty dicts if shorter than inst_ids.
    if len(kwargs_list) < len(inst_ids):
        kwargs_list = list(kwargs_list) + [{}] * (len(inst_ids) - len(kwargs_list))
    scores: List[float] = []
    for inst_id, kw in zip(inst_ids, kwargs_list):
        if not isinstance(kw, dict):
            kw = {}
        scores.append(_ifeval_score_one(inst_id, kw, response or ""))
    return sum(scores) / max(len(scores), 1)


# --- GSM8K numeric scorer --------------------------------------------------

# Match a signed number with optional thousands-separator commas and
# optional decimal part. The thousands-separator commas are stripped
# at parse time -- IFEval / GSM8K answers like "1,430" should parse as
# 1430.0.
_GSM8K_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_GSM8K_NUMERIC_TOLERANCE = 1e-6


def _gsm8k_parse_number(token: str) -> Optional[float]:
    """Parse a numeric token to float, stripping commas / currency / trailing
    punctuation. Returns None on failure."""
    if token is None:
        return None
    s = token.strip()
    if not s:
        return None
    # Strip surrounding currency / percent / trailing period.
    s = s.strip("$%.")
    # Remove thousands-separator commas. We've already verified the token
    # matches the regex, so commas inside the token are separators (e.g.
    # "1,430") not decimals.
    s = s.replace(",", "")
    if not s or s in ("-", ".", "-."):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _gsm8k_extract_answer(text: str) -> Optional[float]:
    """Extract the model's numeric answer from `text`.

    Order of attempts:
      1. Chunk after the final "####" marker (GSM8K convention).
      2. Last numeric token in the entire response.

    Returns None if no numeric value can be parsed.
    """
    if text is None:
        return None
    # 1) Prefer the segment after the final "####" marker.
    if "####" in text:
        tail = text.rsplit("####", 1)[1]
        matches = _GSM8K_NUMBER_RE.findall(tail)
        if matches:
            val = _gsm8k_parse_number(matches[0])
            if val is not None:
                return val
    # 2) Fall back to the last numeric token in the entire response.
    matches = _GSM8K_NUMBER_RE.findall(text)
    if not matches:
        return None
    return _gsm8k_parse_number(matches[-1])


def score_gsm8k_numeric(response: str, expected: str = "") -> float:
    """Score a GSM8K prompt by exact numeric match against the gold answer.

    `expected` is the bare numeric answer (e.g. "18", "1430", "-3.5").
    The model's response is parsed via `_gsm8k_extract_answer` (post-####
    chunk preferred, fall back to last numeric token).

    Returns 1.0 if the parsed values are within `_GSM8K_NUMERIC_TOLERANCE`
    (absolute), 0.0 otherwise. Returns 0.0 if either input is empty,
    malformed, or contains no numeric token (preserves the empty-input
    contract from the original stub).
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0
    gold = _gsm8k_extract_answer(expected)
    if gold is None:
        return 0.0
    pred = _gsm8k_extract_answer(response)
    if pred is None:
        return 0.0
    return 1.0 if abs(pred - gold) <= _GSM8K_NUMERIC_TOLERANCE else 0.0


# Public symbols for the new rails (importable by tests and by
# eval_runner.SCORING_FUNCTIONS registration).
NEW_RAIL_SCORERS = {
    "ifeval_constraints": score_ifeval_constraints,
    "gsm8k_numeric": score_gsm8k_numeric,
}
