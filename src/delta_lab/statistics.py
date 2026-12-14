"""Statistical test functions for R9 AstroSage validation.

Provides confidence intervals and significance tests for D+ recovery
analysis in Phase 2 candidate evaluation.

Functions:
    wilson_ci          -- Wilson score confidence interval for binomial proportion
    jeffreys_ci        -- Jeffreys prior (Beta(0.5,0.5)) confidence interval
    mcnemar_test       -- McNemar's test for paired binary outcomes
    mcnemar_from_scores -- Convenience wrapper computing contingency table from score dicts
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

# ---------------------------------------------------------------------------
# scipy availability: used for z-scores, beta quantiles, chi2 survival.
# Falls back gracefully where possible; see per-function docs.
# ---------------------------------------------------------------------------

try:
    from scipy.stats import beta as _beta_dist
    from scipy.stats import binomtest as _binomtest
    from scipy.stats import chi2 as _chi2_dist
    from scipy.stats import norm as _norm_dist
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Fallback z-table for common confidence levels (used when scipy missing)
# ---------------------------------------------------------------------------

_Z_TABLE: Dict[float, float] = {
    0.90: 1.6448536269514729,
    0.95: 1.959963984540054,
    0.99: 2.5758293035489004,
}


# ---------------------------------------------------------------------------
# wilson_ci
# ---------------------------------------------------------------------------

def wilson_ci(
    successes: int,
    trials: int,
    confidence: float = 0.90,
) -> Tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Parameters
    ----------
    successes : int
        Number of observed successes.
    trials : int
        Total number of trials.
    confidence : float
        Confidence level (default 0.90).

    Returns
    -------
    (lower, upper) : Tuple[float, float]
        Lower and upper bounds of the confidence interval, clamped
        to [0.0, 1.0].

    Notes
    -----
    If scipy is unavailable, falls back to a z-table lookup for the
    three most common confidence levels (0.90, 0.95, 0.99). For other
    confidence levels without scipy, raises ``ValueError``.
    """
    if trials <= 0:
        return (0.0, 0.0)

    p_hat = successes / trials

    # z-score
    if _HAS_SCIPY:
        z = _norm_dist.ppf(1.0 - (1.0 - confidence) / 2.0)
    else:
        z = _Z_TABLE.get(confidence)
        if z is None:
            raise ValueError(
                f"scipy unavailable and confidence={confidence} not in "
                f"z-table (supported without scipy: {sorted(_Z_TABLE)})"
            )

    z2 = z * z
    n = trials
    denominator = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denominator
    margin = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denominator

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return (lower, upper)


# ---------------------------------------------------------------------------
# jeffreys_ci
# ---------------------------------------------------------------------------

def jeffreys_ci(
    successes: int,
    trials: int,
    confidence: float = 0.90,
) -> Tuple[float, float]:
    """Jeffreys prior confidence interval (Beta(0.5, 0.5) prior).

    Parameters
    ----------
    successes : int
        Number of observed successes.
    trials : int
        Total number of trials.
    confidence : float
        Confidence level (default 0.90).

    Returns
    -------
    (lower, upper) : Tuple[float, float]
        Lower and upper bounds of the confidence interval.

    Raises
    ------
    ImportError
        If scipy is not installed. Jeffreys interval requires
        ``scipy.stats.beta.ppf`` and has no closed-form fallback.
    """
    if not _HAS_SCIPY:
        raise ImportError(
            "scipy is required for Jeffreys confidence interval "
            "(scipy.stats.beta.ppf has no closed-form fallback)"
        )

    if trials <= 0:
        return (0.0, 0.0)

    alpha = (1.0 - confidence) / 2.0
    a = successes + 0.5
    b = (trials - successes) + 0.5

    lower = 0.0 if successes == 0 else float(_beta_dist.ppf(alpha, a, b))
    upper = 1.0 if successes == trials else float(_beta_dist.ppf(1.0 - alpha, a, b))

    return (lower, upper)


# ---------------------------------------------------------------------------
# mcnemar_test
# ---------------------------------------------------------------------------

def mcnemar_test(
    a: int,
    b: int,
    c: int,
    d: int,
) -> Dict[str, Any]:
    """McNemar's exact test for paired binary outcomes.

    Used to test whether a candidate model differs significantly from a
    base/control on the same prompt set.

    Parameters
    ----------
    a : int
        Both correct (B+).
    b : int
        Candidate correct, other wrong (D+ recovered).
    c : int
        Candidate wrong, other correct (D- inherited).
    d : int
        Both wrong.

    Returns
    -------
    dict with keys:
        b, c           -- discordant cell counts
        chi2           -- McNemar chi2 statistic: (b - c)^2 / (b + c)
        p_value        -- exact two-sided binomial on the discordant pairs
        significant_0.05 -- p_value < 0.05
        significant_0.10 -- p_value < 0.10
        direction      -- "candidate_better" | "other_better" | "tied"

    Notes
    -----
    ``chi2`` is the uncorrected statistic ``(b - c)^2 / (b + c)`` and is
    reported for reference only. v2.0.0 derived ``p_value`` from it.
    """
    discordant = b + c

    if discordant == 0:
        return {
            "b": b,
            "c": c,
            "chi2": 0.0,
            "p_value": 1.0,
            "significant_0.05": False,
            "significant_0.10": False,
            "direction": "tied",
        }

    chi2 = float((b - c) ** 2) / float(discordant)

    k = min(b, c)
    if _HAS_SCIPY:
        p_value = float(_binomtest(k, discordant, 0.5, alternative="two-sided").pvalue)
    else:
        # Exact two-sided binomial p-value for symmetric p=0.5 without scipy.
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1))
        p_value = min(1.0, 2.0 * tail / (2 ** discordant))
    sig_05 = p_value < 0.05
    sig_10 = p_value < 0.10

    if b > c:
        direction = "candidate_better"
    elif c > b:
        direction = "other_better"
    else:
        direction = "tied"

    return {
        "b": b,
        "c": c,
        "chi2": chi2,
        "p_value": p_value,
        "significant_0.05": sig_05,
        "significant_0.10": sig_10,
        "direction": direction,
    }


# ---------------------------------------------------------------------------
# mcnemar_from_scores
# ---------------------------------------------------------------------------

def mcnemar_from_scores(
    candidate_scores: Dict[str, float],
    other_scores: Dict[str, float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute McNemar's test from per-prompt score dictionaries.

    Only prompts present in **both** dicts are used (intersection), because
    McNemar's is a paired test -- including unpaired prompts would violate
    the pairing assumption.

    Parameters
    ----------
    candidate_scores : dict
        ``{prompt_id: score}`` for the candidate model.
    other_scores : dict
        ``{prompt_id: score}`` for the comparison model.
    threshold : float
        Score >= threshold counts as correct.

    Returns
    -------
    dict -- same as ``mcnemar_test`` output.
    """
    shared = set(candidate_scores) & set(other_scores)

    a = b = c = d = 0
    for pid in shared:
        cand_pass = candidate_scores[pid] >= threshold
        other_pass = other_scores[pid] >= threshold
        if cand_pass and other_pass:
            a += 1
        elif cand_pass and not other_pass:
            b += 1
        elif not cand_pass and other_pass:
            c += 1
        else:
            d += 1

    return mcnemar_test(a, b, c, d)
