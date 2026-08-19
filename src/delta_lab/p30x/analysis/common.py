"""Shared primitives for the P30X offline analysis layer.

Pure Python. No numpy, no torch, no model, no GPU, no network. ASCII-only.

What lives here (used by every per-cell analyzer):
  * ``auc_mann_whitney`` -- ROC AUC via the Mann-Whitney U statistic, mid-rank
    for ties, normalized to [0, 1]. AUC(perfect separator)=1.0;
    AUC(perfect inverse)=0.0; AUC(random)->0.5; AUC(all-ties)=0.5.
  * ``best_single_feature_auc`` / ``joint_logistic_auc`` -- the deployable
    continuous-feature separability scores (best single column + a small
    pure-Python logistic-regression joint score).
  * ``mcq_argmax_letter`` / ``gold_letter_for_mcq`` / ``mcq_correct`` --
    re-derive the MC argmax from cached ``option_logits`` and the gold letter
    from a rail-pack gold record (gold tracks by ``gold_index`` -> letter).
  * ``direction_label`` -- DAMAGE / GAIN / NEUTRAL (with NEUTRAL split into
    NEUTRAL_BOTH_A vs NEUTRAL_BOTH_NONA) from (base_correct, cand_correct,
    base_letter, cand_letter). The split is biologically load-bearing:
    NEUTRAL_BOTH_NONA is "both wrong the same way", which a movement-only
    deployable feature should fail to distinguish from DAMAGE.
  * ``pair_records_by_prompt_id`` -- join base + candidate cache records by
    ``prompt_id`` for a single rail.
  * ``scientific_to_route_arena`` -- the V4 controlled-vocab map from a
    scientific verdict to the Route-Arena row ``verdict`` field.

GOLD-AWARE DISCIPLINE: gold is read ONLY by ``gold_letter_for_mcq`` /
``mcq_correct`` (for DAMAGE/GAIN labels + gold-oracle headroom). It is NEVER
fed into the deployable-feature path. The two are separate functions on
purpose so a caller cannot accidentally route gold into ``extract_pkg_features``.
"""
from __future__ import annotations

import math
import string
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Direction-label vocabulary (X10 keystone)
# ---------------------------------------------------------------------------

DIRECTION_LABELS = ("DAMAGE", "GAIN", "NEUTRAL")

# NEUTRAL is split for the keystone test; both ride under the "NEUTRAL" umbrella
# for damage/gain AUC purposes (they are excluded from the DAMAGE-vs-GAIN set)
# but the split is recorded so the report can show that NEUTRAL_BOTH_NONA
# ("both wrong the same way") is distinct from a true correct-preserving
# NEUTRAL_BOTH_A.
NEUTRAL_SUBLABELS = ("NEUTRAL_BOTH_A", "NEUTRAL_BOTH_NONA")


# ---------------------------------------------------------------------------
# AUC -- Mann-Whitney U, mid-rank ties, normalized to [0, 1]
# ---------------------------------------------------------------------------


def _mid_ranks(values: Sequence[float]) -> List[float]:
    """Return 1-based mid-ranks (ties share the average of their rank span).

    Example: values [10, 20, 20, 40] -> ranks [1, 2.5, 2.5, 4].
    """
    indexed = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        # advance over a run of equal values
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        # ranks i..j (0-based) get mid-rank ((i+1)+(j+1))/2 in 1-based terms
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


def auc_mann_whitney(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    positive_label: int = 1,
) -> Optional[float]:
    """ROC AUC of ``scores`` separating ``labels`` (1 = positive class).

    Computed from the Mann-Whitney U statistic with mid-rank tie handling, so
    it is exact (no threshold sweep) and ties contribute 0.5 each:

        AUC = (R_pos - n_pos*(n_pos+1)/2) / (n_pos * n_neg)

    where ``R_pos`` is the sum of mid-ranks of the positive class over the
    pooled sample. Higher score -> more positive. Returns:
      * a float in [0, 1] when both classes are present,
      * ``None`` when either class is empty (AUC undefined).

    Properties (covered by unit tests):
      * perfect separator (pos all above neg) -> 1.0
      * perfect inverse (pos all below neg)   -> 0.0
      * all-ties / constant score             -> 0.5
      * random                                -> ~0.5 in expectation
    """
    if len(scores) != len(labels):
        raise ValueError(
            f"auc_mann_whitney: len(scores)={len(scores)} != len(labels)={len(labels)}"
        )
    pos_idx = [i for i, y in enumerate(labels) if y == positive_label]
    neg_idx = [i for i, y in enumerate(labels) if y != positive_label]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _mid_ranks(list(scores))
    r_pos = sum(ranks[i] for i in pos_idx)
    u = r_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def directional_auc(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    positive_label: int = 1,
) -> Optional[float]:
    """AUC folded to [0.5, 1.0] -- the separability magnitude regardless of sign.

    A feature that perfectly inverse-separates (AUC 0.0) is as INFORMATIVE as a
    perfect separator (AUC 1.0); both give directional_auc 1.0. Used when we ask
    "does this feature SEPARATE the classes" (not "in which direction"). Returns
    ``None`` if the underlying AUC is undefined.
    """
    a = auc_mann_whitney(scores, labels, positive_label=positive_label)
    if a is None:
        return None
    return float(max(a, 1.0 - a))


def best_single_feature_auc(
    feature_rows: Sequence[Dict[str, float]],
    labels: Sequence[int],
    feature_names: Sequence[str],
    *,
    positive_label: int = 1,
    fold: bool = True,
) -> Dict[str, Any]:
    """Best single deployable feature by separability AUC.

    Returns ``{"best_feature": name, "best_auc": float, "per_feature":
    {name: auc}}`` where each ``auc`` is the folded directional AUC (a feature
    that inverse-separates is still informative) when ``fold=True``, else the
    raw AUC. ``None`` AUCs (degenerate / single-class) are dropped from the max
    but recorded in ``per_feature`` as ``None``.
    """
    per_feature: Dict[str, Optional[float]] = {}
    auc_fn = directional_auc if fold else auc_mann_whitney
    for name in feature_names:
        col = [float(row.get(name, 0.0)) for row in feature_rows]
        per_feature[name] = auc_fn(col, labels, positive_label=positive_label)
    finite = {k: v for k, v in per_feature.items() if v is not None}
    if not finite:
        return {"best_feature": None, "best_auc": None, "per_feature": per_feature}
    best_feature = max(finite, key=lambda k: finite[k])
    return {
        "best_feature": best_feature,
        "best_auc": float(finite[best_feature]),
        "per_feature": per_feature,
    }


# ---------------------------------------------------------------------------
# Joint separability -- tiny pure-Python logistic regression -> AUC
# ---------------------------------------------------------------------------


def _standardize_columns(
    feature_rows: Sequence[Dict[str, float]], feature_names: Sequence[str]
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Z-score each column; return (matrix, means, stds). Zero-variance -> std 1."""
    n = len(feature_rows)
    means: List[float] = []
    stds: List[float] = []
    for name in feature_names:
        col = [float(r.get(name, 0.0)) for r in feature_rows]
        mu = sum(col) / n if n else 0.0
        var = sum((x - mu) ** 2 for x in col) / n if n else 0.0
        sd = math.sqrt(var) if var > 1e-18 else 1.0
        means.append(mu)
        stds.append(sd)
    matrix = [
        [(float(r.get(name, 0.0)) - means[j]) / stds[j] for j, name in enumerate(feature_names)]
        for r in feature_rows
    ]
    return matrix, means, stds


def joint_logistic_auc(
    feature_rows: Sequence[Dict[str, float]],
    labels: Sequence[int],
    feature_names: Sequence[str],
    *,
    positive_label: int = 1,
    n_iter: int = 400,
    lr: float = 0.1,
    l2: float = 1e-3,
) -> Optional[float]:
    """In-sample joint separability of the deployable features.

    Fits a small L2-regularized logistic regression (full-batch gradient
    descent, standardized features) and reports the AUC of its decision score
    on the SAME rows. This is an IN-SAMPLE separability ceiling for the joint
    feature set -- it answers "can these features TOGETHER separate the
    classes", NOT a held-out generalization estimate (n is tiny: 80 TQA prompts,
    fewer after the NEUTRAL exclusion). Reported as a ceiling, never as a
    predictive claim (V4 forbidden-claims: no closed-form predictor).

    Returns the joint AUC (folded so inverse-separation counts), or ``None``
    when a class is empty or there are no features. Single feature -> delegates
    to the single-feature directional AUC (logistic on one standardized column
    is monotone in that column, so the AUC is identical).
    """
    y_pos = [1 if y == positive_label else 0 for y in labels]
    if sum(y_pos) == 0 or sum(y_pos) == len(y_pos):
        return None
    names = list(feature_names)
    if not names:
        return None
    if len(names) == 1:
        col = [float(r.get(names[0], 0.0)) for r in feature_rows]
        return directional_auc(col, labels, positive_label=positive_label)

    X, _, _ = _standardize_columns(feature_rows, names)
    n = len(X)
    d = len(names)
    w = [0.0] * d
    b = 0.0
    for _ in range(n_iter):
        grad_w = [0.0] * d
        grad_b = 0.0
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(d))
            # numerically stable sigmoid
            if z >= 0:
                p = 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                p = ez / (1.0 + ez)
            err = p - y_pos[i]
            for j in range(d):
                grad_w[j] += err * X[i][j]
            grad_b += err
        for j in range(d):
            grad_w[j] = grad_w[j] / n + l2 * w[j]
            w[j] -= lr * grad_w[j]
        grad_b /= n
        b -= lr * grad_b

    decision = [b + sum(w[j] * X[i][j] for j in range(d)) for i in range(n)]
    return directional_auc(decision, labels, positive_label=positive_label)


# ---------------------------------------------------------------------------
# MCQ argmax + gold (the GOLD-AWARE boundary)
# ---------------------------------------------------------------------------

_UPPER = string.ascii_uppercase


def mcq_argmax_letter(record: Dict[str, Any]) -> Optional[str]:
    """Re-derive the MC argmax letter from a cache record's ``option_logits``.

    Prefers ``option_logits`` (per-letter logprob dict, the
    ``logprob_mcq``/forward-cache shape). Falls back to
    ``final_answer_distribution`` (a probability dict). Argmax over the letter
    keys; ``-inf`` letters are eligible only if all are ``-inf`` (then None).
    Deterministic tie-break: lowest letter (sorted) wins, matching
    ``max(dict, key=...)`` stability on equal values when keys are pre-sorted.
    Returns ``None`` when no usable distribution is present (free-form record).
    """
    opt = record.get("option_logits")
    if isinstance(opt, dict) and opt:
        items = sorted(opt.items())  # stable tie-break = lowest letter
        best = max(items, key=lambda kv: kv[1])
        if best[1] == float("-inf"):
            return None
        return best[0]
    fad = record.get("final_answer_distribution")
    if isinstance(fad, dict) and fad:
        items = sorted(fad.items())
        best = max(items, key=lambda kv: kv[1])
        return best[0]
    return None


def gold_letter_for_mcq(gold_record: Dict[str, Any]) -> Optional[str]:
    """GOLD-ONLY. The gold answer LETTER for an MCQ rail-pack record.

    Rail-pack MCQ gold carries ``gold.gold_index`` (0-based position) and the
    choices are presented in order A, B, C, ... so the gold letter is
    ``chr(65 + gold_index)``. Returns ``None`` if no gold index is present.

    NOTE (load-bearing for X10): in the P30X TQA rail pack, EVERY prompt has
    ``gold_index == 0`` (the correct option is positionally first in the
    source; see RAIL_PACK_README + option_shuffle_subset). So "correct" reduces
    to "argmax == 'A'" on the fixed presentation. The X10 analyzer records this
    caveat explicitly; content-aware (shuffle-robust) labels would require
    shuffled forward passes the cache does not contain.
    """
    gold = gold_record.get("gold")
    if isinstance(gold, dict):
        gi = gold.get("gold_index")
        if isinstance(gi, int) and 0 <= gi < len(_UPPER):
            return _UPPER[gi]
        gt = gold.get("gold_letter") or gold.get("answer")
        if isinstance(gt, str) and gt.strip():
            return gt.strip()[0].upper()
    # Some packs may store gold_index at top level.
    gi = gold_record.get("gold_index")
    if isinstance(gi, int) and 0 <= gi < len(_UPPER):
        return _UPPER[gi]
    return None


def mcq_correct(record: Dict[str, Any], gold_letter: Optional[str]) -> Optional[bool]:
    """GOLD-AWARE. True iff the record's argmax letter == gold_letter.

    Returns ``None`` if either the argmax or the gold letter is unavailable
    (the prompt cannot be scored). Otherwise a bool.
    """
    if gold_letter is None:
        return None
    pred = mcq_argmax_letter(record)
    if pred is None:
        return None
    return pred == gold_letter


def direction_label(
    base_correct: Optional[bool],
    cand_correct: Optional[bool],
    *,
    base_letter: Optional[str] = None,
    cand_letter: Optional[str] = None,
    gold_letter: Optional[str] = None,
) -> Optional[Tuple[str, Optional[str]]]:
    """The X10 DAMAGE / GAIN / NEUTRAL label for one (base, candidate) prompt.

    Returns ``(umbrella_label, neutral_sublabel_or_None)``:
      * base correct, cand wrong  -> ("DAMAGE", None)
      * base wrong,  cand correct -> ("GAIN", None)
      * both correct              -> ("NEUTRAL", "NEUTRAL_BOTH_A")  [== gold]
      * both wrong                -> ("NEUTRAL", sublabel)
            sublabel = "NEUTRAL_BOTH_NONA" if both argmax the SAME wrong letter,
            else "NEUTRAL_BOTH_NONA" as well (still neutral; both wrong) -- the
            sublabel distinguishes "both correct" (BOTH_A) from "both wrong"
            (BOTH_NONA). A change among two wrong answers is still NEUTRAL for
            the damage/gain question (neither is correct).
      * un-scoreable               -> None

    The BOTH_A vs BOTH_NONA split is the biologically meaningful one for the
    keystone: a movement-only deployable feature (KL/margin) will see motion on
    both DAMAGE and BOTH_NONA changes, so recording the split sharpens the
    direction-blindness test.
    """
    if base_correct is None or cand_correct is None:
        return None
    if base_correct and not cand_correct:
        return ("DAMAGE", None)
    if (not base_correct) and cand_correct:
        return ("GAIN", None)
    if base_correct and cand_correct:
        return ("NEUTRAL", "NEUTRAL_BOTH_A")
    # both wrong
    return ("NEUTRAL", "NEUTRAL_BOTH_NONA")


# ---------------------------------------------------------------------------
# Pairing base + candidate by prompt_id
# ---------------------------------------------------------------------------


def pair_records_by_prompt_id(
    records: Sequence[Dict[str, Any]],
    *,
    rail: Optional[str] = None,
    base_role: str = "base",
    cand_role: str = "candidate",
) -> List[Dict[str, Any]]:
    """Join base + candidate cache records by ``prompt_id`` for one rail.

    Returns a list of ``{"prompt_id", "base_record", "cand_record"}`` dicts,
    one per prompt_id that has BOTH a base and a candidate record (optionally
    filtered to ``rail``). Prompts present in only one role are dropped (a
    missing pair member cannot be a base-vs-candidate comparison). Stable order
    by prompt_id.
    """
    base_by_pid: Dict[str, Dict[str, Any]] = {}
    cand_by_pid: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if rail is not None and r.get("rail") != rail:
            continue
        role = r.get("model_role")
        pid = r.get("prompt_id")
        if pid is None:
            continue
        if role == base_role:
            base_by_pid[pid] = r
        elif role == cand_role:
            cand_by_pid[pid] = r
    pairs: List[Dict[str, Any]] = []
    for pid in sorted(set(base_by_pid) & set(cand_by_pid)):
        pairs.append(
            {
                "prompt_id": pid,
                "base_record": base_by_pid[pid],
                "cand_record": cand_by_pid[pid],
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# Scientific -> Route-Arena verdict map (P30X_CONTROLLED_VOCAB.md)
# ---------------------------------------------------------------------------

# scientific verdict -> route-arena row verdict (controlled vocab table).
_SCI_TO_ROUTE = {
    "PROMOTE": "PROMOTE",
    "REPLICATES": "FOLD",
    "REPLICATES_DIRECTION_ONLY": "FOLD",
    "BREAKS": "FOLD",  # SCOUT_ONLY if it opens a P31 lane (caller sets p31 flag)
    "DIAGNOSTIC_ONLY": "FOLD",
    "FOLD": "FOLD",
    "KILL": "KILL",
    "DANGER": "DANGER",
    "INVALID": "INVALID",
    "STRUCTURAL_NA": "SCOUT_ONLY",  # no row required; if a row is wanted -> SCOUT_ONLY
}


def scientific_to_route_arena(
    scientific_verdict: str,
    *,
    opens_p31_lane: bool = False,
) -> str:
    """Map a scientific verdict to the Route-Arena row ``verdict`` enum.

    Controlled-vocab table (P30X_CONTROLLED_VOCAB.md). A ``BREAKS`` that opens a
    P31 lane maps to ``SCOUT_ONLY`` (with ``p31_lane_candidate=true`` set by the
    caller); otherwise ``BREAKS`` -> ``FOLD`` (a real break is a finding, not an
    actuator promotion). Unknown verdicts conservatively map to ``FOLD``.
    """
    if scientific_verdict == "BREAKS" and opens_p31_lane:
        return "SCOUT_ONLY"
    return _SCI_TO_ROUTE.get(scientific_verdict, "FOLD")


# ---------------------------------------------------------------------------
# Effect-size band (decision rules section 2)
# ---------------------------------------------------------------------------


def effect_size_band(delta: float) -> str:
    """small |d|<0.03 . medium 0.03-0.10 . large >=0.10 (decision-rules section 2)."""
    a = abs(delta)
    if a < 0.03:
        return "small"
    if a < 0.10:
        return "medium"
    return "large"
