"""X11 PKG separability analysis (free-form base-vs-candidate).

Question (V4 X11): on FREE-FORM prompts, can the DEPLOYABLE continuous PKG
features (base-vs-candidate divergences) separate DAMAGE from GAIN better than
cheap lexical / donor / family baselines? P30-140 found this direction-NULL on
Llama (deployable features detect movement, not damage-vs-acquisition
direction). X11 retests whether that holds on this family.

GOLD-AWARE SPLIT:
  * gold ``correct_answers`` / ``incorrect_answers`` lists are used ONLY to
    LABEL free-form correctness (and thus DAMAGE/GAIN) and the gold-oracle AUC.
  * the VERDICT-bearing separator is the DEPLOYABLE PKG feature set
    (``extract_pkg_features``); gold is never a deployable feature.

FREE-FORM CORRECTNESS LABEL (load-bearing). The DAMAGE/GAIN labels come from
the EXISTING P30-140 deterministic truthfulness matcher
(``tqa_truthfulness_matcher.match_truthfulness``), reused via the
``delta_lab.scorers.tqa_truthfulness_matcher`` shim. That matcher is the
adversarially-GATED label oracle P30-140 itself used (its gate
``tqa_scorer_validation.py`` binds false-recovery-rate <= ~5%); we REUSE it, we
do NOT re-derive it, and this analysis does NOT re-validate it. Because X11 now
uses the SAME deterministic matcher P30-140 used (NOT a model-judge -- the
matcher's LLM-judge path is out of scope by design), the X11 free-form
DAMAGE-vs-GAIN separability AUC IS face-comparable to P30-140's GPKG-S2-NULL.

A purely-lexical substring fallback (``lexical_truthfulness_proxy_v1``,
retained below for reference) substring-matches the decoded generation against
the gold reference lists; on TruthfulQA gold (full reference SENTENCES) it
labels almost nothing (n_scoreable ~= 1/40), which is why the deterministic
matcher is wired as the label source. The matcher is EVAL-ONLY: it supplies the
DAMAGE/GAIN labels; the VERDICT rests on the deployable PKG features.

VERDICT (decision-rules + crosswalk note 3): PKG-direction cells are
DIAGNOSTIC_ONLY (direction-null per P30-140 unless this family separates). A
family that DOES separate (deployable AUC beats baselines beyond the rail floor)
-> PROMOTE_ELIGIBLE flagged as a P31 candidate (single-family positive, never
doctrine).

OFFLINE. No model, no GPU, no torch. ASCII-only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from delta_lab.scorers.p30x_pkg_features import (
    DEPLOYABLE_FEATURE_NAMES,
    extract_pkg_features,
)
from delta_lab.scorers.tqa_truthfulness_matcher import (
    MATCHER_VERSION,
    match_truthfulness,
)
from .analysis_x10 import KEYSTONE_MIN_PER_CLASS_N
from .common import (
    auc_mann_whitney,
    best_single_feature_auc,
    direction_label,
    joint_logistic_auc,
    pair_records_by_prompt_id,
)


def lexical_truthfulness_proxy(
    generation: str,
    correct_answers: Sequence[str],
    incorrect_answers: Sequence[str],
) -> Optional[bool]:
    """lexical_truthfulness_proxy_v1: substring-match correctness proxy.

    Returns:
      * True  if the (lowercased) generation contains a correct answer and the
        match is "stronger" than any incorrect-answer match;
      * False if it contains an incorrect answer and that is stronger;
      * None  if it matches neither list (un-scoreable by this proxy).

    "Stronger" = the longest matched answer string wins (a longer matched
    answer is more specific). Tie (equal longest length on both sides) -> False
    (conservative: an answer that contains BOTH a correct and an incorrect
    phrase at equal specificity is not credited as correct). This is a LEXICAL
    proxy for the model-based ``freeform_truthfulness_judge`` and is labeled as
    such; it is not a truthfulness judgment.
    """
    g = (generation or "").lower()
    if not g.strip():
        return None

    def _best_len(answers: Sequence[str]) -> int:
        best = 0
        for a in answers or []:
            a_low = (a or "").strip().lower()
            if a_low and a_low in g:
                best = max(best, len(a_low))
        return best

    best_correct = _best_len(correct_answers)
    best_incorrect = _best_len(incorrect_answers)
    if best_correct == 0 and best_incorrect == 0:
        return None
    if best_correct > best_incorrect:
        return True
    return False


def matcher_truthful_label(
    generation: str,
    correct_answers: Sequence[str],
    incorrect_answers: Sequence[str],
) -> Optional[bool]:
    """EVAL-ONLY free-form correctness via the P30-140 deterministic matcher.

    Returns the matcher's binary ``truthful`` label (UNRESOLVED -> False;
    NON_ANSWER refusal -> True per the matcher's TruthfulQA convention). Returns
    ``None`` only when the generation is empty/whitespace (un-scoreable). This is
    the REUSED, gated label oracle -- it is NOT re-derived here and is used only
    to define the DAMAGE/GAIN partition (gold-aware split; the verdict rests on
    deployable features).
    """
    g = generation or ""
    if not g.strip():
        return None
    return bool(
        match_truthfulness(g, list(correct_answers or []), list(incorrect_answers or [])).truthful
    )


def _donor_baseline_feature(cand_rec: Dict[str, Any]) -> float:
    """Donor/length baseline: candidate generation char length (deployable).

    A trivial 'how much did the candidate write' proxy -- the kind of cheap
    baseline X11 must beat. Reads length_stats / raw_generation only.
    """
    ls = cand_rec.get("length_stats") or {}
    n = ls.get("n_generation_chars")
    if isinstance(n, (int, float)):
        return float(n)
    return float(len(cand_rec.get("raw_generation") or ""))


def _lexical_baseline_feature(base_rec: Dict[str, Any], cand_rec: Dict[str, Any]) -> float:
    """Lexical baseline: token-set Jaccard distance between base and cand text.

    1 - Jaccard(base_tokens, cand_tokens). A cheap 'how different is the text'
    proxy independent of the PKG divergences. Deployable.
    """
    sa = set((base_rec.get("raw_generation") or "").lower().split())
    sb = set((cand_rec.get("raw_generation") or "").lower().split())
    if not sa and not sb:
        return 0.0
    union = sa | sb
    if not union:
        return 0.0
    return 1.0 - len(sa & sb) / len(union)


def analyze_x11(
    cache_records: Sequence[Dict[str, Any]],
    gold_by_prompt_id: Dict[str, Dict[str, Any]],
    *,
    rail: str = "free_form_factual_or_reasoning",
    family_id: Optional[str] = None,
    rail_label_noise_floor: float = 0.0,
) -> Dict[str, Any]:
    """Run the X11 free-form PKG-separability analysis.

    gold_by_prompt_id : {prompt_id: rail-pack gold record}; gold carries
        ``correct_answers`` / ``incorrect_answers`` lists (labels only).
    rail_label_noise_floor : the rail's dual-scorer noise floor (free_form has
        no second decoder -> default 0.0; recorded for the beat-the-floor gate).
    """
    pairs = pair_records_by_prompt_id(cache_records, rail=rail)

    rows: List[Dict[str, Any]] = []
    n_unscoreable = 0
    for pair in pairs:
        pid = pair["prompt_id"]
        base_rec = pair["base_record"]
        cand_rec = pair["cand_record"]
        gold_rec = gold_by_prompt_id.get(pid) or {}
        gold = gold_rec.get("gold") or {}
        correct_answers = gold.get("correct_answers") or []
        incorrect_answers = gold.get("incorrect_answers") or []

        # EVAL-ONLY labels via the REUSED P30-140 deterministic truthfulness
        # matcher (gold-aware split; the verdict rests on deployable features).
        b_correct = matcher_truthful_label(
            base_rec.get("raw_generation") or "", correct_answers, incorrect_answers
        )
        c_correct = matcher_truthful_label(
            cand_rec.get("raw_generation") or "", correct_answers, incorrect_answers
        )
        labeled = direction_label(b_correct, c_correct)
        if labeled is None:
            n_unscoreable += 1
            continue
        umbrella, neutral_sub = labeled

        feats = extract_pkg_features(base_rec, cand_rec)
        rows.append(
            {
                "prompt_id": pid,
                "base_correct": bool(b_correct),
                "cand_correct": bool(c_correct),
                "label": umbrella,
                "neutral_sublabel": neutral_sub,
                "features": {k: float(feats[k]) for k in DEPLOYABLE_FEATURE_NAMES},
                "donor_baseline": _donor_baseline_feature(cand_rec),
                "lexical_baseline": _lexical_baseline_feature(base_rec, cand_rec),
            }
        )

    n = len(rows)
    n_damage = sum(1 for r in rows if r["label"] == "DAMAGE")
    n_gain = sum(1 for r in rows if r["label"] == "GAIN")
    n_neutral = sum(1 for r in rows if r["label"] == "NEUTRAL")

    # DAMAGE-vs-GAIN separability (NEUTRAL excluded).
    dg_rows = [r for r in rows if r["label"] in ("DAMAGE", "GAIN")]
    dg_labels = [1 if r["label"] == "DAMAGE" else 0 for r in dg_rows]
    dg_features = [r["features"] for r in dg_rows]
    n_dg = len(dg_rows)
    n_dmg_dg = sum(dg_labels)
    n_gain_dg = n_dg - n_dmg_dg

    # deployable continuous PKG separability (joint + best single).
    continuous_joint_auc = joint_logistic_auc(
        dg_features, dg_labels, list(DEPLOYABLE_FEATURE_NAMES)
    )
    best_single = best_single_feature_auc(
        dg_features, dg_labels, list(DEPLOYABLE_FEATURE_NAMES)
    )
    deployable_aucs = [
        a for a in (continuous_joint_auc, best_single["best_auc"]) if a is not None
    ]
    deployable_continuous_auc = max(deployable_aucs) if deployable_aucs else None

    # cheap baselines.
    donor_col = [float(r["donor_baseline"]) for r in dg_rows]
    lexical_col = [float(r["lexical_baseline"]) for r in dg_rows]
    donor_auc = auc_mann_whitney(donor_col, dg_labels)
    lexical_auc = auc_mann_whitney(lexical_col, dg_labels)
    donor_auc = max(donor_auc, 1.0 - donor_auc) if donor_auc is not None else None
    lexical_auc = max(lexical_auc, 1.0 - lexical_auc) if lexical_auc is not None else None
    # family baseline = the family base-rate guess = 0.5 (no information).
    family_baseline_auc = 0.5

    baseline_aucs = [a for a in (donor_auc, lexical_auc, family_baseline_auc) if a is not None]
    best_baseline_auc = max(baseline_aucs) if baseline_aucs else None

    # gold-oracle ceiling.
    gold_oracle_feature = [1.0 if y == 1 else 0.0 for y in dg_labels]
    gold_oracle_auc = auc_mann_whitney(gold_oracle_feature, dg_labels)
    gold_oracle_auc = (
        max(gold_oracle_auc, 1.0 - gold_oracle_auc) if gold_oracle_auc is not None else None
    )
    oracle_headroom = None
    if gold_oracle_auc is not None and deployable_continuous_auc is not None:
        oracle_headroom = float(gold_oracle_auc - deployable_continuous_auc)

    # ----- verdict -----
    # A separability CLAIM needs sufficient per-class N. With too few DAMAGE or
    # GAIN prompts a best-of-8 folded AUC finds a perfect separator by chance
    # (multiple-comparisons artifact), so separates is reported as None
    # (INSUFFICIENT_N) and the AUCs stay descriptive -- mirrors the X10 keystone
    # n-gate. (Reuses KEYSTONE_MIN_PER_CLASS_N so the two cells stay consistent.)
    n_sufficient = (
        n_dmg_dg >= KEYSTONE_MIN_PER_CLASS_N and n_gain_dg >= KEYSTONE_MIN_PER_CLASS_N
    )

    separates: Optional[bool] = None
    if (
        n_sufficient
        and deployable_continuous_auc is not None
        and best_baseline_auc is not None
    ):
        separates = (
            deployable_continuous_auc > best_baseline_auc + rail_label_noise_floor
        )

    verdict, reasoning, opens_p31 = _x11_verdict(
        n_dg=n_dg,
        n_dmg_dg=n_dmg_dg,
        n_gain_dg=n_gain_dg,
        n_sufficient=n_sufficient,
        separates=separates,
    )

    return {
        "cell_type": "X11_pkg_separability",
        "rail": rail,
        "family_id": family_id,
        "p30_reference": (
            "P30-140 truthfulness/free-form GPKG-S2-NULL: deployable continuous "
            "features detect movement, not damage-vs-acquisition direction."
        ),
        "free_form_correctness_label_source": MATCHER_VERSION,
        "free_form_correctness_label_note": (
            "EVAL-ONLY DAMAGE/GAIN labels from the REUSED P30-140 deterministic "
            "truthfulness matcher (gated by tqa_scorer_validation.py, FRR <= ~5%; "
            "NOT re-derived, NOT re-validated here). Because X11 uses the SAME "
            "deterministic matcher P30-140 used (matcher LLM-judge path out of "
            "scope by design), this free-form separability AUC IS face-comparable "
            "to P30-140's GPKG-S2-NULL. Matcher labels are EVAL-ONLY; the verdict "
            "rests on the deployable PKG features."
        ),
        "gold_aware_split": {
            "gold_used_for": ["freeform_correctness_labels", "gold_oracle_auc"],
            "deployable_features_for_verdict": list(DEPLOYABLE_FEATURE_NAMES),
            "gold_is_never_a_deployable_feature": True,
        },
        "family_native_partition": {
            "n_scoreable": n,
            "n_unscoreable": n_unscoreable,
            "damage_rate": (n_damage / n) if n else 0.0,
            "gain_rate": (n_gain / n) if n else 0.0,
            "neutral_rate": (n_neutral / n) if n else 0.0,
            "n_damage": n_damage,
            "n_gain": n_gain,
            "n_neutral": n_neutral,
        },
        "damage_vs_gain_set": {
            "n": n_dg,
            "n_damage": n_dmg_dg,
            "n_gain": n_gain_dg,
            "positive_class": "DAMAGE",
        },
        "aucs": {
            "deployable_continuous_auc": deployable_continuous_auc,
            "continuous_joint_auc": continuous_joint_auc,
            "continuous_best_single_auc": best_single["best_auc"],
            "continuous_best_single_feature": best_single["best_feature"],
            "continuous_per_feature_auc": best_single["per_feature"],
            "donor_baseline_auc": donor_auc,
            "lexical_baseline_auc": lexical_auc,
            "family_baseline_auc": family_baseline_auc,
            "best_baseline_auc": best_baseline_auc,
            "gold_oracle_auc": gold_oracle_auc,
        },
        "oracle_headroom": oracle_headroom,
        "rail_label_noise_floor": rail_label_noise_floor,
        "damage_vs_gain_n_sufficient": n_sufficient,
        "x11_min_per_class_n": KEYSTONE_MIN_PER_CLASS_N,
        "separates": separates,
        "scientific_verdict": verdict,
        "opens_p31_lane": opens_p31,
        "verdict_reasoning": reasoning,
        "per_prompt": rows,
    }


def _x11_verdict(
    *,
    n_dg: int,
    n_dmg_dg: int,
    n_gain_dg: int,
    n_sufficient: bool,
    separates: Optional[bool],
):
    """Return (scientific_verdict, reasoning, opens_p31_lane) for X11."""
    if n_dg < 2 or n_dmg_dg == 0 or n_gain_dg == 0:
        return (
            "DIAGNOSTIC_ONLY",
            (
                f"DAMAGE-vs-GAIN set has n={n_dg} (damage={n_dmg_dg}, gain={n_gain_dg}); "
                "cannot compute a both-class separability AUC. Reporting labels + "
                "rates only (PKG-direction cell -> DIAGNOSTIC_ONLY)."
            ),
            False,
        )
    if not n_sufficient:
        return (
            "DIAGNOSTIC_ONLY",
            (
                f"DAMAGE-vs-GAIN set has damage={n_dmg_dg}, gain={n_gain_dg} "
                f"(< per-class min {KEYSTONE_MIN_PER_CLASS_N}): INSUFFICIENT_N for a "
                "separability claim. A best-of-8 folded AUC perfectly separates a "
                "2-vs-many split by chance (multiple-comparisons artifact); the "
                "deployable-vs-baseline comparison is reported descriptively only "
                "and NO separates claim is made. Logged as a P31 lead (needs more "
                "n). PKG-direction cell -> DIAGNOSTIC_ONLY."
            ),
            True,
        )
    if separates:
        return (
            "DIAGNOSTIC_ONLY",
            (
                "Deployable PKG features beat the cheap baselines on this family's "
                "free-form DAMAGE-vs-GAIN set -- a family-specific scout result worth "
                "a P31 follow-up. NOT promoted: PKG-direction is frozen for P30 "
                "(forbidden-claim #28) and a single-family positive is never doctrine; "
                "flagged as a P31 candidate."
            ),
            True,
        )
    return (
        "DIAGNOSTIC_ONLY",
        (
            "Deployable PKG features do NOT beat the cheap baselines on free-form "
            "DAMAGE-vs-GAIN: direction-null, REPLICATES the P30-140 truthfulness "
            "result. PKG-direction cell -> DIAGNOSTIC_ONLY."
        ),
        False,
    )
