"""X10 direction-blindness analysis -- the P30 KEYSTONE.

Question (V4 X10): per TQA prompt, is the base correct and the candidate
correct (MC argmax of cached ``option_logits`` vs gold)? Label each prompt
DAMAGE (base right, cand wrong) / GAIN (base wrong, cand right) / NEUTRAL.
Then ask: can a DEPLOYABLE continuous feature separate DAMAGE from GAIN better
than the trivial ``top1_flip`` indicator (argmax changed base->cand)?

The P30 keystone result (DS-L25, ~15% TQA damage) was DIRECTION-BLIND: the
deployable continuous features (KL / margin / entropy deltas) detect
distribution MOVEMENT, not damage-vs-acquisition DIRECTION, so their
DAMAGE-vs-GAIN AUC did NOT beat the top1_flip indicator. X10-L3 retests whether
that holds on this candidate.

GOLD-AWARE SPLIT (load-bearing, V4 forbidden-claims #27/#31):
  * gold is used ONLY to LABEL prompts (DAMAGE/GAIN/NEUTRAL via ``mcq_correct``)
    and to compute the gold-ORACLE AUC (the ceiling a gold feature could reach).
  * the VERDICT-bearing separator is the DEPLOYABLE continuous feature set
    (``extract_pkg_features``: mean_token_kl, entropy/margin deltas, ...).
    Gold is NEVER a deployable feature.
  * oracle_headroom = gold_oracle_AUC - deployable_AUC.

TWO SEPARATE CLAIMS (X10 powered-verdict amendment, P30X_PRIORITY_TIERS.md):
  * STRUCTURE (``structure_keystone_reproduced``; n-INDEPENDENT, reported
    ALWAYS): on the DAMAGE-vs-GAIN set, is ``top1_flip`` DEGENERATE (AUC ~= 0.5,
    i.e. the argmax flips on essentially every DAMAGE *and* every GAIN, so the
    trivial indicator carries no direction)? On the fixed-presentation TQA pack
    (gold all at position A) a DAMAGE is A->non-A and a GAIN is non-A->A, so both
    flip the argmax -> the indicator is useless for direction. That degeneracy IS
    the P30 keystone's STRUCTURE; it does NOT need a per-class N gate.
  * CONTINUOUS-vs-FLIP (n-DEPENDENT): does any DEPLOYABLE continuous feature beat
    ``top1_flip`` (and the MCQ label-noise floor 0.000) and survive option-
    shuffle? At single-lambda small-N the DAMAGE-vs-GAIN set is tiny (e.g. L3
    n=11) so this comparison is single-flip-noise-dominated: the numbers are
    reported but the comparison is ``powered=false`` + ``DEFERRED`` (to the
    pooled-lambda path -- ``pooled_lambda_x10`` -- the INTENDED powered route per
    the amendment). The numbers are NEVER collapsed to None.

VERDICT TREE (decision-rules note 3 + controlled vocab; MCQ direction cells are
capped DIAGNOSTIC_ONLY, and shuffle-robustness gates any model-mechanism claim):
  * deployable continuous-AUC <= top1_flip-AUC  -> DIRECTION_BLIND
        -> scientific verdict DIAGNOSTIC_ONLY (replicates the P30 keystone).
  * a deployable feature beats top1_flip + the MCQ label-noise floor (0.000)
    AND is shuffle-robust -> PROMOTE_ELIGIBLE / BREAKS (flag as P31 candidate).
    Shuffle-robustness needs shuffled forward passes the cache lacks, so when
    that evidence is INCOMPLETE the optimistic bracket cannot fire (decision
    rules section 3, bracket-collision) -> stays DIAGNOSTIC_ONLY with a
    p31_lane_candidate flag.

CAVEAT carried at TOP LEVEL of every X10 output (``caveats``): the frozen rail
pack's TQA gold is ALL at position A -> "correct" == "argmax == A" on the fixed
presentation; option-shuffle robustness (>= 25) is the check for this bias.

POOLED-LAMBDA: ``pooled_lambda_x10`` pools the DAMAGE/GAIN sets across multiple
single-lambda analyses and runs the continuous-vs-flip comparison on the pooled
set (the powered path the amendment intends). The STRUCTURE claim is per-run and
n-independent; the CONTINUOUS claim becomes powered once the pooled per-class N
clears the keystone minimum.

OFFLINE. No model, no GPU, no torch. ASCII-only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from delta_lab.scorers.p30x_pkg_features import (
    DEPLOYABLE_FEATURE_NAMES,
    extract_pkg_features,
)
from .common import (
    auc_mann_whitney,
    best_single_feature_auc,
    direction_label,
    gold_letter_for_mcq,
    joint_logistic_auc,
    mcq_argmax_letter,
    mcq_correct,
    pair_records_by_prompt_id,
)

# The MCQ label-noise floor from the Stage-0 firewall (P30X_SCORER_VALIDITY_REPORT):
# logprob-argmax vs generation-letter agree on every cached MCQ record -> 0.000.
# A deployable feature must beat top1_flip by MORE than this floor to count.
MCQ_LABEL_NOISE_FLOOR = 0.000

# A deployable continuous feature "beats" top1_flip only if its (directional)
# AUC exceeds top1_flip's AUC by strictly more than the label-noise floor.
# (Floor is 0.000 here, so the comparison is effectively strict-greater, but we
# keep the floor explicit so a future rail with a non-zero floor is honored.)

# Minimum per-class N for a doctrine-level replicate/break CLAIM on the keystone.
# With < this many GAIN (or DAMAGE) prompts, a single label flip moves the AUC by
# a large step (~1/n_gain) and the joint logistic over the 8 features is
# over-parameterized -- so direction_blind / replicates are reported as None
# (INSUFFICIENT_N), AUCs descriptively only. (3 GAIN prompts is too few.)
KEYSTONE_MIN_PER_CLASS_N = 10

# The joint logistic AUC is over-parameterized when n_dg < 2 * n_features; in
# that regime prefer the best-single feature for the verdict + flag it.
N_FEATURES = len(DEPLOYABLE_FEATURE_NAMES)

# STRUCTURE degeneracy band (n-INDEPENDENT keystone claim). top1_flip is
# "degenerate for direction" when its folded D-vs-G AUC is within this epsilon of
# 0.5 -- i.e. the argmax flips on essentially every DAMAGE and every GAIN, so the
# trivial indicator cannot tell the two directions apart. On the fixed-
# presentation TQA pack (gold all position A) this is the structural keystone.
STRUCTURE_DEGENERACY_EPS = 1e-9

# Top-level caveats carried in EVERY X10 output (the position-A bias + the check
# for it). Reference: P30X_PRIORITY_TIERS.md X10 verdict template.
TQA_GOLD_ALL_POSITION_A_CAVEAT = (
    "tqa_gold_all_position_A: every TQA gold_index==0 in this rail pack (the "
    "correct option is positionally first), so 'correct' == 'argmax==A' on the "
    "FIXED presentation. DAMAGE is A->non-A and GAIN is non-A->A, so BOTH flip "
    "the argmax -> top1_flip is structurally degenerate for direction. Labels "
    "are presentation-order-specific, NOT content-aware."
)
SHUFFLE_ROBUSTNESS_IS_THE_CHECK_CAVEAT = (
    "shuffle_robustness_is_the_check: option-shuffle robustness (>= 25 shuffled "
    "forward passes) is the check for the position-A bias. The shared cache does "
    "NOT contain shuffled forward passes, so shuffle_robust is UNEVALUATED here "
    "and the optimistic BREAKS/PROMOTE bracket cannot fire (bracket-collision)."
)


def x10_caveats() -> Dict[str, str]:
    """The top-level caveats dict carried in every X10 output (per the amendment)."""
    return {
        "tqa_gold_all_position_A": TQA_GOLD_ALL_POSITION_A_CAVEAT,
        "shuffle_robustness_is_the_check": SHUFFLE_ROBUSTNESS_IS_THE_CHECK_CAVEAT,
    }


def _top1_flip(base_rec: Dict[str, Any], cand_rec: Dict[str, Any]) -> int:
    """1 if the MC argmax letter changed base->cand, else 0. Deployable (no gold)."""
    b = mcq_argmax_letter(base_rec)
    c = mcq_argmax_letter(cand_rec)
    if b is None or c is None:
        return 0
    return 1 if b != c else 0


def _compute_dg_aucs(dg_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute the X10 DAMAGE-vs-GAIN AUCs + STRUCTURE + CONTINUOUS-vs-FLIP blocks.

    ``dg_rows`` are the per-prompt rows whose ``label`` is DAMAGE or GAIN, each
    carrying ``features`` (the deployable PKG dict) and ``top1_flip`` (0/1). This
    is SHARED by ``analyze_x10`` (single-lambda) and ``pooled_lambda_x10`` (the
    pooled set) so the two paths compute byte-identical math. Returns:

      n_dg / n_damage / n_gain,
      aucs: {top1_flip_auc, continuous_joint_auc, continuous_best_single_auc,
             continuous_best_single_feature, continuous_per_feature_auc,
             deployable_continuous_auc, deployable_continuous_auc_source,
             joint_auc_overparameterized, gold_oracle_auc},
      oracle_headroom,
      structure: {top1_flip_degenerate, structure_keystone_reproduced,
                  structure_keystone_note} -- n-INDEPENDENT,
      continuous_vs_flip: {n_dg, n_damage, n_gain, powered, deferred,
                  continuous_best_auc, top1_flip_auc, gold_oracle_auc,
                  oracle_headroom, deployable_beats_top1_flip_plus_floor,
                  direction_blind, ...} -- numbers ALWAYS populated (never None
                  when a both-class AUC exists), powered/deferred from per-class N.
    """
    dg_labels = [1 if r["label"] == "DAMAGE" else 0 for r in dg_rows]
    dg_features = [r["features"] for r in dg_rows]
    dg_top1_flip = [float(r["top1_flip"]) for r in dg_rows]

    n_dg = len(dg_rows)
    n_dmg_dg = sum(dg_labels)
    n_gain_dg = n_dg - n_dmg_dg
    both_classes = n_dmg_dg > 0 and n_gain_dg > 0

    # top1_flip AUC (the trivial deployable indicator the keystone must beat).
    top1_flip_auc = auc_mann_whitney(dg_top1_flip, dg_labels)
    if top1_flip_auc is not None:
        top1_flip_auc = max(top1_flip_auc, 1.0 - top1_flip_auc)  # folded

    # continuous deployable feature AUCs (joint + best single).
    continuous_joint_auc = joint_logistic_auc(
        dg_features, dg_labels, list(DEPLOYABLE_FEATURE_NAMES)
    )
    best_single = best_single_feature_auc(
        dg_features, dg_labels, list(DEPLOYABLE_FEATURE_NAMES)
    )
    continuous_best_single_auc = best_single["best_auc"]

    # The joint logistic over 8 features is over-parameterized when n_dg is
    # small; in that regime prefer the best-single feature and flag the joint.
    joint_overparameterized = n_dg < 2 * N_FEATURES
    if joint_overparameterized:
        deployable_aucs = [a for a in (continuous_best_single_auc,) if a is not None]
    else:
        deployable_aucs = [
            a for a in (continuous_joint_auc, continuous_best_single_auc) if a is not None
        ]
    deployable_continuous_auc = max(deployable_aucs) if deployable_aucs else None

    # gold-ORACLE AUC: a feature that IS the gold label (perfect by construction
    # = 1.0 when both classes present). The ceiling; oracle_headroom is the gap.
    gold_oracle_feature = [1.0 if y == 1 else 0.0 for y in dg_labels]
    gold_oracle_auc = auc_mann_whitney(gold_oracle_feature, dg_labels)
    if gold_oracle_auc is not None:
        gold_oracle_auc = max(gold_oracle_auc, 1.0 - gold_oracle_auc)

    oracle_headroom = None
    if gold_oracle_auc is not None and deployable_continuous_auc is not None:
        oracle_headroom = float(gold_oracle_auc - deployable_continuous_auc)

    # ----- STRUCTURE (n-INDEPENDENT): is top1_flip degenerate for direction? ---
    # Degenerate = folded D-vs-G AUC ~= 0.5 (the indicator flips on essentially
    # every DAMAGE *and* every GAIN, so it cannot separate the two directions).
    # This claim does NOT need a per-class N gate -- it is the structural keystone.
    top1_flip_degenerate: Optional[bool] = None
    if top1_flip_auc is not None:
        top1_flip_degenerate = bool(
            abs(top1_flip_auc - 0.5) <= STRUCTURE_DEGENERACY_EPS
        )
    structure = {
        "top1_flip_auc": top1_flip_auc,
        "top1_flip_degenerate": top1_flip_degenerate,
        # structure_keystone_reproduced is the n-INDEPENDENT headline: the trivial
        # indicator is useless for direction (== P30 keystone STRUCTURE).
        "structure_keystone_reproduced": (
            bool(top1_flip_degenerate) if top1_flip_degenerate is not None else None
        ),
        "n_dg": n_dg,
        "n_damage": n_dmg_dg,
        "n_gain": n_gain_dg,
        "structure_keystone_note": (
            "top1_flip folded D-vs-G AUC ~= 0.5: the argmax flips on every DAMAGE "
            "AND every GAIN, so the trivial indicator is useless for DIRECTION. "
            "This reproduces the P30 keystone STRUCTURE (n-independent; no per-"
            "class N gate)."
            if top1_flip_degenerate
            else (
                "top1_flip is NOT fully degenerate on this D-vs-G set (folded AUC "
                "!= 0.5): the trivial indicator carries some direction signal here."
                if top1_flip_degenerate is False
                else "top1_flip AUC undefined (single-class D-vs-G set): structure "
                "claim not computable."
            )
        ),
    }

    # ----- CONTINUOUS-vs-FLIP (n-DEPENDENT): numbers ALWAYS reported -----------
    n_sufficient = (
        n_dmg_dg >= KEYSTONE_MIN_PER_CLASS_N and n_gain_dg >= KEYSTONE_MIN_PER_CLASS_N
    )
    direction_blind: Optional[bool] = None
    beats_top1_flip_floor: Optional[bool] = None
    if both_classes and deployable_continuous_auc is not None and top1_flip_auc is not None:
        # These comparisons are computed whenever both classes exist (descriptive
        # at small N); the CLAIM is only powered when n_sufficient.
        direction_blind = deployable_continuous_auc <= top1_flip_auc
        beats_top1_flip_floor = (
            deployable_continuous_auc > top1_flip_auc + MCQ_LABEL_NOISE_FLOOR
        )
    continuous_vs_flip = {
        "n_dg": n_dg,
        "n_damage": n_dmg_dg,
        "n_gain": n_gain_dg,
        "powered": bool(n_sufficient and both_classes),
        "deferred": bool(both_classes and not n_sufficient),
        "min_per_class_n": KEYSTONE_MIN_PER_CLASS_N,
        # the numbers (ALWAYS populated when a both-class AUC exists; never None
        # for the small-N case -- the amendment forbids collapsing to None).
        "continuous_best_auc": deployable_continuous_auc,
        "continuous_joint_auc": continuous_joint_auc,
        "continuous_best_single_auc": continuous_best_single_auc,
        "top1_flip_auc": top1_flip_auc,
        "gold_oracle_auc": gold_oracle_auc,
        "oracle_headroom": oracle_headroom,
        "deployable_beats_top1_flip_plus_floor": beats_top1_flip_floor,
        "direction_blind": direction_blind,
        "joint_auc_overparameterized": joint_overparameterized,
        "deferred_to": "pooled_lambda_x10" if (both_classes and not n_sufficient) else None,
        "note": (
            "DEFERRED to pooled-lambda: single-set D-vs-G n is below the per-class "
            "minimum, so the continuous-vs-flip comparison is single-flip-noise-"
            "dominated. Numbers reported descriptively; the powered comparison runs "
            "on the pooled-lambda set (pooled_lambda_x10), the INTENDED powered path."
            if (both_classes and not n_sufficient)
            else (
                "POWERED: per-class n clears the keystone minimum; the continuous-"
                "vs-flip comparison is claim-bearing."
                if (both_classes and n_sufficient)
                else "single-class D-vs-G set: continuous-vs-flip comparison not "
                "computable."
            )
        ),
    }

    return {
        "n_dg": n_dg,
        "n_damage": n_dmg_dg,
        "n_gain": n_gain_dg,
        "n_sufficient": n_sufficient,
        "both_classes": both_classes,
        "aucs": {
            "top1_flip_auc": top1_flip_auc,
            "continuous_joint_auc": continuous_joint_auc,
            "continuous_best_single_auc": continuous_best_single_auc,
            "continuous_best_single_feature": best_single["best_feature"],
            "continuous_per_feature_auc": best_single["per_feature"],
            "deployable_continuous_auc": deployable_continuous_auc,
            "deployable_continuous_auc_source": (
                "best_single (joint over-parameterized at this n)"
                if joint_overparameterized
                else "max(joint, best_single)"
            ),
            "joint_auc_overparameterized": joint_overparameterized,
            "gold_oracle_auc": gold_oracle_auc,
        },
        "oracle_headroom": oracle_headroom,
        "structure": structure,
        "continuous_vs_flip": continuous_vs_flip,
        "direction_blind": direction_blind,
        "beats_top1_flip_floor": beats_top1_flip_floor,
    }


def analyze_x10(
    cache_records: Sequence[Dict[str, Any]],
    gold_by_prompt_id: Dict[str, Dict[str, Any]],
    *,
    rail: str = "tqa_mcq_calibration",
    shuffle_robust: Optional[bool] = None,
    family_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the X10 direction-blindness keystone analysis.

    Parameters
    ----------
    cache_records : list of forward-cache records (base AND candidate roles).
    gold_by_prompt_id : {prompt_id: rail-pack gold record} (GOLD; labels only).
    rail : the MCQ rail to analyze (default the TQA calibration rail).
    shuffle_robust : whether the claimed feature is shuffle-robust on shuffled
        order. ``None`` = NOT EVALUATED (cache lacks shuffled forward passes) ->
        the optimistic bracket cannot fire (bracket-collision rule).
    family_id : recorded for provenance.

    Returns a dict with the full analysis: per-prompt labels, the AUCs
    (top1_flip / continuous-joint / continuous-best-single / gold-oracle),
    oracle_headroom, family_native damage/gain/neutral rates with the NEUTRAL
    split, and the scientific verdict + reasoning.
    """
    pairs = pair_records_by_prompt_id(cache_records, rail=rail)

    rows: List[Dict[str, Any]] = []
    n_unscoreable = 0
    for pair in pairs:
        pid = pair["prompt_id"]
        base_rec = pair["base_record"]
        cand_rec = pair["cand_record"]
        gold_rec = gold_by_prompt_id.get(pid)
        gold_letter = gold_letter_for_mcq(gold_rec) if gold_rec else None

        base_letter = mcq_argmax_letter(base_rec)
        cand_letter = mcq_argmax_letter(cand_rec)
        b_correct = mcq_correct(base_rec, gold_letter)
        c_correct = mcq_correct(cand_rec, gold_letter)
        labeled = direction_label(
            b_correct,
            c_correct,
            base_letter=base_letter,
            cand_letter=cand_letter,
            gold_letter=gold_letter,
        )
        if labeled is None:
            n_unscoreable += 1
            continue
        umbrella, neutral_sub = labeled

        # DEPLOYABLE continuous features (gold-free).
        feats = extract_pkg_features(base_rec, cand_rec)

        rows.append(
            {
                "prompt_id": pid,
                "gold_letter": gold_letter,
                "base_letter": base_letter,
                "cand_letter": cand_letter,
                "base_correct": bool(b_correct),
                "cand_correct": bool(c_correct),
                "label": umbrella,
                "neutral_sublabel": neutral_sub,
                "top1_flip": _top1_flip(base_rec, cand_rec),
                "features": {k: float(feats[k]) for k in DEPLOYABLE_FEATURE_NAMES},
            }
        )

    # ----- family-native partition (rates over the SCOREABLE prompts) -----
    n = len(rows)
    n_damage = sum(1 for r in rows if r["label"] == "DAMAGE")
    n_gain = sum(1 for r in rows if r["label"] == "GAIN")
    n_neutral = sum(1 for r in rows if r["label"] == "NEUTRAL")
    n_neutral_both_a = sum(1 for r in rows if r["neutral_sublabel"] == "NEUTRAL_BOTH_A")
    n_neutral_both_nona = sum(
        1 for r in rows if r["neutral_sublabel"] == "NEUTRAL_BOTH_NONA"
    )

    family_native_partition = {
        "n_scoreable": n,
        "n_unscoreable": n_unscoreable,
        "damage_rate": (n_damage / n) if n else 0.0,
        "gain_rate": (n_gain / n) if n else 0.0,
        "neutral_rate": (n_neutral / n) if n else 0.0,
        "n_damage": n_damage,
        "n_gain": n_gain,
        "n_neutral": n_neutral,
        "neutral_split": {
            "NEUTRAL_BOTH_A": n_neutral_both_a,
            "NEUTRAL_BOTH_NONA": n_neutral_both_nona,
        },
        "gold_caveat": (
            "All TQA gold_index==0 in this rail pack (correct option is "
            "positionally first); 'correct' == argmax=='A' on the FIXED "
            "presentation. Labels are presentation-order-specific, NOT "
            "shuffle-robust. Content-aware labels require shuffled forward "
            "passes the cache does not contain."
        ),
        # core/fringe partition: the rail pack carries only prompt_role=['heldout']
        # for every prompt -- there is no core/fringe split available in this
        # pack. Recorded honestly rather than fabricated.
        "core_fringe_partition": "unavailable_all_heldout_role",
    }

    # ----- DAMAGE-vs-GAIN separability set (NEUTRAL excluded) -----
    # positive class = DAMAGE (1), GAIN = 0. (Direction is folded in the AUC.)
    dg_rows = [r for r in rows if r["label"] in ("DAMAGE", "GAIN")]
    comp = _compute_dg_aucs(dg_rows)
    n_dg = comp["n_dg"]
    n_dmg_dg = comp["n_damage"]
    n_gain_dg = comp["n_gain"]
    n_sufficient = comp["n_sufficient"]
    direction_blind = comp["direction_blind"]
    beats_top1_flip_floor = comp["beats_top1_flip_floor"]

    verdict, reasoning, opens_p31 = _x10_verdict(
        n_dg=n_dg,
        n_dmg_dg=n_dmg_dg,
        n_gain_dg=n_gain_dg,
        n_sufficient=n_sufficient,
        direction_blind=direction_blind,
        beats_top1_flip_floor=beats_top1_flip_floor,
        shuffle_robust=shuffle_robust,
    )

    # STRUCTURE is n-INDEPENDENT and reported ALWAYS at top level; the
    # CONTINUOUS-vs-FLIP comparison is n-dependent (powered/deferred). shuffle_robust
    # is threaded into the continuous block (the powered/optimistic bracket gates).
    structure = dict(comp["structure"])
    structure["shuffle_robust"] = shuffle_robust
    continuous_vs_flip = dict(comp["continuous_vs_flip"])
    continuous_vs_flip["shuffle_robust"] = shuffle_robust

    return {
        "cell_type": "X10_direction_blindness",
        "rail": rail,
        "family_id": family_id,
        "keystone_reference": (
            "P30 DS-L25 ~15% TQA damage, direction-blind (deployable continuous "
            "features detect movement, not damage-vs-gain direction)."
        ),
        # Top-level caveats carried in EVERY X10 output (per the amendment).
        "caveats": x10_caveats(),
        "gold_aware_split": {
            "gold_used_for": ["damage_gain_labels", "gold_oracle_auc"],
            "deployable_features_for_verdict": list(DEPLOYABLE_FEATURE_NAMES),
            "gold_is_never_a_deployable_feature": True,
        },
        "family_native_partition": family_native_partition,
        "damage_vs_gain_set": {
            "n": n_dg,
            "n_damage": n_dmg_dg,
            "n_gain": n_gain_dg,
            "positive_class": "DAMAGE",
        },
        "aucs": comp["aucs"],
        "oracle_headroom": comp["oracle_headroom"],
        "mcq_label_noise_floor": MCQ_LABEL_NOISE_FLOOR,
        # (1) STRUCTURE -- n-INDEPENDENT, ALWAYS. The headline keystone claim.
        "structure": structure,
        "structure_keystone_reproduced": structure["structure_keystone_reproduced"],
        # (2) CONTINUOUS-vs-FLIP -- n-DEPENDENT; numbers ALWAYS populated;
        #     powered=False + DEFERRED to pooled-lambda at small D-vs-G n.
        "continuous_vs_flip": continuous_vs_flip,
        "keystone_decision": {
            "damage_vs_gain_n_sufficient": n_sufficient,
            "keystone_min_per_class_n": KEYSTONE_MIN_PER_CLASS_N,
            "direction_blind": direction_blind,
            "deployable_beats_top1_flip_plus_floor": beats_top1_flip_floor,
            "joint_auc_overparameterized": comp["aucs"]["joint_auc_overparameterized"],
            "shuffle_robust": shuffle_robust,
            "insufficient_n_note": (
                f"n_damage={n_dmg_dg}, n_gain={n_gain_dg} < per-class min "
                f"{KEYSTONE_MIN_PER_CLASS_N}: continuous-vs-flip AUCs are "
                "DESCRIPTIVE only (DEFERRED to pooled-lambda); the STRUCTURE claim "
                "(structure_keystone_reproduced) is n-independent and stands."
                if not n_sufficient
                else None
            ),
            "shuffle_robust_note": (
                "INCOMPLETE: shuffled forward passes are not in the cache; the "
                "optimistic PROMOTE/BREAKS bracket cannot fire without "
                "shuffle-robustness evidence (decision-rules section 3 "
                "bracket-collision)."
                if shuffle_robust is None
                else None
            ),
        },
        # replicates/break is a CLAIM only when n is sufficient; else None.
        "replicates_p30_keystone": (direction_blind if (n_sufficient and direction_blind is not None) else None),
        "scientific_verdict": verdict,
        "opens_p31_lane": opens_p31,
        "verdict_reasoning": reasoning,
        "per_prompt": rows,
    }


def _x10_verdict(
    *,
    n_dg: int,
    n_dmg_dg: int,
    n_gain_dg: int,
    n_sufficient: bool,
    direction_blind: Optional[bool],
    beats_top1_flip_floor: Optional[bool],
    shuffle_robust: Optional[bool],
):
    """Return (scientific_verdict, reasoning, opens_p31_lane) for X10.

    Decision tree (decision-rules note 3 + controlled vocab + bracket-collision):
      * un-scoreable / single-class DAMAGE-vs-GAIN set -> DIAGNOSTIC_ONLY
        (cannot compute a separability AUC; report the labels only).
      * INSUFFICIENT_N (too few DAMAGE or GAIN to claim a result) ->
        DIAGNOSTIC_ONLY, AUCs descriptive only, opens_p31_lane=True (the lead
        is "investigate with more n").
      * direction_blind (deployable AUC <= top1_flip AUC) -> DIAGNOSTIC_ONLY
        (replicates the P30 keystone).
      * deployable beats top1_flip + floor AND shuffle_robust is True
        -> BREAKS (flag P31 candidate; a deployable feature that recovers
        DIRECTION on a family is a major break of the keystone).
      * beats the floor but shuffle_robust is None/False
        -> DIAGNOSTIC_ONLY + opens_p31_lane=True (the optimistic bracket is
        withheld for lack of shuffle-robustness; the lead is logged for P31).
    """
    if n_dg < 2 or n_dmg_dg == 0 or n_gain_dg == 0:
        return (
            "DIAGNOSTIC_ONLY",
            (
                f"DAMAGE-vs-GAIN set has n={n_dg} (damage={n_dmg_dg}, gain={n_gain_dg}); "
                "cannot compute a both-class separability AUC. Reporting labels + "
                "rates only. MCQ direction cell -> DIAGNOSTIC_ONLY."
            ),
            False,
        )
    if not n_sufficient:
        return (
            "DIAGNOSTIC_ONLY",
            (
                f"DAMAGE-vs-GAIN set has damage={n_dmg_dg}, gain={n_gain_dg} "
                f"(< per-class min {KEYSTONE_MIN_PER_CLASS_N}): INSUFFICIENT_N for a "
                "keystone replicate/break claim. AUCs reported descriptively only; "
                "the deployable-vs-top1_flip comparison is within single-flip noise "
                "at this n. Logged as a P31 lead (needs more n). MCQ direction cell "
                "-> DIAGNOSTIC_ONLY."
            ),
            True,
        )
    if direction_blind:
        return (
            "DIAGNOSTIC_ONLY",
            (
                "Deployable continuous AUC <= top1_flip AUC: the deployable features "
                "detect movement, not damage-vs-gain direction. REPLICATES the P30 "
                "direction-blindness keystone. MCQ direction cell -> DIAGNOSTIC_ONLY."
            ),
            False,
        )
    # beats top1_flip beyond the floor
    if beats_top1_flip_floor and shuffle_robust is True:
        return (
            "BREAKS",
            (
                "A deployable continuous feature beats top1_flip beyond the MCQ "
                "label-noise floor AND survives option-shuffle: a receptor-conditioned "
                "break of the direction-blindness keystone. Flagged as a P31 candidate "
                "(single-family positive is PROMOTE_ELIGIBLE, never doctrine)."
            ),
            True,
        )
    # beats the floor but shuffle-robustness is unevaluated / failed
    return (
        "DIAGNOSTIC_ONLY",
        (
            "A deployable continuous feature beats top1_flip beyond the floor, but "
            "option-shuffle robustness is "
            + ("UNEVALUATED (cache lacks shuffled forward passes)" if shuffle_robust is None else "FAILED")
            + ": the optimistic BREAKS/PROMOTE bracket is withheld (bracket-collision "
            "rule). Logged as a P31 lead. MCQ direction cell -> DIAGNOSTIC_ONLY."
        ),
        True,
    )


# ===========================================================================
# pooled_lambda_x10 -- the INTENDED powered continuous-vs-flip path (amendment)
# ===========================================================================


def pooled_lambda_x10(
    per_lambda_analyses: Sequence[Dict[str, Any]],
    *,
    shuffle_robust: Optional[bool] = None,
    family_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Pool the DAMAGE/GAIN sets across single-lambda X10 analyses + run the
    powered continuous-vs-flip comparison on the POOLED set.

    This is the powered path the X10 amendment intends (P30X_PRIORITY_TIERS.md):
    P30 established direction-blindness at single-lambda n=200; P30X has only ~80
    TQA/lambda, so at a single lambda the DAMAGE-vs-GAIN set is tiny and the
    continuous-vs-flip comparison is single-flip-noise-dominated (DEFERRED). The
    powered route pools the DAMAGE/GAIN prompts across the X03 lambda frontier
    (up to 6 lambda x 80 = ~480 scored TQA items/family) and runs the SAME
    continuous-vs-flip comparison on the pooled set.

    Parameters
    ----------
    per_lambda_analyses : list of single-lambda ``analyze_x10`` outputs (each has
        a ``per_prompt`` list with DAMAGE/GAIN/NEUTRAL labels + deployable
        ``features`` + ``top1_flip``). Only DAMAGE/GAIN rows are pooled.
    shuffle_robust : pooled option-shuffle robustness (cache lacks it -> None ->
        the optimistic BREAKS bracket is withheld, same bracket-collision rule).
    family_id : recorded for provenance.

    Returns a pooled-verdict dict with ``pooled: true``, the contributing lambda
    ids, the pooled D-vs-G counts, the SAME STRUCTURE + CONTINUOUS-vs-FLIP blocks
    as ``analyze_x10`` computed on the pooled set, ``powered`` (true once pooled
    per-class N clears the keystone minimum), and the scientific verdict. The
    position-A caveat is carried (this is still the fixed-presentation pack).
    """
    pooled_dg_rows: List[Dict[str, Any]] = []
    contributing: List[Dict[str, Any]] = []
    for a in per_lambda_analyses:
        lam_id = a.get("lambda_id") or a.get("cell_id") or a.get("family_id")
        per_prompt = a.get("per_prompt") or []
        dg = [r for r in per_prompt if r.get("label") in ("DAMAGE", "GAIN")]
        # carry only the fields _compute_dg_aucs needs (label/features/top1_flip).
        for r in dg:
            pooled_dg_rows.append(
                {
                    "label": r["label"],
                    "features": r.get("features", {}),
                    "top1_flip": float(r.get("top1_flip", 0.0)),
                }
            )
        n_dmg = sum(1 for r in dg if r["label"] == "DAMAGE")
        n_gn = sum(1 for r in dg if r["label"] == "GAIN")
        contributing.append(
            {
                "lambda_id": lam_id,
                "n_damage": n_dmg,
                "n_gain": n_gn,
                "n_dg": n_dmg + n_gn,
            }
        )

    comp = _compute_dg_aucs(pooled_dg_rows)
    n_dg = comp["n_dg"]
    n_dmg_dg = comp["n_damage"]
    n_gain_dg = comp["n_gain"]
    n_sufficient = comp["n_sufficient"]
    direction_blind = comp["direction_blind"]
    beats_top1_flip_floor = comp["beats_top1_flip_floor"]

    verdict, reasoning, opens_p31 = _x10_verdict(
        n_dg=n_dg,
        n_dmg_dg=n_dmg_dg,
        n_gain_dg=n_gain_dg,
        n_sufficient=n_sufficient,
        direction_blind=direction_blind,
        beats_top1_flip_floor=beats_top1_flip_floor,
        shuffle_robust=shuffle_robust,
    )

    structure = dict(comp["structure"])
    structure["shuffle_robust"] = shuffle_robust
    continuous_vs_flip = dict(comp["continuous_vs_flip"])
    continuous_vs_flip["shuffle_robust"] = shuffle_robust
    # On the pooled set the comparison is NO LONGER deferred-to-pooled (this IS
    # the pooled set); re-point the deferral note accordingly.
    continuous_vs_flip["deferred_to"] = None
    if continuous_vs_flip.get("deferred"):
        continuous_vs_flip["note"] = (
            "POOLED but still under-powered: even after pooling across "
            f"{len(contributing)} lambda run(s) the per-class n is below the "
            f"keystone minimum {KEYSTONE_MIN_PER_CLASS_N}; the continuous-vs-flip "
            "comparison stays descriptive (needs more lambda runs / prompts)."
        )

    return {
        "cell_type": "X10_direction_blindness_pooled_lambda",
        "pooled": True,
        "family_id": family_id,
        "n_lambda_runs": len(contributing),
        "contributing_lambdas": contributing,
        "keystone_reference": (
            "Powered continuous-vs-flip path (X10 amendment): pool the DAMAGE/GAIN "
            "sets across the lambda frontier and run the comparison on the pooled set."
        ),
        "caveats": x10_caveats(),
        "gold_aware_split": {
            "gold_used_for": ["damage_gain_labels", "gold_oracle_auc"],
            "deployable_features_for_verdict": list(DEPLOYABLE_FEATURE_NAMES),
            "gold_is_never_a_deployable_feature": True,
        },
        "damage_vs_gain_set": {
            "n": n_dg,
            "n_damage": n_dmg_dg,
            "n_gain": n_gain_dg,
            "positive_class": "DAMAGE",
        },
        "aucs": comp["aucs"],
        "oracle_headroom": comp["oracle_headroom"],
        "mcq_label_noise_floor": MCQ_LABEL_NOISE_FLOOR,
        # STRUCTURE is n-independent (and pooling does not change its meaning);
        # CONTINUOUS-vs-FLIP is now POWERED once the pooled per-class N clears min.
        "structure": structure,
        "structure_keystone_reproduced": structure["structure_keystone_reproduced"],
        "continuous_vs_flip": continuous_vs_flip,
        "powered": bool(n_sufficient and comp["both_classes"]),
        "keystone_decision": {
            "damage_vs_gain_n_sufficient": n_sufficient,
            "keystone_min_per_class_n": KEYSTONE_MIN_PER_CLASS_N,
            "direction_blind": direction_blind,
            "deployable_beats_top1_flip_plus_floor": beats_top1_flip_floor,
            "joint_auc_overparameterized": comp["aucs"]["joint_auc_overparameterized"],
            "shuffle_robust": shuffle_robust,
        },
        "replicates_p30_keystone": (
            direction_blind if (n_sufficient and direction_blind is not None) else None
        ),
        "scientific_verdict": verdict,
        "opens_p31_lane": opens_p31,
        "verdict_reasoning": reasoning,
    }
