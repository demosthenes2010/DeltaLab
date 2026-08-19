"""P30X X10 held-out adjudication -- prompt-level held-out cross-validation.

OFFLINE / CPU-ONLY. No GPU, no model load, no network. ASCII-only (Windows
cp1252 safe). Deterministic: re-running overwrites the same result JSON
byte-for-byte (all randomness flows from numpy.random.default_rng(seed) with
declared integer seeds 0..19; inputs are frozen caches).

WHY THIS DRIVER EXISTS
----------------------
The prior MUST-HIT driver (scripts/p30x_produce_must_hit_verdicts.py) pooled
X03's 6-lambda DAMAGE/GAIN per family and found the pooled IN-SAMPLE
joint-logistic continuous-best AUC BEATS top1_flip on L3/Q25/M7
(0.6389/0.6893/0.9183). That AUC is the IN-SAMPLE joint-logistic separability
CEILING (common.py::joint_logistic_auc docstring), suspected to be an
in-sample / class-imbalance artifact (M7 row-imbalance 10.9:1). This driver runs
the DECISIVE held-out check, implementing exactly the pre-registered protocol in
runs/phase30x_cross_receptor_canon/cells/_X10_HELDOUT_ADJUDICATION_prereg.md.

PROTOCOL (pre-registered; see the pre-reg for full rationale)
-------------------------------------------------------------
  * Families L3 / Q25 (claim-bearing); M7 / S3 DEFERRED (prompt-level minority
    power gate: < 5 distinct minority-class prompts -> defer).
  * Per family: pool the 6 X03-frontier caches' per-prompt DEPLOYABLE continuous
    features (p30x_pkg_features; gold used ONLY for the DAMAGE/GAIN label) +
    top1_flip + prompt_id.
  * PROMPT-LEVEL stratified k=5 folds (all rows of a prompt across all 6 lambda
    in the SAME fold; row-level folding leaks). Stratify by direction-majority.
  * 20 repeats, deterministic fold seeds 0..19. Out-of-fold (OOF) predictions
    pooled per repeat -> ONE held-out AUC per repeat. top1_flip held-out AUC on
    the SAME OOF rows, computed identically.
  * Continuous logistic: train-fold-only standardization; in-sample hyperparams
    (n_iter=400, lr=0.1, l2=1e-3); 8 features; NO tuning; UNFOLDED held-out AUC.
  * top1_flip: FOLDED held-out AUC (matches in-sample _compute_dg_aucs).
  * 95% CI = [2.5, 97.5] percentile across the 20 per-repeat AUCs.
  * SUCCESS (binding): continuous CI strictly above top1_flip CI (CI-exclusion).

DISCIPLINE: deployable_features_only=true; gold_features_used=[]; n-power gate
honored at the prompt level (no fake positives -- recall the X11 best-of-8
AUC=1.0 imbalance artifact this check exists to rule out). Held-out does NOT
resolve the position-A measurement-interface confound (carried as a caveat).

USAGE
-----
  python scripts/p30x_heldout_x10_adjudication.py
  python scripts/p30x_heldout_x10_adjudication.py --print-json   # echo to stdout
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Offline guards -- set BEFORE any import that might touch HF.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402  (deterministic RNG only)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.p30x.analysis.analysis_x10 import _top1_flip  # noqa: E402
from delta_lab.p30x.analysis.common import (  # noqa: E402
    auc_mann_whitney,
    direction_label,
    gold_letter_for_mcq,
    mcq_correct,
    pair_records_by_prompt_id,
)
from delta_lab.scorers.p30x_pkg_features import (  # noqa: E402
    DEPLOYABLE_FEATURE_NAMES,
    extract_pkg_features,
)

# --- constants (mirror the pre-reg) ------------------------------------------

CANON_DIR = PROJECT_ROOT / "runs" / "phase30x_cross_receptor_canon"
X03_FRONTIER_DIR = CANON_DIR / "x03_frontier"
RAIL_PACK_DIR = CANON_DIR / "shared" / "rail_pack"
CELLS_DIR = CANON_DIR / "cells"
PREREG_PATH = CELLS_DIR / "_X10_HELDOUT_ADJUDICATION_prereg.md"
RESULT_PATH = CELLS_DIR / "_X10_HELDOUT_ADJUDICATION_result.json"

# All four STATIC_OK families are scanned; the gate (Section 1a) decides RUN/DEFER.
FAMILIES = ("L3", "Q25", "M7", "S3")
LAMBDAS = ("0.02", "0.05", "0.10", "0.15", "0.25", "0.30")
TQA_RAIL = "tqa_mcq_calibration"

# Prompt-level minority-class power gate (pre-reg Section 1a, binding).
MIN_DISTINCT_MINORITY_PROMPTS = 5

# Held-out CV knobs (pre-reg Sections 3-5, binding).
K_FOLDS = 5
N_REPEATS = 20
SEEDS = tuple(range(N_REPEATS))  # 0..19

# Continuous logistic hyperparameters -- IDENTICAL to common.joint_logistic_auc.
LOGIT_N_ITER = 400
LOGIT_LR = 0.1
LOGIT_L2 = 1e-3

FEATURE_NAMES = tuple(DEPLOYABLE_FEATURE_NAMES)  # the 8 deployable features

# S3 is also task-deferred (gain n=7 below the power gate); flagged for the note.
TASK_DEFERRED_FAMILIES = ("S3",)

TQA_GOLD_ALL_POSITION_A_CAVEAT = (
    "tqa_gold_all_position_A: every TQA gold_index==0 in this rail pack, so "
    "'correct' == 'argmax==A' on the fixed presentation; DAMAGE is A->non-A and "
    "GAIN is non-A->A. Held-out CV distinguishes an in-sample/imbalance artifact "
    "(CI overlap) from a separation that survives held-out (CI exclusion), but it "
    "does NOT resolve the position-A measurement-interface confound: even a "
    "CI-exclusion PASS keeps the flag DIAGNOSTIC_ONLY pending an option-shuffle "
    "(>=25 shuffled passes) robustness check (GPU-required; OUT OF SCOPE here)."
)

SUCCESS_CRITERION_TEXT = (
    "CI-EXCLUSION: percentile(continuous_oof_auc_per_repeat, 2.5) > "
    "percentile(top1_flip_oof_auc_per_repeat, 97.5). '>0.5' alone is NOT the "
    "criterion (top1_flip is ~0.5 by position-A construction)."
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


def _load_gold() -> Dict[str, Dict[str, Any]]:
    path = RAIL_PACK_DIR / f"{TQA_RAIL}.jsonl"
    gold: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return gold
    for rec in _read_jsonl(path):
        pid = rec.get("prompt_id")
        if pid is not None:
            gold[pid] = rec
    return gold


def _cache_path(family: str, lam: str) -> Path:
    return X03_FRONTIER_DIR / f"{family}_L{lam}" / "shared_forward_cache.jsonl"


# --- per-family pooled DAMAGE/GAIN row extraction ----------------------------


def pool_family_rows(
    family: str, gold_by_pid: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Pool the DAMAGE/GAIN rows across the 6 lambda caches for one family.

    Each returned row carries the deployable feature vector (8 floats), the
    top1_flip indicator (0/1), the binary direction label (1=DAMAGE, 0=GAIN),
    and the prompt_id (the fold-assignment key). NEUTRAL rows are excluded.
    Gold is used ONLY to assign the DAMAGE/GAIN label.
    """
    rows: List[Dict[str, Any]] = []
    for lam in LAMBDAS:
        cp = _cache_path(family, lam)
        if not cp.exists():
            continue
        recs = _read_jsonl(cp)
        pairs = pair_records_by_prompt_id(recs, rail=TQA_RAIL)
        for pair in pairs:
            pid = pair["prompt_id"]
            gold_rec = gold_by_pid.get(pid)
            gold_letter = gold_letter_for_mcq(gold_rec) if gold_rec else None
            b_correct = mcq_correct(pair["base_record"], gold_letter)
            c_correct = mcq_correct(pair["cand_record"], gold_letter)
            labeled = direction_label(b_correct, c_correct)
            if labeled is None:
                continue
            umbrella, _ = labeled
            if umbrella not in ("DAMAGE", "GAIN"):
                continue  # NEUTRAL excluded from the D-vs-G set
            feats = extract_pkg_features(pair["base_record"], pair["cand_record"])
            rows.append(
                {
                    "prompt_id": pid,
                    "label": 1 if umbrella == "DAMAGE" else 0,  # positive = DAMAGE
                    "direction": umbrella,
                    "top1_flip": float(
                        _top1_flip(pair["base_record"], pair["cand_record"])
                    ),
                    "features": [float(feats[name]) for name in FEATURE_NAMES],
                }
            )
    return rows


def prompt_majority(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Direction-majority per prompt: 'damage' vs 'gain'.

    Because no prompt is ever both DAMAGE-majority and GAIN-majority in this pack
    (pre-reg Section 1a), every prompt's rows share one direction and the
    majority is unambiguous (no ties). Computed defensively all the same.
    """
    dmg: Dict[str, int] = {}
    gain: Dict[str, int] = {}
    for r in rows:
        pid = r["prompt_id"]
        if r["label"] == 1:
            dmg[pid] = dmg.get(pid, 0) + 1
        else:
            gain[pid] = gain.get(pid, 0) + 1
    out: Dict[str, str] = {}
    for pid in set(dmg) | set(gain):
        out[pid] = "damage" if dmg.get(pid, 0) > gain.get(pid, 0) else "gain"
    return out


def distinct_minority_prompts(majority: Dict[str, str]) -> Tuple[int, str]:
    """(count, label) of the minority direction class at the PROMPT level."""
    n_dmg_prompts = sum(1 for v in majority.values() if v == "damage")
    n_gain_prompts = sum(1 for v in majority.values() if v == "gain")
    if n_gain_prompts <= n_dmg_prompts:
        return n_gain_prompts, "gain"
    return n_dmg_prompts, "damage"


# --- prompt-level stratified k-fold assignment -------------------------------


def assign_prompt_folds(
    majority: Dict[str, str], seed: int, k: int = K_FOLDS
) -> Dict[str, int]:
    """Stratified prompt->fold map. Within each direction class, permute the
    distinct prompts deterministically by ``default_rng(seed)`` then round-robin
    into k folds (so each fold gets a near-even share of damage and of gain
    prompts). All lambda-rows of a prompt inherit the prompt's fold downstream.
    """
    rng = np.random.default_rng(seed)
    fold_of: Dict[str, int] = {}
    for klass in ("damage", "gain"):
        members = sorted(pid for pid, v in majority.items() if v == klass)
        order = rng.permutation(len(members))
        for rank, idx in enumerate(order):
            fold_of[members[int(idx)]] = rank % k
    return fold_of


# --- continuous logistic (train-fold-only standardization; unfolded AUC) -----


def _standardize_train(
    train_x: Sequence[Sequence[float]],
) -> Tuple[List[float], List[float]]:
    """Per-column mean/std from TRAIN rows only. Zero-variance column -> std 1."""
    d = len(FEATURE_NAMES)
    n = len(train_x)
    means: List[float] = []
    stds: List[float] = []
    for j in range(d):
        col = [float(train_x[i][j]) for i in range(n)]
        mu = sum(col) / n if n else 0.0
        var = sum((v - mu) ** 2 for v in col) / n if n else 0.0
        sd = var ** 0.5 if var > 1e-18 else 1.0
        means.append(mu)
        stds.append(sd)
    return means, stds


def _apply_standardize(
    x: Sequence[Sequence[float]], means: Sequence[float], stds: Sequence[float]
) -> List[List[float]]:
    d = len(FEATURE_NAMES)
    return [
        [(float(row[j]) - means[j]) / stds[j] for j in range(d)] for row in x
    ]


def _fit_logistic(
    train_x: Sequence[Sequence[float]], train_y: Sequence[int]
) -> Tuple[List[float], float]:
    """Full-batch L2 logistic regression -- identical math to
    common.joint_logistic_auc (standardized features, numerically stable
    sigmoid, n_iter/lr/l2 from the in-sample defaults). Returns (weights, bias).
    Deterministic: zero-initialized, fixed iteration count, no randomness.
    """
    import math

    n = len(train_x)
    d = len(FEATURE_NAMES)
    w = [0.0] * d
    b = 0.0
    for _ in range(LOGIT_N_ITER):
        grad_w = [0.0] * d
        grad_b = 0.0
        for i in range(n):
            z = b + sum(w[j] * train_x[i][j] for j in range(d))
            if z >= 0:
                p = 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                p = ez / (1.0 + ez)
            err = p - train_y[i]
            for j in range(d):
                grad_w[j] += err * train_x[i][j]
            grad_b += err
        for j in range(d):
            grad_w[j] = grad_w[j] / n + LOGIT_L2 * w[j]
            w[j] -= LOGIT_LR * grad_w[j]
        grad_b /= n
        b -= LOGIT_LR * grad_b
    return w, b


def _decision_scores(
    x: Sequence[Sequence[float]], w: Sequence[float], b: float
) -> List[float]:
    d = len(FEATURE_NAMES)
    return [b + sum(w[j] * row[j] for j in range(d)) for row in x]


# --- one repeat: OOF continuous + top1_flip held-out AUCs ---------------------


def _one_repeat_aucs(
    rows: Sequence[Dict[str, Any]],
    majority: Dict[str, str],
    seed: int,
) -> Tuple[Optional[float], Optional[float]]:
    """Run one repeat: prompt-level k-fold, pool OOF predictions, return
    (continuous_heldout_auc_unfolded, top1_flip_heldout_auc_folded).

    Both AUCs are computed on the IDENTICAL OOF rows (same fold assignment). The
    continuous OOF score is the logistic decision value (trained per fold, fixed
    sign -> UNFOLDED). The top1_flip OOF score is the raw indicator (FOLDED, like
    in-sample _compute_dg_aucs).
    """
    fold_of = assign_prompt_folds(majority, seed, K_FOLDS)
    n = len(rows)
    labels = [int(r["label"]) for r in rows]
    flip_scores = [float(r["top1_flip"]) for r in rows]

    cont_oof: List[Optional[float]] = [None] * n

    for fold in range(K_FOLDS):
        test_idx = [i for i in range(n) if fold_of[rows[i]["prompt_id"]] == fold]
        train_idx = [i for i in range(n) if fold_of[rows[i]["prompt_id"]] != fold]
        if not test_idx or not train_idx:
            continue
        train_y = [labels[i] for i in train_idx]
        # A train fold with a single class cannot fit a discriminative logistic;
        # leave its test OOF scores as None (excluded from the AUC pool). This is
        # rare given stratification but handled honestly.
        if len(set(train_y)) < 2:
            continue
        raw_train = [rows[i]["features"] for i in train_idx]
        raw_test = [rows[i]["features"] for i in test_idx]
        means, stds = _standardize_train(raw_train)
        std_train = _apply_standardize(raw_train, means, stds)
        std_test = _apply_standardize(raw_test, means, stds)
        w, b = _fit_logistic(std_train, train_y)
        scores = _decision_scores(std_test, w, b)
        for local_i, global_i in enumerate(test_idx):
            cont_oof[global_i] = scores[local_i]

    # Pool the OOF rows that received a continuous prediction.
    keep = [i for i in range(n) if cont_oof[i] is not None]
    if not keep:
        return None, None
    pooled_labels = [labels[i] for i in keep]
    if len(set(pooled_labels)) < 2:
        return None, None  # AUC undefined without both classes in the OOF pool

    pooled_cont = [float(cont_oof[i]) for i in keep]
    pooled_flip = [flip_scores[i] for i in keep]

    cont_auc = auc_mann_whitney(pooled_cont, pooled_labels)  # UNFOLDED (trained sign)
    flip_auc = auc_mann_whitney(pooled_flip, pooled_labels)
    if flip_auc is not None:
        flip_auc = max(flip_auc, 1.0 - flip_auc)  # FOLDED (matches in-sample)

    return (
        float(cont_auc) if cont_auc is not None else None,
        float(flip_auc) if flip_auc is not None else None,
    )


# --- in-sample number (cited, not recomputed) for the contrast ---------------


def _in_sample_continuous_best(family: str) -> Optional[float]:
    """The existing pooled in-sample continuous-best AUC (the FLAGGED ceiling)."""
    p = (
        CELLS_DIR
        / f"X10-{family}"
        / "analysis"
        / f"X10-{family}_pooled_lambda_analysis.json"
    )
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return d.get("continuous_vs_flip", {}).get("continuous_best_auc")


# --- per-family adjudication --------------------------------------------------


def adjudicate_family(
    family: str, gold_by_pid: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    rows = pool_family_rows(family, gold_by_pid)
    n_dmg = sum(1 for r in rows if r["label"] == 1)
    n_gain = sum(1 for r in rows if r["label"] == 0)
    majority = prompt_majority(rows)
    n_minority_prompts, minority_label = distinct_minority_prompts(majority)
    in_sample = _in_sample_continuous_best(family)

    base: Dict[str, Any] = {
        "family": family,
        "n_dmg": n_dmg,
        "n_gain": n_gain,
        "distinct_minority_prompts": n_minority_prompts,
        "minority_label": minority_label,
        "in_sample_continuous_best_auc": in_sample,
    }

    # --- gate: defer if too few distinct minority prompts --------------------
    if n_minority_prompts < MIN_DISTINCT_MINORITY_PROMPTS:
        why = (
            f"distinct {minority_label} prompts = {n_minority_prompts} < gate "
            f"{MIN_DISTINCT_MINORITY_PROMPTS}: prompt-level k={K_FOLDS} CV would "
            "memorize a few specific items, not generalize. The pooled in-sample "
            f"AUC ({_fmt(in_sample)}) is generated by these few minority prompts "
            "repeated across lambdas vs the majority class -- the X11 best-of-8 "
            "imbalance-artifact mechanism. Structural finding IS the verdict; no "
            "held-out AUC computed."
        )
        if family in TASK_DEFERRED_FAMILIES:
            why = "task-deferred (gain n below the power gate). " + why
        base.update(
            {
                "decision": "DEFER",
                "continuous_heldout_auc_mean": None,
                "continuous_heldout_auc_ci95": None,
                "top1_flip_heldout_auc_mean": None,
                "top1_flip_heldout_auc_ci95": None,
                "ci_excludes": None,
                "possibility": "deferred_prompt_level_underpowered",
                "note": why,
            }
        )
        return base

    # --- claim-bearing held-out CV -------------------------------------------
    cont_aucs: List[float] = []
    flip_aucs: List[float] = []
    for seed in SEEDS:
        c, f = _one_repeat_aucs(rows, majority, seed)
        if c is not None and f is not None:
            cont_aucs.append(c)
            flip_aucs.append(f)

    if len(cont_aucs) < 2:
        base.update(
            {
                "decision": "RUN",
                "continuous_heldout_auc_mean": None,
                "continuous_heldout_auc_ci95": None,
                "top1_flip_heldout_auc_mean": None,
                "top1_flip_heldout_auc_ci95": None,
                "ci_excludes": None,
                "possibility": "deferred_prompt_level_underpowered",
                "note": (
                    "RUN gate passed but < 2 valid repeats produced a both-class "
                    "OOF pool; cannot form a CI. Treated as structurally "
                    "under-powered."
                ),
            }
        )
        return base

    cont_arr = np.asarray(cont_aucs, dtype=float)
    flip_arr = np.asarray(flip_aucs, dtype=float)
    cont_lo, cont_hi = (float(x) for x in np.percentile(cont_arr, [2.5, 97.5]))
    flip_lo, flip_hi = (float(x) for x in np.percentile(flip_arr, [2.5, 97.5]))
    cont_mean = float(cont_arr.mean())
    flip_mean = float(flip_arr.mean())

    # Binding success criterion: continuous CI strictly ABOVE top1_flip CI.
    ci_excludes = bool(cont_lo > flip_hi)
    possibility = (
        "2_or_3_imbalance_or_position_a" if ci_excludes else "1_in_sample_overfit"
    )
    if ci_excludes:
        note = (
            "held-out CI-EXCLUSION: continuous CI strictly above top1_flip CI. "
            "In-sample beat SURVIVES held-out under prompt-level CV. Possibilities "
            "(2) imbalance-driven and (3) position-A memorization both remain; "
            "held-out cannot separate them. Flag STAYS DIAGNOSTIC_ONLY -> ESCALATE "
            "to option-shuffle (>=25 shuffled GPU passes; out of scope here)."
        )
    else:
        note = (
            "held-out CI OVERLAP: continuous CI not strictly above top1_flip CI. "
            "The in-sample beat COLLAPSES held-out -> in-sample/imbalance artifact. "
            "Direction-blindness keystone HOLDS for this family; flag RESOLVES."
        )

    base.update(
        {
            "decision": "RUN",
            "n_valid_repeats": len(cont_aucs),
            "continuous_heldout_auc_mean": cont_mean,
            "continuous_heldout_auc_ci95": [cont_lo, cont_hi],
            "top1_flip_heldout_auc_mean": flip_mean,
            "top1_flip_heldout_auc_ci95": [flip_lo, flip_hi],
            "ci_excludes": ci_excludes,
            "possibility": possibility,
            "note": note,
        }
    )
    return base


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


# --- synthesis ----------------------------------------------------------------


def synthesize(per_family: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Keystone synthesis (pre-reg Section 6). HOLDS iff every in-scope family
    resolves to 1_in_sample_overfit or deferred_prompt_level_underpowered;
    ESCALATES iff any claim-bearing family lands 2_or_3_imbalance_or_position_a.
    """
    escalate_fams = [
        f
        for f, d in per_family.items()
        if d.get("possibility") == "2_or_3_imbalance_or_position_a"
    ]
    verdict = "ESCALATE" if escalate_fams else "HELD"
    if verdict == "HELD":
        narrative = (
            "Keystone HELD. Every in-scope family resolves to either an "
            "in-sample/imbalance artifact (held-out CI overlap) or a "
            "prompt-level-underpowered structural deferral. The flagged in-sample "
            "continuous-beats-flip result does NOT survive a prompt-level held-out "
            "check -> the direction-blindness keystone stands; the flag RESOLVES."
        )
    else:
        narrative = (
            "Keystone ESCALATES. Claim-bearing family(ies) "
            f"{escalate_fams} showed a held-out CI-EXCLUSION (continuous CI "
            "strictly above top1_flip CI) under prompt-level CV. Held-out cannot "
            "separate imbalance-driven from position-A-memorization survival; the "
            "flag STAYS DIAGNOSTIC_ONLY and ESCALATES to an option-shuffle "
            "robustness check (>=25 shuffled GPU passes; out of scope here)."
        )
    return {
        "keystone_verdict": verdict,
        "escalate_families": escalate_fams,
        "narrative": narrative,
    }


# --- main ---------------------------------------------------------------------


def run() -> Dict[str, Any]:
    gold_by_pid = _load_gold()
    per_family: Dict[str, Dict[str, Any]] = {}
    for fam in FAMILIES:
        per_family[fam] = adjudicate_family(fam, gold_by_pid)
    synth = synthesize(per_family)

    result = {
        "adjudication": "X10_HELDOUT_PROMPT_LEVEL_CV",
        "prereg_path": str(PREREG_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "provenance": "offline / cpu_only / no_model_load / no_network",
        "deterministic": "numpy.default_rng(seed); seeds 0..19; frozen caches",
        "k_folds": K_FOLDS,
        "n_repeats": N_REPEATS,
        "seeds": list(SEEDS),
        "fold_unit": "prompt (all lambda rows of a prompt in the same fold)",
        "min_distinct_minority_prompts_gate": MIN_DISTINCT_MINORITY_PROMPTS,
        "deployable_features_only": True,
        "gold_features_used": [],
        "feature_names": list(FEATURE_NAMES),
        "logistic_hyperparameters": {
            "n_iter": LOGIT_N_ITER,
            "lr": LOGIT_LR,
            "l2": LOGIT_L2,
            "note": "identical to common.joint_logistic_auc; no tuning",
        },
        "folding_asymmetry": (
            "continuous held-out AUC UNFOLDED (trained sign must hold out-of-sample); "
            "top1_flip held-out AUC FOLDED (fixed indicator; matches in-sample "
            "_compute_dg_aucs)."
        ),
        "ci_method": "across-repeats [2.5, 97.5] percentile of the 20 per-repeat AUCs",
        "success_criterion": SUCCESS_CRITERION_TEXT,
        "caveats": {"tqa_gold_all_position_A": TQA_GOLD_ALL_POSITION_A_CAVEAT},
        "per_family": per_family,
        "keystone_synthesis": synth,
    }
    return result


def _write_result(result: Dict[str, Any]) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys=True for byte-stable output across runs.
    RESULT_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=True, sort_keys=True),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--print-json", action="store_true", help="echo the result JSON to stdout"
    )
    args = parser.parse_args()

    result = run()
    _write_result(result)

    # ASCII-only console summary.
    print("X10 HELD-OUT ADJUDICATION (prompt-level CV; offline/cpu)")
    print(f"  pre-reg : {result['prereg_path']}")
    print(f"  result  : {str(RESULT_PATH.relative_to(PROJECT_ROOT))}")
    print(
        f"  k={result['k_folds']} repeats={result['n_repeats']} "
        f"gate(min_distinct_minority_prompts)={result['min_distinct_minority_prompts_gate']}"
    )
    for fam in FAMILIES:
        d = result["per_family"][fam]
        if d["decision"] == "DEFER":
            print(
                f"  {fam}: DEFER ({d['possibility']}) "
                f"distinct_minority_prompts={d['distinct_minority_prompts']} "
                f"({d['minority_label']}); in_sample={_fmt(d['in_sample_continuous_best_auc'])}"
            )
        else:
            print(
                f"  {fam}: RUN  cont_heldout={_fmt(d['continuous_heldout_auc_mean'])} "
                f"CI{_fmt_ci(d['continuous_heldout_auc_ci95'])} vs "
                f"top1_flip={_fmt(d['top1_flip_heldout_auc_mean'])} "
                f"CI{_fmt_ci(d['top1_flip_heldout_auc_ci95'])} | "
                f"ci_excludes={d['ci_excludes']} -> {d['possibility']} "
                f"(in_sample={_fmt(d['in_sample_continuous_best_auc'])})"
            )
    synth = result["keystone_synthesis"]
    print(f"  KEYSTONE: {synth['keystone_verdict']} (escalate={synth['escalate_families']})")

    if args.print_json:
        print(json.dumps(result, indent=2, ensure_ascii=True, sort_keys=True))


def _fmt_ci(ci: Optional[Sequence[float]]) -> str:
    if not ci:
        return "[n/a]"
    return f"[{ci[0]:.4f},{ci[1]:.4f}]"


if __name__ == "__main__":
    main()
