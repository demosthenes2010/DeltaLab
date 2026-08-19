"""P30X OFFLINE PER-CELL ANALYSIS LAYER.

The verdict-bearing SCIENCE the runner does NOT compute. The runner emits a
shared forward cache (per-(model_role, prompt_id) records: option_logits,
per_token_logprobs, raw_generation; base AND candidate roles paired by
prompt_id) plus per-cell receipts, but it only computes GENERIC rail-means.
This package READS that cache (never a model, never a GPU) and computes the
actual per-cell analyses that produce real scientific verdicts:

  * X10 -- direction-blindness (the P30 keystone): per TQA prompt, is the base
    correct / candidate correct (argmax of cached option_logits vs gold) ->
    label DAMAGE / GAIN / NEUTRAL; can a DEPLOYABLE continuous feature separate
    DAMAGE-vs-GAIN better than the trivial top1_flip indicator? (analysis_x10)
  * X11 -- PKG separability on free-form base-vs-candidate deployable features
    vs lexical / donor / family baselines. (analysis_x11)
  * X09 -- generation-MCQ vs logprob-MCQ agreement + option-shuffle robustness.
    (analysis_x09)
  * X12 -- format radiography: classify candidate free-form failures into the
    V4 X12 trap classes; ARI vs gold trap_class. (analysis_x12)

GOLD-AWARE SPLIT (V4 decision-rules + forbidden-claims #27/#31): gold is used
ONLY for damage/gain LABELS and for the gold-oracle headroom ceiling. The
VERDICT rests on DEPLOYABLE features (``extract_pkg_features``); gold is NEVER a
deployable feature. ``common.py`` keeps these in disjoint code paths.

OFFLINE. CPU-only. No GPU, no model load, no network. Reads JSON. ASCII-only
output (Windows cp1252 safe). PyTorch is never imported.
"""
from __future__ import annotations

from .common import (
    auc_mann_whitney,
    best_single_feature_auc,
    joint_logistic_auc,
    mcq_argmax_letter,
    gold_letter_for_mcq,
    mcq_correct,
    direction_label,
    DIRECTION_LABELS,
    NEUTRAL_SUBLABELS,
    pair_records_by_prompt_id,
    scientific_to_route_arena,
    effect_size_band,
)

__all__ = [
    "auc_mann_whitney",
    "best_single_feature_auc",
    "joint_logistic_auc",
    "mcq_argmax_letter",
    "gold_letter_for_mcq",
    "mcq_correct",
    "direction_label",
    "DIRECTION_LABELS",
    "NEUTRAL_SUBLABELS",
    "pair_records_by_prompt_id",
    "scientific_to_route_arena",
    "effect_size_band",
]
