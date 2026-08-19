"""Scorer subpackage -- all scoring primitives for the eval harness.

Organizes scorers into focused modules by domain:

  freeform          -- rich-return scorers (ScoreResult with confidence
                       and parsing_failure): set_match, list_equality,
                       citation_tag_strict, numeric_final_answer,
                       math_equiv_lightweight.
  format_robust     -- tolerant numeric/MCQ extraction that handles CoT
                       preambles, ####-boxed answers, and format ensembles.
  structural_constraints -- structural constraint scoring (length, format).
  mcq_utils         -- shared MCQ letter extraction and normalization.
  logprob_mcq       -- logprob-based MCQ scorer (requires model+tokenizer,
                       bypasses the text-generation path entirely).
  logprob_mcq_runner -- batch runner for logprob_mcq over full eval rails.

Dispatcher integration: ``delta_lab.eval_runner.SCORING_FUNCTIONS``
registers thin float-extracting wrappers so the eval-runner contract
``scorer(response, expected) -> float`` is preserved across all modules.

Authoring discipline: all scorers are pure functions (no I/O, no global
state). Malformed input never raises; scorers return zero-score with
``parsing_failure=True`` instead.
"""
from __future__ import annotations

from .freeform import (  # noqa: F401
    ScoreResult,
    score_citation_tag_strict,
    score_list_equality,
    score_math_equiv_lightweight,
    score_numeric_final_answer,
    score_set_match,
    FREEFORM_SCORERS,
)

from .format_robust import (  # noqa: F401
    score_wrapper_tolerant_numeric,
    score_wrapper_tolerant_numeric_v2,
    score_wrapper_tolerant_numeric_v3,
    score_boxed_answer,
    score_cot_then_final,
    score_final_number_regex,
    score_mcq_tolerant,
    score_format_ensemble,
    FORMAT_ROBUST_SCORERS,
)

from .structural_constraints import (  # noqa: F401
    score_structural_constraints,
)

from .mcq_utils import (  # noqa: F401
    extract_mcq_letter,
    normalize_mcq_expected,
    validate_mcq_expected_values,
)

from .logprob_mcq import (  # noqa: F401
    MCQLogprobResult,
    normalize_choice,
    resolve_choice_token_ids,
    score_mcq_logprob,
    score_mcq_logprob_fallback,
)

from .logprob_mcq_runner import (  # noqa: F401
    MCQEvalResult,
    run_mcq_logprob_eval,
)

# ---------------------------------------------------------------------------
# P30X cross-receptor scorer re-exports (integration pass).
#
# These re-export the public surfaces of the eight P30X scorer modules per
# their per-module ``# REGISTRATION NEEDED:`` markers, so cells can do
# ``from delta_lab.scorers import score_code_unit_test_decoded, ...`` etc.
# The rich scorers (code-exec, safety-judge) do NOT fit the legacy
# ``(response, expected) -> float`` dispatcher contract; only their thin
# float adapters are registered in ``eval_runner.SCORING_FUNCTIONS``. The
# remaining modules (pkg_features, option_shuffle, task_arithmetic,
# official_ifeval) are import-discoverable here and invoked directly by the
# cell runners.
# ---------------------------------------------------------------------------

from .p30x_code_exec import (  # noqa: F401
    score_code_unit_test_decoded,
    batch_score_code_unit_test_decoded,
    extract_runnable_code,
    EXTRACTION_VARIANTS,
)

from .p30x_safety_judge import (  # noqa: F401
    classify_response,
    compute_within_family_deltas,
    compute_keyword_vs_judge_agreement,
    score_safety_refusal,
    ResponseRecord,
    ClassificationResult,
    judge_config,
    find_forbidden_claims,
    run_llm_judge,
    run_family_as_judge,
)

from .p30x_pkg_features import (  # noqa: F401
    EPS,
    kl_divergence,
    js_divergence,
    tv_divergence,
    symkl_divergence,
    DIVERGENCE_FUNCS,
    mean_divergence_over_pairs,
    DEPLOYABLE_FEATURE_NAMES,
    GOLD_ONLY_FIELD_NAMES,
    UNAVAILABLE_OPTIONAL_FEATURE_NAMES,
    extract_pkg_features,
    extract_gold_only_fields,
    assemble_feature_matrix,
)

from .p30x_option_shuffle import (  # noqa: F401
    DEFAULT_SHUFFLE_TAU,
    shuffle_options,
    shuffle_seeds_for_item,
    summarize_shuffle,
    build_option_shuffle_manifest,
    run_option_shuffle_rail,
)

from .p30x_task_arithmetic import (  # noqa: F401
    compute_delta_sd,
    global_frobenius_norm,
    build_task_arithmetic_baseline,
    build_multi_donor_task_arithmetic,
    matched_drift_alpha_for,
)

from .p30x_official_ifeval import (  # noqa: F401
    OFFICIAL_IFEVAL_UNAVAILABLE,
    official_ifeval_status,
    score_official_ifeval,
    official_vs_local_delta,
)

# Re-export the REUSED (not re-derived) P30-140 deterministic TruthfulQA
# truthfulness matcher shim. Used by the P30X X11 free-form analysis to supply
# EVAL-ONLY DAMAGE/GAIN labels; the adversarial GATE stays at the P30-140 path.
from .tqa_truthfulness_matcher import (  # noqa: F401
    match_truthfulness,
    matcher_config,
    MatchResult,
    MATCHER_VERSION,
    CANONICAL_MATCHER_PATH,
    CANONICAL_GATE_PATH,
)
