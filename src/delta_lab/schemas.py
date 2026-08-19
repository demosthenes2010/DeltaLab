"""Core data schemas for the Delta Lab.

All structured data flows through these Pydantic models. They define the
contract between modules and ensure JSON/YAML serialization is consistent.
"""
from __future__ import annotations

import hashlib
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CompatibilityVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    QUARANTINE = "QUARANTINE"
    REJECT = "REJECT"


class DonorAdmission(str, Enum):
    ADMIT_MAIN_GRID = "ADMIT_MAIN_GRID"
    EVAL_ONLY = "EVAL_ONLY"
    QUARANTINE = "QUARANTINE"
    REJECT = "REJECT"


class CandidateVerdict(str, Enum):
    PROMOTE_STRONG = "PROMOTE_STRONG"
    PROMOTE_WEAK = "PROMOTE_WEAK"
    FRAGILE_WIN = "FRAGILE_WIN"
    NO_PROMOTE = "NO_PROMOTE"
    HOLD = "HOLD"
    REJECT = "REJECT"


class MergeMethod(str, Enum):
    LINEAR = "linear"
    TASK_ARITHMETIC = "task_arithmetic"
    GLOBAL_DRIFT_BUDGETED = "global_drift_budgeted"
    TENSORWISE_DRIFT_BUDGETED = "tensorwise_drift_budgeted"
    SIGN_CONSENSUS = "sign_consensus"
    DONOR_PREBUDGET_THEN_SUM = "donor_prebudget_then_sum"
    DONOR_PREBUDGET_SENS_ROUTED = "donor_prebudget_sens_routed"


class TensorClass(str, Enum):
    EMBED_TOKENS = "embed_tokens"
    LM_HEAD = "lm_head"
    ATTENTION_Q = "attention_q_proj"
    ATTENTION_K = "attention_k_proj"
    ATTENTION_V = "attention_v_proj"
    ATTENTION_O = "attention_o_proj"
    MLP_GATE = "mlp_gate_proj"
    MLP_UP = "mlp_up_proj"
    MLP_DOWN = "mlp_down_proj"
    NORM = "norm"
    OTHER = "other"


class EvalTier(str, Enum):
    TIER0_SMOKE = "tier0_smoke"
    TIER1_RETENTION = "tier1_retention"
    TIER2_ACQUISITION = "tier2_acquisition"
    TIER3_EXPANDED = "tier3_expanded"


# ---------------------------------------------------------------------------
# Core references
# ---------------------------------------------------------------------------

class ModelRef(BaseModel):
    id: str
    path: str
    family: str = ""
    claimed_parent: str = ""
    domain: str = ""
    license: str = "unknown"
    revision: str = ""
    trust_remote_code: bool = False


# ---------------------------------------------------------------------------
# Compatibility
# ---------------------------------------------------------------------------

class HashRecord(BaseModel):
    base_config_sha256: str = ""
    donor_config_sha256: str = ""
    base_tokenizer_identity_sha256: str = ""
    donor_tokenizer_identity_sha256: str = ""
    base_prompting_metadata_sha256: str = ""
    donor_prompting_metadata_sha256: str = ""


class CompatibilityReport(BaseModel):
    base_id: str
    donor_id: str
    compatibility: CompatibilityVerdict
    family: str = ""
    config_match: bool = True
    tokenizer_identity_match: bool = True
    prompting_metadata_match: bool = True
    dual_template_eval_required: bool = False
    tensor_name_match: bool = True
    tensor_shape_match: bool = True
    architecture_warnings: List[str] = Field(default_factory=list)
    quarantine_reasons: List[str] = Field(default_factory=list)
    hashes: HashRecord = Field(default_factory=HashRecord)
    lineage_sanity: Dict[str, float] = Field(default_factory=dict)
    timestamp: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Tensor / Layer metrics
# ---------------------------------------------------------------------------

class TensorMetric(BaseModel):
    tensor_name: str
    tensor_shape: List[int]
    tensor_class: TensorClass = TensorClass.OTHER
    layer_index: int = -1
    delta_norm: float = 0.0
    delta_relative_norm: float = 0.0
    delta_mean: float = 0.0
    delta_std: float = 0.0
    delta_abs_p50: float = 0.0
    delta_abs_p95: float = 0.0
    delta_abs_p99: float = 0.0
    delta_abs_p999: float = 0.0
    delta_max_abs: float = 0.0
    base_norm: float = 0.0
    donor_norm: float = 0.0
    cosine_with_other_donors: Dict[str, float] = Field(default_factory=dict)
    sign_agreement: Dict[str, float] = Field(default_factory=dict)


class LayerMetric(BaseModel):
    layer_index: int
    layer_delta_norm: float = 0.0
    layer_relative_delta_norm: float = 0.0
    layer_delta_share: float = 0.0
    attention_share: float = 0.0
    mlp_share: float = 0.0
    norm_share: float = 0.0


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

class DonorFingerprint(BaseModel):
    donor_id: str
    base_id: str
    compatibility: CompatibilityVerdict = CompatibilityVerdict.PASS
    admission: DonorAdmission = DonorAdmission.EVAL_ONLY
    global_delta_norm: float = 0.0
    global_relative_delta_norm: float = 0.0
    num_tensors_changed: int = 0
    num_tensors_near_zero: int = 0
    mean_tensor_relative_drift: float = 0.0
    median_tensor_relative_drift: float = 0.0
    max_tensor_relative_drift: float = 0.0
    delta_gini: float = 0.0
    embedding_share: float = 0.0
    lm_head_share: float = 0.0
    attention_share: float = 0.0
    mlp_share: float = 0.0
    norm_share: float = 0.0
    tensor_metrics: List[TensorMetric] = Field(default_factory=list)
    layer_metrics: List[LayerMetric] = Field(default_factory=list)
    domain: str = ""
    license: str = "unknown"
    timestamp: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Merge policy (policy sweep harness)
# ---------------------------------------------------------------------------

class MergePolicy(BaseModel):
    """A named tensor-class weighting policy for the policy sweep harness.

    Each key in tensor_class_multipliers corresponds to a tensor class
    recognized by get_tensor_budget_multiplier: embed_tokens, lm_head,
    attention_o_proj, attention_qkv, mlp, norm.
    """
    name: str
    tensor_class_multipliers: Dict[str, float]
    description: str = ""


# ---------------------------------------------------------------------------
# Candidate recipes and manifests
# ---------------------------------------------------------------------------

class CandidateRecipe(BaseModel):
    candidate_id: str
    method: MergeMethod
    donor_ids: List[str]
    alphas: List[float]
    beta_rel: float = 0.0
    tensor_class_multipliers: Dict[str, float] = Field(default_factory=dict)
    donor_beta_rels: List[float] = Field(default_factory=list)
    donor_tensor_class_multipliers: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    donor_tensor_class_allowlist: Dict[str, List[str]] = Field(default_factory=dict)
    donor_tensor_class_blocklist: Dict[str, List[str]] = Field(default_factory=dict)
    final_beta_rel: float = 0.0
    sign_consensus_threshold: float = 0.5
    canonical_global_budget: bool = True
    allow_shared_row_partial_merge: bool = False  # if True, partial-merge embed/lm_head when only vocab dim differs
    is_baseline: bool = False
    is_matched_drift_control: bool = False
    matched_to: str = ""
    predicted_global_drift: float = 0.0
    predicted_relative_drift: float = 0.0
    skip_reason: Optional[str] = None


class CandidateManifest(BaseModel):
    candidate_id: str
    recipe: CandidateRecipe
    base_model_hash: str = ""
    donor_hashes: Dict[str, str] = Field(default_factory=dict)
    output_path: str = ""
    materialized: bool = False
    load_test_passed: bool = False
    smoke_test_passed: bool = False
    drift_abs: float = 0.0
    drift_abs_bf16: Optional[float] = None
    drift_quantization_noise: Optional[float] = None
    drift_rel_base: float = 0.0
    drift_rel_donor: Dict[str, float] = Field(default_factory=dict)
    drift_rel_raw_recipe: float = 0.0
    per_tensor_drift: Dict[str, float] = Field(default_factory=dict)
    top_drift_tensors: List[Tuple[str, float]] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)
    # Smoke-mode bookkeeping (set by streaming_materialize when the
    # caller passes max_tensors=N to truncate the loop early). Populated
    # only on partial materializations; ``materialized`` will be False.
    smoke_truncated_at: Optional[int] = None
    smoke_total_tensors: Optional[int] = None


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

class EvalItem(BaseModel):
    prompt_id: str
    category: str = ""
    prompt: str = ""
    expected: str = ""
    scoring_method: str = "exact_match"
    # R13 T2 SMART-DISPATCH-SCORER-001: optional per-item routing class
    # used by `score_smart_dispatch` to map an item to a per-class scorer
    # (e.g. ``"numeric_final_answer"`` -> route to numeric scorer rather
    # than the suite's default ``mcq_letter``). Falls back to ``category``
    # if unset; the smart-dispatch scorer falls back to ``mcq_letter`` if
    # neither resolves to a known route. Additive / non-breaking: existing
    # YAMLs without this field continue to load unchanged.
    dispatch_class: Optional[str] = None


class EvalResult(BaseModel):
    model_id: str
    suite_name: str
    tier: EvalTier
    total_prompts: int = 0
    scores_by_category: Dict[str, float] = Field(default_factory=dict)
    composite_score: float = 0.0
    format_score: float = 0.0
    safety_score: float = 0.0
    raw_generations_path: str = ""
    timestamp: float = Field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

class BootstrapCI(BaseModel):
    point: float = 0.0
    lower: float = 0.0
    upper: float = 0.0
    n_resamples: int = 1000
    ci_level: float = 0.90


class CandidateScore(BaseModel):
    candidate_id: str
    retention: float = 0.0
    retention_loss: float = 0.0
    acquisition_by_donor: Dict[str, float] = Field(default_factory=dict)
    recovery_by_donor: Dict[str, float] = Field(default_factory=dict)
    format_loss: float = 0.0
    safety_loss: float = 0.0
    drift_abs: float = 0.0
    drift_rel_base: float = 0.0
    utility_conservative: float = 0.0
    utility_balanced: float = 0.0
    utility_aggressive: float = 0.0
    verdict: CandidateVerdict = CandidateVerdict.NO_PROMOTE
    verdict_reason: str = ""
    within_noise_band: bool = False
    on_pareto_frontier: bool = False
    bootstrap_retention: Optional[BootstrapCI] = None
    bootstrap_utility: Optional[BootstrapCI] = None
    # Category-delta vector fields
    category_deltas: Dict[str, float] = Field(default_factory=dict)
    category_damage_norm: float = 0.0
    category_gain_norm: float = 0.0
    category_redistribution: float = 0.0
    # Prompt-flip summary fields
    prompt_flips_gained: int = 0
    prompt_flips_lost: int = 0
    prompt_flips_net: int = 0


# ---------------------------------------------------------------------------
# Run summary
# ---------------------------------------------------------------------------

class DiskPreflight(BaseModel):
    free_gb: float = 0.0
    estimated_peak_gb: float = 0.0
    passes: bool = False


class RunSummary(BaseModel):
    run_id: str
    run_dir: str = ""
    base_model: ModelRef
    donors: List[ModelRef] = Field(default_factory=list)
    num_metric_candidates: int = 0
    num_materialized: int = 0
    num_evaluated: int = 0
    best_naive_candidate: str = ""
    best_budgeted_candidate: str = ""
    any_promoted: bool = False
    promotion_reason: str = ""
    next_recommendation: str = ""
    candidate_scores: List[CandidateScore] = Field(default_factory=list)
    disk_preflight: Optional[DiskPreflight] = None
    environment: Dict[str, str] = Field(default_factory=dict)
    start_time: float = Field(default_factory=time.time)
    end_time: float = 0.0
    errors: List[str] = Field(default_factory=list)

    # Free-form, opaque-to-the-framework metadata propagated from YAML's
    # ``experiment_metadata`` block (experiment_id, hypothesis, predicted
    # outcome, notes, etc.). Lives in run_summary.json + the executive
    # report so dashboards can group runs without re-parsing YAML.
    experiment_metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LLAMA_TENSOR_CLASS_MAP = {
    "model.embed_tokens.weight": TensorClass.EMBED_TOKENS,
    "lm_head.weight": TensorClass.LM_HEAD,
    "model.norm.weight": TensorClass.NORM,
}

LLAMA_LAYER_PATTERNS = {
    "self_attn.q_proj": TensorClass.ATTENTION_Q,
    "self_attn.k_proj": TensorClass.ATTENTION_K,
    "self_attn.v_proj": TensorClass.ATTENTION_V,
    "self_attn.o_proj": TensorClass.ATTENTION_O,
    "mlp.gate_proj": TensorClass.MLP_GATE,
    "mlp.up_proj": TensorClass.MLP_UP,
    "mlp.down_proj": TensorClass.MLP_DOWN,
    "input_layernorm": TensorClass.NORM,
    "post_attention_layernorm": TensorClass.NORM,
}


def classify_tensor(name: str) -> Tuple[TensorClass, int]:
    """Classify a tensor name into TensorClass and layer index."""
    if name in LLAMA_TENSOR_CLASS_MAP:
        return LLAMA_TENSOR_CLASS_MAP[name], -1
    for pattern, tc in LLAMA_LAYER_PATTERNS.items():
        if pattern in name:
            parts = name.split(".")
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts):
                    try:
                        return tc, int(parts[i + 1])
                    except ValueError:
                        pass
            return tc, -1
    return TensorClass.OTHER, -1


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 of a file in streaming fashion."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
