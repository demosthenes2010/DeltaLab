"""YAML loader for the Operator Autopsy (OA) cloud orchestrator.

This module is the SINGLE SOURCE OF TRUTH for the YAML translation of
``configs/wave_2_operator_autopsy_SCAFFOLD.yaml`` (and any future OA YAML)
consumed by ``scripts/run_operator_autopsy_eval.py``.

OA pipeline lineage:
- The Distiller pipeline (Lane D / DD-* labels) tests patch quality:
  given a fixed donor pool + base + budget, which compression operator
  preserves a target surface while reducing tax. Its YAML schema is
  ``distiller_eval.candidates`` with each candidate naming a per-method
  compression operator (``class_only``, ``svd_truncation``,
  ``topk_tensor``, ``dare``, ``tsv_compress``).
- The Operator Autopsy pipeline (Lane C / OA-* labels) tests
  operator-fitness: at matched magnitude + matched zero-fraction
  controls, does an operator's hidden interference hypothesis make
  it beat magnitude-matched Task Arithmetic by a meaningful margin
  on the operator-relevant axis. Its YAML schema is the top-level
  ``candidates`` block where each candidate names a multi-donor
  weighted sum + optional post-merge operator + per-tensor budget.

The two pipelines REUSE:
- ``delta_lab.distiller.apply_distiller`` (5 backends: ``class_only``,
  ``svd_truncation``, ``topk_tensor``, ``tsv_compress``, ``dare``).
- ``delta_lab.budgets.apply_tensorwise_budget`` (per-tensor budget cap).
- The eval suite loaders (``delta_lab.eval_runner.load_eval_suite``).

The two pipelines DO NOT share the schema or the runtime recipe —
``OperatorCandidateSpec`` is OA-specific and is INCOMPATIBLE with
``delta_lab.schemas.CandidateRecipe`` (used by
``scripts/superllama_v1_candidate_matrix.py``); per the OA-pre-reg's
anti-duplication rule we keep these parallel and reuse only the
math primitives (``apply_distiller``, ``apply_tensorwise_budget``).

Hard Rule #11 (probe-namespace separation) compliance: this module is
imported lazily by ``scripts/run_operator_autopsy_eval.py::main`` only
when ``--config`` is set, so the legacy import path does not regress
when run_distiller_eval is invoked.

Phase 16 § (binding): the OA-* verdict family is operator-fitness;
DD-* is patch quality. This loader does NOT emit either bracket. The
verdict layer downstream of cloud eval is responsible for OA-A / OA-B
/ OA-C / OA-D / OA-E emission.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# Constants — method strings + alias maps
# ---------------------------------------------------------------------------

# Methods the OA YAML schema permits. Six entries:
#   weighted_sum   -> linear weighted sum across donors; no post-merge op
#   identity       -> no-op; base evaluated within the same matrix run
#   dare           -> post-merge DARE (drop_rate, seed) on the summed delta
#   svd_truncation -> post-merge SVD (rank_k) on the summed delta
#   tsv_compress   -> post-merge TSV (rank_fraction) on the summed delta
#   class_only     -> post-merge class-only filter (class_set) on the summed delta
#
# weighted_sum and identity bypass apply_distiller entirely. dare /
# svd_truncation / tsv_compress / class_only dispatch through
# apply_distiller after the per-donor sum is computed.
ALLOWED_OA_METHODS: Tuple[str, ...] = (
    "weighted_sum",
    "identity",
    "dare",
    "svd_truncation",
    "tsv_compress",
    "class_only",
)

# Methods whose post-merge step bypasses apply_distiller (no-op or pure sum).
NON_DISTILLER_METHODS: Tuple[str, ...] = ("weighted_sum", "identity")

# YAML class_set value -> delta_lab.distiller.CLASS_SETS key alias map.
# The OA YAML's class_only candidates use ``class_set: mlp_gate_only`` etc.
# Three of those names match CLASS_SETS verbatim:
#   mlp_gate_only / mlp_down_only / mlp_up_only
# The fourth — ``lm_head_embed_only`` (per OA pre-reg §2.1 lm_head + embed
# combined patch per B3 SP-C lm_head partial-exception finding) — is a
# YAML-only name; the closest CLASS_SETS entry is ``lm_head_and_embed``
# which has identical semantics ({LM_HEAD, EMBED_TOKENS}). Translation
# here is pure rename: the math behind the patch is unchanged.
CLASS_SET_ALIAS_MAP: Dict[str, str] = {
    "mlp_gate_only": "mlp_gate_only",
    "mlp_down_only": "mlp_down_only",
    "mlp_up_only": "mlp_up_only",
    "lm_head_embed_only": "lm_head_and_embed",
}

# YAML method_kwargs key -> apply_distiller kwarg name alias.
# Only one rename today: ``rank_k`` (OA YAML SVD rank) ->
# ``rank`` (apply_distiller's API; consistent with Distiller's YAML).
SVD_RANK_KWARG_ALIASES: Tuple[str, ...] = ("rank_k", "rank")


# ---------------------------------------------------------------------------
# Default values for optional YAML fields
# ---------------------------------------------------------------------------

DEFAULT_SUITE_MAX_PROMPTS: int = 200
DEFAULT_SUITE_MAX_NEW_TOKENS: int = 256
DEFAULT_MAX_PROMPTS_RETENTION: int = 200
DEFAULT_RETENTION_MAX_NEW_TOKENS: int = 256
DEFAULT_SMOKE_MAX_NEW_TOKENS: int = 128
DEFAULT_SMOKE_THRESHOLD: float = 0.1
DEFAULT_MODEL_DTYPE: str = "bfloat16"
DEFAULT_USE_CHAT_TEMPLATE: bool = True

# Materialize dtype: BF16 (default; matches OA pre-reg §0 /
# experiment_metadata.model_dtype convention) or FP32 (post Wave-1.C
# fp32 Path A landing — when bf16 round-trip noise is a concern).
# Strict allowlist; typo surfaces as ValueError before cloud rental.
DEFAULT_MATERIALIZE_DTYPE: str = "bf16"
ALLOWED_MATERIALIZE_DTYPES: Tuple[str, ...] = ("bf16", "fp32")


# ---------------------------------------------------------------------------
# OperatorCandidateSpec dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatorCandidateSpec:
    """One OA candidate: id + method + per-method kwargs + per-donor alphas.

    Mirrors the YAML's ``candidates[i]`` shape:

        - id: control_dare_random_matched
          method: dare
          method_kwargs:
            drop_rate: 0.5
            seed: 42
          donor_alphas:
            openmath2: 1.0
            tulu_31: 1.0
            deepseek_r1_distill: 1.0
            nemotron_nano: 1.0
          beta_rel: 0.005
          notes: "..."

    For ``method: identity`` the YAML may omit ``donor_alphas`` and
    ``beta_rel`` entirely — the candidate is the base model evaluated
    within the same matrix run for sample-size / scorer parity, with
    no donor delta applied. Defaults handle that case.
    """

    id: str
    method: str
    method_kwargs: Dict[str, Any] = field(default_factory=dict)
    donor_alphas: Dict[str, float] = field(default_factory=dict)
    beta_rel: float = 0.0
    notes: str = ""


# ---------------------------------------------------------------------------
# OperatorAutopsyConfig dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatorAutopsyConfig:
    """Resolved configuration for the OA cloud orchestrator.

    All fields are derived from a single YAML; defaults are filled in
    only where the YAML omits an optional field. Fields whose name
    starts with ``_yaml_`` carry the original parsed source for
    downstream audit / provenance logging.
    """

    # The 7 top-level OA YAML blocks (after schema validation).
    experiment_metadata: Dict[str, Any]
    run: Dict[str, Any]
    base_model: Dict[str, Any]
    donors: List[Dict[str, Any]]
    candidates: List[OperatorCandidateSpec]
    eval: Dict[str, Any]
    gates: Dict[str, Any]

    # Cost + wall caps (per OA pre-reg §10).
    cost: Dict[str, Any]
    wall: Dict[str, Any]

    # Activation-status block + load-bearing wave_1c_outcome record.
    activation_status: Dict[str, Any]
    surface_vector_compute: Dict[str, Any]
    wave_1c_outcome: Dict[str, Any]

    # Materialize dtype: bf16 (default) or fp32. Mirrors the
    # DistillerEvalConfig.materialize_dtype field. fp32 doubles
    # per-candidate disk footprint but eliminates the BF16
    # round-trip at materialize-write time.
    materialize_dtype: str = DEFAULT_MATERIALIZE_DTYPE

    # Provenance: original parsed YAML for downstream audit.
    _yaml_source_path: Optional[Path] = None
    _yaml_raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# RuntimeRecipe — the per-candidate dispatch plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeRecipe:
    """Per-candidate runtime dispatch plan.

    Built by ``translate_to_runtime_recipe`` from an
    ``OperatorCandidateSpec`` plus the resolved donor + base paths. The
    materializer consumes this to build the candidate state-dict step by
    step:

      1. For each donor in ``donor_alphas`` keys, compute (donor - base)
         delta. Materialize per-tensor.
      2. Scale each donor's delta by ``donor_alphas[donor_id]``.
      3. Sum the scaled deltas across donors per-tensor (weighted sum).
         For ``identity`` this step is skipped — the candidate is base.
      4. Apply post-merge operator from ``method`` / ``method_kwargs``:
         - ``weighted_sum`` / ``identity``: no-op (skip apply_distiller).
         - ``dare``: dispatch through ``apply_distiller("dare", ...)``.
         - ``svd_truncation``: dispatch through
           ``apply_distiller("svd_truncation", ...)``.
         - ``tsv_compress``: dispatch through
           ``apply_distiller("tsv_compress", ...)``.
         - ``class_only``: dispatch through
           ``apply_distiller("class_only", ...)``.
      5. Apply per-tensor budget cap at ``beta_rel`` via
         ``delta_lab.budgets.apply_tensorwise_budget``. For
         ``identity`` this step is also skipped (no delta to clip).
    """

    candidate_id: str
    method: str

    # Step 4 dispatch info: which apply_distiller method + kwargs to
    # call (None for ``weighted_sum`` and ``identity``).
    apply_distiller_method: Optional[str]
    apply_distiller_kwargs: Dict[str, Any]

    # Step 1-3: per-donor multi-donor scaling + summation. donor_alphas
    # is a Dict[donor_id, alpha], donor_paths maps donor_id -> filesystem
    # path. ``identity`` has empty donor_alphas (no donor weight applied).
    donor_alphas: Dict[str, float]
    donor_paths: Dict[str, str]

    # Step 5: per-tensor budget cap. For ``identity``, beta_rel is 0
    # (no clip — the candidate IS the base, no delta exists).
    beta_rel: float

    # Provenance: base path, materialize dtype, and notes.
    base_path: str
    materialize_dtype: str
    notes: str


# ---------------------------------------------------------------------------
# YAML loader + translator
# ---------------------------------------------------------------------------


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """Load and parse the OA YAML config.

    Returns the raw dict from yaml.safe_load. No schema validation here;
    that is done by load_operator_autopsy_config.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"YAML config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(
            f"YAML root must be a mapping; got {type(cfg).__name__}"
        )
    return cfg


def _validate_candidate_dict(
    raw: Dict[str, Any],
    idx: int,
    donor_ids: Tuple[str, ...],
) -> OperatorCandidateSpec:
    """Validate and convert one YAML candidate dict to an OperatorCandidateSpec.

    Raises KeyError or ValueError on schema violations.
    """
    if not isinstance(raw, dict):
        raise ValueError(
            f"candidates[{idx}] must be a mapping (got "
            f"{type(raw).__name__})"
        )
    if "id" not in raw:
        raise KeyError(f"candidates[{idx}] missing required 'id'")
    if "method" not in raw:
        raise KeyError(
            f"candidates[{idx}] (id={raw.get('id')!r}) missing 'method'"
        )

    cand_id = str(raw["id"])
    method = str(raw["method"])
    if method not in ALLOWED_OA_METHODS:
        raise ValueError(
            f"candidates[{idx}] (id={cand_id!r}) has unknown method "
            f"{method!r}; valid: {list(ALLOWED_OA_METHODS)}"
        )

    method_kwargs = dict(raw.get("method_kwargs", {}) or {})
    notes = str(raw.get("notes", ""))

    # ``identity`` candidates: donor_alphas + beta_rel optional; default
    # to empty / 0.0. The materializer skips both the delta sum and the
    # budget clip for identity, so these defaults are harmless.
    if method == "identity":
        donor_alphas = dict(raw.get("donor_alphas", {}) or {})
        beta_rel = float(raw.get("beta_rel", 0.0))
        return OperatorCandidateSpec(
            id=cand_id,
            method=method,
            method_kwargs=method_kwargs,
            donor_alphas=donor_alphas,
            beta_rel=beta_rel,
            notes=notes,
        )

    # All non-identity candidates require donor_alphas + beta_rel.
    if "donor_alphas" not in raw:
        raise KeyError(
            f"candidates[{idx}] (id={cand_id!r}, method={method!r}) "
            f"missing required 'donor_alphas'"
        )
    raw_alphas = raw["donor_alphas"]
    if not isinstance(raw_alphas, dict) or not raw_alphas:
        raise ValueError(
            f"candidates[{idx}] (id={cand_id!r}) donor_alphas must be a "
            f"non-empty mapping (got {type(raw_alphas).__name__})"
        )

    donor_alphas: Dict[str, float] = {}
    for k, v in raw_alphas.items():
        if k not in donor_ids:
            raise KeyError(
                f"candidates[{idx}] (id={cand_id!r}) donor_alphas key "
                f"{k!r} not in OA donor pool {list(donor_ids)}"
            )
        donor_alphas[str(k)] = float(v)

    if "beta_rel" not in raw:
        raise KeyError(
            f"candidates[{idx}] (id={cand_id!r}, method={method!r}) "
            f"missing required 'beta_rel'"
        )
    beta_rel = float(raw["beta_rel"])

    # Per-method kwarg shape checks — surface typos at YAML-load time.
    if method == "dare":
        if "drop_rate" not in method_kwargs:
            raise KeyError(
                f"candidates[{idx}] (id={cand_id!r}) method=dare "
                f"requires method_kwargs.drop_rate"
            )
        drop_rate = float(method_kwargs["drop_rate"])
        if not 0.0 <= drop_rate < 1.0:
            raise ValueError(
                f"candidates[{idx}] (id={cand_id!r}) method=dare "
                f"drop_rate must be in [0, 1); got {drop_rate}"
            )
    elif method == "svd_truncation":
        # Accept either ``rank_k`` (OA YAML convention) or ``rank``
        # (apply_distiller native).
        if not any(k in method_kwargs for k in SVD_RANK_KWARG_ALIASES):
            raise KeyError(
                f"candidates[{idx}] (id={cand_id!r}) method=svd_truncation "
                f"requires method_kwargs."
                f"{' or method_kwargs.'.join(SVD_RANK_KWARG_ALIASES)}"
            )
    elif method == "tsv_compress":
        if "rank_fraction" not in method_kwargs:
            raise KeyError(
                f"candidates[{idx}] (id={cand_id!r}) method=tsv_compress "
                f"requires method_kwargs.rank_fraction"
            )
    elif method == "class_only":
        if "class_set" not in method_kwargs:
            raise KeyError(
                f"candidates[{idx}] (id={cand_id!r}) method=class_only "
                f"requires method_kwargs.class_set"
            )
        class_set_yaml = str(method_kwargs["class_set"])
        if class_set_yaml not in CLASS_SET_ALIAS_MAP:
            raise ValueError(
                f"candidates[{idx}] (id={cand_id!r}) class_set "
                f"{class_set_yaml!r} not in alias map "
                f"{list(CLASS_SET_ALIAS_MAP)}"
            )

    return OperatorCandidateSpec(
        id=cand_id,
        method=method,
        method_kwargs=method_kwargs,
        donor_alphas=donor_alphas,
        beta_rel=beta_rel,
        notes=notes,
    )


def load_operator_autopsy_config(
    config_path: Path,
) -> OperatorAutopsyConfig:
    """Load + validate the OA YAML, return an OperatorAutopsyConfig.

    Schema rules (strict; raises on violation BEFORE any cloud rental):

      1. Root keys ``run``, ``experiment_metadata``, ``base_model``,
         ``donors``, ``candidates``, ``eval`` are required.
      2. ``donors`` is a non-empty list of dicts each with ``id`` + ``path``.
      3. ``candidates`` is a non-empty list. Every candidate has an ``id``
         + ``method`` (one of ALLOWED_OA_METHODS).
      4. Candidate ids are unique (cloud output dirs collide otherwise).
      5. For non-identity candidates: ``donor_alphas`` is required; every
         key matches a donor in ``donors``; ``beta_rel`` is required.
      6. Per-method kwarg presence: ``dare`` -> drop_rate; ``svd_truncation``
         -> rank_k or rank; ``tsv_compress`` -> rank_fraction;
         ``class_only`` -> class_set in CLASS_SET_ALIAS_MAP.
      7. ``materialize_dtype`` (top-level, optional) defaults to "bf16";
         only "bf16" or "fp32" valid.

    Raises
    ------
    FileNotFoundError, KeyError, ValueError on schema violation.
    """
    cfg = load_yaml_config(config_path)

    for required in (
        "run",
        "experiment_metadata",
        "base_model",
        "donors",
        "candidates",
        "eval",
    ):
        if required not in cfg:
            raise KeyError(
                f"{config_path}: YAML missing required top-level key "
                f"{required!r}"
            )

    # base_model: required to be a mapping with at least 'id' + 'path'.
    base_model = cfg["base_model"]
    if not isinstance(base_model, dict):
        raise ValueError(
            f"{config_path}: 'base_model' must be a mapping (got "
            f"{type(base_model).__name__})"
        )
    for required in ("id", "path"):
        if required not in base_model:
            raise KeyError(
                f"{config_path}: base_model missing required key "
                f"{required!r}"
            )

    # donors: non-empty list with unique ids.
    raw_donors = cfg["donors"]
    if not isinstance(raw_donors, list) or not raw_donors:
        raise ValueError(
            f"{config_path}: 'donors' must be a non-empty list (got "
            f"{type(raw_donors).__name__})"
        )
    donor_ids: List[str] = []
    seen_donor_ids: Dict[str, int] = {}
    for idx, d in enumerate(raw_donors):
        if not isinstance(d, dict):
            raise ValueError(
                f"{config_path}: donors[{idx}] must be a mapping"
            )
        for required in ("id", "path"):
            if required not in d:
                raise KeyError(
                    f"{config_path}: donors[{idx}] missing required key "
                    f"{required!r}"
                )
        did = str(d["id"])
        if did in seen_donor_ids:
            raise ValueError(
                f"{config_path}: donors duplicate id {did!r} at "
                f"indices {seen_donor_ids[did]} and {idx}"
            )
        seen_donor_ids[did] = idx
        donor_ids.append(did)
    donor_ids_t = tuple(donor_ids)

    # candidates: non-empty list with unique ids.
    raw_candidates = cfg["candidates"]
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError(
            f"{config_path}: 'candidates' must be a non-empty list (got "
            f"{type(raw_candidates).__name__})"
        )
    candidates: List[OperatorCandidateSpec] = []
    seen_candidate_ids: Dict[str, int] = {}
    for idx, raw in enumerate(raw_candidates):
        spec = _validate_candidate_dict(raw, idx, donor_ids_t)
        if spec.id in seen_candidate_ids:
            raise ValueError(
                f"{config_path}: candidates duplicate id {spec.id!r} at "
                f"indices {seen_candidate_ids[spec.id]} and {idx}; "
                f"candidate ids must be unique (cloud output dirs collide "
                f"otherwise)"
            )
        seen_candidate_ids[spec.id] = idx
        candidates.append(spec)

    # materialize_dtype: optional top-level field, strict allowlist.
    materialize_dtype = str(
        cfg.get("materialize_dtype", DEFAULT_MATERIALIZE_DTYPE)
    )
    if materialize_dtype not in ALLOWED_MATERIALIZE_DTYPES:
        raise ValueError(
            f"{config_path}: materialize_dtype {materialize_dtype!r} "
            f"is not one of {list(ALLOWED_MATERIALIZE_DTYPES)}; "
            f"only 'bf16' and 'fp32' are supported."
        )

    # Eval block: needs at least 'suites' (list) for the multi-rail loop +
    # 'retention_suite' for the special-case retention rail.
    ev = cfg["eval"]
    if not isinstance(ev, dict):
        raise ValueError(
            f"{config_path}: 'eval' must be a mapping (got "
            f"{type(ev).__name__})"
        )
    if "retention_suite" not in ev:
        raise KeyError(
            f"{config_path}: eval.retention_suite is required"
        )
    if "suites" not in ev or not isinstance(ev["suites"], list) or not ev["suites"]:
        raise ValueError(
            f"{config_path}: eval.suites must be a non-empty list"
        )
    seen_suite_ids: Dict[str, int] = {}
    for sidx, s in enumerate(ev["suites"]):
        if not isinstance(s, dict):
            raise ValueError(
                f"{config_path}: eval.suites[{sidx}] must be a mapping"
            )
        if "id" not in s:
            raise KeyError(
                f"{config_path}: eval.suites[{sidx}] missing required 'id'"
            )
        if "path" not in s:
            raise KeyError(
                f"{config_path}: eval.suites[{sidx}] (id={s['id']!r}) "
                f"missing required 'path'"
            )
        sid = str(s["id"])
        if sid in seen_suite_ids:
            raise ValueError(
                f"{config_path}: eval.suites duplicate id {sid!r} at "
                f"indices {seen_suite_ids[sid]} and {sidx}; "
                f"suite ids must be unique (acq_scores[id] = score "
                f"otherwise silently overwrites)"
            )
        seen_suite_ids[sid] = sidx

    return OperatorAutopsyConfig(
        experiment_metadata=dict(cfg.get("experiment_metadata", {}) or {}),
        run=dict(cfg.get("run", {}) or {}),
        base_model=dict(base_model),
        donors=[dict(d) for d in raw_donors],
        candidates=candidates,
        eval=dict(ev),
        gates=dict(cfg.get("gates", {}) or {}),
        cost=dict(cfg.get("cost", {}) or {}),
        wall=dict(cfg.get("wall", {}) or {}),
        activation_status=dict(cfg.get("activation_status", {}) or {}),
        surface_vector_compute=dict(
            cfg.get("surface_vector_compute", {}) or {}
        ),
        wave_1c_outcome=dict(cfg.get("wave_1c_outcome", {}) or {}),
        materialize_dtype=materialize_dtype,
        _yaml_source_path=Path(config_path),
        _yaml_raw=cfg,
    )


# ---------------------------------------------------------------------------
# RuntimeRecipe builder
# ---------------------------------------------------------------------------


def translate_to_runtime_recipe(
    spec: OperatorCandidateSpec,
    donor_paths: Dict[str, str],
    base_path: str,
    *,
    materialize_dtype: str = DEFAULT_MATERIALIZE_DTYPE,
) -> RuntimeRecipe:
    """Build a RuntimeRecipe from one OperatorCandidateSpec.

    Translates the YAML's ``method`` + ``method_kwargs`` into:
      - ``apply_distiller_method`` (None for weighted_sum / identity).
      - ``apply_distiller_kwargs`` (per-method shape; renames as needed).
      - ``donor_alphas`` (per-donor scale factor; identity has empty).
      - ``donor_paths`` filtered to the donors this candidate uses.
      - ``beta_rel`` (post-merge per-tensor budget cap).

    Per-method translation rules:

    weighted_sum / identity:
        ``apply_distiller_method = None``; the materializer's step 4 is
        a no-op. ``identity`` further has empty donor_alphas (no
        per-donor delta is summed at all; the candidate IS the base).

    dare:
        ``apply_distiller_method = "dare"``; kwargs are
        ``{"drop_rate": <YAML drop_rate>, "seed": <YAML seed>}``. Note
        that the apply_distiller("dare", ...) handler takes a
        ``generator`` kwarg, not a ``seed`` directly; the materializer
        constructs the generator from the seed at apply time.

    svd_truncation:
        ``apply_distiller_method = "svd_truncation"``; kwargs are
        ``{"rank": <YAML rank_k or rank>}``. The OA YAML uses ``rank_k``
        (matching the OA pre-reg's §2.1 SVD entry); we translate to the
        apply_distiller native ``rank``.

    tsv_compress:
        ``apply_distiller_method = "tsv_compress"``; kwargs are
        ``{"rank_fraction": <YAML rank_fraction>}``.

    class_only:
        ``apply_distiller_method = "class_only"``; kwargs are
        ``{"class_set_name": <CLASS_SET_ALIAS_MAP[YAML class_set]>}``.
        The OA YAML's ``lm_head_embed_only`` translates to the
        delta_lab.distiller.CLASS_SETS entry ``lm_head_and_embed``.

    Parameters
    ----------
    spec : OperatorCandidateSpec
    donor_paths : Dict[str, str]
        Map from donor_id to filesystem path. Must contain every key in
        ``spec.donor_alphas``.
    base_path : str
        Filesystem path to the base model.
    materialize_dtype : str, default "bf16"
        Propagates to the runtime recipe so the materialize layer can
        write the candidate as bf16 or fp32.

    Returns
    -------
    RuntimeRecipe
    """
    if materialize_dtype not in ALLOWED_MATERIALIZE_DTYPES:
        raise ValueError(
            f"materialize_dtype {materialize_dtype!r} not in "
            f"{list(ALLOWED_MATERIALIZE_DTYPES)}"
        )

    # Validate donor_paths covers donor_alphas.
    missing = [d for d in spec.donor_alphas if d not in donor_paths]
    if missing:
        raise KeyError(
            f"translate_to_runtime_recipe: donor_paths missing donor(s) "
            f"{missing} for candidate {spec.id!r}"
        )
    filtered_donor_paths = {
        d: donor_paths[d] for d in spec.donor_alphas
    }

    if spec.method in NON_DISTILLER_METHODS:
        return RuntimeRecipe(
            candidate_id=spec.id,
            method=spec.method,
            apply_distiller_method=None,
            apply_distiller_kwargs={},
            donor_alphas=dict(spec.donor_alphas),
            donor_paths=filtered_donor_paths,
            beta_rel=spec.beta_rel,
            base_path=str(base_path),
            materialize_dtype=materialize_dtype,
            notes=spec.notes,
        )

    apply_distiller_kwargs: Dict[str, Any] = {}
    if spec.method == "dare":
        apply_distiller_kwargs["drop_rate"] = float(
            spec.method_kwargs["drop_rate"]
        )
        if "seed" in spec.method_kwargs:
            apply_distiller_kwargs["seed"] = int(
                spec.method_kwargs["seed"]
            )
    elif spec.method == "svd_truncation":
        # Accept ``rank_k`` (OA YAML) or ``rank`` (apply_distiller native).
        rank_value: Optional[int] = None
        for alias in SVD_RANK_KWARG_ALIASES:
            if alias in spec.method_kwargs:
                rank_value = int(spec.method_kwargs[alias])
                break
        # _validate_candidate_dict already requires one of these keys to
        # be present for svd_truncation, so rank_value is non-None here.
        apply_distiller_kwargs["rank"] = rank_value
    elif spec.method == "tsv_compress":
        apply_distiller_kwargs["rank_fraction"] = float(
            spec.method_kwargs["rank_fraction"]
        )
    elif spec.method == "class_only":
        yaml_class_set = str(spec.method_kwargs["class_set"])
        apply_distiller_kwargs["class_set_name"] = (
            CLASS_SET_ALIAS_MAP[yaml_class_set]
        )

    return RuntimeRecipe(
        candidate_id=spec.id,
        method=spec.method,
        apply_distiller_method=spec.method,
        apply_distiller_kwargs=apply_distiller_kwargs,
        donor_alphas=dict(spec.donor_alphas),
        donor_paths=filtered_donor_paths,
        beta_rel=spec.beta_rel,
        base_path=str(base_path),
        materialize_dtype=materialize_dtype,
        notes=spec.notes,
    )


__all__ = [
    # Public API
    "OperatorCandidateSpec",
    "OperatorAutopsyConfig",
    "RuntimeRecipe",
    "load_yaml_config",
    "load_operator_autopsy_config",
    "translate_to_runtime_recipe",
    # Constants
    "ALLOWED_OA_METHODS",
    "NON_DISTILLER_METHODS",
    "CLASS_SET_ALIAS_MAP",
    "SVD_RANK_KWARG_ALIASES",
    "DEFAULT_SUITE_MAX_PROMPTS",
    "DEFAULT_SUITE_MAX_NEW_TOKENS",
    "DEFAULT_MAX_PROMPTS_RETENTION",
    "DEFAULT_RETENTION_MAX_NEW_TOKENS",
    "DEFAULT_SMOKE_MAX_NEW_TOKENS",
    "DEFAULT_SMOKE_THRESHOLD",
    "DEFAULT_MODEL_DTYPE",
    "DEFAULT_USE_CHAT_TEMPLATE",
    "DEFAULT_MATERIALIZE_DTYPE",
    "ALLOWED_MATERIALIZE_DTYPES",
]
