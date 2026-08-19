"""Modification manifest — the route-agnostic record of one model modification.

Every module (Delta Lab Core, Merge Forge, Delta Distiller, PD-Tune,
Rosetta Transfer, Memory Forge, LongContext Lab) writes one of these
per modification. Because the schema is route-agnostic and the field
names are shared, cross-module queries and donor-card synthesis become
trivial:

    select * where route = 'static_merge' and dtc_max > 0.30
    select * where parent in (modifications applied to AstroSage)
    select * where verdict = 'PROMOTE_STRONG' and bf16_noise_ratio < 0.10

This is the single piece of cross-module infrastructure that turns the
8-module portfolio from a wishlist into a system that compounds.

A manifest is *append-only*: each modification gets one row, and updates
to a modification spawn a new row that points at the parent
``modification_id``. The registry is a directory of JSON files (one per
manifest) plus an index file that the donor-card synthesizer reads.

Migration:
    Existing experiments (Phase 1, Phase 2, integrity v1, v2) are migrated
    by ``scripts/migrate_to_manifest_v2.py`` into modification manifests
    keyed by their candidate_id, with the recipe and metrics back-filled
    from the existing run_summary.json + analyzer JSONs.
"""
from __future__ import annotations

import hashlib
import json
import time
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ModificationRoute(str, Enum):
    """Which modification path this manifest records."""

    # Delta Lab Core / Merge Forge — static same-parent delta transfer
    STATIC_MERGE = "static_merge"
    # Direction-quality blend test (this paper's method)
    INTEGRITY_BLEND = "integrity_blend"
    # Matched random control
    MATCHED_RANDOM = "matched_random"
    # Delta Distiller — top-k tensor, SVD truncation, class-only deltas
    DELTA_DISTILL_TOPK = "delta_distill_topk"
    DELTA_DISTILL_SVD = "delta_distill_svd"
    DELTA_DISTILL_CLASS = "delta_distill_class"
    # PD-Tune — precision-debt-aware fine-tuning
    PD_LORA = "pd_lora"
    PD_SFT = "pd_sft"
    # Rosetta Transfer — distillation from unlike teacher
    ROSETTA_BLACKBOX = "rosetta_blackbox"
    ROSETTA_LOGIT = "rosetta_logit"
    ROSETTA_PROBE = "rosetta_probe"
    # Memory Forge — adapter-based memory updates
    MEMORY_ADAPTER = "memory_adapter"
    # LongContext Lab
    LONGCONTEXT_TRAIN = "longcontext_train"
    LONGCONTEXT_KV_QUANT = "longcontext_kv_quant"
    # Phase 1 baseline scoring (donor + base alone, not a modification proper)
    BASELINE_PHASE1 = "baseline_phase1"


class ModificationVerdict(str, Enum):
    BRANCH_DEAD = "BRANCH_DEAD"
    NO_TRANSFER = "NO_TRANSFER"
    WEAK_TRANSFER = "WEAK_TRANSFER"
    VALIDATED_WEAK = "VALIDATED_WEAK"
    VALIDATED_STRONG = "VALIDATED_STRONG"
    PROMOTED = "PROMOTED"
    FAILED_RUN = "FAILED_RUN"
    PENDING = "PENDING"
    INSTRUMENT_ONLY = "INSTRUMENT_ONLY"  # baseline / control row


class ControlClass(str, Enum):
    GLOBAL_DRIFT_RANDOM = "global_drift_random"
    TENSORWISE_POLICY_RANDOM = "tensorwise_policy_random"
    PER_TENSOR_NORM_MATCHED = "per_tensor_norm_matched"
    DONOR_BLEND_RANDOM = "donor_blend_random"
    NONE = "none"


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------


class TransferMetrics(BaseModel):
    """Standard outcome metrics shared across all routes that produce a
    candidate model whose performance is measured against the donor's
    evaluation. Some fields are None for routes that don't produce a
    candidate (e.g. baseline_phase1)."""

    d_plus_recovered: Optional[int] = None
    d_plus_total: Optional[int] = None
    d_plus_recovery_fraction: Optional[float] = None
    d_minus_inherited: Optional[int] = None
    d_minus_total: Optional[int] = None
    d_minus_inheritance_fraction: Optional[float] = None
    retention_score: Optional[float] = None
    retention_drop_pp: Optional[float] = None
    acquisition_score: Optional[float] = None
    drift_abs: Optional[float] = None
    drift_rel_base: Optional[float] = None
    bf16_noise_ratio: Optional[float] = None
    # Route-specific position on a dose-response curve, when applicable.
    # Use 1.0 for "pure donor" or "no perturbation," <1.0 for blends or
    # compressed deltas, >1.0 for over-magnitude experiments.
    dtc_position: Optional[float] = None
    # Wilson 90% CI on the D+ recovery fraction
    d_plus_ci_90: Optional[Tuple[float, float]] = None
    # Training-time telemetry for routes that materialise a candidate via
    # iterative training (PD_LORA, PD_SFT, MEMORY_ADAPTER, etc.). Each
    # entry is one logged eval step; canonical fields used by PDTUNE:
    #   {step, d_plus_recovery, retention, drift, per_tensor_update_norm_max,
    #    r_t_update_correlation, a_t_update_correlation, optim_state_norm,
    #    bf16_noise_ratio_running}
    # Other routes may add their own keys; consumers should treat unknown
    # keys as opaque metadata.
    training_curve: List[Dict[str, Any]] = Field(default_factory=list)


class DonorCleanlinessSnapshot(BaseModel):
    """Per-donor behavioural metrics that go into a donor card. These are
    properties of the donor itself, not the modification — but each
    modification carries a snapshot so the manifest is self-contained."""

    donor_id: str
    donor_uplift_pp: Optional[float] = None
    d_plus_count: Optional[int] = None
    d_minus_count: Optional[int] = None
    cleanliness: Optional[float] = None  # 1 - |D-|/|D+|
    max_h_t: Optional[float] = None
    max_h_t_class: Optional[str] = None


class ControlSnapshot(BaseModel):
    """If the modification was tested against matched controls, summarise
    each control's outcome here."""

    control_class: ControlClass
    control_d_plus_recovered: Optional[int] = None
    control_retention: Optional[float] = None
    real_beats_control: Optional[bool] = None
    ci_overlap: Optional[bool] = None


class StabilityFlags(BaseModel):
    """Numerical stability indicators captured during materialisation /
    eval. Populated by routes that materialise a candidate checkpoint."""

    sigsegv_during_eval: bool = False
    failed_stage: Optional[str] = None  # 'load_model' | 'retention' | 'acquisition' | None
    has_nan: bool = False
    has_inf: bool = False
    max_abs_weight: Optional[float] = None
    p99_abs_weight: Optional[float] = None
    p999_abs_weight: Optional[float] = None
    bf16_quantization_noise: Optional[float] = None


# ---------------------------------------------------------------------------
# Top-level manifest
# ---------------------------------------------------------------------------


class ModificationManifest(BaseModel):
    """Route-agnostic record of one model modification.

    A modification is *anything* a module produces that has a recipe, a
    base model, optional donors / teachers / data sources, optional
    controls, and outcome metrics. Static merges, blends, top-k tensor
    deltas, SVD-compressed deltas, PD-LoRA training runs, distillation
    students — they all become one of these.
    """

    # Identity
    modification_id: str
    schema_version: int = 1
    route: ModificationRoute
    timestamp: float = Field(default_factory=time.time)

    # Lineage
    base_model_id: str
    base_model_path: Optional[str] = None
    donor_id: Optional[str] = None
    donor_path: Optional[str] = None
    teacher_id: Optional[str] = None        # rosetta only
    teacher_path: Optional[str] = None
    data_source_ids: List[str] = Field(default_factory=list)  # pd_tune / memory / rosetta
    parent_modifications: List[str] = Field(default_factory=list)
    # The eval suite identity matters for cross-module comparison —
    # AstroSage's eval (acq_astrosage.yaml) cannot be compared to
    # UltraMedical's. Carry the suite name + version explicitly.
    eval_suite_id: Optional[str] = None
    eval_suite_version: Optional[str] = None
    retention_suite_id: Optional[str] = None

    # Recipe — route-specific config. Stored as a dict so each route can
    # carry its own knobs without the schema knowing about them.
    recipe: Dict[str, Any] = Field(default_factory=dict)
    recipe_hash: Optional[str] = None  # sha256 of canonical recipe JSON

    # Metrics
    metrics: TransferMetrics = Field(default_factory=TransferMetrics)
    donor_snapshot: Optional[DonorCleanlinessSnapshot] = None
    controls: List[ControlSnapshot] = Field(default_factory=list)
    stability: StabilityFlags = Field(default_factory=StabilityFlags)

    # Verdict
    verdict: ModificationVerdict = ModificationVerdict.PENDING
    verdict_reason: str = ""
    verdict_pre_registered: bool = False
    pre_registration_path: Optional[str] = None

    # Artifact pointers — paths to raw JSONLs, candidate checkpoints
    # (typically deleted after eval), reports, etc. Relative to the repo
    # root or the run-data root, not absolute, so the registry is portable.
    artifact_paths: Dict[str, str] = Field(default_factory=dict)

    # Free-form notes — used by the cross-module insight log to point
    # at unexpected findings worth investigating in another module.
    notes: str = ""
    cross_module_pointers: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_recipe_hash(recipe: Dict[str, Any]) -> str:
    """Deterministic hash of a recipe dict (canonical JSON, sha256)."""
    canon = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def write_manifest(
    manifest: ModificationManifest,
    registry_dir: Path,
) -> Path:
    """Atomic write of one manifest into the registry directory.

    Path: ``registry_dir/manifests/{modification_id}.json``
    Idempotent: re-writing the same modification_id replaces the file.
    """
    out_dir = registry_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    if manifest.recipe and not manifest.recipe_hash:
        manifest.recipe_hash = compute_recipe_hash(manifest.recipe)
    path = out_dir / f"{manifest.modification_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(manifest.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def read_manifest(path: Path) -> ModificationManifest:
    """Load one manifest from disk."""
    return ModificationManifest(
        **json.loads(path.read_text(encoding="utf-8"))
    )


def iter_manifests(registry_dir: Path) -> List[ModificationManifest]:
    """Walk the registry and return every manifest."""
    manifest_dir = registry_dir / "manifests"
    if not manifest_dir.exists():
        return []
    out: List[ModificationManifest] = []
    for f in sorted(manifest_dir.glob("*.json")):
        try:
            out.append(read_manifest(f))
        except Exception as exc:  # tolerate malformed entries
            print(f"WARN: skipping malformed manifest {f.name}: {exc}")
    return out


def query_manifests(
    registry_dir: Path,
    *,
    route: Optional[ModificationRoute] = None,
    donor_id: Optional[str] = None,
    base_model_id: Optional[str] = None,
    verdict: Optional[ModificationVerdict] = None,
    min_d_plus_recovery: Optional[float] = None,
    max_bf16_noise_ratio: Optional[float] = None,
) -> List[ModificationManifest]:
    """Filter manifests by common criteria. Returns a flat list.

    This is the foundation of cross-module queries:

        # Every static merge of AstroSage that beat all matched controls
        query_manifests(registry_dir,
                        route=ModificationRoute.STATIC_MERGE,
                        donor_id='astrosage',
                        verdict=ModificationVerdict.VALIDATED_STRONG)

        # Every distilled delta that preserved >=80% of original D+ recovery
        query_manifests(registry_dir,
                        route=ModificationRoute.DELTA_DISTILL_SVD,
                        min_d_plus_recovery=0.8 * baseline_dtc_max)
    """
    out: List[ModificationManifest] = []
    for m in iter_manifests(registry_dir):
        if route is not None and m.route != route:
            continue
        if donor_id is not None and m.donor_id != donor_id:
            continue
        if base_model_id is not None and m.base_model_id != base_model_id:
            continue
        if verdict is not None and m.verdict != verdict:
            continue
        if min_d_plus_recovery is not None:
            f = m.metrics.d_plus_recovery_fraction
            if f is None or f < min_d_plus_recovery:
                continue
        if max_bf16_noise_ratio is not None:
            n = m.metrics.bf16_noise_ratio
            if n is None or n > max_bf16_noise_ratio:
                continue
        out.append(m)
    return out


# ---------------------------------------------------------------------------
# Donor card v2 — synthesis across modules
# ---------------------------------------------------------------------------


def build_donor_card(
    registry_dir: Path,
    donor_id: str,
) -> Dict[str, Any]:
    """Synthesise a per-donor card from every manifest in the registry.

    Output structure (designed to be paper-figure-ready):
        donor_id: str
        n_modifications_total: int
        modifications_by_route: { route: count }
        best_static_merge: ModificationManifest (or None)
        directional_transfer_curve: list of {dtc_position, d_plus_recovery_fraction}
        distiller_results: list of (route, recipe summary, d_plus_recovery_fraction)
        pd_tune_results: list (when run)
        rosetta_results: list (when run)
        cleanliness: float
        dtc_max: float
        verdicts_by_route: dict
        instability_count: number of FAILED_RUN manifests
    """
    manifests = [m for m in iter_manifests(registry_dir) if m.donor_id == donor_id]
    if not manifests:
        return {
            "donor_id": donor_id,
            "n_modifications_total": 0,
            "modifications_by_route": {},
        }

    by_route: Dict[str, List[ModificationManifest]] = {}
    for m in manifests:
        by_route.setdefault(m.route.value, []).append(m)

    # Find the best static merge by D+ recovery
    static_merges = by_route.get(ModificationRoute.STATIC_MERGE.value, [])
    if static_merges:
        ranked = sorted(
            static_merges,
            key=lambda mm: (mm.metrics.d_plus_recovery_fraction or 0.0),
            reverse=True,
        )
        best_static = ranked[0]
    else:
        best_static = None

    # Build the directional transfer curve from integrity_blend manifests.
    # Average across seeds at each unique alpha (dtc_position). Each
    # candidate has its own modification_id, so without aggregation
    # we'd emit one row per (alpha, seed) and the curve would have
    # duplicate alpha rows. Tracks per-seed counts and observed range
    # so callers can flag single-seed coverage in plots.
    blends = [
        mm for mm in by_route.get(ModificationRoute.INTEGRITY_BLEND.value, [])
        if mm.metrics.dtc_position is not None
    ]
    by_alpha: Dict[float, List[ModificationManifest]] = {}
    for mm in blends:
        a = round(float(mm.metrics.dtc_position), 4)
        by_alpha.setdefault(a, []).append(mm)
    dtc_curve = []
    for alpha in sorted(by_alpha):
        rows = by_alpha[alpha]
        recoveries = [
            r.metrics.d_plus_recovery_fraction
            for r in rows
            if r.metrics.d_plus_recovery_fraction is not None
        ]
        if not recoveries:
            continue
        dtc_curve.append({
            "dtc_position": alpha,
            "d_plus_recovery_fraction": sum(recoveries) / len(recoveries),
            "d_plus_recovery_fraction_min": min(recoveries),
            "d_plus_recovery_fraction_max": max(recoveries),
            "n_seeds": len(recoveries),
            "modification_ids": [r.modification_id for r in rows],
        })
    dtc_max = (
        max((p["d_plus_recovery_fraction"] or 0.0) for p in dtc_curve)
        if dtc_curve else None
    )

    # Donor cleanliness from any manifest's snapshot
    cleanliness = None
    for m in manifests:
        if m.donor_snapshot and m.donor_snapshot.cleanliness is not None:
            cleanliness = m.donor_snapshot.cleanliness
            break

    instability_count = sum(
        1 for m in manifests if m.verdict == ModificationVerdict.FAILED_RUN
    )

    return {
        "donor_id": donor_id,
        "n_modifications_total": len(manifests),
        "modifications_by_route": {k: len(v) for k, v in by_route.items()},
        "best_static_merge_id": (
            best_static.modification_id if best_static else None
        ),
        "best_static_merge_d_plus_recovery": (
            best_static.metrics.d_plus_recovery_fraction
            if best_static else None
        ),
        "directional_transfer_curve": dtc_curve,
        "dtc_max": dtc_max,
        "cleanliness": cleanliness,
        "verdicts_by_route": {
            route: [m.verdict.value for m in manifests_in_route]
            for route, manifests_in_route in by_route.items()
        },
        "instability_count": instability_count,
        "schema_version": 2,
    }
