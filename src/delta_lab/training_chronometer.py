"""Training-Time Chronometer (P13 §8 / T4) — LoRA SFT driver with telemetry.

Background
----------
P13 T4 tests whether the static dose-response geometry validated in R12
predicts the trajectory of a real fine-tuning run. The chronometer wraps
a LoRA SFT loop with the same per-tensor budget ledger that the static
merge harness uses (``delta_lab.budgets.apply_tensorwise_budget``),
emitting one telemetry record per N steps so a downstream comparator
can match training checkpoints to points on the static β-curve.

This module is the *training driver* for that hypothesis. It supports
four conditions out of the P13 §8.3 set::

    C0  uniform LoRA baseline (no budget)
    C1  uniform LoRA with global drift budget
    C2  OPLoRA orthogonal projection (per-tensor projector)
    C4  H_t / R_t allocated rank (per-tensor rank scaling)

C3 (NB-LoRA bounded singular values) is intentionally NOT wired here —
the sentinel implementation is absent from the project per P13 task
instructions; the prompt explicitly authorises SKIP + document.
C5/C6 are compositions that can be built by stacking C2's projector with
C4's allocator at construction time. C7 (chronometer-modulated LR) is
left as a stretch hook — see ``ChronometerCallback.update_lr_hint``.

Design constraints
------------------

1. **HF-compatible.** Operates on any ``nn.Module`` whose target
   linears match the substrings ``q_proj/k_proj/v_proj/o_proj/
   gate_proj/up_proj/down_proj``. Reuses ``pdtune._replace_linear_with_lora``
   so we inherit the validated wiring path. A real Llama or TinyLlama
   loaded via ``transformers.AutoModelForCausalLM`` slots in unchanged.

2. **β_eff convention matches the static curve.** Every telemetry tick
   computes ``β_eff = max_t (||LoRA_delta_t||_F /
   (γ_class(t) · ||W_base_t||_F))``. This is the static budget formula
   from ``delta_lab.budgets.apply_tensorwise_budget`` solved for β.
   The maximum (not mean) is reported because clipping is a max
   operator — at any point in the static sweep, β was the smallest
   value that *made every per-tensor norm fit*. Aggregating the LoRA
   delta the same way puts the training trajectory on the same x-axis
   as the static curve.

3. **All telemetry is callback-driven.** The trainer does not write
   files; it calls a ``TelemetryCallback`` after each scoring tick.
   This decouples the loop from the disk format and lets the cloud
   orchestrator wrap the callback in a PhaseRunner-aware writer.

4. **No NN downloads.** The driver accepts an already-loaded model and
   tokenizer. Cloud orchestrators handle the HF snapshot. Tests use a
   tiny synthetic Llama from ``pdtune.build_tiny_llama`` to exercise
   the full path without touching disk.

5. **Probe-namespace.** Per hard rule #11, any new probe family
   authored here uses the ``chronometer_*`` prefix. The synthetic
   Stage-1 donor task is registered as ``chronometer_synthetic_json``.

Cross-module contract
---------------------

- ``delta_lab.budgets.apply_tensorwise_budget`` — convention source for
  β_eff. Static-vs-training comparator imports this.
- ``delta_lab.oplora.compute_orthogonal_projectors``,
  ``delta_lab.oplora.project_lora_update``,
  ``delta_lab.oplora.compute_rho_k`` — C2 actuator + ρ_k telemetry.
- ``delta_lab.pdtune._replace_linear_with_lora``,
  ``delta_lab.pdtune._bf16_noise_ratio``,
  ``delta_lab.pdtune.compute_per_tensor_R``,
  ``delta_lab.pdtune.compute_per_tensor_A`` — wiring + sensitivity
  utilities.
- ``delta_lab.cloud_phase_runner.PhaseRunner`` — wraps the cloud
  pipeline; the chronometer driver is invoked inside a phase.

The schema for telemetry records is in
``runs/r13_t4_training_chronometer/TELEMETRY_SCHEMA.json``.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .budgets import (
    DEFAULT_TENSOR_CLASS_MULTIPLIERS,
    get_tensor_budget_multiplier,
)
from .oplora import (
    compute_orthogonal_projectors,
    compute_rho_k,
)
from .pdtune import (
    LoRAConfig,
    LoRALinear,
    _bf16_noise_ratio,
    _replace_linear_with_lora,
    compute_per_tensor_R,
    compute_per_tensor_A,
)


# ---------------------------------------------------------------------------
# Telemetry record schema (mirrored in TELEMETRY_SCHEMA.json)
# ---------------------------------------------------------------------------


@dataclass
class TelemetryRecord:
    """One observation along the training trajectory.

    Schema mirrors P13 §8.4 with naming chosen to match the static
    sweep_analysis.json fields (``drift_abs``, ``retention``,
    ``d_plus_recovered``, ``dtc_max``) so the comparator can join
    rows without renaming.
    """

    # Identity
    step: int
    condition: str
    seed: int
    wall_seconds: float

    # Eval-side (training-trajectory measurements)
    d_plus_recovery: float
    d_minus_inheritance: float
    retention: float
    domain_acquisition: float
    training_loss: float

    # Geometry (per-checkpoint LoRA delta)
    drift_abs: float                  # ||sum_t LoRA_delta_t||_F via sqrt-sum-of-squares
    drift_rel: float                  # drift_abs / sum_t ||W_base_t||_F
    beta_eff_max: float               # max_t (||delta_t|| / (gamma_t · ||W_base_t||))
    beta_eff_p95: float               # 95th-percentile across tensors (diagnostic)
    binding_fraction: float           # frac of tensors where beta_eff > clip threshold

    # Per-tensor (most-stretched 8 tensors; full table is too big for jsonl)
    per_tensor_update_norm_top8: List[Tuple[str, float]]
    per_tensor_beta_eff_top8: List[Tuple[str, float]]

    # H_t / R_t / A_t weighted update share (allocates training pressure)
    h_t_weighted_update_share: float
    r_t_weighted_update_share: float
    a_t_weighted_update_share: float

    # OPLoRA / NB-LoRA hooks
    rho_k_per_tensor_class: Dict[str, float]
    principal_angle_to_donor: Optional[float]
    bf16_noise_ratio: float

    # Optimizer / parse rails
    optimizer_moment_p95: float
    parse_failure_rate_by_rail: Dict[str, float]

    # Static-vs-training residuals (filled in offline if not yet known)
    static_dplus_at_matched_beta: Optional[float] = None
    residual_dplus: Optional[float] = None
    static_retention_at_matched_beta: Optional[float] = None
    residual_retention: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Tuples don't survive JSON round-trip cleanly; flatten to lists.
        d["per_tensor_update_norm_top8"] = [list(p) for p in self.per_tensor_update_norm_top8]
        d["per_tensor_beta_eff_top8"] = [list(p) for p in self.per_tensor_beta_eff_top8]
        # Sanitise NaN to null for strict-JSON consumers (Python's json
        # module accepts NaN by default but downstream tooling like jq
        # and JSON Schema validators reject it).
        if isinstance(d.get("training_loss"), float) and math.isnan(d["training_loss"]):
            d["training_loss"] = None
        for k in ("rho_k_per_tensor_class",):
            v = d.get(k)
            if isinstance(v, dict):
                d[k] = {kk: (None if (isinstance(vv, float) and math.isnan(vv)) else vv) for kk, vv in v.items()}
        return d


@dataclass
class StaticReferenceCurve:
    """The static β-curve we compare training trajectories against.

    Built from ``runs/um_beta_sweep_v1/sweep_analysis.json`` (UltraMedical)
    or any other multi-β sweep. Comparison is monotone-interpolated by
    drift_abs (preferred) or β (secondary diagnostic).
    """

    donor_id: str
    points: List[Dict[str, float]]  # each: {"beta", "drift_abs", "dtc_max", "retention"}

    def predict_at_drift_abs(self, drift_abs: float) -> Tuple[Optional[float], Optional[float]]:
        """Linear-interpolate (DTC_max, retention) at the given drift_abs.

        Returns ``(None, None)`` when the trajectory is below the static
        curve's smallest drift_abs (extrapolation refused — comparator
        marks residual as N/A in that case).
        """
        if not self.points:
            return None, None
        sorted_pts = sorted(self.points, key=lambda p: p["drift_abs"])
        if drift_abs < sorted_pts[0]["drift_abs"]:
            return None, None
        # Walk through bracketed pairs
        for i in range(len(sorted_pts) - 1):
            lo, hi = sorted_pts[i], sorted_pts[i + 1]
            if lo["drift_abs"] <= drift_abs <= hi["drift_abs"]:
                span = hi["drift_abs"] - lo["drift_abs"]
                if span <= 0:
                    return float(lo["dtc_max"]), float(lo["retention"])
                t = (drift_abs - lo["drift_abs"]) / span
                dtc = lo["dtc_max"] + t * (hi["dtc_max"] - lo["dtc_max"])
                ret = lo["retention"] + t * (hi["retention"] - lo["retention"])
                return float(dtc), float(ret)
        # Above the top point — extrapolate flat (clipping caps the curve)
        top = sorted_pts[-1]
        return float(top["dtc_max"]), float(top["retention"])


# ---------------------------------------------------------------------------
# Per-tensor telemetry helpers
# ---------------------------------------------------------------------------


def _aggregate_drift_abs(lora_modules: Dict[str, "LoRALinear"]) -> Tuple[float, Dict[str, float]]:
    """Sum-of-squares aggregate of ``||LoRA_delta_t||_F`` across all
    wrapped tensors. Returns ``(global_drift_abs, per_tensor)``.
    """
    per_tensor: Dict[str, float] = {}
    sq = 0.0
    for name, mod in lora_modules.items():
        d = mod.lora_delta()  # float32, shape (out, in)
        nrm = float(d.detach().pow(2).sum().sqrt().item())
        per_tensor[name] = nrm
        sq += nrm * nrm
    return math.sqrt(sq), per_tensor


def _compute_beta_eff_per_tensor(
    per_tensor_update: Dict[str, float],
    base_norms: Dict[str, float],
    tensor_class_multipliers: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """β_eff_t = ||LoRA_delta_t||_F / (γ_class(t) · ||W_base_t||_F)."""
    out: Dict[str, float] = {}
    mults = tensor_class_multipliers or DEFAULT_TENSOR_CLASS_MULTIPLIERS
    for name, nrm in per_tensor_update.items():
        # base_norm key is "<lora_qual_name>.weight"
        base_key = f"{name}.weight"
        bn = base_norms.get(base_key, 0.0)
        gamma = get_tensor_budget_multiplier(name, mults)
        denom = gamma * bn
        if denom <= 0:
            out[name] = 0.0
        else:
            out[name] = nrm / denom
    return out


def _binding_fraction(per_tensor_beta_eff: Dict[str, float], threshold: float) -> float:
    """Fraction of tensors where ``β_eff_t > threshold`` — i.e. the
    static budget at that β would clip them.
    """
    if not per_tensor_beta_eff:
        return 0.0
    above = sum(1 for v in per_tensor_beta_eff.values() if v > threshold)
    return above / len(per_tensor_beta_eff)


def _percentile(values: Iterable[float], p: float) -> float:
    arr = np.array(list(values), dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.percentile(arr, p))


def _principal_angle_radians(delta: torch.Tensor, ref: torch.Tensor) -> Optional[float]:
    """First principal angle between row spaces of two matrices.

    Used as a single-scalar geometry summary of how aligned the LoRA
    delta is with the *donor* delta direction. Returns None when either
    input is empty or non-2D.
    """
    if delta.dim() != 2 or ref.dim() != 2 or delta.numel() == 0 or ref.numel() == 0:
        return None
    if delta.shape != ref.shape:
        return None
    a = delta.detach().double().reshape(-1)
    b = ref.detach().double().reshape(-1)
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na <= 0 or nb <= 0:
        return None
    cos = float((a @ b).item()) / (na * nb)
    cos = max(-1.0, min(1.0, cos))
    return math.acos(cos)


# ---------------------------------------------------------------------------
# Condition configuration
# ---------------------------------------------------------------------------


@dataclass
class ChronometerConfig:
    """Configuration for one chronometer training run.

    Parameters
    ----------
    condition:
        One of ``"C0"``, ``"C1"``, ``"C2"``, ``"C4"``. C3/C5/C6/C7 are
        out-of-scope for this driver (see module docstring).
    lora_config:
        Standard LoRA wiring config (rank, alpha, target substrings).
    seed:
        Random seed for the trainer.
    learning_rate:
        Optimizer LR. SGD by default per NKG R5/R6 finding that Adam
        is catastrophic on transformer retention (the project notes §Proven
        Constants).
    max_steps:
        Number of optimizer steps. Stage-1 scaffold uses ~30; Stage-2
        8B uses ~200-300 with telemetry every 10 steps.
    telemetry_every:
        Tick cadence for the callback.
    eval_every:
        Cadence for re-running D+/D-/retention scoring (cheaper to run
        every ~50 steps than every telemetry tick).
    global_drift_budget:
        For C1: hard cap on the global ``||sum_t LoRA_delta_t||_F``.
        Updates that would exceed it are scaled down post-step. ``None``
        disables the budget (used by C0).
    h_t_allocation:
        For C4: per-tensor rank multiplier. Map of base-tensor-name to
        rank scaling factor. The effective rank used at each tensor is
        ``round(lora_config.rank * h_t_allocation[name])``, clamped to
        ``[1, lora_config.rank * 2]``. ``None`` disables (C0/C1/C2 use
        uniform rank).
    oplora_config:
        For C2: the OPLoRA projection config. The driver computes
        ``(P_L, P_R)`` once at init time per target tensor, then applies
        them after every optimizer step before the LoRA update writes
        back. ``None`` disables (C0/C1/C4 don't project).
    rho_k_for_telemetry:
        Always reported — the rank used for the ρ_k diagnostic. Default
        8. Independent of whether OPLoRA is active.
    static_reference:
        Optional static curve to embed residuals into the telemetry at
        write-time. If absent, residuals are filled offline by the
        comparator script.
    """

    condition: str
    lora_config: LoRAConfig = field(default_factory=LoRAConfig)
    seed: int = 42
    learning_rate: float = 1e-3
    max_steps: int = 30
    telemetry_every: int = 5
    eval_every: int = 50
    global_drift_budget: Optional[float] = None
    h_t_allocation: Optional[Dict[str, float]] = None
    oplora_config: Optional[OPLoRAConfig] = None
    rho_k_for_telemetry: int = 8
    static_reference: Optional[StaticReferenceCurve] = None

    def __post_init__(self) -> None:
        valid = {"C0", "C1", "C2", "C4"}
        if self.condition not in valid:
            raise ValueError(
                f"Unsupported condition {self.condition!r}; "
                f"this driver supports {sorted(valid)}. "
                "C3 (NB-LoRA) is SKIPPED per P13 task — implementation absent. "
                "C5/C6 compose C2+C4 — build at the call site by passing "
                "both oplora_config and h_t_allocation. "
                "C7 (chronometer-modulated LR) is a stretch — wire via "
                "TelemetryCallback.update_lr_hint."
            )


# ---------------------------------------------------------------------------
# Telemetry callback
# ---------------------------------------------------------------------------


class TelemetryCallback:
    """Default callback: collect records in memory + optional jsonl write.

    Cloud orchestrators subclass this to forward to a PhaseRunner
    progress dir (the watchdog watches mtime there) or to ship records
    out via SFTP. The ``update_lr_hint`` hook is reserved for C7 — by
    default it returns ``None`` (LR unchanged).
    """

    def __init__(self, jsonl_path: Optional[Path] = None) -> None:
        self.records: List[TelemetryRecord] = []
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def on_telemetry(self, record: TelemetryRecord) -> None:
        self.records.append(record)
        if self.jsonl_path is not None:
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_dict()) + "\n")

    def update_lr_hint(self, record: TelemetryRecord) -> Optional[float]:
        """C7 stretch hook. Default returns ``None`` (LR unchanged).

        A C7-enabled callback would inspect the latest record's
        ``binding_fraction`` and ``retention`` and return a new LR.
        """
        return None


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------


class TrainingChronometer:
    """LoRA SFT driver with telemetry hooks for the T4 chronometer.

    Usage (Stage-1 scaffold sketch)::

        cfg = ChronometerConfig(condition="C0", max_steps=30, telemetry_every=5)
        chrono = TrainingChronometer(cfg, model, tokenizer)
        cb = TelemetryCallback(jsonl_path=Path("runs/.../C0/telemetry.jsonl"))
        chrono.fit(
            train_loss_fn=lambda: ce_loss_on_next_batch(),
            score_d_plus_fn=score_d_plus,
            score_d_minus_fn=score_d_minus,
            score_retention_fn=score_retention,
            score_domain_acquisition_fn=score_domain_acq,
            retention_probe_loss_fn=retention_loss_batch,
            donor_probe_loss_fn=donor_loss_batch,
            telemetry_callback=cb,
            donor_delta_state_dict=donor_delta_state_dict,
        )
    """

    def __init__(
        self,
        config: ChronometerConfig,
        model: nn.Module,
        tokenizer: Any = None,
    ) -> None:
        self.config = config
        self.model = model
        self.tokenizer = tokenizer

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Capture base norms BEFORE wrapping (for β_eff denominator)
        self._base_norms: Dict[str, float] = {
            name: float(p.detach().float().pow(2).sum().sqrt().item())
            for name, p in model.named_parameters()
            if any(
                s + ".weight" in name
                for s in config.lora_config.target_module_substrings
            )
        }

        # Wire LoRA. C4 (rank allocation) takes effect here.
        self._lora_modules = self._wire_lora(model, config)

        # OPLoRA projectors (C2 only). Computed once on the FROZEN base.
        self._oplora_projectors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        if config.condition == "C2":
            if config.oplora_config is None:
                raise ValueError(
                    "C2 requires oplora_config; got None. Pass an OPLoRAConfig "
                    "with the desired rank_k."
                )
            self._build_oplora_projectors(config.oplora_config)

        # Freeze all non-LoRA params
        for n, p in model.named_parameters():
            if "lora_A" not in n and "lora_B" not in n:
                p.requires_grad = False

        # Optimizer: SGD only (R5/R6 retention finding)
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
        self._optim = torch.optim.SGD(
            lora_params, lr=config.learning_rate, momentum=0.0
        )

        # Sensitivity placeholders (filled by fit)
        self._R: Dict[str, float] = {}
        self._A: Dict[str, float] = {}

    # -------- LoRA wiring with C4 rank allocation --------------------------

    def _wire_lora(
        self, model: nn.Module, config: ChronometerConfig
    ) -> Dict[str, "LoRALinear"]:
        """Wire LoRA. For C4, override per-tensor rank from h_t_allocation."""
        if config.condition != "C4" or config.h_t_allocation is None:
            return _replace_linear_with_lora(model, config.lora_config)

        # C4: walk and wire each tensor with its allocated rank
        replacements: Dict[str, "LoRALinear"] = {}
        targets = config.lora_config.target_module_substrings
        base_rank = config.lora_config.rank
        max_rank = base_rank * 2
        alloc = config.h_t_allocation

        def _recurse(parent: nn.Module, prefix: str) -> None:
            for name, child in list(parent.named_children()):
                qual = f"{prefix}.{name}" if prefix else name
                if isinstance(child, nn.Linear) and any(s in qual for s in targets):
                    mult = float(alloc.get(qual, 1.0))
                    rank = int(round(base_rank * mult))
                    rank = max(1, min(rank, max_rank))
                    wrapped = LoRALinear(child, rank, config.lora_config.alpha)
                    wrapped = wrapped.to(child.weight.device)
                    setattr(parent, name, wrapped)
                    replacements[qual] = wrapped
                else:
                    _recurse(child, qual)

        _recurse(model, prefix="")
        return replacements

    # -------- OPLoRA projector cache (C2) ---------------------------------

    def _build_oplora_projectors(self, oplora_cfg: OPLoRAConfig) -> None:
        """Pre-compute (P_L, P_R) for every wrapped tensor matching
        OPLoRAConfig.target_modules. Stored once; reused after every step.
        """
        for qual_name, mod in self._lora_modules.items():
            if not any(t in qual_name for t in oplora_cfg.target_modules):
                continue
            base_W = mod.base.weight.detach()
            try:
                P_L, P_R = compute_orthogonal_projectors(
                    base_W, rank_k=oplora_cfg.rank_k, svd_dtype=oplora_cfg.svd_dtype
                )
                self._oplora_projectors[qual_name] = (P_L, P_R)
            except Exception:
                # Skip tensors where SVD fails (very rare; e.g. zero weight)
                continue

    def _apply_oplora_to_step(self) -> None:
        """After-optimizer hook for C2: project lora_B @ lora_A into the
        orthogonal complement of the top-k subspace of base.

        Implementation: rather than projecting the raw delta after each
        step (would require recomputing B@A every step and storing back
        as two factors), we project ``lora_B`` only — multiplying B from
        the left by P_L is equivalent to projecting (B @ A) from the
        left, since (P_L B) A = P_L (B A). For the right projector,
        multiply A from the right by P_R: B (A P_R) = (B A) P_R.
        Both are no-cost matmuls in the LoRA factor dimension.
        """
        for qual_name, (P_L, P_R) in self._oplora_projectors.items():
            mod = self._lora_modules.get(qual_name)
            if mod is None:
                continue
            with torch.no_grad():
                # lora_B: (out, rank), lora_A: (rank, in)
                # Project lora_B from left: P_L @ lora_B
                B_dtype = mod.lora_B.dtype
                A_dtype = mod.lora_A.dtype
                P_L_w = P_L.to(B_dtype).to(mod.lora_B.device)
                P_R_w = P_R.to(A_dtype).to(mod.lora_A.device)
                mod.lora_B.data = P_L_w @ mod.lora_B.data
                mod.lora_A.data = mod.lora_A.data @ P_R_w

    # -------- Global drift budget (C1) ------------------------------------

    def _apply_global_drift_budget(self) -> None:
        """C1: scale all LoRA factors so the aggregate
        ``||sum_t LoRA_delta_t||_F`` stays under ``global_drift_budget``.
        """
        budget = self.config.global_drift_budget
        if budget is None or budget <= 0:
            return
        global_drift, _ = _aggregate_drift_abs(self._lora_modules)
        if global_drift <= budget:
            return
        # Scale each LoRA factor pair by sqrt(s) where s = budget/drift,
        # so the product B@A scales by s.
        s = budget / max(global_drift, 1e-12)
        scale = math.sqrt(s)
        with torch.no_grad():
            for mod in self._lora_modules.values():
                mod.lora_B.data.mul_(scale)
                mod.lora_A.data.mul_(scale)

    # -------- Telemetry computation ---------------------------------------

    def _build_telemetry(
        self,
        step: int,
        wall_seconds: float,
        d_plus: float,
        d_minus: float,
        retention: float,
        domain_acq: float,
        last_train_loss: float,
        donor_delta_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> TelemetryRecord:
        # Aggregate drift
        global_drift, per_tensor_update = _aggregate_drift_abs(self._lora_modules)
        total_base_norm = sum(self._base_norms.values()) or 1e-12
        drift_rel = global_drift / total_base_norm

        # β_eff per tensor
        per_tensor_beta_eff = _compute_beta_eff_per_tensor(
            per_tensor_update, self._base_norms
        )
        beta_eff_max = max(per_tensor_beta_eff.values(), default=0.0)
        beta_eff_p95 = _percentile(per_tensor_beta_eff.values(), 95.0)
        # Use the static curve's smallest β as the "binding" threshold —
        # if the static curve was swept at β ∈ {0.005, 0.01, 0.0225, 0.03},
        # the conservative threshold is 0.005. Comparator can override.
        binding_threshold = 0.005
        binding_frac = _binding_fraction(per_tensor_beta_eff, binding_threshold)

        # Top-8 most-stretched tensors (for human eyeball)
        sorted_update = sorted(
            per_tensor_update.items(), key=lambda kv: -kv[1]
        )[:8]
        sorted_beta = sorted(
            per_tensor_beta_eff.items(), key=lambda kv: -kv[1]
        )[:8]

        # H_t / R_t / A_t weighted update share.
        #
        # Reports the weighted-average fraction of total update mass
        # carried by tensors with high sensitivity. Concretely:
        #   share = sum_t (||delta_t||^2 * w_t) / (sum_t ||delta_t||^2)
        #         / mean(w_t)
        # where w_t is R_t (retention sensitivity) or A_t (donor
        # applicability) per tensor. Normalising by mean(w_t) makes
        # the metric scale-free with respect to overall sensitivity
        # magnitude — share ≈ 1 when update is uniformly distributed,
        # >1 when concentrated on high-w tensors, <1 when concentrated
        # on low-w tensors.
        per_tensor_norm_sq = {n: v * v for n, v in per_tensor_update.items()}
        total_norm_sq = sum(per_tensor_norm_sq.values()) or 1e-12

        def _weighted_share(weights: Dict[str, float]) -> float:
            if not weights or not per_tensor_norm_sq:
                return 0.0
            num = 0.0
            ws_used: List[float] = []
            for name, nsq in per_tensor_norm_sq.items():
                w = weights.get(f"{name}.weight", weights.get(name, 0.0))
                num += nsq * w
                ws_used.append(w)
            mean_w = (sum(ws_used) / len(ws_used)) if ws_used else 0.0
            if mean_w <= 0:
                return 0.0
            return float((num / total_norm_sq) / mean_w)

        h_share = _weighted_share(self._A) if self._A else 0.0
        r_share = _weighted_share(self._R) if self._R else 0.0
        a_share = h_share  # A_t ≡ H_t in this naming; kept for schema parity

        # ρ_k per tensor class (sample lm_head + attention + mlp)
        rho_k_per_class: Dict[str, float] = {}
        for class_name, substrings in [
            ("attention_qkv", ("q_proj", "k_proj", "v_proj")),
            ("attention_o_proj", ("o_proj",)),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        ]:
            picks = [
                qn for qn in self._lora_modules
                if any(s in qn for s in substrings)
            ]
            if not picks:
                continue
            qn = picks[0]
            mod = self._lora_modules[qn]
            try:
                rho = compute_rho_k(
                    mod.base.weight.detach(),
                    mod.lora_delta(),
                    rank_k=self.config.rho_k_for_telemetry,
                )
                rho_k_per_class[class_name] = float(rho)
            except Exception:
                rho_k_per_class[class_name] = float("nan")

        # Principal angle to donor delta (if provided)
        principal_angle: Optional[float] = None
        if donor_delta_state_dict and self._lora_modules:
            angles = []
            for qn, mod in self._lora_modules.items():
                ref = donor_delta_state_dict.get(f"{qn}.weight")
                if ref is None:
                    continue
                a = _principal_angle_radians(mod.lora_delta(), ref.float())
                if a is not None:
                    angles.append(a)
            if angles:
                principal_angle = float(np.mean(angles))

        # BF16 noise ratio (max across LoRA delta tensors)
        bf16_noise = 0.0
        for mod in self._lora_modules.values():
            try:
                bf16_noise = max(bf16_noise, _bf16_noise_ratio(mod.lora_delta()))
            except Exception:
                pass

        # Optimizer moment p95 (SGD has no momentum; placeholder 0.0)
        opt_moment_p95 = 0.0

        rec = TelemetryRecord(
            step=step,
            condition=self.config.condition,
            seed=self.config.seed,
            wall_seconds=wall_seconds,
            d_plus_recovery=d_plus,
            d_minus_inheritance=d_minus,
            retention=retention,
            domain_acquisition=domain_acq,
            training_loss=last_train_loss,
            drift_abs=global_drift,
            drift_rel=drift_rel,
            beta_eff_max=beta_eff_max,
            beta_eff_p95=beta_eff_p95,
            binding_fraction=binding_frac,
            per_tensor_update_norm_top8=[(n, v) for n, v in sorted_update],
            per_tensor_beta_eff_top8=[(n, v) for n, v in sorted_beta],
            h_t_weighted_update_share=h_share,
            r_t_weighted_update_share=r_share,
            a_t_weighted_update_share=a_share,
            rho_k_per_tensor_class=rho_k_per_class,
            principal_angle_to_donor=principal_angle,
            bf16_noise_ratio=bf16_noise,
            optimizer_moment_p95=opt_moment_p95,
            parse_failure_rate_by_rail={},  # filled by scoring callback
        )

        # Static-vs-training fill-in
        if self.config.static_reference is not None:
            dtc, ret_pred = self.config.static_reference.predict_at_drift_abs(
                global_drift
            )
            rec.static_dplus_at_matched_beta = dtc
            rec.static_retention_at_matched_beta = ret_pred
            if dtc is not None:
                rec.residual_dplus = d_plus - dtc
            if ret_pred is not None:
                rec.residual_retention = retention - ret_pred

        return rec

    # -------- Main fit loop -----------------------------------------------

    def fit(
        self,
        train_loss_fn: Callable[[], torch.Tensor],
        score_d_plus_fn: Callable[[nn.Module], float],
        score_d_minus_fn: Callable[[nn.Module], float],
        score_retention_fn: Callable[[nn.Module], float],
        score_domain_acquisition_fn: Callable[[nn.Module], float],
        retention_probe_loss_fn: Callable[[], torch.Tensor],
        donor_probe_loss_fn: Callable[[], torch.Tensor],
        telemetry_callback: TelemetryCallback,
        donor_delta_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        sensitivity_n_batches: int = 4,
    ) -> List[TelemetryRecord]:
        """Run training; emit telemetry every ``telemetry_every`` steps.

        Returns the list of records (also flushed to ``telemetry_callback``).
        Scoring (D+, D-, retention, domain_acq) reuses the previous
        scored values between ``eval_every`` ticks to keep cloud cost
        bounded.
        """
        # Sensitivity probes — we still want H_t/R_t/A_t telemetry even
        # if the actuator doesn't use them (C0/C1/C2). Done once at start.
        self._R = compute_per_tensor_R(
            self.model, retention_probe_loss_fn, n_batches=sensitivity_n_batches,
        )
        self._A = compute_per_tensor_A(
            self.model, donor_probe_loss_fn, n_batches=sensitivity_n_batches,
        )

        t0 = time.time()
        last_train_loss = float("nan")

        # Initial scoring (step 0)
        with torch.no_grad():
            d_plus = float(score_d_plus_fn(self.model))
            d_minus = float(score_d_minus_fn(self.model))
            retention = float(score_retention_fn(self.model))
            domain_acq = float(score_domain_acquisition_fn(self.model))
        rec = self._build_telemetry(
            step=0,
            wall_seconds=time.time() - t0,
            d_plus=d_plus, d_minus=d_minus, retention=retention,
            domain_acq=domain_acq, last_train_loss=last_train_loss,
            donor_delta_state_dict=donor_delta_state_dict,
        )
        telemetry_callback.on_telemetry(rec)

        records: List[TelemetryRecord] = [rec]
        for step in range(1, self.config.max_steps + 1):
            self._optim.zero_grad(set_to_none=True)
            loss = train_loss_fn()
            if not torch.isfinite(loss):
                # Skip the step; record will show last_train_loss=nan
                continue
            loss.backward()
            self._optim.step()
            last_train_loss = float(loss.detach().item())

            # Apply post-step actuator
            if self.config.condition == "C1":
                self._apply_global_drift_budget()
            elif self.config.condition == "C2":
                self._apply_oplora_to_step()
            # C0, C4: nothing post-step

            # Telemetry tick?
            if step % self.config.telemetry_every == 0 or step == self.config.max_steps:
                # Re-score only at eval_every cadence; reuse last otherwise.
                if step % self.config.eval_every == 0 or step == self.config.max_steps:
                    with torch.no_grad():
                        d_plus = float(score_d_plus_fn(self.model))
                        d_minus = float(score_d_minus_fn(self.model))
                        retention = float(score_retention_fn(self.model))
                        domain_acq = float(score_domain_acquisition_fn(self.model))
                rec = self._build_telemetry(
                    step=step,
                    wall_seconds=time.time() - t0,
                    d_plus=d_plus, d_minus=d_minus, retention=retention,
                    domain_acq=domain_acq, last_train_loss=last_train_loss,
                    donor_delta_state_dict=donor_delta_state_dict,
                )
                telemetry_callback.on_telemetry(rec)
                records.append(rec)

                # C7 stretch hook: callback can suggest LR change
                lr_hint = telemetry_callback.update_lr_hint(rec)
                if lr_hint is not None and lr_hint > 0:
                    for g in self._optim.param_groups:
                        g["lr"] = float(lr_hint)

        return records


# ---------------------------------------------------------------------------
# Comparator (offline; static-vs-training residual table)
# ---------------------------------------------------------------------------


def build_comparison_table(
    records: List[TelemetryRecord],
    static_curve: StaticReferenceCurve,
) -> List[Dict[str, Any]]:
    """Build per-checkpoint table of (drift_abs, observed D+, predicted
    D+, residual, observed retention, predicted retention, residual).

    Used by the comparator script to write
    ``STATIC_VS_TRAINING_FRONTIER.md``.
    """
    rows: List[Dict[str, Any]] = []
    for r in records:
        pred_dtc, pred_ret = static_curve.predict_at_drift_abs(r.drift_abs)
        rows.append({
            "step": r.step,
            "condition": r.condition,
            "drift_abs": r.drift_abs,
            "beta_eff_max": r.beta_eff_max,
            "binding_fraction": r.binding_fraction,
            "obs_d_plus": r.d_plus_recovery,
            "pred_d_plus": pred_dtc,
            "residual_d_plus": (r.d_plus_recovery - pred_dtc) if pred_dtc is not None else None,
            "obs_retention": r.retention,
            "pred_retention": pred_ret,
            "residual_retention": (r.retention - pred_ret) if pred_ret is not None else None,
        })
    return rows


def spearman_beta_eff_to_dplus(records: List[TelemetryRecord]) -> Optional[float]:
    """Spearman ρ between ``beta_eff_max`` and ``d_plus_recovery`` across
    all telemetry ticks. Returns None when ``len(records) < 3``.

    Used as the T4-B bracket discriminator (≥0.6 is the trigger).
    """
    if len(records) < 3:
        return None
    xs = [r.beta_eff_max for r in records]
    ys = [r.d_plus_recovery for r in records]
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(xs, ys)
        if rho is None or math.isnan(rho):
            return None
        return float(rho)
    except Exception:
        # Manual rank correlation
        def _ranks(arr: List[float]) -> np.ndarray:
            order = np.argsort(np.array(arr))
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(len(arr))
            return ranks
        rx, ry = _ranks(xs), _ranks(ys)
        if rx.std() == 0 or ry.std() == 0:
            return None
        return float(np.corrcoef(rx, ry)[0, 1])


def fire_bracket(
    records: List[TelemetryRecord],
    static_curve: StaticReferenceCurve,
    *,
    a_dplus_residual_pp: float = 0.15,
    a_retention_residual_pp: float = 0.03,
    a_min_checkpoints: int = 3,
    b_min_spearman: float = 0.6,
    c_dplus_excess_pp: float = 0.20,
    e_retention_drop_pp: float = 0.05,
) -> Dict[str, Any]:
    """Fire the T4 pre-reg bracket (P13 §8.6). Order: A → C → B → E → D.

    Returns a dict with ``verdict``, ``audit`` (the per-bracket evidence),
    and ``checkpoint_count``.
    """
    table = build_comparison_table(records, static_curve)
    audit: Dict[str, Any] = {"comparison_table_rows": len(table)}

    # T4-A: at >=3 ticks, |residual_dplus| <= 15pp AND
    # |residual_retention| <= 3pp AND monotonic D+ growth
    a_eligible = [
        row for row in table
        if row["residual_d_plus"] is not None
        and row["residual_retention"] is not None
    ]
    a_within = [
        row for row in a_eligible
        if abs(row["residual_d_plus"]) <= a_dplus_residual_pp
        and abs(row["residual_retention"]) <= a_retention_residual_pp
    ]
    audit["a_within_count"] = len(a_within)
    # Monotonic check on D+ recovery
    dplus_seq = [r.d_plus_recovery for r in records]
    monotone = all(dplus_seq[i] <= dplus_seq[i + 1] + 1e-6 for i in range(len(dplus_seq) - 1))
    audit["a_monotone"] = monotone
    if len(a_within) >= a_min_checkpoints and monotone:
        return {"verdict": "T4-A", "audit": audit, "checkpoint_count": len(records)}

    # T4-C: training D+ exceeds static by >20pp at matched retention
    c_excess = [
        row for row in a_eligible
        if row["pred_d_plus"] is not None
        and (row["obs_d_plus"] - row["pred_d_plus"]) > c_dplus_excess_pp
        and abs(row["residual_retention"]) <= a_retention_residual_pp
    ]
    audit["c_excess_count"] = len(c_excess)
    if c_excess:
        return {"verdict": "T4-C", "audit": audit, "checkpoint_count": len(records)}

    # T4-B: Spearman(β_eff, D+) >= 0.6 but absolute residual >15pp on
    # at least one row
    rho = spearman_beta_eff_to_dplus(records)
    audit["spearman_beta_eff_dplus"] = rho
    has_large_residual = any(
        row["residual_d_plus"] is not None and abs(row["residual_d_plus"]) > a_dplus_residual_pp
        for row in a_eligible
    )
    audit["b_has_large_residual"] = has_large_residual
    if rho is not None and rho >= b_min_spearman and has_large_residual:
        return {"verdict": "T4-B", "audit": audit, "checkpoint_count": len(records)}

    # T4-E: D+ rises but retention falls >5pp before meaningful gain
    if len(records) >= 2:
        first = records[0]
        last_dplus_rise = max((r.d_plus_recovery - first.d_plus_recovery) for r in records[1:])
        worst_retention_drop = max((first.retention - r.retention) for r in records[1:])
        audit["e_dplus_rise"] = last_dplus_rise
        audit["e_worst_retention_drop"] = worst_retention_drop
        if (
            last_dplus_rise > 0.0
            and worst_retention_drop > e_retention_drop_pp
            and last_dplus_rise < c_dplus_excess_pp
        ):
            return {"verdict": "T4-E", "audit": audit, "checkpoint_count": len(records)}

    # T4-D: no correlation
    return {"verdict": "T4-D", "audit": audit, "checkpoint_count": len(records)}
