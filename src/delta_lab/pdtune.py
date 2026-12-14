"""PD-Tune - precision-debt-aware LoRA fine-tuning harness (scaffolding v1).

Implements the FFM-7 spec from NKG R6 at tiny-model scale. Two
conditions are supported:

- **C0**: uniform LoRA (rank=8 on all attention + MLP projection
  tensors, no per-tensor budget).
- **C4**: PD-budgeted LoRA - same uniform rank, but each LoRA
  update step is per-tensor scaled so the effective per-step delta
  norm is bounded by ``beta_t * ||W_base_t||_F`` where
  ``beta_t = beta0 / R_t_normalized``. R_t is the per-tensor retention
  sensitivity (Frobenius norm of the gradient on a retention probe,
  median-normalized).

The harness honors NKG R5/R6 hard constraints:

- SGD direction (``torch.optim.SGD`` with ``momentum=0.0``); Adam is
  catastrophic on transformers under retention pressure.
- BF16 weights to match production stack; per-tensor BF16 noise ratio
  is logged as a pre-flight signal.
- Per-seed JSON; this scaffold runs one seed per condition (seed=42).

This module is intentionally self-contained (no peft / unsloth
dependency) so it works in a fully offline environment.

Telemetry per logged step:

- ``per_tensor_update_norm_max``: maximum ``||delta W_t||_F`` across all
  trainable LoRA-target tensors.
- ``r_t_update_correlation``: Spearman ``rho(R_t, ||delta W_t||_F)``.
  Negative is desired (PD-aware shrinking).
- ``a_t_update_correlation``: Spearman ``rho(A_t, ||delta W_t||_F)``.
  Positive is desired (acquisition concentrated where applicability is
  high).
- ``d_plus_recovery``: fraction of D+ probes the candidate now answers
  the donor way.
- ``d_minus_inheritance``: fraction of D- probes (donor-wrong) the
  candidate now answers the donor way (low is good).
- ``retention``: fraction of retention probes the candidate still
  answers the base way.
- ``drift``: Frobenius drift of the LoRA update from initial (zero).
- ``optim_state_norm``: norm of optimizer momentum buffers (zero in
  scaffold; placeholder for projection-aware momentum studies).
- ``bf16_noise_ratio_running``: max over tensors of
  ``||cast_bf16(W) - W||_F / ||W||_F`` for the current candidate weights.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modification_manifest import (
    ModificationManifest,
    ModificationRoute,
    ModificationVerdict,
    StabilityFlags,
    TransferMetrics,
    write_manifest,
)
from .model_family import (
    LLAMA_3_1_8B_ADAPTER,
    ModelFamilyAdapter,
    detect_family,
)
from .oplora import (
    compute_rho_k_per_tensor,
    project_lora_update,
    compute_orthogonal_projectors,
)


# ---------------------------------------------------------------------------
# LoRA primitives
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """A LoRA-adapted ``nn.Linear`` wrapper.

    The base linear is frozen; only ``lora_A`` and ``lora_B`` are trained.
    Forward output:  ``base(x) + (alpha / rank) * lora_B(lora_A(x))``.

    Parameters of the base linear are KEPT in BF16 to match production
    weight precision; the LoRA adapters themselves are held in float32
    so the small-magnitude updates accumulate without precision loss.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        # Freeze the base
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / max(rank, 1)

        # LoRA adapters
        self.lora_A = nn.Parameter(
            torch.zeros(rank, self.in_features, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.out_features, rank, dtype=torch.float32)
        )
        # Standard LoRA init: A ~ Kaiming, B = 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # Cast LoRA path to base dtype for numerical compatibility, then
        # back. Float32 internally for accumulator safety.
        x_f32 = x.float()
        lora_out = F.linear(F.linear(x_f32, self.lora_A), self.lora_B)
        return base_out + (self.scaling * lora_out).to(base_out.dtype)

    def lora_delta(self) -> torch.Tensor:
        """Materialise the implicit weight delta ``B @ A * scaling`` in
        float32. Used for telemetry (drift, BF16 noise, applied norm).
        """
        return self.scaling * (self.lora_B @ self.lora_A)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class LoRAConfig:
    """Configuration for the LoRA wiring."""

    rank: int = 8
    alpha: float = 16.0
    # Substrings that select a base ``nn.Linear`` for LoRA wrapping.
    target_module_substrings: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )


@dataclass
class TrainingResult:
    """Outcome bundle returned by ``PDLoRATrainer.fit``."""

    condition: str
    seed: int
    n_steps: int
    final_d_plus_recovery: float
    final_d_minus_inheritance: float
    final_retention: float
    final_drift: float
    final_per_tensor_update_norm_max: float
    final_r_t_correlation: float
    final_a_t_correlation: float
    final_bf16_noise_ratio: float
    training_curve: List[Dict[str, float]] = field(default_factory=list)
    per_tensor_R: Dict[str, float] = field(default_factory=dict)
    per_tensor_A: Dict[str, float] = field(default_factory=dict)
    per_tensor_drift_budget: Dict[str, float] = field(default_factory=dict)
    wall_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Sensitivity computation (per-tensor R and A)
# ---------------------------------------------------------------------------


def _grad_norms_under_loader(
    target_named_params: Dict[str, nn.Parameter],
    forward_loss_fn: Callable[[], torch.Tensor],
    n_batches: int,
) -> Dict[str, float]:
    """Average per-tensor gradient Frobenius norm over ``n_batches``.

    ``forward_loss_fn`` returns a scalar loss; the caller is responsible
    for sampling a different batch on each invocation.
    """
    accum: Dict[str, float] = {n: 0.0 for n in target_named_params}
    seen = 0
    for _ in range(n_batches):
        # zero only the targets (faster, equivalent for these params)
        for p in target_named_params.values():
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
        loss = forward_loss_fn()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        for name, param in target_named_params.items():
            if param.grad is None:
                continue
            gn = float(
                param.grad.detach().float().pow(2).sum().sqrt().item()
            )
            accum[name] += gn
        seen += 1
    if seen == 0:
        return {name: 0.0 for name in target_named_params}
    return {name: v / seen for name, v in accum.items()}


def _normalize_by_median(d: Dict[str, float], eps: float = 1e-12) -> Dict[str, float]:
    vals = [v for v in d.values() if math.isfinite(v) and v > 0]
    if not vals:
        return {k: 1.0 for k in d}
    med = float(np.median(vals))
    if med <= 0:
        return {k: 1.0 for k in d}
    return {k: max(v / (med + eps), eps) for k, v in d.items()}


def compute_per_tensor_R(
    model: nn.Module,
    retention_loss_fn: Callable[[], torch.Tensor],
    n_batches: int = 8,
    target_substrings: Tuple[str, ...] = (
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
        "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    ),
) -> Dict[str, float]:
    """Per-tensor retention sensitivity ``R_t`` = ``E[||grad_t L_retention||]``.

    ``retention_loss_fn`` MUST sample a fresh retention batch per call.
    Returns a dict keyed by parameter name (selected by
    ``target_substrings``).
    """
    targets: Dict[str, nn.Parameter] = {}
    # We need the gradient on the BASE parameters (underlying frozen Linear).
    # But the model passed in may already have LoRA adapters wrapping them;
    # we explicitly enable grad on the base weights for the duration of this
    # measurement, then restore.
    saved_requires_grad: Dict[str, bool] = {}
    for name, param in model.named_parameters():
        if any(s in name for s in target_substrings):
            saved_requires_grad[name] = param.requires_grad
            param.requires_grad = True
            targets[name] = param

    try:
        norms = _grad_norms_under_loader(
            targets, retention_loss_fn, n_batches=n_batches
        )
    finally:
        for name, was in saved_requires_grad.items():
            for n2, p2 in model.named_parameters():
                if n2 == name:
                    p2.requires_grad = was
                    break

    return norms


def compute_per_tensor_A(
    model: nn.Module,
    donor_loss_fn: Callable[[], torch.Tensor],
    n_batches: int = 8,
    target_substrings: Tuple[str, ...] = (
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
        "gate_proj.weight", "up_proj.weight", "down_proj.weight",
    ),
) -> Dict[str, float]:
    """Per-tensor applicability sensitivity ``A_t`` = ``E[||grad_t L_donor||]``.

    Same mechanics as ``compute_per_tensor_R`` but on a donor-task batch.
    """
    return compute_per_tensor_R(
        model,
        retention_loss_fn=donor_loss_fn,
        n_batches=n_batches,
        target_substrings=target_substrings,
    )


# ---------------------------------------------------------------------------
# LoRA wiring helpers
# ---------------------------------------------------------------------------


def _replace_linear_with_lora(
    root: nn.Module,
    lora_config: LoRAConfig,
) -> Dict[str, LoRALinear]:
    """Walk ``root`` and replace every ``nn.Linear`` whose qualified name
    contains any of ``lora_config.target_module_substrings`` with a
    ``LoRALinear`` wrapper. Returns a name -> LoRALinear map.
    """
    replacements: Dict[str, LoRALinear] = {}

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            qual = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(
                s in qual for s in lora_config.target_module_substrings
            ):
                wrapped = LoRALinear(child, lora_config.rank, lora_config.alpha)
                wrapped = wrapped.to(child.weight.device)
                setattr(parent, name, wrapped)
                replacements[qual] = wrapped
            else:
                _recurse(child, qual)

    _recurse(root, prefix="")
    return replacements


def _lora_param_to_base_tensor_name(
    lora_qual_name: str,
) -> str:
    """Return the canonical base-weight parameter name for a LoRA wrapper.

    LoRA wrapper at ``model.layers.0.self_attn.q_proj`` has its underlying
    base weight at ``model.layers.0.self_attn.q_proj.base.weight`` *after*
    wiring, but the original BASE param name (what ``compute_per_tensor_R``
    sees BEFORE wiring) is ``model.layers.0.self_attn.q_proj.weight``.
    """
    return f"{lora_qual_name}.weight"


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------


def _spearman(xs: List[float], ys: List[float]) -> float:
    if len(xs) < 3 or len(ys) < 3:
        return 0.0
    try:
        from scipy.stats import spearmanr  # type: ignore

        rho, _ = spearmanr(xs, ys)
        if rho is None or math.isnan(rho):
            return 0.0
        return float(rho)
    except Exception:
        # Manual rank correlation fallback
        def _ranks(arr: List[float]) -> List[float]:
            order = np.argsort(np.array(arr))
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(len(arr))
            return list(ranks)

        rx, ry = _ranks(xs), _ranks(ys)
        mx = float(np.mean(rx))
        my = float(np.mean(ry))
        num = sum((rx[i] - mx) * (ry[i] - my) for i in range(len(rx)))
        denx = math.sqrt(sum((r - mx) ** 2 for r in rx))
        deny = math.sqrt(sum((r - my) ** 2 for r in ry))
        if denx == 0 or deny == 0:
            return 0.0
        return num / (denx * deny)


def _bf16_noise_ratio(weight: torch.Tensor) -> float:
    """Return ``||cast(W, BF16) - W||_F / (||W||_F + eps)`` with W in float32."""
    if weight.numel() == 0:
        return 0.0
    w32 = weight.detach().float()
    w_bf16 = w32.to(torch.bfloat16).to(torch.float32)
    num = float((w_bf16 - w32).pow(2).sum().sqrt().item())
    den = float(w32.pow(2).sum().sqrt().item()) + 1e-12
    return num / den


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class PDLoRATrainer:
    """Train a LoRA-wrapped model under condition C0 (uniform) or C4
    (PD-budgeted per-tensor drift).

    ``model`` should already be on the correct device. If it has not yet
    been LoRA-wrapped, ``fit`` will wrap it on first call.
    """

    def __init__(
        self,
        condition: str,
        model: nn.Module,
        lora_config: LoRAConfig,
        max_steps: int = 200,
        eval_every: int = 50,
        log_every: int = 10,
        learning_rate: float = 1e-2,
        beta0: float = 0.01,
        seed: int = 42,
        budget_formula: str = "orig",
    ) -> None:
        if condition not in ("C0", "C4"):
            raise ValueError(f"Unknown condition: {condition}")
        if budget_formula not in ("orig", "alt1", "alt2"):
            raise ValueError(
                f"Unknown budget_formula: {budget_formula!r}. "
                "Allowed: 'orig', 'alt1', 'alt2'."
            )
        self.condition = condition
        self.lora_config = lora_config
        self.model = model
        self.max_steps = max_steps
        self.eval_every = max(1, eval_every)
        self.log_every = max(1, log_every)
        self.learning_rate = learning_rate
        self.beta0 = beta0
        self.seed = seed
        # PDTUNE-002: which budget formula governs C4's per-tensor budget.
        #
        # - "orig" : B_t = (beta0 / R_t_norm) * ||W_base_t||_F  (v1 default).
        # - "alt1" : B_t = (beta0 / R_t_norm)                   (drop the
        #            base-norm factor — every tensor gets the same absolute
        #            budget at equal R_t_norm).
        # - "alt2" : R_t' = R_t / ||W_base_t||_F (mass-normalised),
        #            R_t'_norm = R_t' / median(R_t'),
        #            B_t = (beta0 / R_t'_norm) * ||W_base_t||_F.
        #            Algebraically equals beta0 * (||W_base_t||_F)^2 *
        #            median(R_t/||W_base_t||_F) / R_t — i.e. base-norm
        #            squared dominance, not reduced.
        self.budget_formula = budget_formula

        # Filled after fit
        self._lora_modules: Dict[str, LoRALinear] = {}
        self._base_norms: Dict[str, float] = {}
        self._R: Dict[str, float] = {}
        self._A: Dict[str, float] = {}
        self._drift_budget: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        train_step_loss_fn: Callable[[], torch.Tensor],
        score_d_plus_fn: Callable[[nn.Module], float],
        score_d_minus_fn: Callable[[nn.Module], float],
        score_retention_fn: Callable[[nn.Module], float],
        retention_probe_loss_fn: Callable[[], torch.Tensor],
        donor_probe_loss_fn: Callable[[], torch.Tensor],
        sensitivity_n_batches: int = 8,
    ) -> TrainingResult:
        """Run the training loop. Returns a TrainingResult with telemetry."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        t0 = time.time()

        # 1. Sensitivity probes (compute BEFORE wrapping; we want grads on
        #    the base weights themselves, which become the LoRA targets).
        self._R = compute_per_tensor_R(
            self.model, retention_probe_loss_fn,
            n_batches=sensitivity_n_batches,
        )
        self._A = compute_per_tensor_A(
            self.model, donor_probe_loss_fn,
            n_batches=sensitivity_n_batches,
        )

        # 2. Capture base weight Frobenius norms (for drift budget scaling)
        self._base_norms = {
            name: float(p.detach().float().pow(2).sum().sqrt().item())
            for name, p in self.model.named_parameters()
            if any(
                s + ".weight" in name
                for s in self.lora_config.target_module_substrings
            )
        }

        # 3. Wire LoRA. Freeze everything else.
        self._lora_modules = _replace_linear_with_lora(
            self.model, self.lora_config
        )
        for p in self.model.parameters():
            p.requires_grad = False
        for lora in self._lora_modules.values():
            lora.lora_A.requires_grad = True
            lora.lora_B.requires_grad = True

        trainable_params = [
            p for lora in self._lora_modules.values()
            for p in (lora.lora_A, lora.lora_B)
        ]
        optimizer = torch.optim.SGD(
            trainable_params, lr=self.learning_rate, momentum=0.0,
        )

        # 4. Compute per-tensor drift budgets (used by C4)
        self._drift_budget = self._compute_drift_budgets()

        # 5. Training loop with telemetry
        curve: List[Dict[str, float]] = []
        last_metrics: Dict[str, float] = {}

        for step in range(1, self.max_steps + 1):
            optimizer.zero_grad()
            loss = train_step_loss_fn()
            if not torch.isfinite(loss):
                # Skip this step; keep training
                continue
            loss.backward()

            # Save pre-step adapter state to compute per-tensor update norm
            pre_state: Dict[str, torch.Tensor] = {}
            for qual, lora in self._lora_modules.items():
                pre_state[qual] = lora.lora_delta().detach().clone()

            # C4 - gradient projection per tensor: scale lora_A.grad and
            # lora_B.grad jointly so the resulting update's per-tensor
            # drift is bounded by self._drift_budget[base_name].
            if self.condition == "C4":
                self._project_grads_to_drift_budget()

            optimizer.step()

            # Telemetry every log_every steps OR at last step
            should_log = (step % self.log_every == 0) or (step == self.max_steps)
            should_score = (step % self.eval_every == 0) or (step == self.max_steps)

            if should_log or should_score:
                # Per-tensor update norm = ||delta_post - delta_pre||_F
                per_tensor_update_norm: Dict[str, float] = {}
                for qual, lora in self._lora_modules.items():
                    post = lora.lora_delta().detach()
                    delta_step = post - pre_state[qual]
                    per_tensor_update_norm[qual] = float(
                        delta_step.pow(2).sum().sqrt().item()
                    )

                # Per-tensor drift = ||current_lora_delta||_F
                per_tensor_drift: Dict[str, float] = {}
                total_drift_sq = 0.0
                for qual, lora in self._lora_modules.items():
                    cur = lora.lora_delta().detach()
                    n = float(cur.pow(2).sum().item())
                    per_tensor_drift[qual] = math.sqrt(n)
                    total_drift_sq += n
                total_drift = math.sqrt(total_drift_sq)

                # Correlations w.r.t. R and A. We index R/A by the BASE
                # weight name (qual + ".weight"); update norms are keyed
                # by the LoRA wrapper qual.
                base_keys = [
                    _lora_param_to_base_tensor_name(q)
                    for q in self._lora_modules.keys()
                ]
                update_vec = [
                    per_tensor_update_norm[q]
                    for q in self._lora_modules.keys()
                ]
                r_vec = [self._R.get(bk, 0.0) for bk in base_keys]
                a_vec = [self._A.get(bk, 0.0) for bk in base_keys]
                r_corr = _spearman(r_vec, update_vec)
                a_corr = _spearman(a_vec, update_vec)

                # BF16 noise of the running candidate weight (base + lora_delta)
                bf16_max = 0.0
                for qual, lora in self._lora_modules.items():
                    cand = (
                        lora.base.weight.detach().float()
                        + lora.lora_delta().detach()
                    )
                    bf16_max = max(bf16_max, _bf16_noise_ratio(cand))

                # Optimizer state norm (zero for SGD momentum=0)
                optim_state_norm = 0.0

                if should_score:
                    self.model.train(False)
                    with torch.no_grad():
                        d_plus = float(score_d_plus_fn(self.model))
                        d_minus = float(score_d_minus_fn(self.model))
                        retention = float(score_retention_fn(self.model))
                    self.model.train(True)
                else:
                    # Reuse last scoring values to keep curve dense
                    d_plus = last_metrics.get("d_plus_recovery", 0.0)
                    d_minus = last_metrics.get("d_minus_inheritance", 0.0)
                    retention = last_metrics.get("retention", 0.0)

                row = {
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "d_plus_recovery": d_plus,
                    "d_minus_inheritance": d_minus,
                    "retention": retention,
                    "drift": total_drift,
                    "per_tensor_update_norm_max": (
                        max(per_tensor_update_norm.values())
                        if per_tensor_update_norm else 0.0
                    ),
                    "r_t_update_correlation": r_corr,
                    "a_t_update_correlation": a_corr,
                    "optim_state_norm": optim_state_norm,
                    "bf16_noise_ratio_running": bf16_max,
                }
                curve.append(row)
                last_metrics = row

        # 6. Final scoring
        self.model.train(False)
        with torch.no_grad():
            final_d_plus = float(score_d_plus_fn(self.model))
            final_d_minus = float(score_d_minus_fn(self.model))
            final_retention = float(score_retention_fn(self.model))

        wall = time.time() - t0
        last = curve[-1] if curve else {
            "drift": 0.0,
            "per_tensor_update_norm_max": 0.0,
            "r_t_update_correlation": 0.0,
            "a_t_update_correlation": 0.0,
            "bf16_noise_ratio_running": 0.0,
        }

        return TrainingResult(
            condition=self.condition,
            seed=self.seed,
            n_steps=self.max_steps,
            final_d_plus_recovery=final_d_plus,
            final_d_minus_inheritance=final_d_minus,
            final_retention=final_retention,
            final_drift=float(last["drift"]),
            final_per_tensor_update_norm_max=float(
                last["per_tensor_update_norm_max"]
            ),
            final_r_t_correlation=float(last["r_t_update_correlation"]),
            final_a_t_correlation=float(last["a_t_update_correlation"]),
            final_bf16_noise_ratio=float(last["bf16_noise_ratio_running"]),
            training_curve=curve,
            per_tensor_R=dict(self._R),
            per_tensor_A=dict(self._A),
            per_tensor_drift_budget=dict(self._drift_budget),
            wall_seconds=wall,
        )

    def write_manifest(
        self,
        result: TrainingResult,
        candidate_id: str,
        registry_path: Path,
        *,
        base_model_id: str,
        donor_id: str,
        eval_suite_id: str,
        retention_suite_id: str,
        condition_tag: Optional[str] = None,
        notes: str = "",
        d_plus_total: int = 0,
        d_minus_total: int = 0,
        retention_baseline: float = 1.0,
    ) -> Path:
        """Write the per-condition ModificationManifest."""
        ctag = condition_tag or self.condition
        d_plus_recovered = int(round(result.final_d_plus_recovery * d_plus_total))
        d_minus_inherited = int(round(result.final_d_minus_inheritance * d_minus_total))
        retention_drop_pp = (retention_baseline - result.final_retention) * 100.0

        # PDTUNE-002: budget_formula is "uniform" for C0 (no per-tensor
        # budget), or one of the C4 formulas otherwise.
        budget_formula_tag = (
            "uniform" if self.condition == "C0" else self.budget_formula
        )

        recipe: Dict[str, Any] = {
            "method": "pd_lora",
            "condition": ctag,
            "rank": self.lora_config.rank,
            "alpha": self.lora_config.alpha,
            "target_modules": list(self.lora_config.target_module_substrings),
            "max_steps": self.max_steps,
            "eval_every": self.eval_every,
            "log_every": self.log_every,
            "learning_rate": self.learning_rate,
            "beta0": self.beta0,
            "seed": self.seed,
            "optimizer": "SGD",
            "momentum": 0.0,
            "budget_formula": budget_formula_tag,
            "drift_budget_per_tensor": (
                {k: float(v) for k, v in result.per_tensor_drift_budget.items()}
                if self.condition == "C4" else None
            ),
            "per_tensor_budget_top10": (
                _top_n_dict(result.per_tensor_drift_budget, 10)
                if self.condition == "C4" else None
            ),
            "per_tensor_R_top10": _top_n_dict(result.per_tensor_R, 10),
            "per_tensor_A_top10": _top_n_dict(result.per_tensor_A, 10),
        }

        metrics = TransferMetrics(
            d_plus_recovered=d_plus_recovered,
            d_plus_total=d_plus_total or None,
            d_plus_recovery_fraction=result.final_d_plus_recovery,
            d_minus_inherited=d_minus_inherited,
            d_minus_total=d_minus_total or None,
            d_minus_inheritance_fraction=result.final_d_minus_inheritance,
            retention_score=result.final_retention,
            retention_drop_pp=retention_drop_pp,
            acquisition_score=result.final_d_plus_recovery,
            drift_abs=result.final_drift,
            drift_rel_base=None,
            bf16_noise_ratio=result.final_bf16_noise_ratio,
            dtc_position=None,
            d_plus_ci_90=None,
            training_curve=result.training_curve,
        )

        verdict = (
            ModificationVerdict.WEAK_TRANSFER
            if result.final_d_plus_recovery > 0
            else ModificationVerdict.NO_TRANSFER
        )

        manifest = ModificationManifest(
            modification_id=candidate_id,
            route=ModificationRoute.PD_LORA,
            base_model_id=base_model_id,
            donor_id=donor_id,
            eval_suite_id=eval_suite_id,
            retention_suite_id=retention_suite_id,
            recipe=recipe,
            metrics=metrics,
            stability=StabilityFlags(
                bf16_quantization_noise=result.final_bf16_noise_ratio,
            ),
            verdict=verdict,
            verdict_reason=(
                f"PDTUNE scaffold v1, condition={ctag}, "
                f"D+ recovery={result.final_d_plus_recovery:.3f}, "
                f"retention={result.final_retention:.3f}, "
                f"wall={result.wall_seconds:.1f}s"
            ),
            verdict_pre_registered=False,
            notes=notes
            or "PDTUNE scaffold v1 - tiny synthetic Llama, not a paper-grade run.",
            cross_module_pointers=[
                "Cartography: per-tensor R/A surfaces inform sensitivity-map design",
                "Distiller: low-rank LoRA wiring shares the rank-allocation prior",
            ],
        )

        return write_manifest(manifest, registry_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_drift_budgets(self) -> Dict[str, float]:
        """Return per-base-tensor drift budget under the active formula.

        For C4 with ``budget_formula="orig"`` (v1 default):
            ``B_t = (beta0 / R_t_norm) * ||W_base_t||_F``
            where ``R_t_norm = R_t / median(R_t)``.
        For ``budget_formula="alt1"``:
            ``B_t = beta0 / R_t_norm``  (drop the base-norm factor — every
            tensor gets the same absolute budget at equal R_t_norm).
        For ``budget_formula="alt2"``:
            ``R_t' = R_t / ||W_base_t||_F``
            ``R_t'_norm = R_t' / median(R_t')``
            ``B_t = (beta0 / R_t'_norm) * ||W_base_t||_F``
            (algebraically equals ``beta0 * ||W_base_t||_F^2 *
            median(R_t/||W_base_t||_F) / R_t``; reported in the manifest's
            recipe.notes for auditability).

        For C0: returns an empty dict (no budget enforced).
        """
        if self.condition == "C0":
            return {}
        # Restrict to tensors that we actually wrapped with LoRA
        target_base_names = [
            _lora_param_to_base_tensor_name(q)
            for q in self._lora_modules.keys()
        ]
        budgets: Dict[str, float] = {}
        if self.budget_formula == "orig":
            R_target = {n: self._R.get(n, 0.0) for n in target_base_names}
            R_norm = _normalize_by_median(R_target)
            for n in target_base_names:
                beta_t = self.beta0 / max(R_norm.get(n, 1.0), 1e-6)
                base_norm = self._base_norms.get(n, 0.0)
                budgets[n] = beta_t * base_norm
        elif self.budget_formula == "alt1":
            R_target = {n: self._R.get(n, 0.0) for n in target_base_names}
            R_norm = _normalize_by_median(R_target)
            for n in target_base_names:
                beta_t = self.beta0 / max(R_norm.get(n, 1.0), 1e-6)
                # Drop the base-norm factor: same absolute budget at equal R_t_norm.
                budgets[n] = beta_t
        elif self.budget_formula == "alt2":
            # Mass-normalise R_t before median-normalising.
            R_per_mass: Dict[str, float] = {}
            for n in target_base_names:
                m = self._base_norms.get(n, 0.0)
                if m <= 0.0:
                    R_per_mass[n] = 0.0
                else:
                    R_per_mass[n] = self._R.get(n, 0.0) / m
            R_norm = _normalize_by_median(R_per_mass)
            for n in target_base_names:
                beta_t = self.beta0 / max(R_norm.get(n, 1.0), 1e-6)
                base_norm = self._base_norms.get(n, 0.0)
                budgets[n] = beta_t * base_norm
        else:
            raise ValueError(
                f"Unknown budget_formula: {self.budget_formula!r}"
            )
        return budgets

    def _project_grads_to_drift_budget(self) -> None:
        """Scale each LoRA wrapper's (lora_A.grad, lora_B.grad) so that the
        induced per-tensor weight update at the current step is bounded by
        ``self._drift_budget[base_name]``.

        The update on the implicit weight delta when SGD takes one step is
        approximately:
            d(W_new) = -lr * scaling * (B @ A_grad + B_grad @ A)
        We compute its norm directly and rescale both LoRA grads by the
        same factor to clamp it.
        """
        for qual, lora in self._lora_modules.items():
            base_name = _lora_param_to_base_tensor_name(qual)
            budget = self._drift_budget.get(base_name)
            if budget is None:
                continue
            if budget <= 0.0:
                if lora.lora_A.grad is not None:
                    lora.lora_A.grad.zero_()
                if lora.lora_B.grad is not None:
                    lora.lora_B.grad.zero_()
                continue
            if lora.lora_A.grad is None or lora.lora_B.grad is None:
                continue
            # Predicted update on the materialised weight delta.
            with torch.no_grad():
                step_update = -self.learning_rate * lora.scaling * (
                    lora.lora_B @ lora.lora_A.grad
                    + lora.lora_B.grad @ lora.lora_A
                )
                step_norm = float(step_update.pow(2).sum().sqrt().item())
            if step_norm <= budget or step_norm <= 1e-12:
                continue
            scale = budget / (step_norm + 1e-12)
            lora.lora_A.grad.mul_(scale)
            lora.lora_B.grad.mul_(scale)


def _top_n_dict(d: Dict[str, float], n: int) -> List[Tuple[str, float]]:
    return sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:n]


# ---------------------------------------------------------------------------
# Convenience: build a tiny synthetic Llama for scaffolding
# ---------------------------------------------------------------------------


def build_tiny_llama(
    *,
    vocab_size: int = 128,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    max_position_embeddings: int = 128,
    seed: int = 42,
    device: Optional[str] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Build a small ``LlamaForCausalLM`` suitable for scaffolding tests.

    No download. Initialises with ``torch.manual_seed(seed)`` so the
    scaffold is reproducible across runs.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=max_position_embeddings,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        use_cache=False,
    )
    model = LlamaForCausalLM(cfg)
    if device:
        model = model.to(device)
    model = model.to(dtype)
    return model


# ---------------------------------------------------------------------------
# Adapter reversibility (Memory Forge promotion gate criterion 4)
# ---------------------------------------------------------------------------
#
# The Memory Forge v2 design (`docs/MODULE_MEMORY_FORGE_DESIGN_v2.md`,
# promotion gate criterion 4 / bracket T7-E) requires a checker that
# verifies "zeroing out adapter weights restores base-equivalent eval".
# The HOLDING_VERDICT for T7 (P13) flagged this as one of three BLOCKING
# offline pickup items and described it as "trivial to write (~50 lines)".
#
# Design choices (post-advisor; documented for the maintainer):
#
# 1. Eval path -- the prompt's signature took ``eval_suite: list[EvalItem]``
#    but no tokenizer.  Real eval via ``run_eval_suite`` requires a tokenizer
#    and HF model that synthetic tests can't supply.  Per empowerment rule
#    #10(e) (catch maintainer prompt errors) we add an explicit
#    ``eval_fn`` callable parameter -- this matches the existing
#    ``score_d_plus_fn`` / ``score_retention_fn`` pattern in test_pdtune.py
#    and lets real-model integration land later via P-1 with the same
#    surface (a real ``eval_fn`` that wraps ``run_eval_suite`` + tokenizer).
#    ``eval_suite`` stays as an optional metadata pointer (used only in
#    the report's ``note`` for traceability).
# 2. ``base_state_dict`` interpretation -- since LoRALinear wraps a frozen
#    base and forward-adds a delta, zero(adapter) is base-equivalent BY
#    CONSTRUCTION unless the base was mutated.  The meaningful failure
#    mode is "did anyone enable grad on base weights and shift them".
#    We treat ``base_state_dict`` as a bitwise sanity-check reference for
#    every wrapped LoRALinear's underlying base.weight.  If the bitwise
#    check passes, ``eval_base_expected`` equals ``eval_post_zero_out`` by
#    construction; if it fails, the report flags ``reversibility_pass=False``
#    and ``delta_from_base`` reflects the post-zero-out vs expected gap.
# 3. Adapter-zeroing mechanics -- snapshot lora_A / lora_B per LoRALinear,
#    zero in-place inside ``torch.no_grad()``, eval, restore from snapshot.
#    Iterate via ``model.modules()`` and pick ``LoRALinear`` instances.
#    Does NOT depend on P-1's ``detach_lora_from_model`` (which doesn't
#    exist yet per HOLDING_VERDICT); the natural integration point with
#    P-1 is documented in the INSIGHTS finding for the maintainer.


@dataclass
class AdapterReversibilityReport:
    """Outcome of ``verify_adapter_reversibility``.

    Fields:

    - ``reversibility_pass``: True iff the post-zero-out eval is within
      ``tolerance_used`` of the expected base eval AND every wrapped
      LoRALinear's base.weight is bitwise-equal to ``base_state_dict``
      (when supplied).
    - ``eval_with_adapter``: eval score with the adapter active.
    - ``eval_post_zero_out``: eval score after zeroing lora_A / lora_B.
    - ``eval_base_expected``: expected base eval -- either the caller-
      supplied value (when provided) or ``eval_post_zero_out`` (the
      construction-equivalent default).
    - ``delta_from_base``: ``|eval_post_zero_out - eval_base_expected|``.
    - ``tolerance_used``: tolerance threshold the caller passed in.
    - ``note``: human-readable explanation -- adapter count, base
      bitwise-check status, eval-suite metadata pointer if any.
    """

    reversibility_pass: bool
    eval_with_adapter: float
    eval_post_zero_out: float
    eval_base_expected: float
    delta_from_base: float
    tolerance_used: float
    note: str


def _collect_lora_modules(model: nn.Module) -> Dict[str, "LoRALinear"]:
    """Walk ``model`` and return a name -> LoRALinear map for every LoRA
    wrapper in place.  Used by ``verify_adapter_reversibility`` so we don't
    have to depend on a trainer instance carrying ``_lora_modules``.
    """
    found: Dict[str, "LoRALinear"] = {}

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for name, child in parent.named_children():
            qual = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                found[qual] = child
            else:
                _recurse(child, qual)

    _recurse(model, prefix="")
    return found


def _check_base_bitwise(
    lora_modules: Dict[str, "LoRALinear"],
    base_state_dict: Optional[Dict[str, torch.Tensor]],
) -> Tuple[bool, List[str]]:
    """Verify every wrapped LoRALinear's base.weight matches the
    corresponding entry in ``base_state_dict`` bitwise.  Returns
    ``(all_match, mismatches)``.

    The expected base-weight key for a wrapper at qualified path ``qual``
    is ``f"{qual}.weight"`` -- this matches the convention used by
    ``compute_per_tensor_R`` / ``_lora_param_to_base_tensor_name`` so
    the same naming holds before and after wrapping.
    """
    if base_state_dict is None:
        return True, []
    mismatches: List[str] = []
    for qual, lora in lora_modules.items():
        key = _lora_param_to_base_tensor_name(qual)
        ref = base_state_dict.get(key)
        if ref is None:
            # No reference for this tensor -- treat as soft-skip; the
            # caller may have passed a partial state-dict on purpose.
            continue
        cur = lora.base.weight.detach()
        if cur.shape != ref.shape or cur.device != ref.device or cur.dtype != ref.dtype:
            # Move the reference onto the current tensor's device for the
            # comparison; this is the common case (state-dict was saved on
            # CPU but the model lives on cuda).
            try:
                ref_cmp = ref.to(device=cur.device, dtype=cur.dtype)
            except Exception:
                mismatches.append(qual)
                continue
        else:
            ref_cmp = ref
        if cur.shape != ref_cmp.shape:
            mismatches.append(qual)
            continue
        if not torch.equal(cur, ref_cmp):
            mismatches.append(qual)
    return (not mismatches), mismatches


def verify_adapter_reversibility(
    model_with_adapter: nn.Module,
    base_state_dict: Optional[Dict[str, torch.Tensor]],
    eval_suite: Optional[List[Any]] = None,
    *,
    eval_fn: Optional[Callable[[nn.Module], float]] = None,
    tolerance: float = 0.005,
    scorer_name: str = "mcq_letter",
    n_prompts: int = 50,
    eval_base_expected: Optional[float] = None,
) -> AdapterReversibilityReport:
    """Verify that zeroing out adapter weights restores base-equivalent eval.

    Steps:

    1. Run ``eval_fn(model_with_adapter)`` -- record baseline (adapter on).
    2. Snapshot every ``LoRALinear``'s ``lora_A``/``lora_B``, zero them
       in-place under ``no_grad`` (the math: forward output reverts to
       ``base(x)`` because the LoRA path becomes ``B(0) @ A(0) = 0``).
    3. Run ``eval_fn`` again -- record post-zero-out.
    4. Restore ``lora_A``/``lora_B`` from the snapshot.
    5. Bitwise-check every wrapped ``base.weight`` against
       ``base_state_dict`` (if supplied) -- catches the case where the
       base was mutated despite ``requires_grad=False`` (e.g. via direct
       ``.data`` assignment).
    6. Compute ``delta_from_base = |post_zero_out - eval_base_expected|``;
       ``reversibility_pass = (delta <= tolerance) and all_bitwise_match``.

    Parameters
    ----------
    model_with_adapter:
        A model with at least one ``LoRALinear`` wrapper installed.  If no
        LoRALinear wrappers are found the function still runs (zero adapters
        means post-zero-out == with-adapter trivially) and ``note`` records
        the absence so the caller doesn't silently get a meaningless pass.
    base_state_dict:
        Reference base weights, keyed by the BASE tensor name (e.g.
        ``model.layers.0.self_attn.q_proj.weight``).  Pass ``None`` to skip
        the bitwise check.  Tensors are moved onto the wrapper's device/dtype
        for the comparison so cross-device callers don't need to pre-place.
    eval_suite:
        Optional metadata pointer (list of EvalItem or any sentinel).  Not
        executed directly -- the caller provides ``eval_fn`` for the actual
        scoring path.  Recorded in ``note`` for traceability.
    eval_fn:
        Callable ``(model) -> float`` returning a scalar score in [0, 1].
        Required.  Synthetic tests pass a closure over a probe set; real-
        model callers wrap ``run_eval_suite`` + a tokenizer.
    tolerance:
        Absolute tolerance on ``delta_from_base``.  Default 0.005 (matches
        Memory Forge design v2 promotion gate criterion 4).
    scorer_name:
        Name of the scoring function used (recorded in ``note``).  Default
        ``mcq_letter`` matches the Memory Forge probe-toolkit default.
    n_prompts:
        Number of probes the eval used (recorded in ``note``).
    eval_base_expected:
        Override for the expected base eval.  Default ``None``: use
        ``eval_post_zero_out`` (the construction-equivalent value).  Real-
        model callers can pass an independently measured base eval.

    Returns
    -------
    AdapterReversibilityReport with ``reversibility_pass``,
    ``eval_with_adapter``, ``eval_post_zero_out``, ``eval_base_expected``,
    ``delta_from_base``, ``tolerance_used``, and ``note``.

    Notes
    -----
    The natural integration point with P-1 PD-TUNE-REAL-MODEL's
    ``detach_lora_from_model`` (when it lands) is the snapshot-and-restore
    path: P-1 can short-circuit the in-place zero by physically detaching
    the LoRA wrappers and running the eval against the unwrapped base.
    Until then we keep the adapter wired and zero its parameters; the
    forward output is identical either way because LoRA's contribution
    is ``scaling * B @ A`` and zeroing both A and B zeros the path.
    """
    if eval_fn is None:
        raise ValueError(
            "verify_adapter_reversibility requires an `eval_fn` callable. "
            "The signature in MODULE_MEMORY_FORGE_DESIGN_v2.md does not "
            "specify how to drive `eval_suite` (no tokenizer / no model-load "
            "path); callers should wrap their preferred eval-suite runner "
            "in a closure -- this matches the test_pdtune.py pattern of "
            "score_d_plus_fn / score_retention_fn."
        )

    # 1. Baseline (adapter on)
    was_training = model_with_adapter.training
    model_with_adapter.train(False)
    try:
        with torch.no_grad():
            eval_with_adapter = float(eval_fn(model_with_adapter))

        lora_modules = _collect_lora_modules(model_with_adapter)
        adapter_count = len(lora_modules)

        # 2. Snapshot + zero in-place
        snapshot: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for qual, lora in lora_modules.items():
                snapshot[qual] = (
                    lora.lora_A.detach().clone(),
                    lora.lora_B.detach().clone(),
                )
                lora.lora_A.zero_()
                lora.lora_B.zero_()

        # 3. Post-zero-out eval
        try:
            with torch.no_grad():
                eval_post_zero_out = float(eval_fn(model_with_adapter))
        finally:
            # 4. Restore -- always, even if eval raises
            with torch.no_grad():
                for qual, (a_snap, b_snap) in snapshot.items():
                    lora = lora_modules[qual]
                    lora.lora_A.copy_(a_snap)
                    lora.lora_B.copy_(b_snap)
    finally:
        model_with_adapter.train(was_training)

    # 5. Bitwise base check
    base_match, mismatches = _check_base_bitwise(lora_modules, base_state_dict)

    # 6. Delta + verdict
    expected = (
        eval_base_expected if eval_base_expected is not None else eval_post_zero_out
    )
    delta = abs(eval_post_zero_out - expected)
    eval_pass = delta <= tolerance
    reversibility_pass = bool(eval_pass and base_match)

    note_parts: List[str] = []
    note_parts.append(f"adapters_zeroed_and_restored={adapter_count}")
    note_parts.append(f"scorer={scorer_name}")
    note_parts.append(f"n_prompts={n_prompts}")
    if eval_suite is not None:
        try:
            note_parts.append(f"eval_suite_size={len(eval_suite)}")
        except TypeError:
            note_parts.append("eval_suite=<non-sized>")
    if base_state_dict is None:
        note_parts.append("base_bitwise_check=skipped(no_state_dict)")
    elif base_match:
        note_parts.append("base_bitwise_check=pass")
    else:
        note_parts.append(
            f"base_bitwise_check=FAIL({len(mismatches)} mismatches: "
            f"{mismatches[:3]}{'...' if len(mismatches) > 3 else ''})"
        )
    if not eval_pass:
        note_parts.append(
            f"eval_delta={delta:.6f}>tolerance={tolerance} "
            f"(post_zero_out={eval_post_zero_out:.6f}, "
            f"expected={expected:.6f})"
        )
    elif eval_base_expected is not None:
        note_parts.append(
            f"eval_delta={delta:.6f}<=tolerance={tolerance} "
            f"(post_zero_out={eval_post_zero_out:.6f}, "
            f"expected={expected:.6f})"
        )
    else:
        note_parts.append(
            "expected=post_zero_out(construction-equivalent default)"
        )

    return AdapterReversibilityReport(
        reversibility_pass=reversibility_pass,
        eval_with_adapter=eval_with_adapter,
        eval_post_zero_out=eval_post_zero_out,
        eval_base_expected=expected,
        delta_from_base=delta,
        tolerance_used=tolerance,
        note="; ".join(note_parts),
    )


# ---------------------------------------------------------------------------
# Real-model HuggingFace loader (P13 T7 P-1 unblocker)
# ---------------------------------------------------------------------------
#
# These functions wire HuggingFace causal-LM loading into the PD-Tune
# surface so the same machinery that runs against a synthetic
# ``build_tiny_llama`` (h=64, 2 layers) can drive a real Llama-3.1-8B / OLMo
# 3 / TinyLlama checkpoint.  Cross-cutting unblocker for:
#
# - **T4 Training-Time Chronometer** -- needs a real-model PD-Tune loop to
#   produce live telemetry under varying conditions (C0 .. C7).
# - **T7 Memory Forge toy run** -- HOLDING_VERDICT P-1 (this is the lane).
# - **LongContext Lab adapter routes** -- needs LoRA attachment on a real
#   transformer's QKV / MLP tensors, not the synthetic h=64 stub.
#
# Implementation choices (post-advisor):
#
# 1. **No peft.**  ``import peft`` raises ``ModuleNotFoundError`` in the
#    project conda env (verified 2026-05-04).  Hand-rolled LoRA via the
#    existing ``LoRALinear`` is already battle-tested by
#    ``test_pdtune.py``; the new ``attach_lora_to_model`` is a thin
#    wrapper over ``_replace_linear_with_lora``.
#
# 2. **PR-A* tiny-Llama amendment** (per hard rule #10(b)).  The prompt
#    suggested ``sshleifer/tiny-gpt2`` for the test corpus, but GPT-2
#    uses ``transformers.modeling_utils.Conv1D`` (transposed Linear)
#    instead of ``nn.Linear``; the existing ``_replace_linear_with_lora``
#    recursion only matches ``nn.Linear``.  We use a tiny Llama saved
#    via ``save_pretrained`` then loaded via ``from_pretrained`` -- this
#    exercises the identical HF load path and is more faithful to the
#    HOLDING_VERDICT P-1 spec ("TinyLlama-1.1B (and Llama-3.2-1B)").
#
# 3. **PDLoRATrainer is untouched.**  Its ``condition not in ("C0", "C4")``
#    guard rejects every flag-driven path the new ``fit()`` supports.  We
#    add a NEW module-level ``fit()`` that does its own LoRA wiring and
#    SGD/AdamW loop, reusing the helpers (``_replace_linear_with_lora``,
#    ``LoRALinear``, ``oplora.project_lora_update``, ``compute_rho_k_per_tensor``).
#    Backward compat: ``test_pdtune.py`` still imports ``PDLoRATrainer``
#    directly -- bytes unchanged.

# Symbolic family-class -> family-attribute mapping.  ``target_classes``
# entries like ``"attention_qkv"`` translate via this table to the family
# adapter's tensor-pattern list (``adapter.attention_qkv_tensors``), so a
# single canonical class name picks up the right substrings whether the
# family is Llama, OLMo 3, or Gemma.
_TARGET_CLASS_TO_ADAPTER_FIELD: Dict[str, str] = {
    "attention_qkv": "attention_qkv_tensors",
    "attention_o_proj": "attention_o_tensors",
    "attention_o": "attention_o_tensors",  # alias
    "mlp": "mlp_tensors",
    "embedding": "embedding_tensors",
    "embed_tokens": "embedding_tensors",
    "lm_head": "lm_head_tensors",
    "norm": "norm_tensors",
}


def load_hf_model_for_pdtune(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    trust_remote_code: bool = False,
) -> Tuple[nn.Module, Any, ModelFamilyAdapter]:
    """Load an HF causal-LM for PD-Tune training.

    Mirrors the surface of ``delta_lab/eval_runner.py::load_model_for_eval``
    with one extra return value: an auto-detected
    :class:`ModelFamilyAdapter` so downstream LoRA placement targets the
    right tensor classes per family.

    Parameters
    ----------
    model_path:
        HF repo path (e.g. ``"meta-llama/Llama-3.1-8B"``) OR a local
        directory holding a saved checkpoint (preferred for tests, since
        it avoids network).
    dtype:
        ``"bfloat16"`` (default; matches the production stack), ``"float16"``,
        or ``"float32"``.
    device_map:
        Either ``"cuda:0"``, ``"auto"``, or ``"cpu"``.  Default ``"cuda:0"``;
        the eval_runner doc explains why ``"auto"`` is fragile after a
        previous unload.
    trust_remote_code:
        Forwarded to ``AutoModelForCausalLM.from_pretrained``.  Default
        ``False`` (production policy).

    Returns
    -------
    (model, tokenizer, family_adapter)
        ``family_adapter`` is the auto-detected adapter; if the model is
        Llama-3.1-derived (typical), this is ``LLAMA_3_1_8B_ADAPTER``.

    Notes
    -----
    The real-model PR-A demonstration uses a tiny Llama saved to a temp
    directory rather than ``sshleifer/tiny-gpt2`` (Conv1D not Linear, as
    explained at the top of this section).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = None
    if dtype == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "float32":
        torch_dtype = torch.float32
    else:
        raise ValueError(
            f"load_hf_model_for_pdtune: unknown dtype {dtype!r}; "
            f"expected one of bfloat16/float16/float32."
        )

    # device_map="cpu" is treated as a None pass-through; transformers
    # interprets the empty value as "load on CPU."
    dm: Any = device_map
    if device_map == "cpu":
        dm = None

    # Optional: clear cache before load (matches eval_runner's pattern).
    if torch.cuda.is_available() and device_map != "cpu":
        import gc as _gc
        _gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=dm,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )
    model.train(False)

    # If device_map == "cpu", transformers may have left the model on CPU.
    # Honor the request explicitly.
    if device_map == "cpu":
        model = model.to("cpu")

    # Auto-detect family from the state-dict's tensor names.
    try:
        keys = list(model.state_dict().keys())
        family_adapter = detect_family(keys)
    except Exception:
        # Defensive: fall back to Llama-3.1.  A future iteration can graduate
        # the fallback to KeyError once detect_family is exhaustive.
        family_adapter = LLAMA_3_1_8B_ADAPTER

    return model, tokenizer, family_adapter


# ---------------------------------------------------------------------------
# LoRA attach / detach
# ---------------------------------------------------------------------------


def _resolve_target_substrings(
    target_classes: Sequence[str],
    family_adapter: ModelFamilyAdapter,
) -> Tuple[str, ...]:
    """Resolve canonical ``target_classes`` to family-adapter substrings.

    For each class in ``target_classes``, look up the matching field on
    the adapter (e.g. ``"attention_qkv"`` -> ``adapter.attention_qkv_tensors``)
    and concatenate the substrings.  Unknown class names raise
    ``ValueError`` listing the valid keys.  This is what lets a single
    ``target_classes=["attention_qkv", "attention_o_proj", "mlp"]``
    work correctly across Llama / OLMo / Gemma -- each family supplies
    its own substring list.

    Substring semantics: even when the adapter's ``regex_mode`` is True,
    we treat the substrings as literal text -- ``LoRALinear`` wrapping
    is keyed off ``if pattern in qual``, which is robust whether the
    underlying pattern was authored as substring or regex (regex anchors
    like ``^`` / ``$`` collapse to substring matches that are still
    present in the qualified name).
    """
    substrings: List[str] = []
    valid = sorted(set(_TARGET_CLASS_TO_ADAPTER_FIELD))
    for cls in target_classes:
        field_name = _TARGET_CLASS_TO_ADAPTER_FIELD.get(cls)
        if field_name is None:
            raise ValueError(
                f"Unknown target_class {cls!r}; valid: {valid}"
            )
        adapter_field = getattr(family_adapter, field_name, None)
        if not adapter_field:
            continue
        for pattern in adapter_field:
            # Drop regex anchors / escapes; the wrap step uses
            # substring-in-qualname semantics.
            cleaned = (
                pattern.replace("^", "")
                .replace("$", "")
                .replace("\\.", ".")
            )
            substrings.append(cleaned)
    # Dedupe while preserving order.
    seen: set = set()
    unique: List[str] = []
    for s in substrings:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return tuple(unique)


def attach_lora_to_model(
    model: nn.Module,
    *,
    target_classes: Sequence[str] = ("attention_qkv", "attention_o_proj", "mlp"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    family_adapter: Optional[ModelFamilyAdapter] = None,
) -> nn.Module:
    """Attach LoRA modules to tensors matching the target classes.

    ``target_classes`` are canonical names (``"attention_qkv"``,
    ``"attention_o_proj"``, ``"mlp"``, ``"embedding"``, ``"lm_head"``,
    ``"norm"``).  They translate via the family adapter to family-specific
    substrings (e.g. on Llama 3.1, ``"attention_qkv"`` ->
    ``["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]``).

    This function MUTATES ``model`` in place: every matched ``nn.Linear``
    is swapped for a :class:`LoRALinear` wrapper.  Returns the same
    ``model`` for chaining.

    ``dropout`` is currently not wired into ``LoRALinear`` (the existing
    scaffolding uses dropout=0 via the SGD-only NKG-R5 hard rule).  The
    parameter is accepted for API symmetry with peft and reserved for
    future use; if non-zero is passed we raise rather than silently
    ignore.

    Parameters
    ----------
    model:
        Model to wrap.
    target_classes:
        Canonical class names; default covers the standard PD-LoRA target
        set ``(attention_qkv, attention_o_proj, mlp)``.
    rank:
        LoRA rank.  Default 8.
    alpha:
        LoRA alpha.  Default 16.0.
    dropout:
        Reserved for future use; only ``0.0`` is currently supported.
    family_adapter:
        Family adapter governing the class -> substring mapping.
        Defaults to ``LLAMA_3_1_8B_ADAPTER`` if omitted.

    Returns
    -------
    The mutated ``model`` (same instance).
    """
    if dropout != 0.0:
        raise NotImplementedError(
            f"attach_lora_to_model: dropout={dropout} is reserved for "
            "future use; the existing LoRALinear scaffolding follows the "
            "NKG-R5 SGD/no-dropout invariant.  Pass dropout=0.0."
        )
    adapter = family_adapter if family_adapter is not None else LLAMA_3_1_8B_ADAPTER
    substrings = _resolve_target_substrings(target_classes, adapter)
    if not substrings:
        raise ValueError(
            f"attach_lora_to_model: no substrings resolved from "
            f"target_classes={list(target_classes)!r} under family "
            f"{adapter.family_id!r}"
        )
    cfg = LoRAConfig(
        rank=rank,
        alpha=alpha,
        target_module_substrings=substrings,
    )
    _replace_linear_with_lora(model, cfg)
    return model


def detach_lora_from_model(model: nn.Module) -> nn.Module:
    """Remove LoRA modules; restore base nn.Linear in place.

    Used by the reversibility checker (Memory Forge promotion gate
    criterion 4) and for "evaluate the unwrapped base" flows.  The
    operation is the inverse of ``attach_lora_to_model``: every
    :class:`LoRALinear` in ``model`` is replaced by its underlying
    ``self.base`` ``nn.Linear``.

    Returns the same ``model`` for chaining.
    """

    def _recurse(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                # Restore the unwrapped base in place.
                base = child.base
                # The LoRA wrapper froze base.requires_grad; restore to
                # the conventional default for an nn.Linear.
                for p in base.parameters():
                    p.requires_grad = True
                setattr(parent, name, base)
            else:
                _recurse(child)

    _recurse(model)
    return model


# ---------------------------------------------------------------------------
# FitResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class FitResult:
    """Bundle returned by the module-level ``fit()`` for real-model runs.

    Mirrors a subset of :class:`TrainingResult` fields plus the new
    chronometer-style metadata.  Kept lightweight to avoid bloating
    ``test_pdtune.py``'s assertion surface.
    """

    condition: str
    n_steps: int
    final_loss: float
    drift_abs_final: float
    drift_rel_final: float
    telemetry: List[Dict[str, Any]] = field(default_factory=list)
    per_tensor_update_norm_final: Dict[str, float] = field(default_factory=dict)
    rho_k_final: Dict[str, float] = field(default_factory=dict)
    is_synthetic: bool = False
    family_id: Optional[str] = None
    wall_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Module-level fit()
# ---------------------------------------------------------------------------


def _flatten_lora_delta(
    lora_modules: Dict[str, "LoRALinear"],
) -> Dict[str, torch.Tensor]:
    """Materialise current LoRA deltas as a state-dict-shaped dict.

    Keys are the BASE tensor names (``model.layers.0.self_attn.q_proj.weight``)
    so consumers like ``compute_rho_k_per_tensor`` can match against a
    base state-dict.  Values are the materialised float32 deltas.
    """
    out: Dict[str, torch.Tensor] = {}
    for qual, lora in lora_modules.items():
        out[_lora_param_to_base_tensor_name(qual)] = (
            lora.lora_delta().detach().float().cpu()
        )
    return out


def _snapshot_base_state(
    lora_modules: Dict[str, "LoRALinear"],
) -> Dict[str, torch.Tensor]:
    """Snapshot every wrapped LoRALinear's frozen base.weight to CPU/float32."""
    out: Dict[str, torch.Tensor] = {}
    for qual, lora in lora_modules.items():
        out[_lora_param_to_base_tensor_name(qual)] = (
            lora.base.weight.detach().float().cpu().clone()
        )
    return out


def _principal_angle_to_donor_delta(
    materialised_lora_delta: Dict[str, torch.Tensor],
    donor_delta: Dict[str, torch.Tensor],
) -> float:
    """Mean per-tensor cosine alignment between the running LoRA delta
    and a supplied donor delta.  Returns ``0.0`` if no shared tensors.

    Operates entirely on flattened vectors (no SVD), so it's fast enough
    to call every telemetry tick even on 8B-parameter models.
    """
    cos_vals: List[float] = []
    for name, ld in materialised_lora_delta.items():
        if name not in donor_delta:
            continue
        dd = donor_delta[name]
        if ld.shape != dd.shape:
            continue
        a = ld.flatten().double()
        b = dd.flatten().double()
        an = float(a.norm().item())
        bn = float(b.norm().item())
        if an <= 0.0 or bn <= 0.0:
            continue
        cos_vals.append(float((a @ b).item()) / (an * bn))
    if not cos_vals:
        return 0.0
    return float(np.mean(cos_vals))


def _model_for_fit(
    model_path: Optional[str],
    *,
    dtype: str,
    device_map: str,
    trust_remote_code: bool,
) -> Tuple[nn.Module, Optional[Any], ModelFamilyAdapter, bool]:
    """Resolve the model + tokenizer + family adapter + is_synthetic flag.

    Synthetic path is taken when ``model_path is None`` OR
    ``model_path.startswith("synthetic")``.  The synthetic model is the
    existing :func:`build_tiny_llama` (h=64, 2 layers).
    """
    if model_path is None or model_path.startswith("synthetic"):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device_map == "cpu":
            device = "cpu"
        torch_dtype = (
            torch.bfloat16 if dtype == "bfloat16"
            else torch.float16 if dtype == "float16"
            else torch.float32
        )
        model = build_tiny_llama(device=device, dtype=torch_dtype)
        return model, None, LLAMA_3_1_8B_ADAPTER, True

    model, tokenizer, family_adapter = load_hf_model_for_pdtune(
        model_path,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    return model, tokenizer, family_adapter, False


def _make_synthetic_loss_fn(
    model: nn.Module, train_dataset: List[Dict[str, Any]],
) -> Callable[[], torch.Tensor]:
    """Build a closure that samples a batch from ``train_dataset`` and
    returns a causal-LM cross-entropy loss.

    Each example is expected to be a dict with an ``input_ids`` key whose
    value is a list/tensor of token ids; supports next-token-prediction
    on the same sequence (``y = x``).
    """
    if not train_dataset:
        raise ValueError("fit(): empty train_dataset")

    device = next(model.parameters()).device
    cursor = {"i": 0}

    def loss_fn() -> torch.Tensor:
        i = cursor["i"] % len(train_dataset)
        cursor["i"] += 1
        ex = train_dataset[i]
        ids = ex.get("input_ids")
        if ids is None:
            raise ValueError(
                "fit(): each train_dataset example must have an "
                "'input_ids' field"
            )
        if isinstance(ids, list):
            x = torch.tensor([ids], dtype=torch.long, device=device)
        else:
            x = ids.to(device).long()
            if x.dim() == 1:
                x = x.unsqueeze(0)
        out = model(input_ids=x)
        logits = out.logits[:, :-1, :].contiguous()
        target = x[:, 1:].contiguous()
        return F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            target.reshape(-1),
        )

    return loss_fn


def fit(
    model_path: Optional[str],
    train_dataset: List[Dict[str, Any]],
    *,
    condition: str = "C0",
    rank: int = 8,
    alpha: float = 16.0,
    target_classes: Optional[Sequence[str]] = None,
    learning_rate: float = 1e-4,
    n_steps: int = 200,
    drift_budget: Optional[float] = None,
    use_oplora: bool = False,
    use_nb_lora: bool = False,
    h_t_allocation: bool = False,
    chronometer_modulated_lr: bool = False,
    telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    n_telemetry_steps: int = 10,
    optimizer_name: str = "sgd",
    momentum: float = 0.0,
    seed: int = 42,
    dtype: str = "bfloat16",
    device_map: str = "cuda:0",
    trust_remote_code: bool = False,
    h_t_map: Optional[Dict[str, float]] = None,
    donor_delta: Optional[Dict[str, torch.Tensor]] = None,
    oplora_rank_k: int = 8,
) -> FitResult:
    """Run a real-model PD-Tune training loop with telemetry.

    This is the **real-model** entry point.  It reuses the synthetic
    helpers (``LoRALinear``, ``_replace_linear_with_lora``) and adds
    optional behaviour governed by boolean flags:

    +-----------+----------------------------------------------------------+
    | Flag      | Effect                                                   |
    +===========+==========================================================+
    | ``drift_budget``         | Per-step uniform clip on materialised     |
    |                           | LoRA delta; mirrors PDLoRATrainer's C4    |
    |                           | budget but at the global-drift level.     |
    +-----------+----------------------------------------------------------+
    | ``use_oplora``           | After each optimizer step, project        |
    |                           | the materialised LoRA delta onto the      |
    |                           | orthogonal complement of the top-``k``    |
    |                           | singular subspace of the base via         |
    |                           | ``oplora.project_lora_update``.           |
    +-----------+----------------------------------------------------------+
    | ``use_nb_lora``          | Reserved (NB-LoRA scaffolding does not    |
    |                           | yet exist in delta_lab); raises           |
    |                           | NotImplementedError.                      |
    +-----------+----------------------------------------------------------+
    | ``h_t_allocation``       | Rescale per-tensor lora-A / lora-B grads  |
    |                           | by ``h_t_map[tensor_name]`` -- elements   |
    |                           | with higher H_t get larger updates.       |
    |                           | If ``h_t_map`` is None, no-op.            |
    +-----------+----------------------------------------------------------+
    | ``chronometer_modulated_lr`` | Multiply the optimizer LR by a        |
    |                           | per-step factor that anneals as           |
    |                           | ``1 / (1 + step/n_steps)``.               |
    +-----------+----------------------------------------------------------+

    Symbolic ``condition`` strings are documented for downstream
    integration but do not gate behaviour; the boolean flags do.
    The convention from the prompt is preserved as metadata only.

    Parameters
    ----------
    model_path:
        HF repo path / local directory (real-model path) OR ``None`` /
        ``"synthetic"`` (synthetic h=64 path).  Backward compat: the
        existing synthetic harness keeps working unchanged.
    train_dataset:
        List of ``{"input_ids": [...]}`` dicts.  Sampled in cursor order
        each step (deterministic given ``seed``).
    condition:
        Symbolic label, recorded in ``FitResult.condition`` for
        traceability.  Does not gate behaviour -- see the flags.
    rank, alpha, target_classes, dropout:
        LoRA wiring parameters; ``target_classes`` defaults to
        ``("attention_qkv", "attention_o_proj", "mlp")``.
    learning_rate, n_steps, optimizer_name, momentum, seed:
        Training-loop knobs.  ``optimizer_name`` is ``"sgd"`` (default,
        consistent with PDLoRATrainer) or ``"adamw"``.
    dtype, device_map, trust_remote_code:
        Forwarded to ``load_hf_model_for_pdtune``.
    drift_budget, use_oplora, use_nb_lora, h_t_allocation,
    chronometer_modulated_lr, h_t_map, donor_delta, oplora_rank_k:
        Per-flag knobs documented above.
    telemetry_callback:
        Called every ``n_telemetry_steps`` with the telemetry dict
        documented in the docstring.
    n_telemetry_steps:
        Cadence for the callback (default 10).

    Returns
    -------
    FitResult with telemetry list + final summary fields.

    Notes
    -----
    The synthetic backward-compat path does NOT exercise the OPLoRA /
    NB-LoRA / H_t allocation code by default; tests pin these flags
    explicitly so the round-trip stays minimal-cost.
    """
    if use_nb_lora:
        raise NotImplementedError(
            "fit(): NB-LoRA scaffolding does not yet exist in delta_lab. "
            "Skip this flag (use_nb_lora=False) until NB-LoRA-MODEL-001 "
            "lands per the post-T7 R14+ priority queue."
        )
    if optimizer_name not in ("sgd", "adamw"):
        raise ValueError(
            f"fit(): unknown optimizer_name {optimizer_name!r}; "
            "expected 'sgd' or 'adamw'."
        )
    target_classes = (
        tuple(target_classes)
        if target_classes is not None
        else ("attention_qkv", "attention_o_proj", "mlp")
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.time()

    # 1. Resolve the model.
    model, tokenizer, family_adapter, is_synthetic = _model_for_fit(
        model_path,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )

    # 2. Capture base norms (for drift_rel telemetry) BEFORE wrapping.
    base_norms_before: Dict[str, float] = {}
    family_class_substrings = _resolve_target_substrings(
        target_classes, family_adapter
    )
    for name, p in model.named_parameters():
        if any(s in name for s in family_class_substrings) and name.endswith(".weight"):
            base_norms_before[name] = float(
                p.detach().float().pow(2).sum().sqrt().item()
            )

    # 3. Attach LoRA.
    attach_lora_to_model(
        model,
        target_classes=target_classes,
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        family_adapter=family_adapter,
    )
    lora_modules = _collect_lora_modules(model)

    # Freeze everything except lora_A / lora_B.
    for p in model.parameters():
        p.requires_grad = False
    trainable: List[nn.Parameter] = []
    for lora in lora_modules.values():
        lora.lora_A.requires_grad = True
        lora.lora_B.requires_grad = True
        trainable.extend([lora.lora_A, lora.lora_B])

    # 4. Optimizer.
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            trainable, lr=learning_rate, momentum=momentum,
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable, lr=learning_rate, betas=(0.9, 0.999), weight_decay=0.0,
        )

    # 5. Pre-compute OPLoRA projectors per wrapped tensor (once).
    oplora_projectors: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    if use_oplora:
        for qual, lora in lora_modules.items():
            try:
                P_L, P_R = compute_orthogonal_projectors(
                    lora.base.weight.detach(),
                    rank_k=oplora_rank_k,
                )
                oplora_projectors[qual] = (P_L, P_R)
            except Exception:
                # Skip tensors where SVD fails (rare; tiny tensors).
                continue

    # 6. Loss closure.
    loss_fn = _make_synthetic_loss_fn(model, train_dataset)

    telemetry: List[Dict[str, Any]] = []
    last_loss = float("nan")

    for step in range(1, n_steps + 1):
        # Chronometer LR modulation (multiplicative factor on each step).
        if chronometer_modulated_lr:
            factor = 1.0 / (1.0 + step / max(n_steps, 1))
            for g in optimizer.param_groups:
                g["lr"] = learning_rate * factor

        optimizer.zero_grad()
        loss = loss_fn()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        last_loss = float(loss.detach().item())

        # H_t-weighted gradient rescale (C4 / C5 / C6).
        if h_t_allocation and h_t_map is not None:
            for qual, lora in lora_modules.items():
                base_name = _lora_param_to_base_tensor_name(qual)
                wgt = h_t_map.get(base_name)
                if wgt is None or wgt <= 0.0:
                    continue
                if lora.lora_A.grad is not None:
                    lora.lora_A.grad.mul_(float(wgt))
                if lora.lora_B.grad is not None:
                    lora.lora_B.grad.mul_(float(wgt))

        # Drift budget (C1 -- per-step uniform clip on LoRA grads).
        # We compute the effective per-step delta-W norm via the
        # PDLoRATrainer formula and rescale lora_A / lora_B grads
        # symmetrically when over budget.
        if drift_budget is not None and drift_budget > 0.0:
            lr_eff = optimizer.param_groups[0]["lr"]
            for qual, lora in lora_modules.items():
                if lora.lora_A.grad is None or lora.lora_B.grad is None:
                    continue
                with torch.no_grad():
                    # Predicted update on the materialised delta:
                    # d(W) ~= -lr * scaling * (B @ A_grad + B_grad @ A)
                    pred = -lr_eff * lora.scaling * (
                        lora.lora_B @ lora.lora_A.grad
                        + lora.lora_B.grad @ lora.lora_A
                    )
                    pred_norm = float(pred.pow(2).sum().sqrt().item())
                if pred_norm <= drift_budget or pred_norm <= 1e-12:
                    continue
                scale = drift_budget / (pred_norm + 1e-12)
                lora.lora_A.grad.mul_(scale)
                lora.lora_B.grad.mul_(scale)

        optimizer.step()

        # OPLoRA projection (C2 / C5 / C6) -- project the materialised
        # delta back onto the orthogonal complement of the top-k singular
        # subspace of the base, per Xiong & Xie 2026.
        if use_oplora and oplora_projectors:
            with torch.no_grad():
                for qual, lora in lora_modules.items():
                    if qual not in oplora_projectors:
                        continue
                    P_L, P_R = oplora_projectors[qual]
                    delta = lora.lora_delta()
                    # Tensor shape: (out, in).  P_L is (out, out) and P_R is (in, in).
                    if delta.shape != (P_L.shape[0], P_R.shape[0]):
                        continue
                    projected = project_lora_update(delta, P_L, P_R)
                    # Folded back via A only -- minimal-cost re-anchor: scale
                    # lora_B so the materialised delta moves toward `projected`
                    # in the next forward.  We use a Frobenius-matched shrink
                    # rather than a re-SVD; this preserves the LoRA structure.
                    cur_norm = float(delta.float().pow(2).sum().sqrt().item())
                    proj_norm = float(projected.float().pow(2).sum().sqrt().item())
                    if cur_norm <= 1e-12:
                        continue
                    shrink = proj_norm / cur_norm
                    if not math.isfinite(shrink):
                        continue
                    lora.lora_B.mul_(shrink)

        # Telemetry every n_telemetry_steps OR at last step.
        emit = (step % max(n_telemetry_steps, 1) == 0) or (step == n_steps)
        if emit:
            per_tensor_update_norm: Dict[str, float] = {}
            total_drift_sq = 0.0
            base_total_sq = 0.0
            for qual, lora in lora_modules.items():
                cur = lora.lora_delta().detach()
                n_step = float(cur.pow(2).sum().item())
                per_tensor_update_norm[qual] = math.sqrt(n_step)
                total_drift_sq += n_step
                base_name = _lora_param_to_base_tensor_name(qual)
                bn = base_norms_before.get(base_name, 0.0)
                base_total_sq += bn * bn
            drift_abs = math.sqrt(total_drift_sq)
            drift_rel = drift_abs / max(math.sqrt(base_total_sq), 1e-12)

            # H_t-weighted update share.
            h_t_share = 0.0
            if h_t_map is not None:
                num = 0.0
                den = 0.0
                for qual, n_val in per_tensor_update_norm.items():
                    base_name = _lora_param_to_base_tensor_name(qual)
                    wgt = h_t_map.get(base_name, 0.0)
                    if wgt > 0.0:
                        num += wgt * n_val
                        den += wgt
                h_t_share = num / max(den, 1e-12)

            # rho_k per major tensor class (sampled subset to keep cost
            # bounded -- SVD is ~25 ms/tensor at 2048-d).
            rho_k_map: Dict[str, float] = {}
            if step == n_steps or step % (max(n_telemetry_steps, 1) * 5) == 0:
                # Sample 1 tensor per class to keep telemetry cost cheap.
                seen_class: set = set()
                base_state_sample: Dict[str, torch.Tensor] = {}
                delta_state_sample: Dict[str, torch.Tensor] = {}
                for qual, lora in lora_modules.items():
                    base_name = _lora_param_to_base_tensor_name(qual)
                    klass = base_name.split("self_attn.")[-1].split(".")[0] \
                        if "self_attn." in base_name else (
                            base_name.split("mlp.")[-1].split(".")[0]
                            if "mlp." in base_name else base_name
                        )
                    if klass in seen_class:
                        continue
                    seen_class.add(klass)
                    base_state_sample[base_name] = (
                        lora.base.weight.detach().float().cpu()
                    )
                    delta_state_sample[base_name] = (
                        lora.lora_delta().detach().float().cpu()
                    )
                try:
                    rho_k_map = compute_rho_k_per_tensor(
                        base_state_sample,
                        delta_state_sample,
                        rank_k=oplora_rank_k,
                    )
                except Exception:
                    rho_k_map = {}

            # Principal angle to donor delta (if provided).
            principal_angle = 0.0
            if donor_delta is not None:
                materialised = _flatten_lora_delta(lora_modules)
                principal_angle = _principal_angle_to_donor_delta(
                    materialised, donor_delta,
                )

            t = {
                "step": step,
                "training_loss": last_loss,
                "drift_abs": drift_abs,
                "drift_rel": drift_rel,
                "per_tensor_update_norm": dict(per_tensor_update_norm),
                "h_t_weighted_update_share": h_t_share,
                "rho_k": dict(rho_k_map),
                "principal_angle_to_donor_delta": principal_angle,
                "lr_effective": float(optimizer.param_groups[0]["lr"]),
            }
            telemetry.append(t)
            if telemetry_callback is not None:
                try:
                    telemetry_callback(dict(t))
                except Exception:
                    # Defensive: callback failures must not crash training.
                    pass

    wall = time.time() - t0

    # Final summary fields.
    final_per_tensor: Dict[str, float] = {}
    total_drift_sq = 0.0
    base_total_sq = 0.0
    for qual, lora in lora_modules.items():
        cur = lora.lora_delta().detach()
        n_val = float(cur.pow(2).sum().item())
        final_per_tensor[qual] = math.sqrt(n_val)
        total_drift_sq += n_val
        base_name = _lora_param_to_base_tensor_name(qual)
        bn = base_norms_before.get(base_name, 0.0)
        base_total_sq += bn * bn
    drift_abs = math.sqrt(total_drift_sq)
    drift_rel = drift_abs / max(math.sqrt(base_total_sq), 1e-12)

    # Final rho_k snapshot.
    rho_k_final: Dict[str, float] = {}
    try:
        # Cap to first 8 tensors to keep cost bounded for large models.
        base_sample: Dict[str, torch.Tensor] = {}
        delta_sample: Dict[str, torch.Tensor] = {}
        for i, (qual, lora) in enumerate(lora_modules.items()):
            if i >= 8:
                break
            base_name = _lora_param_to_base_tensor_name(qual)
            base_sample[base_name] = lora.base.weight.detach().float().cpu()
            delta_sample[base_name] = lora.lora_delta().detach().float().cpu()
        rho_k_final = compute_rho_k_per_tensor(
            base_sample, delta_sample, rank_k=oplora_rank_k,
        )
    except Exception:
        rho_k_final = {}

    return FitResult(
        condition=condition,
        n_steps=n_steps,
        final_loss=last_loss,
        drift_abs_final=drift_abs,
        drift_rel_final=drift_rel,
        telemetry=telemetry,
        per_tensor_update_norm_final=final_per_tensor,
        rho_k_final=rho_k_final,
        is_synthetic=is_synthetic,
        family_id=family_adapter.family_id,
        wall_seconds=wall,
    )
