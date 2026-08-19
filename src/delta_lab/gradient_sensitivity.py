"""Gradient-based per-tensor sensitivity (Sens-Merging port).

Liu et al., "Sens-Merging: Sensitivity-Guided Parameter Merging" (ACL 2025;
arXiv:2502.12420) define a per-parameter sensitivity score

    S_j = |theta_j * grad_j|

as a first-order Taylor approximation of "loss change if you zero this
parameter." This module ports that estimator and aggregates per-parameter
scores into per-tensor scalars so it slots into the same R_t / A_t / H_t
abstraction layer used by ``delta_lab/sensitivity.py``.

This is intentionally a parallel implementation, NOT a replacement of
``sensitivity.py``. Both functionals consume one backward pass per probe and
have the same per-probe compute cost on this codebase. The two functionals
differ in:

* Reference (sensitivity.py): ``||grad L||_F = sqrt(sum_j g_j**2)``
* This module (Sens-Merging): ``aggregate_j(|theta_j * g_j|)`` with
  ``aggregate in {"sum", "mean", "max"}``

The Sens-Merging paper sums per-parameter scores; we expose ``sum`` as the
default to match that spec and also expose ``mean`` (scale-stable across
tensors of wildly different parameter counts) and ``max`` (worst-case Taylor
sensitivity).

Validation is in ``scripts/validate_grad_sensitivity_v1.py`` and
``runs/sens_grad_v1/``.
"""
from __future__ import annotations

import gc
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .schemas import EvalItem


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

# Default param filter: matrix tensors only. Layernorms (1-D) and embeddings
# behave differently under Sens-Merging in the paper; leaving the default
# permissive (return True for everything) keeps the API symmetric with
# sensitivity.py, which scores all 291 tensors. Callers can pass a
# ``parameter_filter_fn`` if they want to drop layernorms.
def _default_param_filter(name: str) -> bool:
    return True


# Aggregator registry. Maps aggregate_fn name to the per-tensor reduction
# applied to the absolute Taylor product abs(theta * grad), itself a
# same-shape tensor as theta.
_AGGREGATORS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "sum": lambda t: t.sum(),
    "mean": lambda t: t.mean(),
    "max": lambda t: t.amax(),
    "median": lambda t: t.median(),
}


def _resolve_aggregator(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if name not in _AGGREGATORS:
        raise ValueError(
            f"Unknown aggregate_fn={name!r}. Supported: {sorted(_AGGREGATORS.keys())}"
        )
    return _AGGREGATORS[name]


# ---------------------------------------------------------------------------
# Tokenization helper -- mirrors sensitivity._format_prompt_for_lm gating
# ---------------------------------------------------------------------------

def _format_prompt_for_lm(
    tokenizer: Any,
    prompt: str,
    use_chat_template: bool,
    max_length: int = 4096,
) -> Dict[str, torch.Tensor]:
    """Tokenize a prompt for LM-loss backprop.

    Mirrors ``sensitivity._format_prompt_for_lm`` so that comparisons against
    the reference per-tensor map are apples-to-apples (same string, same
    tokenization, same chat-template handling).
    """
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        try:
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            text = prompt
    else:
        text = prompt
    enc = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=max_length,
    )
    return enc


# ---------------------------------------------------------------------------
# Core: compute_grad_sensitivity_per_tensor
# ---------------------------------------------------------------------------

def compute_grad_sensitivity_per_tensor(
    model: torch.nn.Module,
    probe_loader: List[EvalItem],
    *,
    tokenizer: Any,
    aggregate_fn: str = "mean",
    parameter_filter_fn: Optional[Callable[[str], bool]] = None,
    n_samples: Optional[int] = None,
    use_chat_template: bool = False,
    max_length: int = 4096,
    progress: bool = True,
    progress_every: int = 1,
    cross_probe_aggregate: str = "mean",
) -> Dict[str, float]:
    """Compute per-tensor Sens-Merging-style sensitivity.

    For each probe x_k:
        1. Tokenize the prompt
        2. Forward pass with ``labels=input_ids`` (HF causal-LM next-token CE)
        3. Backward pass
        4. For each parameter tensor that passes the filter, compute
           ``S_t(x_k) = aggregate_fn_j(|theta_j * grad_j|)``
        5. Free gradient memory

    Across probes, take ``cross_probe_aggregate`` (default "mean") of the
    per-probe per-tensor scalars to produce a single ``S_t`` per tensor.

    Parameters
    ----------
    model:
        A pre-loaded ``nn.Module`` (e.g. from ``AutoModelForCausalLM``). Must
        already be on its target device with grads enabled on parameters.
    probe_loader:
        Iterable of ``EvalItem`` objects; only the ``.prompt`` field is used.
    tokenizer:
        HF tokenizer matched to ``model``.
    aggregate_fn:
        Per-tensor aggregator over the elementwise ``|theta * grad|`` tensor.
        Sens-Merging paper uses ``"sum"``. This module defaults to ``"mean"``
        for scale-stability across tensors of very different sizes; explicit
        callers should set it to ``"sum"`` if they want to reproduce the
        paper formula verbatim.
    parameter_filter_fn:
        Optional ``(tensor_name) -> bool``. When provided, only matching
        parameters are scored. Default (``None``): score everything.
    n_samples:
        Truncate ``probe_loader`` to this many samples. ``None`` means use
        all. Sens-Merging paper uses 10 calibration samples per task.
    use_chat_template:
        Match the value used by the eval runner / sensitivity.py reference
        artifact you are comparing against.
    max_length:
        Truncation length for tokenization.
    progress:
        Print progress every ``progress_every`` probes.
    progress_every:
        How often to emit progress lines; default 1 (every probe), since
        with 10 calibration samples per probe we want full visibility.
    cross_probe_aggregate:
        How to combine per-probe per-tensor scalars across the probe set.
        ``"mean"`` (default) matches the reference ``sensitivity.py``
        averaging convention. ``"max"`` is the worst-case Taylor.

    Returns
    -------
    dict
        ``{tensor_name: sensitivity_value}``. Tensors that never received a
        gradient (e.g. detached subgraphs, or filtered out) are absent or
        zero.
    """
    aggregator = _resolve_aggregator(aggregate_fn)
    cross_aggregator = cross_probe_aggregate.lower()
    if cross_aggregator not in {"mean", "sum", "max"}:
        raise ValueError(
            f"Unknown cross_probe_aggregate={cross_probe_aggregate!r}; "
            "expected one of mean / sum / max"
        )
    param_filter = parameter_filter_fn or _default_param_filter

    # Sensitivity needs grads. Eval runners explicitly disable them.
    torch.set_grad_enabled(True)
    model.requires_grad_(True)
    # train(False) keeps dropout off but lets grads flow.
    model.train(False)

    items = list(probe_loader)
    if n_samples is not None:
        items = items[:n_samples]
    if not items:
        return {}

    # Pin parameter handles up front to avoid repeated dict traversal.
    named_params: List[Tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not param_filter(name):
            continue
        named_params.append((name, p))

    # Per-tensor accumulator: list of per-probe scalars.
    per_probe_scores: Dict[str, List[float]] = defaultdict(list)

    for i, item in enumerate(items):
        if progress and (i % progress_every == 0):
            try:
                print(
                    f"[grad-sens] probe {i + 1}/{len(items)} "
                    f"agg={aggregate_fn}",
                    flush=True,
                )
            except Exception:
                pass
        try:
            enc = _format_prompt_for_lm(
                tokenizer, item.prompt, use_chat_template, max_length=max_length,
            )
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(model.device)

            model.zero_grad(set_to_none=True)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            loss = outputs.loss
            if loss is None:
                continue
            loss.backward()

            # Per-parameter elementwise abs(theta * grad) reduced by the
            # chosen aggregator.
            #
            # Performance notes (load-bearing on 8B-class models):
            #   * NEVER materialize a fp32 copy of the parameter tensor --
            #     for ``lm_head.weight`` (~525M params) that's a 2 GB
            #     intermediate and kills wall time.
            #   * PyTorch reduces BF16 ``sum`` / ``amax`` / ``mean`` in fp32
            #     internally, so ``(theta * g).abs().sum()`` already gives
            #     the right precision on BF16 inputs without an explicit
            #     cast.
            #   * Defer ``.item()`` (GPU sync) by collecting per-tensor
            #     scalar tensors first, then stacking + a SINGLE host copy
            #     at the end. With 291 tensors this saves 290 GPU
            #     synchronisations per probe.
            scalar_tensors: List[torch.Tensor] = []
            scalar_names: List[str] = []
            for name, p in named_params:
                if p.grad is None:
                    scalar_tensors.append(
                        torch.tensor(0.0, device=p.device)
                    )
                    scalar_names.append(name)
                    continue
                with torch.no_grad():
                    # ``(theta * g).abs()`` allocates a same-shape
                    # intermediate; we then reduce it. The intermediate is
                    # in the parameter's native dtype (BF16 / FP16 / FP32).
                    s = aggregator((p.detach() * p.grad.detach()).abs())
                # ``aggregator`` returns a 0-d tensor; we cast to fp32 to
                # ensure the host scalar carries enough precision once we
                # finally call .item().
                scalar_tensors.append(s.to(torch.float32))
                scalar_names.append(name)
            stacked = torch.stack(scalar_tensors)  # 1-d, len=len(named_params)
            host = stacked.detach().cpu().tolist()  # ONE sync, not 291
            for name, val in zip(scalar_names, host):
                per_probe_scores[name].append(float(val))
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        finally:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Combine across probes.
    result: Dict[str, float] = {}
    for name, _ in named_params:
        vals = per_probe_scores.get(name, [])
        if not vals:
            result[name] = 0.0
            continue
        if cross_aggregator == "mean":
            result[name] = float(sum(vals) / len(vals))
        elif cross_aggregator == "sum":
            result[name] = float(sum(vals))
        else:  # "max"
            result[name] = float(max(vals))

    return result


# ---------------------------------------------------------------------------
# Convenience wrappers: R_t / A_t / H_t (Sens-Merging variant)
# ---------------------------------------------------------------------------

def compute_R_t_grad(
    model: torch.nn.Module,
    retention_probes: List[EvalItem],
    *,
    tokenizer: Any,
    aggregate_fn: str = "sum",
    **kwargs: Any,
) -> Dict[str, float]:
    """Sens-Merging retention-side per-tensor sensitivity (R_t^grad)."""
    return compute_grad_sensitivity_per_tensor(
        model=model,
        probe_loader=retention_probes,
        tokenizer=tokenizer,
        aggregate_fn=aggregate_fn,
        **kwargs,
    )


def compute_A_t_grad(
    model: torch.nn.Module,
    acquisition_probes: List[EvalItem],
    *,
    tokenizer: Any,
    aggregate_fn: str = "sum",
    **kwargs: Any,
) -> Dict[str, float]:
    """Sens-Merging acquisition-side per-tensor sensitivity (A_t^grad)."""
    return compute_grad_sensitivity_per_tensor(
        model=model,
        probe_loader=acquisition_probes,
        tokenizer=tokenizer,
        aggregate_fn=aggregate_fn,
        **kwargs,
    )


def compute_H_t_grad(
    model: torch.nn.Module,
    retention_probes: List[EvalItem],
    acquisition_probes: List[EvalItem],
    *,
    tokenizer: Any,
    aggregate_fn: str = "sum",
    eps_scale: float = 1e-12,
    **kwargs: Any,
) -> Dict[str, float]:
    """Sens-Merging insertion-desirability (H_t^grad = A_t^grad / R_t^grad).

    Returns
    -------
    dict
        ``{tensor_name: H_t_value}`` with eps stabilization. Eps is scaled by
        ``mean(R_t)`` to adapt to the magnitude scale of whatever aggregate
        you chose, matching the convention in
        ``sensitivity._compute_h_maps``.
    """
    R = compute_R_t_grad(
        model,
        retention_probes,
        tokenizer=tokenizer,
        aggregate_fn=aggregate_fn,
        **kwargs,
    )
    A = compute_A_t_grad(
        model,
        acquisition_probes,
        tokenizer=tokenizer,
        aggregate_fn=aggregate_fn,
        **kwargs,
    )
    if not R:
        return {}
    r_vals = [v for v in R.values() if v > 0.0]
    r_mean = (sum(r_vals) / len(r_vals)) if r_vals else 1.0
    eps = max(eps_scale * r_mean, 1e-30)
    H: Dict[str, float] = {}
    for name, r in R.items():
        a = float(A.get(name, 0.0))
        H[name] = a / (float(r) + eps)
    return H


# ---------------------------------------------------------------------------
# Loader free-up helper -- matches sensitivity.py cleanup convention
# ---------------------------------------------------------------------------

def free_grad_state(model: torch.nn.Module) -> None:
    """Zero grads + empty cache. Convenience for tight memory budgets."""
    model.zero_grad(set_to_none=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_grad_sensitivity_multi_agg(
    model: torch.nn.Module,
    probe_loader: List[EvalItem],
    *,
    tokenizer: Any,
    aggregate_fns: Tuple[str, ...] = ("sum", "mean", "max"),
    parameter_filter_fn: Optional[Callable[[str], bool]] = None,
    n_samples: Optional[int] = None,
    use_chat_template: bool = False,
    max_length: int = 4096,
    progress: bool = True,
    progress_every: int = 1,
    cross_probe_aggregate: str = "mean",
) -> Dict[str, Dict[str, float]]:
    """Compute multiple Sens-Merging-style aggregations from the SAME backward.

    Running ``compute_grad_sensitivity_per_tensor`` once per aggregator is
    wasteful: each call repeats forward + backward + iteration over all
    parameters. This helper runs a single forward+backward per probe and
    produces all requested per-tensor aggregations from the same gradient
    set, keyed by aggregator name.

    Returns
    -------
    dict
        ``{aggregate_fn_name: {tensor_name: float}}``
    """
    aggregators: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
    for name in aggregate_fns:
        aggregators[name] = _resolve_aggregator(name)
    cross_aggregator = cross_probe_aggregate.lower()
    if cross_aggregator not in {"mean", "sum", "max"}:
        raise ValueError(
            f"Unknown cross_probe_aggregate={cross_probe_aggregate!r}; "
            "expected one of mean / sum / max"
        )
    param_filter = parameter_filter_fn or _default_param_filter

    torch.set_grad_enabled(True)
    model.requires_grad_(True)
    model.train(False)

    items = list(probe_loader)
    if n_samples is not None:
        items = items[:n_samples]
    if not items:
        return {a: {} for a in aggregate_fns}

    named_params: List[Tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not param_filter(name):
            continue
        named_params.append((name, p))

    # per_probe_scores[agg_name][tensor_name] = list of per-probe scalars
    per_probe_scores: Dict[str, Dict[str, List[float]]] = {
        a: defaultdict(list) for a in aggregate_fns
    }

    for i, item in enumerate(items):
        if progress and (i % progress_every == 0):
            try:
                print(
                    f"[grad-sens] probe {i + 1}/{len(items)} "
                    f"aggs={list(aggregate_fns)}",
                    flush=True,
                )
            except Exception:
                pass
        try:
            enc = _format_prompt_for_lm(
                tokenizer, item.prompt, use_chat_template, max_length=max_length,
            )
            input_ids = enc["input_ids"].to(model.device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(model.device)

            model.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            loss = outputs.loss
            if loss is None:
                continue
            loss.backward()

            # Compute |theta * grad| ONCE per tensor; reduce three times.
            scalar_tensors: Dict[str, List[torch.Tensor]] = {
                a: [] for a in aggregate_fns
            }
            scalar_names: List[str] = []
            for name, p in named_params:
                scalar_names.append(name)
                if p.grad is None:
                    for a in aggregate_fns:
                        scalar_tensors[a].append(
                            torch.tensor(0.0, device=p.device)
                        )
                    continue
                with torch.no_grad():
                    abs_prod = (p.detach() * p.grad.detach()).abs()
                    for a, agg_fn in aggregators.items():
                        scalar_tensors[a].append(
                            agg_fn(abs_prod).to(torch.float32)
                        )
            for a in aggregate_fns:
                stacked = torch.stack(scalar_tensors[a])
                host = stacked.detach().cpu().tolist()
                for name, val in zip(scalar_names, host):
                    per_probe_scores[a][name].append(float(val))
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        finally:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out: Dict[str, Dict[str, float]] = {}
    for a in aggregate_fns:
        d: Dict[str, float] = {}
        for name, _ in named_params:
            vals = per_probe_scores[a].get(name, [])
            if not vals:
                d[name] = 0.0
                continue
            if cross_aggregator == "mean":
                d[name] = float(sum(vals) / len(vals))
            elif cross_aggregator == "sum":
                d[name] = float(sum(vals))
            else:
                d[name] = float(max(vals))
        out[a] = d
    return out


__all__ = [
    "compute_grad_sensitivity_per_tensor",
    "compute_grad_sensitivity_multi_agg",
    "compute_R_t_grad",
    "compute_A_t_grad",
    "compute_H_t_grad",
    "free_grad_state",
]
