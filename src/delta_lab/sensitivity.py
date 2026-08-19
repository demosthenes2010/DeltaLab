"""Front B PD-aware sensitivity maps -- R_t and A_t.

Per the v3 research program (R7_THREE_FRONT_PROGRAM_V3.md, Front B section), we
compute two per-tensor gradient-norm maps:

    R_t = E_retention      ||grad_{W_t} L_retention||_F   "expensive to damage"
    A_t = E_acquisition    ||grad_{W_t} L_domain||_F      "where new task wants to learn"

These are then combined into an insertion-desirability index:

    H_t       = A_t / (R_t + eps)                         (aggressive)
    H_t_safer = sqrt(A_t) / (R_t + eps)                   (retention-protective)

H_t is consumed by `derived_policy.py` to derive class multipliers, and by
PD-aware actuators (Front B B1-C3..C5) to allocate LoRA rank and trust-region
budget.

Relationship to ``pd_signals.compute_s_j``
------------------------------------------
``pd_signals.compute_s_j`` takes ``(model, probe_batches)`` (already-tokenized
classification-style ``(x, y)`` pairs with cross-entropy on a final logit slice).
That helper is appropriate for synthetic probes and toy networks.

``compute_sensitivity_map`` here takes ``(model_path, eval_items)`` -- text
prompts loaded from a Front-A retention/acquisition YAML suite -- and uses HF
causal-LM next-token cross-entropy via ``labels=input_ids``. That is the right
signal for production 8B-class causal LMs whose retention probes are written
as text prompts, not pre-tokenized tensors.

The two functions live at different abstraction layers and are intentionally
NOT merged. Consumers of either should pick based on what kind of probe data
they have in hand.
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .schemas import EvalItem, TensorClass, classify_tensor


# ---------------------------------------------------------------------------
# Class aggregation -- MUST match budgets.get_tensor_budget_multiplier
# ---------------------------------------------------------------------------

# These class buckets mirror the lumping used by
# ``budgets.get_tensor_budget_multiplier`` so the policy multipliers derived
# from R_t/A_t maps can be plugged straight into the same actuator pipeline.
SENSITIVITY_CLASSES: Tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "attention_qkv",      # Q, K, V lumped (matches budgets.py)
    "attention_o_proj",
    "mlp",                # gate_proj, up_proj, down_proj lumped (matches budgets.py)
    "norm",
    "other",
)


def tensor_to_class(name: str) -> str:
    """Lump a tensor name into a sensitivity class.

    Mirrors the bucketing used by ``budgets.get_tensor_budget_multiplier`` so
    multipliers derived here are directly consumable as
    ``tensor_class_multipliers`` for the tensorwise budget operator.
    """
    tc, _ = classify_tensor(name)
    if tc == TensorClass.EMBED_TOKENS:
        return "embed_tokens"
    if tc == TensorClass.LM_HEAD:
        return "lm_head"
    if tc in (TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K, TensorClass.ATTENTION_V):
        return "attention_qkv"
    if tc == TensorClass.ATTENTION_O:
        return "attention_o_proj"
    if tc in (TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN):
        return "mlp"
    if tc == TensorClass.NORM:
        return "norm"
    return "other"


def tensor_to_layer_index(name: str) -> int:
    """Best-effort layer index extraction. Returns -1 when not in a numbered layer."""
    _, layer = classify_tensor(name)
    if layer >= 0:
        return layer
    # Fallback: regex-scrape "layers.N" out of generic transformer naming.
    m = re.search(r"layers\.(\d+)", name)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return -1
    return -1


# ---------------------------------------------------------------------------
# Tokenization helper -- mirrors eval_runner.generate_response gating
# ---------------------------------------------------------------------------

def _format_prompt_for_lm(
    tokenizer: Any,
    prompt: str,
    use_chat_template: bool,
    max_length: int = 4096,
) -> Dict[str, torch.Tensor]:
    """Tokenize a prompt for LM-loss backprop.

    When ``use_chat_template`` is True and the tokenizer supports it, wrap the
    prompt in the chat template (matches eval_runner.generate_response's gating
    so sensitivity is measured on the same string the eval runner actually
    sees). When False, feed the raw prompt -- this is the right setting for
    base models like Llama-3.1-8B where the Foundation-Sec configs disable the
    chat template.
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
# Core: compute_sensitivity_map
# ---------------------------------------------------------------------------

_DEVICE_MAP_UNSET = object()  # sentinel: caller did not specify device_map


def _resolve_device_map(device: str, device_map: Any) -> Any:
    """Resolve the effective HF ``device_map`` argument.

    Three states are distinguishable:

    - ``device_map`` is the ``_DEVICE_MAP_UNSET`` sentinel (caller did not
      specify it): apply the legacy default of ``"auto" if device=="cuda"
      else None``.  This preserves backwards compatibility for callers that
      do not opt into the new explicit knob.
    - ``device_map is None``: explicit single-device. Returns ``None`` so the
      loader puts everything on one device, then the caller is expected to
      ``model.to(device)`` afterwards. Recommended for sensitivity on
      smaller-VRAM GPUs (e.g. H100 NVL 65 GB) where ``"auto"`` may spill
      layers to CPU and freeze backprop.
    - any other value (``"auto"``, ``"cuda:0"``, dict, ...): forwarded to HF
      verbatim.
    """
    if device_map is _DEVICE_MAP_UNSET:
        return "auto" if device == "cuda" else None
    return device_map


def _summarize_param_devices(model: Any) -> Dict[str, Any]:
    """Collect a small device-distribution summary for diagnostics.

    Returns a dict with:
      - ``first_param_device``: device string of the first named parameter
      - ``n_params``: total trainable parameter tensors
      - ``n_on_cuda``, ``n_on_cpu``, ``n_on_meta``, ``n_on_other``: counts
      - ``cpu_param_examples``: up to 5 names that landed on CPU, useful for
        spotting silent ``device_map="auto"`` spillover that would make
        ``.backward()`` glacially slow.
    """
    summary: Dict[str, Any] = {
        "first_param_device": "",
        "n_params": 0,
        "n_on_cuda": 0,
        "n_on_cpu": 0,
        "n_on_meta": 0,
        "n_on_other": 0,
        "cpu_param_examples": [],
    }
    first = True
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        summary["n_params"] += 1
        dev = str(p.device)
        if first:
            summary["first_param_device"] = dev
            first = False
        if dev.startswith("cuda"):
            summary["n_on_cuda"] += 1
        elif dev == "cpu":
            summary["n_on_cpu"] += 1
            if len(summary["cpu_param_examples"]) < 5:
                summary["cpu_param_examples"].append(name)
        elif dev == "meta":
            summary["n_on_meta"] += 1
        else:
            summary["n_on_other"] += 1
    return summary


def compute_sensitivity_map(
    model_path: str,
    eval_items: List[EvalItem],
    n_samples: int = 50,
    device: str = "cuda",
    dtype: str = "bfloat16",
    use_chat_template: bool = False,
    trust_remote_code: bool = False,
    max_length: int = 4096,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    progress: bool = True,
    device_map: Any = _DEVICE_MAP_UNSET,
    max_memory: Optional[Dict[Any, Any]] = None,
) -> Dict[str, float]:
    """Compute per-tensor sensitivity by averaging gradient norms.

    For each prompt:
      1. Tokenize (with or without chat template)
      2. Forward pass with ``labels=input_ids`` so HF computes shifted next-token CE
      3. Backward pass
      4. Record ``||grad_W_t||_F`` per parameter
      5. Free gradient memory (``zero_grad(set_to_none=True)``) and empty cache

    Average is taken across prompts (not summed). Returns
    ``{tensor_name: sensitivity_value}``.

    Parameters
    ----------
    model_path:
        HF model id or local path. Ignored if ``model`` and ``tokenizer`` are
        provided -- the in-memory model is used directly.
    eval_items:
        List of ``EvalItem`` objects; only the ``.prompt`` field is consumed.
    n_samples:
        Number of prompts to use. Items beyond this are dropped.
    device, dtype:
        Forwarded to ``from_pretrained`` when loading the model. Ignored when
        a pre-loaded model is supplied.
    use_chat_template:
        If True, format prompts with the tokenizer's chat template before
        backprop. Match the value used by the eval runner that produced the
        scores you are diagnosing.
    trust_remote_code:
        Forwarded to HF loaders.
    max_length:
        Truncation length for tokenization.
    model, tokenizer:
        Optional pre-loaded model + tokenizer (for tests / for re-using the
        same load between R and A). When ``model`` is provided, it must already
        be on the desired device with grads enabled on parameters.
    progress:
        If True, print a 1-line progress message every 10 prompts.
    device_map:
        Controls HF model placement. By default (sentinel) the legacy
        ``"auto" if device=="cuda" else None`` heuristic is used, preserving
        backwards-compatibility. Pass ``None`` for explicit single-device
        loading (recommended for sensitivity backprop on smaller GPUs --
        ``"auto"`` may spill layers to CPU and make ``.backward()`` glacially
        slow). Pass ``"auto"``, ``"cuda:0"``, or a dict to forward verbatim.
    max_memory:
        Optional ``max_memory`` dict forwarded to HF when loading -- e.g.
        ``{0: "60GiB", "cpu": "16GiB"}``. Ignored when ``model`` is supplied.
    """
    own_model = False
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = None
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16

        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Resolve device_map. For sensitivity we need every parameter
        # materialized on a real device so backward sees real gradients --
        # ``device_map="auto"`` on a memory-constrained GPU may silently spill
        # to CPU, which then runs backprop on the CPU and stalls the run.
        effective_device_map = _resolve_device_map(device, device_map)
        load_kwargs: Dict[str, Any] = {
            "device_map": effective_device_map,
            "torch_dtype": torch_dtype,
            "trust_remote_code": trust_remote_code,
        }
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        if effective_device_map is None:
            model = model.to(device)
        own_model = True

    # Sensitivity needs grads. Eval runner explicitly disables them; we
    # explicitly turn them back on for every parameter.
    torch.set_grad_enabled(True)
    model.requires_grad_(True)
    # We do NOT call model.train() -- it would activate dropout and skew the
    # grad estimate. ``train(False)`` keeps dropout off but grads still flow
    # through frozen-eval normalization.
    model.train(False)

    items = eval_items[:n_samples]
    if not items:
        if own_model:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {}

    # Track ALL trainable params. We accumulate sum of squared norms so the
    # average is a true mean over prompts.
    grad_norm_sums: Dict[str, float] = defaultdict(float)
    grad_norm_counts: Dict[str, int] = defaultdict(int)

    # Pin parameter handles up front -- iterating model.named_parameters()
    # every step is slow.
    named_params: List[Tuple[str, torch.nn.Parameter]] = [
        (n, p) for (n, p) in model.named_parameters() if p.requires_grad
    ]

    for i, item in enumerate(items):
        if progress and (i % 10 == 0):
            try:
                print(
                    f"[sensitivity] prompt {i + 1}/{len(items)}",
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

            # Free old grad buffers before each forward (set_to_none keeps
            # peak VRAM bounded -- per project memory).
            model.zero_grad(set_to_none=True)

            # HF causal LM: passing ``labels=input_ids`` makes the model
            # compute shifted next-token CE internally and exposes it as
            # outputs.loss. Avoid hand-rolling the shift -- HF masks padding
            # for us.
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            loss = outputs.loss
            if loss is None:
                continue
            loss.backward()

            # Read each grad's Frobenius norm. Cast to float32 first; for BF16
            # the squared sum can otherwise lose precision on tiny grads.
            for name, p in named_params:
                if p.grad is None:
                    continue
                gn = float(
                    p.grad.detach().float().pow(2).sum().sqrt().item()
                )
                grad_norm_sums[name] += gn
                grad_norm_counts[name] += 1
        except torch.cuda.OutOfMemoryError:
            # Try to recover -- skip the prompt rather than aborting the whole map.
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        finally:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Mean across the prompts that contributed a grad. Tensors that never
    # received a grad (e.g. detached subgraphs) emit 0.0 -- callers can filter.
    sensitivity: Dict[str, float] = {}
    for name, _ in named_params:
        c = grad_norm_counts[name]
        if c == 0:
            sensitivity[name] = 0.0
        else:
            sensitivity[name] = grad_norm_sums[name] / float(c)

    if own_model:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return sensitivity


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _aggregate_by_class(
    R_map: Dict[str, float],
    A_map: Dict[str, float],
    H_map: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Per-class mean sensitivity for R, A, H, plus tensor counts."""
    by_class: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"R": [], "A": [], "H": []}
    )
    for name, r_val in R_map.items():
        cls = tensor_to_class(name)
        by_class[cls]["R"].append(float(r_val))
        by_class[cls]["A"].append(float(A_map.get(name, 0.0)))
        by_class[cls]["H"].append(float(H_map.get(name, 0.0)))

    out: Dict[str, Dict[str, float]] = {}
    for cls, vals in by_class.items():
        n = len(vals["R"])
        if n == 0:
            continue
        out[cls] = {
            "R_mean": sum(vals["R"]) / n,
            "A_mean": sum(vals["A"]) / n,
            "H_mean": sum(vals["H"]) / n,
            "n_tensors": n,
        }
    return out


def _aggregate_by_layer(
    R_map: Dict[str, float],
    A_map: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Per-layer mean R, A. Non-layer tensors land in layer key 'shared'."""
    by_layer: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: {"R": [], "A": []}
    )
    for name, r_val in R_map.items():
        idx = tensor_to_layer_index(name)
        key = str(idx) if idx >= 0 else "shared"
        by_layer[key]["R"].append(float(r_val))
        by_layer[key]["A"].append(float(A_map.get(name, 0.0)))

    out: Dict[str, Dict[str, float]] = {}
    for key, vals in by_layer.items():
        n = len(vals["R"])
        if n == 0:
            continue
        out[key] = {
            "R_mean": sum(vals["R"]) / n,
            "A_mean": sum(vals["A"]) / n,
            "n_tensors": n,
        }
    return out


def _compute_h_maps(
    R_map: Dict[str, float],
    A_map: Dict[str, float],
    eps_scale: float = 1e-12,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute H_t = A_t / (R_t + eps) and H_safer = sqrt(A_t) / (R_t + eps).

    The eps is scaled by ``mean(R_t)`` rather than being a bare constant so
    it adapts to the magnitude of the gradients you actually saw -- a hard
    1e-12 epsilon is meaningless when the smallest R_t in your map is 1e-3.
    """
    if not R_map:
        return {}, {}
    r_vals = [v for v in R_map.values() if v > 0.0]
    r_mean = (sum(r_vals) / len(r_vals)) if r_vals else 1.0
    eps = max(eps_scale * r_mean, 1e-30)

    H: Dict[str, float] = {}
    H_safer: Dict[str, float] = {}
    for name, r in R_map.items():
        a = float(A_map.get(name, 0.0))
        denom = float(r) + eps
        H[name] = a / denom
        # ``sqrt`` of A_t is the conservative variant; clamp to >=0 to be safe.
        H_safer[name] = (max(a, 0.0) ** 0.5) / denom
    return H, H_safer


# ---------------------------------------------------------------------------
# compute_R_A_maps
# ---------------------------------------------------------------------------

def compute_R_A_maps(
    model_path: str,
    retention_items: List[EvalItem],
    acquisition_items: List[EvalItem],
    n_samples: int = 50,
    output_path: Optional[str] = None,
    device: str = "cuda",
    dtype: str = "bfloat16",
    use_chat_template: bool = False,
    trust_remote_code: bool = False,
    max_length: int = 4096,
    eps_scale: float = 1e-12,
    model_id: Optional[str] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    device_map: Any = _DEVICE_MAP_UNSET,
    max_memory: Optional[Dict[Any, Any]] = None,
) -> dict:
    """Compute R_t (retention) and A_t (acquisition) sensitivity maps.

    Returns a dict with R_t, A_t, H_t, H_t_safer, by_class, by_layer, metadata.
    If ``output_path`` is provided, the same dict is JSON-dumped there.

    The model is loaded ONCE and reused across both passes. If you pass
    ``model`` and ``tokenizer`` directly, that pre-loaded handle is used
    instead -- useful for tests and for batched workflows that compute many
    map pairs without paying the load cost twice.

    See :func:`compute_sensitivity_map` for ``device_map`` and ``max_memory``
    semantics. Defaults to the legacy heuristic for backwards compatibility.
    """
    own_model = False
    placement_summary: Optional[Dict[str, Any]] = None
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = None
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16

        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        effective_device_map = _resolve_device_map(device, device_map)
        load_kwargs: Dict[str, Any] = {
            "device_map": effective_device_map,
            "torch_dtype": torch_dtype,
            "trust_remote_code": trust_remote_code,
        }
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
        if effective_device_map is None:
            model = model.to(device)
        own_model = True

        # Surface the param-distribution diagnostics so callers can spot
        # silent CPU spillover before paying the cost of two backprop passes.
        placement_summary = _summarize_param_devices(model)
        try:
            print(
                f"[sensitivity] model placement: "
                f"first_param_device={placement_summary['first_param_device']} "
                f"n_params={placement_summary['n_params']} "
                f"cuda={placement_summary['n_on_cuda']} "
                f"cpu={placement_summary['n_on_cpu']} "
                f"meta={placement_summary['n_on_meta']} "
                f"other={placement_summary['n_on_other']}",
                flush=True,
            )
            if placement_summary["n_on_cpu"] > 0:
                print(
                    "[sensitivity] WARNING: "
                    f"{placement_summary['n_on_cpu']} parameter(s) on CPU -- "
                    "backward will be very slow. Set device_map=null to force "
                    "single-device, or raise max_memory limit. CPU examples: "
                    f"{placement_summary['cpu_param_examples']}",
                    flush=True,
                )
        except Exception:
            pass

    R_map = compute_sensitivity_map(
        model_path=model_path,
        eval_items=retention_items,
        n_samples=n_samples,
        device=device,
        dtype=dtype,
        use_chat_template=use_chat_template,
        trust_remote_code=trust_remote_code,
        max_length=max_length,
        model=model,
        tokenizer=tokenizer,
        progress=False,
    )
    A_map = compute_sensitivity_map(
        model_path=model_path,
        eval_items=acquisition_items,
        n_samples=n_samples,
        device=device,
        dtype=dtype,
        use_chat_template=use_chat_template,
        trust_remote_code=trust_remote_code,
        max_length=max_length,
        model=model,
        tokenizer=tokenizer,
        progress=False,
    )

    H_map, H_safer = _compute_h_maps(R_map, A_map, eps_scale=eps_scale)

    by_class = _aggregate_by_class(R_map, A_map, H_map)
    by_layer = _aggregate_by_layer(R_map, A_map)

    metadata = {
        "n_retention": min(len(retention_items), n_samples),
        "n_acquisition": min(len(acquisition_items), n_samples),
        "model_id": model_id or model_path,
        "use_chat_template": bool(use_chat_template),
        "dtype": dtype,
        "eps_scale": eps_scale,
        "timestamp": time.time(),
    }
    if placement_summary is not None:
        metadata["model_placement"] = placement_summary

    result = {
        "model_id": metadata["model_id"],
        "metadata": metadata,
        "R_t": R_map,
        "A_t": A_map,
        "H_t": H_map,
        "H_t_safer": H_safer,
        "by_class": by_class,
        "by_layer": by_layer,
    }

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    if own_model:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


# ---------------------------------------------------------------------------
# IO helper
# ---------------------------------------------------------------------------

def load_sensitivity_maps(path: str) -> dict:
    """Load a sensitivity_maps.json file written by ``compute_R_A_maps``."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
