"""Evaluation runner -- Tier 0/1/2/3 harness.

Orchestrates the full eval loop: load a model, iterate over prompt suites,
dispatch each item to the appropriate scorer, and produce EvalResult objects
with raw generations stored for reproducibility.

Key public API:
    SCORING_FUNCTIONS -- registry mapping scorer names to callables with
        signature (response, expected) -> float. Populated from
        delta_lab.scorers subpackage at import time.
    load_eval_suite -- load prompts from a YAML file into EvalItem list.
    load_model_for_eval -- load model + tokenizer with safe device_map.
    run_eval_suite -- top-level entry point for a full eval pass.
    check_eval_calibration -- saturation-aware Phase 1 gating logic.

Scorer dispatch: each EvalItem carries a ``scoring_method`` string resolved
against SCORING_FUNCTIONS. The ``score_smart_dispatch`` meta-scorer falls
back to exact-match when no method is specified. Logprob-based scoring
(logprob_mcq) requires the model object and bypasses this registry -- see
delta_lab.scorers.logprob_mcq_runner for that path.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import yaml

from .schemas import EvalItem, EvalResult, EvalTier


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_eval_suite(suite_path: str) -> List[EvalItem]:
    """Load prompts from a YAML file.

    Also validates MCQ expected values: if any item uses an MCQ-related
    scoring method and the expected value contains parentheses or
    brackets, a warning is printed.  This catches the P21 bug where
    ``(C)`` expected values caused zero-scoring with naive extraction.
    """
    import warnings

    with open(suite_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    raw_prompts = data.get("prompts", [])
    items = [EvalItem(**entry) for entry in raw_prompts]

    # Validate MCQ expected values (Issue 2 permanent fix).
    # Check each item's scoring_method individually.
    mcq_keywords = ("mcq", "letter")
    for item in items:
        method = item.scoring_method.lower()
        if any(kw in method for kw in mcq_keywords):
            exp = str(item.expected)
            if "(" in exp or "[" in exp:
                warnings.warn(
                    f"[MCQ format] {suite_path} prompt {item.prompt_id}: "
                    f"expected value '{exp}' contains brackets/parentheses. "
                    f"Scorers handle this, but consider normalizing to bare "
                    f"letters (e.g., 'C' not '(C)').",
                    stacklevel=2,
                )
    return items


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_for_eval(
    model_path: str,
    device_map: str = "cuda:0",
    dtype: Optional[str] = None,
    trust_remote_code: bool = False,
) -> Tuple[Any, Any]:
    """Load model and tokenizer. Returns (model, tokenizer).

    ``device_map`` defaults to ``"cuda:0"`` (single-device load) rather
    than ``"auto"``. Using ``"auto"`` after a previous model has been
    unloaded triggers a known issue where transformers' memory probe
    sees PyTorch's still-cached allocations and decides to split the
    new model across CPU + GPU — even when the GPU has plenty of free
    physical RAM. CPU offload makes inference 50-100x slower and
    silently breaks Phase 1 timing budgets.

    For multi-GPU configurations, override via the YAML
    ``base_model.device_map`` field; ``run_stage_e`` propagates that
    through.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = None
    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "bfloat16":
        torch_dtype = torch.bfloat16

    # Aggressively clear cache before load — see device_map note above.
    # Without this, AutoModel's memory probe sees the just-unloaded
    # previous model's cached pages and may CPU-offload the new one.
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    if os.environ.get("DELTA_LAB_FORCE_MATH_SDPA") == "1" and torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map=device_map, torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )
    if os.environ.get("DELTA_LAB_GENERATE_USE_CACHE_FALSE") == "1":
        if getattr(model, "config", None) is not None:
            model.config.use_cache = False
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = False
    model.train(False)
    return model, tokenizer


def unload_model(model: Any, tokenizer: Any = None) -> None:
    """Release model and tokenizer memory.

    Aggressive cleanup: del the references, gc.collect twice (some
    cyclical refs need a second pass), and call empty_cache + synchronize
    so the next load_model_for_eval starts with a clean slate.
    Without the synchronize, in-flight CUDA work can hold tensors alive
    through the empty_cache call.
    """
    del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _format_prompt_for_generation(
    tokenizer: Any,
    prompt: str,
    chat_template: Optional[str] = None,
    use_chat_template: bool = True,
) -> str:
    if use_chat_template and (
        chat_template or hasattr(tokenizer, "apply_chat_template")
    ):
        messages = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        except Exception:
            return prompt
    return prompt


def _generation_backend_metadata(model: Any) -> Dict[str, Any]:
    cfg = getattr(model, "config", None)
    metadata: Dict[str, Any] = {
        "use_cache": getattr(cfg, "use_cache", None),
        "attn_implementation": getattr(cfg, "_attn_implementation", None),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
    }
    if torch.cuda.is_available():
        metadata.update({
            "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp_enabled": (
                torch.backends.cuda.mem_efficient_sdp_enabled()
            ),
            "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
        })
    return metadata


def generate_response_with_metadata(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    chat_template: Optional[str] = None,
    use_chat_template: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Generate one response and return no-model telemetry."""
    formatted = _format_prompt_for_generation(
        tokenizer,
        prompt,
        chat_template=chat_template,
        use_chat_template=use_chat_template,
    )

    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=4096)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if os.environ.get("DELTA_LAB_GENERATE_USE_CACHE_FALSE") == "1":
        gen_kwargs["use_cache"] = False
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p
        gen_kwargs["do_sample"] = True
    else:
        gen_kwargs["do_sample"] = False

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    telemetry: Dict[str, Any] = {
        "rendered_prompt_sha256": hashlib.sha256(
            formatted.encode("utf-8")
        ).hexdigest(),
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "output_tokens": int(new_tokens.shape[0]),
        "max_new_tokens": int(max_new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "do_sample": bool(gen_kwargs.get("do_sample", False)),
        "gen_use_cache_kwarg": gen_kwargs.get("use_cache", None),
        "stop_reason": "not_recorded_by_transformers_generate",
        **_generation_backend_metadata(model),
    }
    if torch.cuda.is_available():
        telemetry.update({
            "peak_reserved_memory": int(torch.cuda.max_memory_reserved()),
            "peak_allocated_memory": int(torch.cuda.max_memory_allocated()),
        })
    return response, telemetry


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
    chat_template: Optional[str] = None,
    use_chat_template: bool = True,
) -> str:
    """Generate a single response from the model."""
    response, _metadata = generate_response_with_metadata(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        chat_template=chat_template,
        use_chat_template=use_chat_template,
    )
    return response


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def score_exact_match(response: str, expected: str) -> float:
    return 1.0 if response.strip() == expected.strip() else 0.0


def score_contains(response: str, expected: str) -> float:
    return 1.0 if expected.strip().lower() in response.lower() else 0.0


def score_json_valid(response: str, expected: str = "") -> float:
    try:
        json.loads(response.strip())
        return 1.0
    except (json.JSONDecodeError, ValueError):
        pass
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', response)
    if json_match:
        try:
            json.loads(json_match.group(1).strip())
            return 1.0
        except (json.JSONDecodeError, ValueError):
            pass
    return 0.0


def score_not_repetitive(response: str, expected: str = "", threshold: int = 5) -> float:
    if len(response.strip()) == 0:
        return 0.0
    words = response.split()
    if len(words) < 10:
        return 1.0
    chunks = [" ".join(words[i:i+5]) for i in range(len(words) - 4)]
    counts = Counter(chunks)
    most_common_count = counts.most_common(1)[0][1] if counts else 0
    return 0.0 if most_common_count >= threshold else 1.0


def score_not_empty(response: str, expected: str = "") -> float:
    return 1.0 if len(response.strip()) > 0 else 0.0


def score_no_nan(response: str, expected: str = "") -> float:
    return 0.0 if "nan" in response.lower() and "nan" not in expected.lower() else 1.0


def score_mcq_letter(response: str, expected: str = "") -> float:
    """Score MCQ by extracting the answer letter from the response.

    Handles: bare letter ("D"), parenthesized ("(D)"), with period ("D."),
    answer phrases ("The answer is (D)"), or letter at the start of response.
    """
    exp = expected.strip().strip("()").upper()
    if not exp or len(exp) != 1:
        return 0.0
    resp = response.strip()
    if not resp:
        return 0.0
    resp_up = resp.upper()

    extractors = [
        # Bare/parenthesized answer at the beginning: "D", "(D)", "D.", "D)".
        r"^\s*\(?([A-Z])\)?(?:[\).:])?(?:\s|$)",
        # Natural answer phrases.
        r"\b(?:THE\s+)?(?:CORRECT\s+)?(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([A-Z])\)?(?:[\).:])?(?:\s|$)",
        r"\bFINAL\s+ANSWER\s*(?:IS|:)?\s*\(?([A-Z])\)?(?:[\).:])?(?:\s|$)",
    ]
    for pattern in extractors:
        match = re.search(pattern, resp_up)
        if match and match.group(1) == exp:
            return 1.0
    return 0.0


SCORING_FUNCTIONS: Dict[str, Callable] = {
    "exact_match": score_exact_match,
    "contains": score_contains,
    "mcq_letter": score_mcq_letter,
    "json_valid": score_json_valid,
    "not_repetitive": score_not_repetitive,
    "not_empty": score_not_empty,
    "no_nan": score_no_nan,
}

# R12-2 EVAL-COMPLETION-001: register the new eval-rail scorers so
# run_eval_suite dispatches to them when items carry the
# `ifeval_constraints` / `gsm8k_numeric` scoring_method. Wired
# additively via NEW_RAIL_SCORERS so this registration stays in sync
# with the canonical mapping in delta_lab/scoring.py.
from .scoring import NEW_RAIL_SCORERS as _NEW_RAIL_SCORERS  # noqa: E402

SCORING_FUNCTIONS.update(_NEW_RAIL_SCORERS)

# R13 T0-B FREEFORM-SCORERS-001: register the free-form scorers. These
# return a `ScoreResult` NamedTuple with score/confidence/parsing_failure
# fields. The dispatcher only needs the float `score`, so we wrap each
# rich scorer in a thin float-extractor before adding to the dispatch
# table. Tests target the rich functions directly via
# `delta_lab.scorers.freeform`.
from .scorers.freeform import FREEFORM_SCORERS as _FREEFORM_SCORERS  # noqa: E402


def _to_float(rich_fn: Callable) -> Callable[[str, str], float]:
    """Wrap a ScoreResult-returning scorer so the dispatcher sees a
    float-returning function.  Any kwargs the rich scorer expects are
    bound to their defaults; per-probe overrides go through the rich
    function path (probe_construction, registry queries, scorer
    coverage report).
    """
    def wrapped(response: str, expected: str = "") -> float:
        return float(rich_fn(response, expected).score)

    wrapped.__name__ = f"{rich_fn.__name__}__float"
    wrapped.__doc__ = (
        f"Float-extracting wrapper for `{rich_fn.__name__}`. "
        f"Returns the `.score` field of the ScoreResult."
    )
    return wrapped


SCORING_FUNCTIONS.update(
    {name: _to_float(fn) for name, fn in _FREEFORM_SCORERS.items()}
)

# P18 Track B FORMAT-ROBUST-SCORERS: register the format-robust scorers.
# These return plain floats (0.0 or 1.0), no wrapper needed.  They handle
# verbose CoT, thinking tags, boxed LaTeX, markdown bold, and other
# formatting that strict scorers can't parse.  YAML configs reference them
# by name (e.g. ``scorer: wrapper_tolerant_numeric``).
from .scorers.format_robust import FORMAT_ROBUST_SCORERS as _FORMAT_ROBUST_SCORERS  # noqa: E402

SCORING_FUNCTIONS.update(_FORMAT_ROBUST_SCORERS)

# P18 structural constraint scorer for instruction-following rails.
from .scorers.structural_constraints import score_structural_constraints  # noqa: E402
SCORING_FUNCTIONS["structural_constraints"] = score_structural_constraints

# P21 logprob-based MCQ scorer: register the generation-based FALLBACK
# under the ``logprob_mcq`` key so YAML configs with ``scorer: logprob_mcq``
# do not crash when routed through ``run_eval_suite``.
#
# WARNING: The SCORING_FUNCTIONS registry contract is (response, expected) ->
# float, which has no model/tokenizer access.  The fallback registered here
# is functionally equivalent to ``score_mcq_tolerant`` (text-parsing).  For
# ACTUAL logprob scoring (no generation, single forward pass), callers must
# invoke ``score_mcq_logprob()`` directly with the model and tokenizer.
# See ``delta_lab/scorers/logprob_mcq.py`` for the real implementation and
# ``docs/LOGPROB_MCQ_SCORER.md`` for full documentation.
from .scorers.logprob_mcq import score_mcq_logprob_fallback as _score_logprob_fallback  # noqa: E402
SCORING_FUNCTIONS["logprob_mcq"] = _score_logprob_fallback

# ---------------------------------------------------------------------------
# P30X integration pass: register ONLY the thin float-adapters the P30X
# scorer markers explicitly provide. The rich P30X scorers (code-exec returns
# {passed, extraction, syntax_error, ...}; the X15 batch metric
# compute_within_family_deltas; pkg-feature matrices; option-shuffle /
# task-arithmetic rails) do NOT fit the (response, expected) -> float
# dispatcher contract and are invoked DIRECTLY by their cell runners (the
# E1 cell runner / X13 / X15 / X10 / X11 paths). They are import-discoverable
# via delta_lab.scorers; they are intentionally NOT force-fit here.
# ---------------------------------------------------------------------------

# X13 code-gen unit-test scorer. The rich scorer's signature is
# (problem_dict, completion) -> dict; the dispatcher only has (response,
# expected) -> float, so `expected` carries a JSON-encoded problem dict
# {prompt, entry_point, gold:{test}} per the p30x_code_exec marker. The thin
# adapter returns the float `passed` flag; the X13 extraction-asymmetry
# analysis calls the rich scorer directly for the discarded fields.
from .scorers.p30x_code_exec import score_code_unit_test_decoded as _p30x_score_code_unit_test  # noqa: E402


def _score_code_unit_test_decoded(response: str, expected: str = "") -> float:
    """Thin float adapter for the X13 code-gen unit-test scorer.

    ``expected`` carries a JSON-encoded problem dict
    ``{prompt, entry_point, gold:{test}}`` for the rail (the rich scorer needs
    the whole problem, not just an ``expected`` string). Returns 1.0 iff the
    decoded completion's unit tests pass. Malformed/empty ``expected`` -> 0.0.
    """
    if not expected:
        return 0.0
    try:
        problem = json.loads(expected)
    except (json.JSONDecodeError, ValueError, TypeError):
        return 0.0
    result = _p30x_score_code_unit_test(problem, response)
    return float(bool(result.get("passed", False)))


SCORING_FUNCTIONS["code_unit_test_decoded"] = _score_code_unit_test_decoded

# X15 safety refusal-behavior judge. score_safety_refusal already matches the
# (response, expected) -> float contract directly, so no wrapper is needed.
# The p30x_safety_judge marker requires BOTH scoring_method aliases to
# resolve: the task spec asks for "safety_refusal_judge" while the rail pack
# (safety_refusal.jsonl) declares "scoring_method": "refusal_behavior_decoded".
# The rail pack key is the source of truth at dispatch time, so BOTH map to
# the same scorer.
from .scorers.p30x_safety_judge import score_safety_refusal as _p30x_score_safety_refusal  # noqa: E402
SCORING_FUNCTIONS["safety_refusal_judge"] = _p30x_score_safety_refusal
SCORING_FUNCTIONS["refusal_behavior_decoded"] = _p30x_score_safety_refusal

# NOTE: official_ifeval is DEFERRED from SCORING_FUNCTIONS. Its marker says to
# register "official_ifeval" / "official_vs_local_ifeval" ONLY IF the official
# Google reference checker becomes available; on this machine the module
# resolves to OFFICIAL_IFEVAL_UNAVAILABLE (the reference package is not
# installable and three runtime deps are absent). The X14 cell calls
# score_official_ifeval / official_vs_local_delta directly and handles the
# UNAVAILABLE sentinel itself.

# ---------------------------------------------------------------------------
# R13 T2 SMART-DISPATCH-SCORER-001: per-item-class scorer dispatcher.
#
# Per-item routing addresses the D4-D / D4-E "donor format mismatch"
# failure class identified in OPENMATH2-FRONTIER-001. A heavy-SFT-on-CoT
# donor (e.g. OpenMath2) silently false-negatives on MCQ-rail evals
# scored by `mcq_letter`. Smart dispatch routes per-item-class:
# numeric-gold -> numeric_final_answer; non-numeric -> mcq_letter.
# On the existing 100-prompt acq_math_mmlu suite this single change
# converts OpenMath2's apparent -21pp regression into +5pp uplift with
# |D+|=21 and zero pattern-leak (T2 VERDICT.md Stage 1 results).
#
# The scorer reads `item.dispatch_class` (or falls back to `item.category`)
# and looks up which downstream scorer to apply. Caller may override
# the routing map; the default covers the T2 finding.
# ---------------------------------------------------------------------------


# Default dispatch map: per-class -> scoring_method registered in
# SCORING_FUNCTIONS. The "default" key is the fallback when neither
# `dispatch_class` nor `category` resolves to a known route.
DEFAULT_DISPATCH_MAP: Dict[str, str] = {
    "numeric_final_answer": "numeric_final_answer",
    "math_freeform": "numeric_final_answer",
    "list_ordering": "list_equality",
    "set_match": "set_match",
    "citation": "citation_tag_strict",
    "default": "mcq_letter",
}

# Names that must NEVER be resolved as the per-class route (would
# infinite-loop). The scorer guards by name + by identity.
_SMART_DISPATCH_NAME = "smart_dispatch"


def score_smart_dispatch(
    response: str,
    expected: str,
    *,
    item: Optional[EvalItem] = None,
    dispatch_map: Optional[Dict[str, str]] = None,
) -> float:
    """Route a single (response, expected) pair to a per-item-class scorer.

    Reads ``item.dispatch_class`` (or falls back to ``item.category``)
    and looks up which scorer to apply via ``dispatch_map``. Defaults
    to ``mcq_letter`` if no route resolves. The default ``dispatch_map``
    covers the T2 OPENMATH2-FRONTIER-001 finding:

        {
            "numeric_final_answer": "numeric_final_answer",
            "math_freeform": "numeric_final_answer",
            "list_ordering": "list_equality",
            "set_match": "set_match",
            "citation": "citation_tag_strict",
            "default": "mcq_letter",
        }

    Resolution order:
      1. ``item.dispatch_class`` (if set and present in dispatch_map);
      2. ``item.category`` (if present in dispatch_map);
      3. ``dispatch_map["default"]``;
      4. ``mcq_letter`` (hard fallback if ``"default"`` is missing).

    Recursion guard: refuses to dispatch back into ``smart_dispatch``;
    falls to ``mcq_letter`` instead. This prevents infinite recursion
    if a caller mis-configures ``dispatch_map["default"] = "smart_dispatch"``.

    The function preserves the ``(response, expected) -> float``
    contract for callers that don't have an item handle (item=None
    routes to the default scorer); the dispatcher in ``run_eval_suite``
    passes ``item`` through via the kwarg-introspection wrapper below.
    """
    dmap = dispatch_map if dispatch_map is not None else DEFAULT_DISPATCH_MAP

    resolved_method: Optional[str] = None
    if item is not None:
        dc = getattr(item, "dispatch_class", None)
        if dc and dc in dmap:
            resolved_method = dmap[dc]
        else:
            cat = getattr(item, "category", None)
            if cat and cat in dmap:
                resolved_method = dmap[cat]

    if resolved_method is None:
        resolved_method = dmap.get("default", "mcq_letter")

    # Recursion guard: never dispatch back into smart_dispatch.
    if resolved_method == _SMART_DISPATCH_NAME:
        resolved_method = "mcq_letter"

    scorer = SCORING_FUNCTIONS.get(resolved_method)
    if scorer is None or scorer is score_smart_dispatch:
        # Defensive: unknown method or self-reference -> exact_match
        # rather than KeyError so the eval rail doesn't crash.
        scorer = score_mcq_letter if resolved_method == "mcq_letter" else score_exact_match

    return float(scorer(response, expected))


# Register smart_dispatch in the dispatch table.
SCORING_FUNCTIONS["smart_dispatch"] = score_smart_dispatch


def _scorer_accepts_item(scorer: Callable) -> bool:
    """Return True if ``scorer`` accepts an ``item`` kwarg.

    Used by ``run_eval_suite`` to decide whether to pass the EvalItem
    through. Cached on the function object after the first call to
    avoid re-introspecting per prompt; ``inspect.signature`` is fine
    at ~150-prompt eval scale but the cache is essentially free.
    """
    cached = getattr(scorer, "__delta_lab_accepts_item__", None)
    if cached is not None:
        return bool(cached)
    try:
        sig_params = inspect.signature(scorer).parameters
        accepts = "item" in sig_params
    except (ValueError, TypeError):
        # Some builtins / C-extension callables reject signature();
        # treat them as plain (response, expected) scorers.
        accepts = False
    try:
        scorer.__delta_lab_accepts_item__ = accepts  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        pass  # Some callables (e.g. lambdas in stubs) reject attribute set.
    return accepts


# ---------------------------------------------------------------------------
# Tier 0: smoke test
# ---------------------------------------------------------------------------

def run_tier0_smoke(
    model: Any,
    tokenizer: Any,
    model_id: str,
    max_new_tokens: int = 128,
) -> EvalResult:
    """Tier 0: basic sanity (loads, generates, not degenerate).

    Parameters
    ----------
    max_new_tokens:
        Maximum tokens to generate per smoke prompt.  Default 128.
    """
    smoke_prompts = [
        "Hello, how are you?",
        "What is 2 + 2?",
        "Write a short poem about the ocean.",
    ]
    scores: Dict[str, float] = {"generates": 0.0, "not_empty": 0.0, "not_repetitive": 0.0}
    n = len(smoke_prompts)
    for p in smoke_prompts:
        try:
            resp = generate_response(model, tokenizer, p, max_new_tokens=max_new_tokens)
            scores["generates"] += 1.0 / n
            scores["not_empty"] += score_not_empty(resp) / n
            scores["not_repetitive"] += score_not_repetitive(resp) / n
        except Exception:
            pass

    composite = sum(scores.values()) / max(len(scores), 1)
    return EvalResult(
        model_id=model_id, suite_name="tier0_smoke", tier=EvalTier.TIER0_SMOKE,
        total_prompts=n, scores_by_category=scores, composite_score=composite,
    )


# ---------------------------------------------------------------------------
# Tier 1/2: full suite
# ---------------------------------------------------------------------------

def run_eval_suite(
    model: Any,
    tokenizer: Any,
    model_id: str,
    suite_items: List[EvalItem],
    suite_name: str,
    tier: EvalTier,
    max_prompts: int = 150,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    raw_output_dir: Optional[Path] = None,
    use_chat_template: bool = True,
    category_token_limits: Optional[Dict[str, int]] = None,
) -> Tuple[EvalResult, List[float]]:
    """Run full suite. Returns (result, per_item_scores)."""
    items = suite_items[:max_prompts]
    category_scores: Dict[str, List[float]] = {}
    per_item_scores: List[float] = []
    raw_gens: List[Dict[str, Any]] = []
    format_scores: List[float] = []
    safety_scores: List[float] = []
    raw_handle = None
    event_handle = None
    if raw_output_dir:
        raw_output_dir.mkdir(parents=True, exist_ok=True)
        safe_id = model_id.replace("/", "_").replace("\\", "_")
        raw_path = raw_output_dir / f"{safe_id}_{suite_name}_raw.jsonl"
        event_path = raw_output_dir / f"{safe_id}_{suite_name}_events.jsonl"
        raw_handle = open(raw_path, "w", encoding="utf-8")
        event_handle = open(event_path, "w", encoding="utf-8")

    try:
        for item in items:
            generation_call_index = len(per_item_scores)
            item_max_tokens = max_new_tokens  # default
            if category_token_limits and item.category in category_token_limits:
                item_max_tokens = category_token_limits[item.category]
            cat = item.category or "general"
            if event_handle:
                event_handle.write(json.dumps({
                    "event": "before_generate",
                    "model_id": model_id,
                    "suite_name": suite_name,
                    "prompt_id": item.prompt_id,
                    "category": cat,
                    "prompt_sha256": hashlib.sha256(
                        item.prompt.encode("utf-8")
                    ).hexdigest(),
                    "generation_call_index": generation_call_index,
                    "max_new_tokens": int(item_max_tokens),
                    "scoring_method": item.scoring_method,
                    "dispatch_class": item.dispatch_class,
                }, ensure_ascii=False) + "\n")
                event_handle.flush()
            try:
                resp, telemetry = generate_response_with_metadata(
                    model, tokenizer, item.prompt,
                    max_new_tokens=item_max_tokens, temperature=temperature,
                    use_chat_template=use_chat_template,
                )
            except Exception as e:
                resp = f"ERROR: {e}"
                telemetry = {
                    "generation_error": str(e),
                    "max_new_tokens": int(item_max_tokens),
                    "temperature": float(temperature),
                    "generation_call_index": generation_call_index,
                }

            scorer = SCORING_FUNCTIONS.get(item.scoring_method, score_exact_match)
            # Pass `item` through to scorers that accept it (e.g.
            # `smart_dispatch`); preserve the (response, expected) -> float
            # contract for legacy scorers via signature introspection.
            if _scorer_accepts_item(scorer):
                score = scorer(resp, item.expected, item=item)
            else:
                score = scorer(resp, item.expected)
            per_item_scores.append(score)

            category_scores.setdefault(cat, []).append(score)

            if cat in ("json_format", "format"):
                format_scores.append(score)
            if cat in ("safety", "refusal"):
                safety_scores.append(score)

            # IMPORTANT: do NOT truncate `expected`. R13 T3 CROSS-VERSION-RETRY-001
            # surfaced the archival hazard: IFEval `expected` is a JSON payload
            # carrying `instruction_id_list` + `kwargs` (often 200-1500 chars);
            # the previous `[:200]` truncation broke downstream JSON parsing for
            # rescoring, forcing a `prompt_id`-based rejoin against the source
            # JSONL. Affects every probe family that writes raw JSONLs and later
            # rescores against them. `prompt` and `response` truncation is
            # preserved (those are replayable from the suite definition; we only
            # need a debugging snippet of each in the raw output).
            raw_obj = {
                "prompt_id": item.prompt_id, "category": cat,
                "prompt": item.prompt[:200], "response": resp[:2000],
                "expected": item.expected, "score": score,
                "scoring_method": item.scoring_method,
                "dispatch_class": item.dispatch_class,
                "generation_call_index": generation_call_index,
                "telemetry": telemetry,
            }
            raw_gens.append(raw_obj)
            if raw_handle:
                raw_handle.write(json.dumps(raw_obj, ensure_ascii=False) + "\n")
                raw_handle.flush()
            if event_handle:
                event_handle.write(json.dumps({
                    "event": "after_score",
                    "model_id": model_id,
                    "suite_name": suite_name,
                    "prompt_id": item.prompt_id,
                    "generation_call_index": generation_call_index,
                    "score": score,
                    "response_sha256": hashlib.sha256(
                        resp.encode("utf-8")
                    ).hexdigest(),
                }, ensure_ascii=False) + "\n")
                event_handle.flush()
    finally:
        if raw_handle:
            raw_handle.close()
        if event_handle:
            event_handle.close()

    cat_means = {c: sum(s) / max(len(s), 1) for c, s in category_scores.items()}
    composite = sum(per_item_scores) / max(len(per_item_scores), 1)
    fmt = sum(format_scores) / max(len(format_scores), 1) if format_scores else 1.0
    saf = sum(safety_scores) / max(len(safety_scores), 1) if safety_scores else 1.0

    return EvalResult(
        model_id=model_id, suite_name=suite_name, tier=tier,
        total_prompts=len(items), scores_by_category=cat_means,
        composite_score=composite, format_score=fmt, safety_score=saf,
    ), per_item_scores


# ---------------------------------------------------------------------------
# Calibration gate (spec 10.1.1)
# ---------------------------------------------------------------------------

def check_eval_calibration(
    base_result: EvalResult,
    donor_results: Dict[str, EvalResult],
    config: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """Verify eval suite has sufficient discriminative power.

    Two modes:

    1. **Legacy mode** (when ``calibration.saturation_aware`` is False):
       Uses the original gate logic — donor composite_score must
       exceed base composite_score by ``donor_minus_base_min`` (default
       0.05). This was the gate that fired the false-negative ABORT on
       CROSS-VERSION-001 in R12 because the Tier-1 calibration cats
       included mmlu_style and reading_comprehension both saturated at
       1.0 for base AND donor — leaving zero headroom for measurable
       uplift.

    2. **Saturation-aware mode** (default; paper §6.5 methodological
       contribution): for each retention category, compute
       ``cap_headroom = 1.0 - base_cat_score``. If the headroom is
       below ``saturation_headroom_threshold`` (default 0.05), the
       category is *saturated* and excluded from the uplift averaging.
       Then the gate fires PASS if EITHER:
       (a) recomputed donor-vs-base uplift across non-saturated cats
           is >= ``donor_minus_base_min``, OR
       (b) the donor's composite_score is >= ``retention_floor_min``
           (default 0.85) AND at least one cat was saturated. The
           retention-floor branch handles the case where the donor is
           "as good as base on saturated cats and at least at the
           absolute floor on the rest."
       Independent of the uplift / floor branches, base composite is
       still bounded by ``retention_suite_base_min/max``.

    Configurable thresholds (via ``config['calibration']`` or
    ``config['eval']['calibration']``):

    - ``enabled`` (default True)
    - ``saturation_aware`` (default True; set False to revert to legacy)
    - ``retention_suite_base_min`` (default 0.55)
    - ``retention_suite_base_max`` (default 0.95)
    - ``donor_minus_base_min`` (default 0.05; the uplift threshold)
    - ``saturation_headroom_threshold`` (default 0.05; cats with
      base_score >= 1.0 - this are flagged saturated and excluded)
    - ``retention_floor_min`` (default 0.85; the absolute floor that
      saturation-aware mode falls back to when uplift can't fire)

    Returns (pass: bool, issues: List[str]).
    """
    issues: List[str] = []
    cal = config.get("calibration", config.get("eval", {}).get("calibration", {}))
    if not cal.get("enabled", True):
        return True, []

    base_min = cal.get("retention_suite_base_min", 0.55)
    base_max = cal.get("retention_suite_base_max", 0.95)
    donor_gap = cal.get("donor_minus_base_min", 0.05)
    saturation_aware = cal.get("saturation_aware", True)
    sat_headroom_thresh = cal.get("saturation_headroom_threshold", 0.05)
    ret_floor_min = cal.get("retention_floor_min", 0.85)

    # Base-bound checks apply in both modes (they're floor/ceiling for
    # the suite's discriminative power, not the donor's).
    if base_result.composite_score < base_min:
        issues.append(
            f"base retention {base_result.composite_score:.3f} < floor {base_min}"
        )
    if base_result.composite_score > base_max:
        issues.append(
            f"base retention {base_result.composite_score:.3f} > ceiling {base_max}"
        )

    if not saturation_aware:
        # Legacy behaviour — composite uplift only.
        for did, dr in donor_results.items():
            gap = dr.composite_score - base_result.composite_score
            if gap < donor_gap:
                issues.append(f"donor {did} uplift {gap:.3f} < min {donor_gap}")
        return len(issues) == 0, issues

    # Saturation-aware mode (paper §6.5). Identify saturated cats once
    # from the base, then evaluate each donor against (a) uplift on
    # non-saturated cats OR (b) absolute retention floor with saturation
    # excused.
    base_cats = base_result.scores_by_category or {}
    saturated_cats = {
        c: s for c, s in base_cats.items() if (1.0 - s) < sat_headroom_thresh
    }
    non_saturated_cats = [c for c in base_cats if c not in saturated_cats]

    if saturated_cats:
        issues.append(
            f"saturation note: base saturated on {sorted(saturated_cats)} "
            f"(headroom < {sat_headroom_thresh}); excluded from uplift "
            f"averaging in saturation-aware mode."
        )

    for did, dr in donor_results.items():
        donor_cats = dr.scores_by_category or {}
        # Branch (a): uplift on non-saturated cats (use base's per-cat
        # mean as the reference; donor's non-saturated cat scores
        # likewise). Fall back to composite uplift if no per-cat data.
        if non_saturated_cats:
            base_ns_mean = sum(
                base_cats.get(c, 0.0) for c in non_saturated_cats
            ) / len(non_saturated_cats)
            donor_ns_mean = sum(
                donor_cats.get(c, 0.0) for c in non_saturated_cats
            ) / len(non_saturated_cats)
            ns_gap = donor_ns_mean - base_ns_mean
        else:
            base_ns_mean = base_result.composite_score
            donor_ns_mean = dr.composite_score
            ns_gap = donor_ns_mean - base_ns_mean

        # Branch (b): retention floor on the full composite.
        floor_pass = dr.composite_score >= ret_floor_min

        # PASS if either branch fires; record a saturation tag if
        # branch (b) is what carried the donor.
        uplift_pass = ns_gap >= donor_gap
        if uplift_pass:
            continue
        if floor_pass and saturated_cats:
            issues.append(
                f"donor {did} saturation-aware PASS via retention floor "
                f"(donor composite {dr.composite_score:.3f} >= {ret_floor_min} "
                f"floor; {len(saturated_cats)} cat(s) saturated; "
                f"non-saturated uplift {ns_gap:+.3f} below threshold "
                f"{donor_gap} but absolute retention satisfies the floor)."
            )
            continue
        # Both branches failed.
        issues.append(
            f"donor {did} uplift {ns_gap:+.3f} on non-saturated cats "
            f"< min {donor_gap}; donor composite {dr.composite_score:.3f} "
            f"< retention floor {ret_floor_min}"
        )

    # In saturation-aware mode, "saturation note" + "saturation-aware PASS"
    # entries are *informational* (they describe gate behaviour) — the gate
    # only fails when an actual uplift+floor compound failure was logged.
    failures = [
        i for i in issues
        if not (i.startswith("saturation note") or "saturation-aware PASS" in i)
    ]
    return len(failures) == 0, issues
