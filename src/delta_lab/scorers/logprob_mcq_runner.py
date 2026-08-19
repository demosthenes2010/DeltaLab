"""Batch runner for logprob-based MCQ evaluation.

Evaluates an entire MCQ rail using ``score_mcq_logprob()`` -- one
forward pass per prompt, no autoregressive decoding.  Much faster than
generation-based scoring (~10x expected speedup: one forward pass per
prompt vs generating 64+ tokens per prompt).

Usage::

    from delta_lab.scorers.logprob_mcq_runner import run_mcq_logprob_eval

    result = run_mcq_logprob_eval(
        model=model,
        tokenizer=tokenizer,
        prompts=[
            {"prompt": "What is 2+2?\\nA) 3  B) 4  C) 5  D) 6",
             "expected": "B", "prompt_id": "q1"},
        ],
    )
    print(f"Accuracy: {result.accuracy:.3f}")
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .logprob_mcq import (
    MCQLogprobResult,
    normalize_choice,
    resolve_choice_token_ids,
    score_mcq_logprob,
)


# ---------------------------------------------------------------------------
# Result dataclass for batch evaluation
# ---------------------------------------------------------------------------


@dataclass
class MCQEvalResult:
    """Result of a batch logprob MCQ evaluation.

    Attributes
    ----------
    accuracy : float
        Fraction of prompts answered correctly (0.0 to 1.0).
    n_correct : int
        Number of correct answers.
    n_total : int
        Total number of prompts evaluated.
    per_prompt : list[MCQLogprobResult]
        Per-prompt results with logprobs and confidence.
    prompt_ids : list[str]
        The prompt_id for each evaluated prompt (parallel to per_prompt).
    wall_seconds : float
        Total wall-clock time for the evaluation in seconds.
    category_accuracy : dict[str, float]
        Accuracy broken down by category (if prompts have a
        ``"category"`` field).
    """

    accuracy: float = 0.0
    n_correct: int = 0
    n_total: int = 0
    per_prompt: List[MCQLogprobResult] = field(default_factory=list)
    prompt_ids: List[str] = field(default_factory=list)
    wall_seconds: float = 0.0
    category_accuracy: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

# Default MCQ choices
DEFAULT_MCQ_CHOICES = ["A", "B", "C", "D"]


def run_mcq_logprob_eval(
    model: Any,
    tokenizer: Any,
    prompts: List[Dict[str, Any]],
    choices: Optional[List[str]] = None,
    use_chat_template: bool = True,
    device: Optional[str] = None,
    log_every: int = 50,
) -> MCQEvalResult:
    """Evaluate all prompts using logprob MCQ scoring.

    Each prompt is scored with a single forward pass (no autoregressive
    decoding), making this substantially faster than generation-based
    evaluation.

    Parameters
    ----------
    model : Any
        A HuggingFace causal LM.
    tokenizer : Any
        The corresponding tokenizer.
    prompts : list[dict]
        Each dict must have:
        - ``"prompt"`` (str): the question text
        - ``"expected"`` (str): the correct answer (e.g. ``"C"`` or
          ``"(C)"``)
        Optional:
        - ``"prompt_id"`` (str): identifier for the prompt
        - ``"category"`` (str): category for per-category accuracy
        - ``"choices"`` (list[str]): per-prompt override for choices
    choices : list[str] or None
        Global choice list.  Defaults to ``["A", "B", "C", "D"]``.
        Per-prompt ``"choices"`` fields override this.
    use_chat_template : bool
        Whether to wrap prompts in the tokenizer's chat template.
    device : str or None
        Device for inference.  None = auto-detect from model.
    log_every : int
        Print progress every N prompts.  Set to 0 to disable.

    Returns
    -------
    MCQEvalResult
        Aggregate accuracy + per-prompt results with logprob diagnostics.
    """
    if choices is None:
        choices = DEFAULT_MCQ_CHOICES

    # Pre-resolve token IDs once for the global choice set.
    # This avoids redundant tokenizer.encode() calls on every prompt.
    # Per-prompt choice overrides still resolve per-prompt (rare path).
    global_token_ids = resolve_choice_token_ids(tokenizer, choices)

    # Diagnostic: log resolved token IDs so tokenizer bugs surface
    # in the first 10 seconds, not after a 30-minute eval run.
    if log_every > 0:
        for letter, tids in sorted(global_token_ids.items()):
            status = f"{len(tids)} variant(s)" if tids else "NONE (will never match!)"
            print(f"  [logprob_mcq] Token IDs for '{letter}': {tids} -- {status}")

    t0 = time.time()
    results: List[MCQLogprobResult] = []
    prompt_ids: List[str] = []
    n_correct = 0

    # Per-category tracking
    cat_correct: Dict[str, int] = {}
    cat_total: Dict[str, int] = {}

    for i, prompt_data in enumerate(prompts):
        prompt_text = prompt_data["prompt"]
        expected = prompt_data["expected"]
        pid = prompt_data.get("prompt_id", f"prompt_{i}")
        category = prompt_data.get("category", "unknown")
        prompt_choices = prompt_data.get("choices", choices)

        # Use pre-resolved token IDs when the prompt uses the global
        # choice set; resolve per-prompt for overrides.
        if prompt_choices is choices:
            preresolved = global_token_ids
        else:
            preresolved = None

        result = score_mcq_logprob(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_text,
            choices=prompt_choices,
            expected=expected,
            use_chat_template=use_chat_template,
            device=device,
            preresolved_token_ids=preresolved,
        )

        results.append(result)
        prompt_ids.append(pid)

        if result.correct:
            n_correct += 1

        # Category tracking
        cat_correct.setdefault(category, 0)
        cat_total.setdefault(category, 0)
        cat_total[category] += 1
        if result.correct:
            cat_correct[category] += 1

        if log_every > 0 and (i + 1) % log_every == 0:
            acc_so_far = n_correct / (i + 1)
            print(
                f"  [logprob_mcq] {i+1}/{len(prompts)} "
                f"acc={acc_so_far:.3f}"
            )

    wall = time.time() - t0
    n_total = len(prompts)
    accuracy = n_correct / n_total if n_total > 0 else 0.0

    # Compute per-category accuracy
    category_accuracy = {}
    for cat in sorted(cat_total):
        ct = cat_total[cat]
        cc = cat_correct.get(cat, 0)
        category_accuracy[cat] = cc / ct if ct > 0 else 0.0

    return MCQEvalResult(
        accuracy=accuracy,
        n_correct=n_correct,
        n_total=n_total,
        per_prompt=results,
        prompt_ids=prompt_ids,
        wall_seconds=wall,
        category_accuracy=category_accuracy,
    )
