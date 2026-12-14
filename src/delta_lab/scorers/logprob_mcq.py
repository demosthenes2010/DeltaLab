"""Logprob-based MCQ scorer -- no text generation, no parsing.

Instead of generating free-form text and regex-parsing it, this scorer
computes the log-probability of each answer choice (A/B/C/D/E) as the
next token after the prompt.  The choice with the highest logprob wins.

This is the same approach used by EleutherAI's lm-evaluation-harness,
HuggingFace lighteval, and OpenAI simple-evals.  It completely
eliminates format-sensitivity and parsing failures that have plagued
generation-based MCQ scoring throughout this project (P21 format
mismatch, ``(C)`` vs ``C`` normalization bugs, etc.).

IMPORTANT: This scorer requires the MODEL and TOKENIZER, not just the
raw output text.  It cannot be used through the standard
``SCORING_FUNCTIONS`` registry which expects ``(response, expected) ->
float``.  A generation-based fallback wrapper is registered under the
``logprob_mcq`` key for YAML config compatibility, but the real logprob
path requires calling ``score_mcq_logprob()`` directly with the model.

Limitations:
- Assumes the answer letter is the VERY NEXT token after the prompt.
  Prompts that elicit chain-of-thought ("Let me think...") will have
  first-token mass on non-answer tokens.  The logprob comparison among
  A/B/C/D is still meaningful as a forced-choice signal, but does not
  reflect the model's free-form answer distribution.
- Works only with HuggingFace causal LMs (any model where
  ``model(input_ids)`` returns an object with a ``.logits`` attribute).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class MCQLogprobResult:
    """Result of a single logprob-based MCQ scoring.

    Attributes
    ----------
    predicted : str
        The highest-logprob choice letter (e.g. ``"C"``).
    expected : str
        The normalized expected answer letter (e.g. ``"C"``).
    correct : bool
        Whether ``predicted == expected``.
    score : float
        ``1.0`` if correct, ``0.0`` otherwise.
    logprobs : dict[str, float]
        Mapping from each choice letter to its best (max across token
        variants) log-probability.  E.g.
        ``{"A": -2.3, "B": -4.1, "C": -0.8, "D": -3.5}``.
    confidence : float
        Softmax probability of the predicted choice **among the choice
        set only** (not over the full vocabulary).  In ``[1/N, 1.0]``
        where N is the number of choices.  This is the interpretable
        "confidence between choices" reading, not the raw vocab-level
        probability.
    """

    predicted: str
    expected: str
    correct: bool
    score: float
    logprobs: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Choice normalization
# ---------------------------------------------------------------------------

# Strip parentheses, brackets, whitespace, periods, etc.
# P30-088 remediation: was [^A-Ea-e]; expanded to [^A-Za-z] so
# variable-letter choice sets (A-G, A-K) are supported. A-E callers
# unaffected.
_NORMALIZE_RE = re.compile(r"[^A-Za-z]")


def normalize_choice(raw: str) -> str:
    """Normalize an MCQ expected answer to a bare uppercase letter.

    Handles ``"C"``, ``"(C)"``, ``"[C]"``, ``" c "``, ``"c."``, etc.
    Returns the uppercase letter or the stripped input if no letter found.

    P30-088 remediation: accepts A-Z (was A-E). Variable-letter MCQ
    choice sets are supported; A-E callers are unaffected. A fallback
    string of length > 1 raises ``ValueError`` because single-letter
    MCQ scoring cannot represent choice sets larger than 26.

    Examples
    --------
    >>> normalize_choice("C")
    'C'
    >>> normalize_choice("(C)")
    'C'
    >>> normalize_choice("  b  ")
    'B'
    >>> normalize_choice("[d]")
    'D'
    >>> normalize_choice("F")
    'F'
    >>> normalize_choice("(K)")
    'K'
    """
    cleaned = _NORMALIZE_RE.sub("", raw.strip())
    if cleaned:
        return cleaned[0].upper()
    # Fallback: return stripped uppercase
    fallback = raw.strip().upper()
    # Part B: defensive guard. Multi-character fallback is out of scope
    # for single-letter MCQ; choice_set_size > 26 (AA, AB, ...) is not
    # representable.
    if len(fallback) > 1:
        raise ValueError(
            f"normalize_choice: input contained no A-Z letter and fallback "
            f"yielded multi-character string {fallback!r} (choice_set_size "
            f"> 26 is not supported by single-letter MCQ scoring)."
        )
    return fallback


# ---------------------------------------------------------------------------
# Token variant resolution
# ---------------------------------------------------------------------------


def resolve_choice_token_ids(
    tokenizer: Any,
    choices: List[str],
) -> Dict[str, List[int]]:
    """For each choice letter, find all single-token IDs across variants.

    Variants checked for each choice ``C``:
    - ``"C"`` (bare uppercase)
    - ``" C"`` (space-prefixed uppercase)

    Lowercase variants are excluded: ``"a"`` is also an English article.

    Only keeps variants that tokenize to exactly ONE token (multi-token
    variants are discarded).  Returns a dict mapping each uppercase
    choice letter to its list of valid token IDs.

    Parameters
    ----------
    tokenizer : Any
        A HuggingFace tokenizer with an ``encode`` method.
    choices : list[str]
        The choice letters, e.g. ``["A", "B", "C", "D"]``.

    Returns
    -------
    dict[str, list[int]]
        Mapping from uppercase choice letter to list of token IDs.
    """
    result: Dict[str, List[int]] = {}

    for choice in choices:
        letter = choice.strip().upper()
        variants = [
            letter,           # "A"
            f" {letter}",     # " A"
        ]

        token_ids: List[int] = []
        seen: set = set()

        for variant in variants:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in seen:
                token_ids.append(ids[0])
                seen.add(ids[0])

        if not token_ids:
            # Warn but don't crash -- the choice simply won't match
            import warnings
            warnings.warn(
                f"Choice '{letter}' has no single-token variants in "
                f"the tokenizer. It will never be predicted."
            )

        result[letter] = token_ids

    return result


# ---------------------------------------------------------------------------
# Core scorer
# ---------------------------------------------------------------------------


def score_mcq_logprob(
    model: Any,
    tokenizer: Any,
    prompt: str,
    choices: List[str],
    expected: str,
    use_chat_template: bool = True,
    device: Optional[str] = None,
    preresolved_token_ids: Optional[Dict[str, List[int]]] = None,
) -> MCQLogprobResult:
    """Score an MCQ prompt by computing logprob of each choice token.

    No text generation.  A single forward pass produces logits at the
    last prompt-token position, then compares log-probabilities for
    each choice letter's token variants.

    Parameters
    ----------
    model : Any
        A HuggingFace causal LM (``model(input_ids)`` returns an object
        with a ``.logits`` attribute).
    tokenizer : Any
        The corresponding tokenizer.
    prompt : str
        The MCQ prompt text.
    choices : list[str]
        The answer choices, e.g. ``["A", "B", "C", "D"]``.
    expected : str
        The correct answer, e.g. ``"C"`` or ``"(C)"``.  Auto-normalized.
    use_chat_template : bool
        If True, wrap the prompt in the tokenizer's chat template
        (same formatting as generation-based scoring).
    device : str or None
        Device to run inference on.  If None, uses the model's device.
    preresolved_token_ids : dict[str, list[int]] or None
        Pre-computed output of ``resolve_choice_token_ids()``.  When
        evaluating many prompts with the same tokenizer and choices,
        pass this to avoid redundant token resolution on every call.
        If None, resolves token IDs internally.

    Returns
    -------
    MCQLogprobResult
        Contains the predicted choice, correctness, logprobs dict, and
        confidence score.
    """
    # Normalize expected
    expected_norm = normalize_choice(expected)

    # Format prompt
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        input_text = prompt

    # Tokenize prompt only (NOT the answer; avoid double-BOS after chat template)
    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)

    # Move to device
    if device is None:
        # Try to infer device from model parameters
        try:
            device = str(next(model.parameters()).device)
        except StopIteration:
            device = "cpu"
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Single forward pass -- no generation
    with torch.no_grad():
        outputs = model(**inputs)

    # Extract logits at the last token position
    # outputs.logits shape: (batch=1, seq_len, vocab_size)
    last_logits = outputs.logits[0, -1, :]  # (vocab_size,)

    # Cast to float32 for numerical stability in log_softmax
    # (BF16 models lose precision in softmax)
    last_logits_f32 = last_logits.detach().float()

    # Compute log-probabilities over full vocabulary
    log_probs = F.log_softmax(last_logits_f32, dim=-1)

    # Resolve token IDs for each choice (use pre-resolved if provided)
    if preresolved_token_ids is not None:
        choice_token_ids = preresolved_token_ids
    else:
        choice_token_ids = resolve_choice_token_ids(tokenizer, choices)

    # Extract best logprob for each choice
    choice_logprobs: Dict[str, float] = {}
    for letter, token_ids in choice_token_ids.items():
        if not token_ids:
            choice_logprobs[letter] = float("-inf")
            continue
        # Aggregate probability mass across deduplicated variants via logsumexp
        variant_logprobs = torch.stack([log_probs[tid] for tid in token_ids])
        choice_logprobs[letter] = float(torch.logsumexp(variant_logprobs, dim=0).cpu())

    # Predict: choice with highest logprob
    if choice_logprobs:
        predicted = max(choice_logprobs, key=lambda k: choice_logprobs[k])
    else:
        predicted = ""

    # Compute confidence: softmax over choice logprobs only
    # This gives an interpretable probability in [1/N, 1.0]
    if choice_logprobs:
        choice_lps = torch.tensor(
            [choice_logprobs[c] for c in sorted(choice_logprobs)],
            dtype=torch.float32,
        )
        # Replace -inf with very large negative for softmax stability
        choice_lps = torch.where(
            torch.isinf(choice_lps),
            torch.full_like(choice_lps, -1e6),
            choice_lps,
        )
        probs = F.softmax(choice_lps, dim=-1)
        # Find the probability of the predicted choice
        sorted_choices = sorted(choice_logprobs)
        pred_idx = sorted_choices.index(predicted) if predicted in sorted_choices else 0
        confidence = float(probs[pred_idx])
    else:
        confidence = 0.0

    correct = predicted == expected_norm
    score = 1.0 if correct else 0.0

    return MCQLogprobResult(
        predicted=predicted,
        expected=expected_norm,
        correct=correct,
        score=score,
        logprobs=choice_logprobs,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Generation-based fallback for SCORING_FUNCTIONS registry
# ---------------------------------------------------------------------------


def score_mcq_logprob_fallback(response: str, expected: str = "") -> float:
    """Generation-based MCQ scorer registered as ``logprob_mcq`` in
    ``SCORING_FUNCTIONS``.

    WARNING: This is NOT actual logprob scoring.  It is a text-parsing
    fallback that uses the same MCQ extraction logic as
    ``score_mcq_tolerant``.  It exists so that YAML configs with
    ``scorer: logprob_mcq`` do not crash when routed through
    ``run_eval_suite`` (which only passes response text, not models).

    For actual logprob scoring, call ``score_mcq_logprob()`` directly
    with the model and tokenizer.
    """
    import warnings
    warnings.warn(
        "logprob_mcq fallback invoked: using text-parsing, NOT actual "
        "logprob scoring. For real logprob scoring, call "
        "score_mcq_logprob() directly with the model and tokenizer. "
        "See docs/LOGPROB_MCQ_SCORER.md for details.",
        UserWarning,
        stacklevel=2,
    )
    from .mcq_utils import extract_mcq_letter, normalize_mcq_expected

    if not expected or not expected.strip():
        return 0.0

    exp = normalize_mcq_expected(expected)
    if not exp:
        return 0.0

    if not response or not response.strip():
        return 0.0

    extracted = extract_mcq_letter(response)
    if extracted is None:
        return 0.0

    return 1.0 if extracted == exp else 0.0
