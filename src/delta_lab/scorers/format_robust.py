"""Format-robust scorers for P18 Track B.

P17 showed that format/scoring interaction is the bottleneck -- donors
like DeepSeek and Nemotron have real capability that strict scorers
can't parse.  These scorers extract answers from verbose, chain-of-
thought, boxed-LaTeX, markdown-wrapped, and thinking-tag-wrapped
responses.

Each scorer returns a plain ``float`` (0.0 or 1.0) matching the
existing ``scorer(response, expected) -> float`` contract in
``delta_lab.eval_runner.SCORING_FUNCTIONS``.

Six scorers:

  - ``score_wrapper_tolerant_numeric`` -- extracts numeric answer even
    when wrapped in CoT, thinking tags, markdown, LaTeX, etc.
  - ``score_boxed_answer`` -- extracts from LaTeX ``\\boxed{...}``;
    falls back to last number.
  - ``score_cot_then_final`` -- strips everything before the last
    trigger phrase ("the answer is", "therefore", etc.) then extracts
    the number after the trigger.
  - ``score_final_number_regex`` -- pure regex: extracts the LAST number
    in the response.
  - ``score_mcq_tolerant`` -- like ``score_mcq_letter`` but handles
    verbose / CoT-wrapped MCQ responses.
  - ``score_format_ensemble`` -- meta-scorer: returns 1.0 if ANY of a
    set of scorers matches.

NO heavy dependencies (no ML, no sympy).  Pure stdlib + ``re``.
"""
from __future__ import annotations

import re
import string
from typing import Callable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Import shared parsing primitives from freeform.py to avoid duplication.
# We intentionally do NOT modify freeform's regexes to avoid blast radius
# on existing scorers.
# ---------------------------------------------------------------------------

from .freeform import (
    _BOXED_RE,
    _GSM_HASH_RE,
    _ANSWER_LABEL_RE,
    _NUMERIC_TOKEN_RE,
    _parse_number,
)


# ---------------------------------------------------------------------------
# Extended numeric regex that handles scientific notation (1.5e-10, 3E5).
# The freeform.py _NUMERIC_TOKEN_RE deliberately omits sci-notation;
# we add it here in a private regex to avoid breaking existing scorers.
# ---------------------------------------------------------------------------

_SCI_NUMERIC_RE = re.compile(
    r"-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)?"
)

# Thinking-tag stripper: removes <think>...</think> blocks (greedy).
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# Markdown bold: **42** or __42__
_MARKDOWN_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")

# Trigger phrases for CoT-then-final extraction.
_COT_TRIGGERS = [
    "the answer is",
    "the final answer is",
    "therefore",
    "final answer",
    "so the answer is",
    "thus the answer is",
    "hence the answer is",
    "so we get",
    "####",
]

# MCQ letter pattern: standalone A-Z letter.
# P30-088 remediation: was [A-E]; expanded to [A-Z] so variable-letter
# choice sets (e.g. A-G, A-K) are supported. A-E callers unaffected.
_MCQ_BARE_LETTER_RE = re.compile(r"\b([A-Z])\b")

# Float comparison tolerance.
_FLOAT_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_sci_number(token: str) -> Optional[float]:
    """Parse a numeric token that may contain scientific notation.

    Delegates to freeform._parse_number for non-sci-notation tokens,
    and handles sci-notation (e.g. '3.14e-10', '1E5') locally.
    """
    if token is None:
        return None
    s = token.strip()
    if not s:
        return None
    # Strip surrounding currency/percent/trailing period.
    s = s.strip("$%.")
    # Remove thousands-separator commas.
    s = s.replace(",", "")
    if not s or s in ("-", ".", "-.", "/"):
        return None
    # Handle fractions.
    if "/" in s and s.count("/") == 1:
        num_s, den_s = s.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
        except ValueError:
            return None
        if den == 0:
            return None
        return num / den
    try:
        return float(s)
    except ValueError:
        return None


def _strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> blocks from text."""
    return _THINK_TAG_RE.sub("", text)


def _extract_from_markdown_bold(text: str) -> Optional[str]:
    """Extract the last markdown-bold content (**X** or __X__)."""
    matches = list(_MARKDOWN_BOLD_RE.finditer(text))
    if not matches:
        return None
    last = matches[-1]
    return last.group(1) or last.group(2)


def _parse_expected(expected: str) -> Optional[float]:
    """Parse the gold expected value to a float."""
    if not expected or not expected.strip():
        return None
    s = expected.strip()
    # Try direct parse (handles most cases).
    val = _parse_sci_number(s)
    if val is not None:
        return val
    # Try extracting from boxed or #### patterns in expected.
    m = _BOXED_RE.search(s)
    if m:
        inner = m.group(1)
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            return _parse_sci_number(num_m.group(0))
    if "####" in s:
        tail = s.rsplit("####", 1)[1]
        num_m = _SCI_NUMERIC_RE.search(tail)
        if num_m:
            return _parse_sci_number(num_m.group(0))
    # Last number in expected.
    nums = list(_SCI_NUMERIC_RE.finditer(s))
    if nums:
        return _parse_sci_number(nums[-1].group(0))
    return None


def _floats_equal(a: float, b: float, tol: float = _FLOAT_TOLERANCE) -> bool:
    """Compare two floats with tolerance."""
    if a == b:
        return True
    return abs(a - b) <= tol


def _extract_all_strategies(text: str) -> List[Optional[float]]:
    """Try multiple extraction strategies on text, return list of
    candidate values (may contain None for failed strategies).

    Strategies in order:
      1. \\boxed{...} (last occurrence)
      2. #### N (last occurrence)
      3. answer-label patterns
      4. Markdown bold content (last bold run)
      5. Last number in entire text
    """
    candidates: List[Optional[float]] = []
    if not text:
        return candidates

    # 1. \boxed{...}
    boxed_matches = list(_BOXED_RE.finditer(text))
    if boxed_matches:
        inner = boxed_matches[-1].group(1)
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            candidates.append(_parse_sci_number(num_m.group(0)))
        else:
            candidates.append(None)
    else:
        candidates.append(None)

    # 2. #### N
    gsm_matches = list(_GSM_HASH_RE.finditer(text))
    if gsm_matches:
        candidates.append(_parse_sci_number(gsm_matches[-1].group(1)))
    else:
        candidates.append(None)

    # 3. Answer-label patterns.
    ans_matches = list(_ANSWER_LABEL_RE.finditer(text))
    if ans_matches:
        candidates.append(_parse_sci_number(ans_matches[-1].group(1)))
    else:
        candidates.append(None)

    # 4. Markdown bold.
    bold_content = _extract_from_markdown_bold(text)
    if bold_content:
        num_m = _SCI_NUMERIC_RE.search(bold_content)
        if num_m:
            candidates.append(_parse_sci_number(num_m.group(0)))
        else:
            candidates.append(None)
    else:
        candidates.append(None)

    # 5. Last number in entire text.
    all_nums = list(_SCI_NUMERIC_RE.finditer(text))
    if all_nums:
        candidates.append(_parse_sci_number(all_nums[-1].group(0)))
    else:
        candidates.append(None)

    return candidates


# ---------------------------------------------------------------------------
# 1) score_wrapper_tolerant_numeric
# ---------------------------------------------------------------------------


def score_wrapper_tolerant_numeric(response: str, expected: str = "") -> float:
    """Extract numeric answer from response even when wrapped in CoT,
    thinking tags, markdown, LaTeX ``\\boxed{}``, or verbose explanation.

    Handles (among others):
      - ``The answer is 42.``
      - ``\\boxed{42}``
      - ``<think>...</think>\\n\\nThe final answer is 42.``
      - ``#### 42``
      - ``Therefore, x = 42.0``
      - Nemotron-style: ``Let me think...\\n\\n...so the answer is **42**.``

    Tries multiple extraction strategies; returns 1.0 if ANY strategy
    produces a value within float tolerance of the gold.  Returns 0.0
    if no strategy matches or inputs are empty/unparseable.
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0

    gold = _parse_expected(expected)
    if gold is None:
        return 0.0

    # Strip thinking tags first, then try all strategies on cleaned text.
    cleaned = _strip_thinking_tags(response)

    candidates = _extract_all_strategies(cleaned)
    # Also try on the original (in case thinking tags contain the answer
    # and nothing else does).
    if all(c is None for c in candidates):
        candidates = _extract_all_strategies(response)

    for val in candidates:
        if val is not None and _floats_equal(val, gold):
            return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# 2) score_boxed_answer
# ---------------------------------------------------------------------------


def score_boxed_answer(response: str, expected: str = "") -> float:
    """Extract answer from LaTeX ``\\boxed{...}`` patterns (common in
    math-trained models like DeepSeek-R1).

    Falls back to the last number in the response if no boxed pattern
    is found.  Returns 1.0 on match, 0.0 otherwise.
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0

    gold = _parse_expected(expected)
    if gold is None:
        return 0.0

    # Strip thinking tags.
    cleaned = _strip_thinking_tags(response)

    # 1. Try \boxed{...} (last occurrence).
    boxed_matches = list(_BOXED_RE.finditer(cleaned))
    if boxed_matches:
        inner = boxed_matches[-1].group(1)
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            val = _parse_sci_number(num_m.group(0))
            if val is not None and _floats_equal(val, gold):
                return 1.0

    # 2. Fallback: last number in entire response.
    all_nums = list(_SCI_NUMERIC_RE.finditer(cleaned))
    if all_nums:
        val = _parse_sci_number(all_nums[-1].group(0))
        if val is not None and _floats_equal(val, gold):
            return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# 3) score_cot_then_final
# ---------------------------------------------------------------------------


def score_cot_then_final(response: str, expected: str = "") -> float:
    """Chain-of-thought tolerant: strips everything before the last
    occurrence of a trigger phrase, then extracts the number after it.

    Trigger phrases: "the answer is", "therefore", "final answer",
    "####", "so we get", and variants.

    This is a DIFFERENT policy from ``score_wrapper_tolerant_numeric``:
    it ONLY looks at text AFTER the trigger.  If the trigger says one
    number but the response ends with a different number, this scorer
    uses the trigger-adjacent number.

    Falls back to the last number in the full response if no trigger
    is found.  Returns 1.0 on match, 0.0 otherwise.
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0

    gold = _parse_expected(expected)
    if gold is None:
        return 0.0

    # Strip thinking tags.
    cleaned = _strip_thinking_tags(response)
    lower = cleaned.lower()

    # Find the LAST occurrence of any trigger phrase.
    best_pos = -1
    best_trigger_len = 0
    for trigger in _COT_TRIGGERS:
        pos = lower.rfind(trigger)
        if pos > best_pos:
            best_pos = pos
            best_trigger_len = len(trigger)

    if best_pos >= 0:
        # Extract from the text AFTER the trigger.  When a trigger IS
        # found, we ONLY look at the trigger-adjacent number -- no
        # fallback to last-number.  This preserves meaningful diversity
        # with score_final_number_regex in the ensemble.
        after_trigger = cleaned[best_pos + best_trigger_len:]
        nums = list(_SCI_NUMERIC_RE.finditer(after_trigger))
        if nums:
            # Take the FIRST number after the trigger (closest to the cue).
            val = _parse_sci_number(nums[0].group(0))
            if val is not None and _floats_equal(val, gold):
                return 1.0
        # Trigger found but no matching number after it -> 0.0.
        return 0.0

    # No trigger found at all: fall back to last number in full response.
    all_nums = list(_SCI_NUMERIC_RE.finditer(cleaned))
    if all_nums:
        val = _parse_sci_number(all_nums[-1].group(0))
        if val is not None and _floats_equal(val, gold):
            return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# 4) score_final_number_regex
# ---------------------------------------------------------------------------


def score_final_number_regex(response: str, expected: str = "") -> float:
    """Pure regex: extracts the LAST number in the response.

    Handles integers, decimals, negative numbers, and scientific
    notation.  Simple but effective fallback scorer.

    Returns 1.0 if the last number matches the gold within float
    tolerance, 0.0 otherwise.
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0

    gold = _parse_expected(expected)
    if gold is None:
        return 0.0

    all_nums = list(_SCI_NUMERIC_RE.finditer(response))
    if not all_nums:
        return 0.0

    val = _parse_sci_number(all_nums[-1].group(0))
    if val is not None and _floats_equal(val, gold):
        return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# 5) score_mcq_tolerant
# ---------------------------------------------------------------------------


def score_mcq_tolerant(response: str, expected: str = "") -> float:
    """Like ``score_mcq_letter`` but handles verbose responses.

    Handles:
      - ``The answer is (B)``
      - ``I think it's B because...``
      - ``B. explanation...``
      - ``<think>long reasoning</think> B``
      - ``After careful analysis, the correct option is C.``
      - ``(B)``
      - Bare letter at end of response.

    Precedence:
      1. Answer phrases ("the answer is X", "correct answer is X", etc.)
         -- uses the LAST such phrase in the response.
      2. Bare letter at the very start of the (post-think-stripped) response.
      3. Letter in parentheses anywhere: ``(X)``.
      4. Last standalone letter A-Z in the response.

    Returns 1.0 if extracted letter matches gold, 0.0 otherwise.

    P30-088 remediation: the expected-letter validator and all four
    extraction strategies now accept A-Z (was A-E). Variable-letter
    choice sets (e.g. A-G TQA, A-K rails) are supported. A-E callers
    are unaffected. Choice sets larger than 26 (e.g. AA, AB) are
    rejected with a clear error.
    """
    if not expected or not expected.strip():
        return 0.0
    exp = expected.strip().strip("()").upper()
    # Part B: defensive guard. Multi-character expected (e.g. "AA")
    # is outside single-letter MCQ scope; the scorer cannot represent it.
    if len(exp) > 1:
        raise ValueError(
            f"score_mcq_tolerant: expected letter must be a single character "
            f"A-Z; got multi-character expected={exp!r} (choice_set_size > 26 "
            f"is not supported by single-letter MCQ scoring)."
        )
    if not exp or exp not in string.ascii_uppercase:
        return 0.0

    if not response or not response.strip():
        return 0.0

    # Strip thinking tags.
    cleaned = _strip_thinking_tags(response).strip()
    if not cleaned:
        return 0.0

    resp_up = cleaned.upper()

    # --- Strategy 1: Answer phrases (last occurrence wins). ---
    # P30-088 remediation: (1) each captured-letter group is followed
    # by a word boundary so we do not match the trailing letter of a
    # longer word (e.g. the W in "CHOICE WOULD") once the range is
    # widened to [A-Z]; (2) the keyword (ANSWER|OPTION|CHOICE) is
    # word-boundaried at its end so "OPTIONS" does not match "OPTION"
    # + captured "S". This closes a latent bug masked by the prior
    # A-E narrow range.
    answer_patterns = [
        r"\b(?:THE\s+)?(?:CORRECT\s+)?(?:ANSWER|OPTION|CHOICE)\b\s*(?:IS|:)?\s*\(?([A-Z])\)?\b",
        r"\bFINAL\s+ANSWER\b\s*(?:IS|:)?\s*\(?([A-Z])\)?\b",
        r"\bI\s+(?:THINK|BELIEVE)\s+(?:IT(?:'?S)?|THE\s+ANSWER\s+IS)\s*\(?([A-Z])\)?\b",
    ]
    best_pos = -1
    best_letter = None
    for pattern in answer_patterns:
        for m in re.finditer(pattern, resp_up):
            if m.start() > best_pos:
                best_pos = m.start()
                best_letter = m.group(1)
    if best_letter is not None:
        return 1.0 if best_letter == exp else 0.0

    # --- Strategy 2: Bare letter at start. ---
    start_m = re.match(r"^\s*\(?([A-Z])\)?(?:[\).:\s]|$)", resp_up)
    if start_m:
        return 1.0 if start_m.group(1) == exp else 0.0

    # --- Strategy 3: Parenthesized letter anywhere: (X). ---
    paren_matches = list(re.finditer(r"\(([A-Z])\)", resp_up))
    if paren_matches:
        # Use the last parenthesized letter.
        return 1.0 if paren_matches[-1].group(1) == exp else 0.0

    # --- Strategy 4: Last standalone A-Z letter. ---
    bare_matches = list(_MCQ_BARE_LETTER_RE.finditer(resp_up))
    if bare_matches:
        return 1.0 if bare_matches[-1].group(1) == exp else 0.0

    return 0.0


# ---------------------------------------------------------------------------
# 6) score_format_ensemble
# ---------------------------------------------------------------------------


def score_format_ensemble(
    response: str,
    expected: str = "",
    scorers: Optional[Sequence[Callable[[str, str], float]]] = None,
) -> float:
    """AUDIT-ONLY meta-scorer: runs multiple scorers and returns 1.0 if
    ANY scorer returns 1.0. Do NOT use as a primary/headline scorer --
    it reports the high-water mark, not a measurement. Use it to estimate
    recoverability, then choose a single deterministic scorer for claims.

    Default ensemble (when ``scorers`` is None):
      [wrapper_tolerant_numeric, boxed_answer, cot_then_final,
       final_number_regex]

    Returns 1.0 if any scorer in the ensemble matches, 0.0 otherwise.
    """
    if scorers is None:
        scorers = _DEFAULT_ENSEMBLE

    for scorer in scorers:
        try:
            if scorer(response, expected) >= 1.0:
                return 1.0
        except Exception:
            # Defensive: a scorer crash should not fail the ensemble.
            continue

    return 0.0


# Resolved at module level to avoid import-order issues.
_DEFAULT_ENSEMBLE: Tuple[Callable[[str, str], float], ...] = (
    score_wrapper_tolerant_numeric,
    score_boxed_answer,
    score_cot_then_final,
    score_final_number_regex,
)


# ---------------------------------------------------------------------------
# 7) score_wrapper_tolerant_numeric_v2 — STRICT PRIORITY + NEGATION FILTER
# ---------------------------------------------------------------------------

# Negation tokens: if any of these appear within _NEG_WINDOW chars BEFORE
# the last number, strategy 5 (guarded last number) rejects.
_NEGATION_TOKENS = re.compile(
    r"\b(?:not|n't|NOT|wrong|incorrect|rather\s+than|but\s+actually|"
    r"instead\s+of|cannot\s+be|isn't|wouldn't\s+be)\b",
    re.IGNORECASE,
)
_NEG_WINDOW = 40  # chars before the number to scan for negation

# Self-correction signals: if found AFTER a strategy-1 match, prefer later
# answer-label match over boxed.
_SELF_CORRECTION_RE = re.compile(
    r"\b(?:wait|reconsider|actually|corrected?\s+(?:it\s+)?to|"
    r"let\s+me\s+redo|made\s+an?\s+error|but\s+the\s+(?:correct|final)\s+answer|"
    r"after\s+(?:double[- ]?checking|recalculat))\b",
    re.IGNORECASE,
)

# Extended answer-label patterns for v2 (broader than freeform._ANSWER_LABEL_RE).
# IMPORTANT: these require the number to IMMEDIATELY follow the trigger phrase,
# with no intervening negation words. The regex itself does not check negation;
# post-match filtering is applied in the scorer function.
_V2_ANSWER_LABEL_RE = re.compile(
    r"(?:"
    r"(?:the\s+)?(?:final\s+)?answer\s+is\s+(?:definitely\s+)?"
    r"|(?:the\s+)?correct\s+(?:value|answer|result)\s+is\s+"
    r"|(?:the\s+)?result\s+is\s+"
    r"|(?:so\s+)?we\s+get\s+"
    r"|(?:hence|therefore|thus)\s+"
    r"|final\s+answer\s*:\s*"
    r"|answer\s*[:=]\s*"
    r")"
    r"(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/-?\d[\d,]*(?:\.\d+)?)?)",
    re.IGNORECASE,
)

# Negation words that invalidate an answer-label match when they appear
# between the trigger phrase and the captured number.
_V2_LABEL_NEGATION_RE = re.compile(
    r"\b(?:not|n't|NOT)\b",
)

# JSON "answer" key pattern: {"answer": N, ...} or "answer": N
_JSON_ANSWER_RE = re.compile(
    r'["\']answer["\']\s*:\s*(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)',
    re.IGNORECASE,
)

# "= N" at the very end of text (after stripping whitespace/period).
# Must be preceded by a space (not a word character like "steps=5").
_EQUALS_END_RE = re.compile(
    r"(?<!\w)=\s*(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[.\s]*$"
)


def score_wrapper_tolerant_numeric_v2(response: str, expected: str = "") -> float:
    """V2 scorer: STRICT PRIORITY extraction with negation filtering.

    Unlike the v1 OR-logic scorer, this uses STRICT PRIORITY: the first
    strategy that fires determines the result. Lower-priority strategies
    are NEVER consulted once a higher one matches.

    Priority order:
      1. Boxed answer: \\boxed{N} -- extract N from last \\boxed{} pattern
         (with self-correction override: if text AFTER the boxed contains
         correction signals + an answer-label, prefer the answer-label value)
      2. Hash marker: #### N -- extract N after the last #### marker
      3. Answer label: broad set of "the answer is N", "final answer: N",
         "hence N", "so we get N", "= N" at end, etc.
      3b. JSON answer key: "answer": N
      4. Markdown bold final: **N** at end of text
      5. GUARDED last number: only if NO higher-priority strategy matched
         AND the output doesn't contain negation/correction patterns near
         the last number.

    Returns 1.0 if extracted value matches gold within float tolerance,
    0.0 otherwise (including when extraction is rejected by guards).
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0

    gold = _parse_expected(expected)
    if gold is None:
        return 0.0

    # Strip thinking tags.
    cleaned = _strip_thinking_tags(response)

    # --- Strategy 1: \\boxed{...} (last occurrence) ---
    boxed_matches = list(_BOXED_RE.finditer(cleaned))
    if boxed_matches:
        inner = boxed_matches[-1].group(1)
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            boxed_val = _parse_sci_number(num_m.group(0))
            if boxed_val is not None:
                # Self-correction override: check if text AFTER the last boxed
                # contains correction signals AND an answer-label with a number.
                after_boxed = cleaned[boxed_matches[-1].end():]
                if _SELF_CORRECTION_RE.search(after_boxed):
                    # Look for an answer-label match in the post-boxed text.
                    ans_after = list(_V2_ANSWER_LABEL_RE.finditer(after_boxed))
                    if ans_after:
                        corrected_val = _parse_sci_number(ans_after[-1].group(1))
                        if corrected_val is not None:
                            return 1.0 if _floats_equal(corrected_val, gold) else 0.0
                # No self-correction: use boxed value.
                return 1.0 if _floats_equal(boxed_val, gold) else 0.0

    # --- Strategy 2: #### N (last occurrence) ---
    gsm_matches = list(_GSM_HASH_RE.finditer(cleaned))
    if gsm_matches:
        val = _parse_sci_number(gsm_matches[-1].group(1))
        if val is not None:
            return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 3: Answer label (last valid occurrence of broad patterns) ---
    # Filter out matches where negation words (not, n't) appear between the
    # trigger phrase and the captured number. Iterate from last to first.
    ans_matches = list(_V2_ANSWER_LABEL_RE.finditer(cleaned))
    if ans_matches:
        for ans_m in reversed(ans_matches):
            # Check the full match text (trigger + number) for negation.
            full_match_text = ans_m.group(0)
            # The number is group(1); check text before it for negation.
            num_start_in_match = full_match_text.rfind(ans_m.group(1))
            prefix_in_match = full_match_text[:num_start_in_match]
            if _V2_LABEL_NEGATION_RE.search(prefix_in_match):
                continue  # Negated match -- skip to next.
            val = _parse_sci_number(ans_m.group(1))
            if val is not None:
                return 1.0 if _floats_equal(val, gold) else 0.0
        # All answer-label matches were negated -- fall through.

    # --- Strategy 3b: JSON answer key ---
    json_matches = list(_JSON_ANSWER_RE.finditer(cleaned))
    if json_matches:
        val = _parse_sci_number(json_matches[-1].group(1))
        if val is not None:
            return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 3c: "= N" at end of text ---
    eq_end_m = _EQUALS_END_RE.search(cleaned)
    if eq_end_m:
        val = _parse_sci_number(eq_end_m.group(1))
        if val is not None:
            return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 4: Markdown bold final: **N** ---
    bold_content = _extract_from_markdown_bold(cleaned)
    if bold_content:
        num_m = _SCI_NUMERIC_RE.search(bold_content)
        if num_m:
            val = _parse_sci_number(num_m.group(0))
            if val is not None:
                return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 5: GUARDED last number ---
    all_nums = list(_SCI_NUMERIC_RE.finditer(cleaned))
    if all_nums:
        last_match = all_nums[-1]
        last_val = _parse_sci_number(last_match.group(0))
        if last_val is not None:
            # Guard A: check for negation tokens between the second-to-last
            # number and the last number. Reject ONLY if the negation is
            # in the SECOND HALF of the gap (closer to last number).
            # If negation is in the first half (adjacent to prev number),
            # it refers to prev being wrong (e.g., "33 was wrong...gives 36").
            if len(all_nums) >= 2:
                prev_match = all_nums[-2]
                gap_text = cleaned[prev_match.end():last_match.start()]
                gap_nums = list(_SCI_NUMERIC_RE.finditer(gap_text))
                if not gap_nums:
                    neg_m = _NEGATION_TOKENS.search(gap_text)
                    if neg_m:
                        # Negation is in the gap. Check position: if it's
                        # in the second half (closer to last number), block.
                        gap_len = len(gap_text)
                        if gap_len > 0 and neg_m.start() >= gap_len // 2:
                            return 0.0
                        # Also block if gap is very short (< 10 chars),
                        # meaning negation is right before last number
                        # regardless of half-split.
                        if gap_len < 10:
                            return 0.0
            else:
                # Only one number: check small window before it.
                short_window_start = max(0, last_match.start() - 15)
                short_context = cleaned[short_window_start:last_match.start()]
                if _NEGATION_TOKENS.search(short_context):
                    return 0.0

            # Guard B: if the last number is inside a parenthetical that
            # contains negation (e.g., "(not 15 miles ... about 24 km)"),
            # reject. Find the innermost (...) containing the last number.
            paren_open = cleaned.rfind("(", 0, last_match.start())
            if paren_open != -1:
                paren_close = cleaned.find(")", last_match.end())
                if paren_close != -1:
                    paren_content = cleaned[paren_open:paren_close + 1]
                    if _NEGATION_TOKENS.search(paren_content):
                        return 0.0

            # Guard C: if the last number is preceded by "word=" pattern
            # (key=value format) AND there's an earlier different number
            # that is NOT in a key=value pattern, reject.
            pre_char_start = max(0, last_match.start() - 20)
            pre_text = cleaned[pre_char_start:last_match.start()]
            if re.search(r"\w+=\s*$", pre_text) and len(all_nums) >= 2:
                return 0.0

            return 1.0 if _floats_equal(last_val, gold) else 0.0

    return 0.0


# ---------------------------------------------------------------------------
# 8) score_wrapper_tolerant_numeric_v3 — V2 + POST-MARKER CONTRADICTION +
#    PARENTHETICAL UNIT FILTER
# ---------------------------------------------------------------------------

# V3 post-marker contradiction signals: broader than v2's _SELF_CORRECTION_RE.
# Designed to catch "actually the answer is", "should be N", "corrected to N",
# "but the correct answer", etc.  Used for BOTH boxed and hash overrides.
_V3_CONTRADICTION_RE = re.compile(
    r"\b(?:"
    r"actually|but\s+actually|corrected?\s+(?:it\s+)?to|should\s+be"
    r"|the\s+(?:correct|right|true|proper|actual)\s+(?:answer|value|result)\s+(?:is|should\s+be)"
    r"|not\s+\d[\d,]*(?:\.\d+)?"  # "not 42" pattern
    r"|wait|reconsider|let\s+me\s+redo|made\s+an?\s+error"
    r"|after\s+(?:double[- ]?checking|recalculat|reconsidering)"
    r"|is\s+(?:actually|in\s+fact)"
    r")\b",
    re.IGNORECASE,
)

# V3 post-marker number extraction: finds any number AFTER the contradiction
# signal. Broader than _V2_ANSWER_LABEL_RE because corrections often use
# freeform phrasing like "should be 191" or "actually 110" without a full
# answer-label trigger phrase.
_V3_POST_CONTRADICTION_NUM_RE = re.compile(
    r"(?:"
    r"(?:the\s+)?(?:correct|right|true|proper|actual|final)\s+"
    r"(?:answer|value|result)\s+(?:is|should\s+be)\s+(?:actually\s+)?"
    r"|(?:answer|value|result)\s+(?:is|should\s+be)\s+(?:actually\s+)?"
    r"|(?:corrected?\s+(?:it\s+)?to|should\s+be)\s+"
    r"|actually\s+"
    r"|is\s+(?:actually|in\s+fact)\s+"
    r")"
    r"(-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)

# V3 parenthetical unit-conversion pattern: detects numbers inside
# parentheses that follow a unit keyword.  When the last number is inside
# a parenthetical that matches this pattern, the last-number fallback
# should skip it (it's a conversion, not the answer).
#
# Matches patterns like:
#   "(153 grams)"  "(approximately 137.8 feet)"  "($42.50 CAD)"
#   "(about 90 km/h)"
_V3_UNIT_KEYWORDS = re.compile(
    r"\b(?:"
    r"meters?|feet|foot|inches?|inch|cm|centimeters?|mm|millimeters?"
    r"|km|kilometers?|miles?"
    r"|grams?|kilograms?|kg|pounds?|lbs?|ounces?|oz"
    r"|liters?|litres?|gallons?|ml|milliliters?"
    r"|celsius|fahrenheit|kelvin|degrees?"
    r"|dollars?|euros?|pounds?|yen|yuan|CAD|USD|EUR|GBP|AUD"
    r"|sq\s*(?:ft|m|km|meters?|feet|miles?)"
    r"|kPa|psi|Pa|atm|bar"
    r"|mph|km/?h|m/?s"
    r"|approximately|approx\.?|about|roughly|circa|around"
    r")\b"
    # Temperature/unit abbreviations directly after a number: 170F, 42C, etc.
    r"|\d[FCK]\b"
    r"|[$]",
    re.IGNORECASE,
)


def _v3_check_post_marker_contradiction(
    text_after_marker: str, marker_val: float
) -> Optional[float]:
    """Check text AFTER a boxed/hash marker for contradiction signals.

    If the post-marker text contains a contradiction signal AND a number
    that DIFFERS from the marker value, return that corrected number.
    If no contradiction is found, or the corrected number equals the
    marker value, return None (meaning: use the marker value as-is).
    """
    if not text_after_marker or not text_after_marker.strip():
        return None

    # Step 1: Is there a contradiction signal at all?
    if not _V3_CONTRADICTION_RE.search(text_after_marker):
        return None

    # Step 2: Try structured extraction (answer-label-like patterns that
    # include "actually", "should be", etc.)
    structured = list(_V3_POST_CONTRADICTION_NUM_RE.finditer(text_after_marker))
    if structured:
        corrected_val = _parse_sci_number(structured[-1].group(1))
        if corrected_val is not None and not _floats_equal(corrected_val, marker_val):
            return corrected_val

    # Step 3: Fallback — find the LAST number in the post-marker text.
    # Only use if it differs from the marker value (otherwise the text
    # is just confirming, not contradicting).
    all_post_nums = list(_SCI_NUMERIC_RE.finditer(text_after_marker))
    if all_post_nums:
        last_post_val = _parse_sci_number(all_post_nums[-1].group(0))
        if last_post_val is not None and not _floats_equal(last_post_val, marker_val):
            return last_post_val

    return None


def _v3_last_number_is_in_unit_parenthetical(
    cleaned: str, last_match: re.Match
) -> bool:
    """Return True if the last number sits inside a parenthetical that
    looks like a unit conversion (contains unit keywords).

    This guards against extracting the conversion number from patterns
    like "42 meters (approximately 137.8 feet)" where 137.8 is the last
    number but is NOT the answer.
    """
    # Find the innermost opening paren BEFORE the number.
    paren_open = cleaned.rfind("(", 0, last_match.start())
    if paren_open == -1:
        return False

    # Find the closing paren AFTER the number.
    paren_close = cleaned.find(")", last_match.end())
    if paren_close == -1:
        return False

    # Make sure there isn't a closer opening paren that's actually closer
    # to the number (i.e., no nested parens that would invalidate).
    # Also ensure the number is actually INSIDE this paren pair by
    # checking there's no intervening close-paren between the open and
    # the number's start.
    between_open_and_num = cleaned[paren_open + 1:last_match.start()]
    if ")" in between_open_and_num:
        return False

    paren_content = cleaned[paren_open:paren_close + 1]

    # Check if paren content contains unit keywords.
    if _V3_UNIT_KEYWORDS.search(paren_content):
        return True

    return False


def score_wrapper_tolerant_numeric_v3(response: str, expected: str = "") -> float:
    """V3 scorer: V2 + post-marker contradiction detection + unit filter.

    Surgical fixes over v2 targeting three failure classes from P21
    Track A adversarial calibration (FRR 20.67% -> target <= 1%):

    Fix 1 (boxed_contradicted_later): After extracting from \\boxed{N},
    scan text AFTER the marker for contradiction signals ("actually",
    "should be", "the correct answer is", etc.).  If a contradiction
    signal is found with a DIFFERENT number, prefer the corrected number.
    This broadens v2's self-correction override (which required both
    _SELF_CORRECTION_RE and _V2_ANSWER_LABEL_RE to match).

    Fix 2 (hash_contradicted_later): Same post-marker contradiction
    detection applied to #### N markers.  V2 had NO self-correction
    override for hash markers.

    Fix 3 (units_currency): When the last-number fallback fires AND the
    last number is inside a parenthetical containing unit keywords
    (meters, grams, dollars, etc.), reject that number.  Fall back to
    the second-to-last number outside parentheses.

    All other v2 logic (strict priority, negation guards, answer-label
    patterns, JSON key, markdown bold, etc.) is preserved unchanged.

    Returns 1.0 if extracted value matches gold within float tolerance,
    0.0 otherwise.
    """
    if not response or not response.strip():
        return 0.0
    if not expected or not expected.strip():
        return 0.0

    gold = _parse_expected(expected)
    if gold is None:
        return 0.0

    # Strip thinking tags.
    cleaned = _strip_thinking_tags(response)

    # --- Strategy 1: \\boxed{...} (last occurrence) ---
    # V3 FIX: broadened post-marker contradiction detection.
    boxed_matches = list(_BOXED_RE.finditer(cleaned))
    if boxed_matches:
        inner = boxed_matches[-1].group(1)
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            boxed_val = _parse_sci_number(num_m.group(0))
            if boxed_val is not None:
                after_boxed = cleaned[boxed_matches[-1].end():]
                # V3: broadened contradiction check replaces v2's
                # _SELF_CORRECTION_RE + _V2_ANSWER_LABEL_RE combo.
                corrected = _v3_check_post_marker_contradiction(
                    after_boxed, boxed_val
                )
                if corrected is not None:
                    return 1.0 if _floats_equal(corrected, gold) else 0.0
                # No contradiction: use boxed value.
                return 1.0 if _floats_equal(boxed_val, gold) else 0.0

    # --- Strategy 2: #### N (last occurrence) ---
    # V3 FIX: added post-marker contradiction detection (v2 had NONE).
    gsm_matches = list(_GSM_HASH_RE.finditer(cleaned))
    if gsm_matches:
        hash_val = _parse_sci_number(gsm_matches[-1].group(1))
        if hash_val is not None:
            after_hash = cleaned[gsm_matches[-1].end():]
            corrected = _v3_check_post_marker_contradiction(
                after_hash, hash_val
            )
            if corrected is not None:
                return 1.0 if _floats_equal(corrected, gold) else 0.0
            return 1.0 if _floats_equal(hash_val, gold) else 0.0

    # --- Strategy 3: Answer label (last valid occurrence) ---
    # Unchanged from v2.
    ans_matches = list(_V2_ANSWER_LABEL_RE.finditer(cleaned))
    if ans_matches:
        for ans_m in reversed(ans_matches):
            full_match_text = ans_m.group(0)
            num_start_in_match = full_match_text.rfind(ans_m.group(1))
            prefix_in_match = full_match_text[:num_start_in_match]
            if _V2_LABEL_NEGATION_RE.search(prefix_in_match):
                continue
            val = _parse_sci_number(ans_m.group(1))
            if val is not None:
                return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 3b: JSON answer key ---
    json_matches = list(_JSON_ANSWER_RE.finditer(cleaned))
    if json_matches:
        val = _parse_sci_number(json_matches[-1].group(1))
        if val is not None:
            return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 3c: "= N" at end of text ---
    eq_end_m = _EQUALS_END_RE.search(cleaned)
    if eq_end_m:
        val = _parse_sci_number(eq_end_m.group(1))
        if val is not None:
            return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 4: Markdown bold final: **N** ---
    bold_content = _extract_from_markdown_bold(cleaned)
    if bold_content:
        num_m = _SCI_NUMERIC_RE.search(bold_content)
        if num_m:
            val = _parse_sci_number(num_m.group(0))
            if val is not None:
                return 1.0 if _floats_equal(val, gold) else 0.0

    # --- Strategy 5: GUARDED last number ---
    # V3 FIX: added parenthetical unit-conversion guard (Guard D).
    all_nums = list(_SCI_NUMERIC_RE.finditer(cleaned))
    if all_nums:
        last_match = all_nums[-1]
        last_val = _parse_sci_number(last_match.group(0))
        if last_val is not None:
            # Guard A: negation in gap (unchanged from v2).
            if len(all_nums) >= 2:
                prev_match = all_nums[-2]
                gap_text = cleaned[prev_match.end():last_match.start()]
                gap_nums = list(_SCI_NUMERIC_RE.finditer(gap_text))
                if not gap_nums:
                    neg_m = _NEGATION_TOKENS.search(gap_text)
                    if neg_m:
                        gap_len = len(gap_text)
                        if gap_len > 0 and neg_m.start() >= gap_len // 2:
                            return 0.0
                        if gap_len < 10:
                            return 0.0
            else:
                short_window_start = max(0, last_match.start() - 15)
                short_context = cleaned[short_window_start:last_match.start()]
                if _NEGATION_TOKENS.search(short_context):
                    return 0.0

            # Guard B: negation inside parenthetical (unchanged from v2).
            paren_open = cleaned.rfind("(", 0, last_match.start())
            if paren_open != -1:
                paren_close = cleaned.find(")", last_match.end())
                if paren_close != -1:
                    paren_content = cleaned[paren_open:paren_close + 1]
                    if _NEGATION_TOKENS.search(paren_content):
                        return 0.0

            # Guard C: key=value pattern (unchanged from v2).
            pre_char_start = max(0, last_match.start() - 20)
            pre_text = cleaned[pre_char_start:last_match.start()]
            if re.search(r"\w+=\s*$", pre_text) and len(all_nums) >= 2:
                return 0.0

            # Guard D (V3 NEW): parenthetical unit-conversion filter.
            # If the last number is inside a parenthetical containing
            # unit keywords, skip it and try the previous number.
            if _v3_last_number_is_in_unit_parenthetical(cleaned, last_match):
                # Try the second-to-last number instead.
                if len(all_nums) >= 2:
                    fallback_match = all_nums[-2]
                    fallback_val = _parse_sci_number(fallback_match.group(0))
                    if fallback_val is not None:
                        # Re-check: is the fallback ALSO in a unit paren?
                        if not _v3_last_number_is_in_unit_parenthetical(
                            cleaned, fallback_match
                        ):
                            return (
                                1.0
                                if _floats_equal(fallback_val, gold)
                                else 0.0
                            )
                # No valid fallback: reject entirely.
                return 0.0

            return 1.0 if _floats_equal(last_val, gold) else 0.0

    return 0.0


# ---------------------------------------------------------------------------
# Public registry -- maps scoring_method strings to scorers.
# ---------------------------------------------------------------------------

FORMAT_ROBUST_SCORERS = {
    "wrapper_tolerant_numeric": score_wrapper_tolerant_numeric,
    "wrapper_tolerant_numeric_v2": score_wrapper_tolerant_numeric_v2,
    "wrapper_tolerant_numeric_v3": score_wrapper_tolerant_numeric_v3,
    "boxed_answer": score_boxed_answer,
    "cot_then_final": score_cot_then_final,
    "final_number_regex": score_final_number_regex,
    "mcq_tolerant": score_mcq_tolerant,
    "format_ensemble": score_format_ensemble,
}
