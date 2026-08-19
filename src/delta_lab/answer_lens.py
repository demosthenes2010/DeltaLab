"""Answer Lens Ladder for P19 Interface Transduction Foundry (WP3).

Deterministic answer extractors that produce a richer view than the
default scorer.  Each lens attempts to extract and compare an answer
from raw model output against the expected reference.

The ladder:
  L0  default_current           - delegate to a named scorer
  L1  strict_numeric            - strict numeric extraction only
  L2  final_line_numeric        - extract number from last line only
  L3  hashmark_gsm8k            - extract after #### marker
  L4  boxed_latex               - extract from \\boxed{...}
  L5  json_answer               - extract from {"answer": ...}
  L6  xml_answer_tag            - extract from <answer>...</answer>
  L7  last_number_with_guardrails - last number, reject if conflicting
  L8  expression_normalized     - normalize math expressions before cmp
  L9  wrapper_tolerant_numeric  - delegate to format-robust scorer
  L10 task_specific_structured  - delegate to structural_constraints

NO heavy dependencies (no ML, no sympy).  Pure stdlib + re + json.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# Shared regex imports from freeform.py (via scorers package).
# ---------------------------------------------------------------------------
from .scorers.freeform import (
    _BOXED_RE,
    _GSM_HASH_RE,
    _ANSWER_LABEL_RE,
    _NUMERIC_TOKEN_RE,
    _parse_number,
)
from .scorers.format_robust import (
    _SCI_NUMERIC_RE,
    _parse_sci_number,
    _parse_expected,
    _floats_equal,
    _strip_thinking_tags,
    _FLOAT_TOLERANCE,
    score_wrapper_tolerant_numeric,
)
from .scorers.structural_constraints import score_structural_constraints
from .scorers.freeform import score_math_equiv_lightweight


# ---------------------------------------------------------------------------
# LensResult dataclass
# ---------------------------------------------------------------------------

@dataclass
class LensResult:
    """Result from applying a single answer lens."""
    lens_id: str
    extractable: bool
    extracted_answer: Optional[str]
    answer_match: bool
    score: float  # 0.0 or 1.0
    parse_fail_reason: Optional[str]


# ---------------------------------------------------------------------------
# Float comparison helper
# ---------------------------------------------------------------------------

def _compare_numeric(extracted: Optional[str], expected: str,
                     tol: float = _FLOAT_TOLERANCE) -> bool:
    """Compare extracted answer against expected numerically."""
    if extracted is None:
        return False
    ext_val = _parse_sci_number(extracted)
    exp_val = _parse_expected(expected)
    if ext_val is None or exp_val is None:
        return False
    return _floats_equal(ext_val, exp_val, tol)


def _make_result(lens_id: str, extracted: Optional[str],
                 expected: str, answer_type: str,
                 fail_reason: Optional[str] = None) -> LensResult:
    """Build a LensResult from extracted answer and expected value."""
    if extracted is None:
        return LensResult(
            lens_id=lens_id,
            extractable=False,
            extracted_answer=None,
            answer_match=False,
            score=0.0,
            parse_fail_reason=fail_reason or "no_extraction",
        )

    if answer_type == "numeric":
        match = _compare_numeric(extracted, expected)
    else:
        # String comparison (case-insensitive, whitespace-stripped).
        match = extracted.strip().lower() == expected.strip().lower()

    return LensResult(
        lens_id=lens_id,
        extractable=True,
        extracted_answer=extracted,
        answer_match=match,
        score=1.0 if match else 0.0,
        parse_fail_reason=None,
    )


# ---------------------------------------------------------------------------
# L0: default_current -- delegate to a named scorer
# ---------------------------------------------------------------------------

def _apply_l0(raw_output: str, expected: str, answer_type: str,
              default_scorer: Optional[Callable[[str, str], float]] = None
              ) -> LensResult:
    """L0: default current scorer.  If no scorer is provided, falls back
    to L1 strict numeric."""
    lens_id = "L0_default_current"
    if default_scorer is None:
        # Fallback: use L1 logic.
        return _apply_l1(raw_output, expected, answer_type)
    try:
        score = float(default_scorer(raw_output, expected))
    except Exception:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="scorer_exception")
    return LensResult(
        lens_id=lens_id,
        extractable=True,
        extracted_answer=None,  # Default scorer doesn't expose extraction.
        answer_match=score >= 1.0,
        score=1.0 if score >= 1.0 else 0.0,
        parse_fail_reason=None,
    )


# ---------------------------------------------------------------------------
# L1: strict_numeric -- strict numeric extraction from full text
# ---------------------------------------------------------------------------

def _apply_l1(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L1: strict numeric extraction -- find the first number that
    matches a standard answer-label pattern."""
    lens_id = "L1_strict_numeric"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    cleaned = _strip_thinking_tags(raw_output)

    # Try answer-label patterns: "answer: X", "the answer is X", "= X"
    matches = list(_ANSWER_LABEL_RE.finditer(cleaned))
    if matches:
        extracted = matches[-1].group(1)
        return _make_result(lens_id, extracted, expected, answer_type)

    # Try #### pattern
    gsm_matches = list(_GSM_HASH_RE.finditer(cleaned))
    if gsm_matches:
        extracted = gsm_matches[-1].group(1)
        return _make_result(lens_id, extracted, expected, answer_type)

    # Try boxed
    boxed_matches = list(_BOXED_RE.finditer(cleaned))
    if boxed_matches:
        inner = boxed_matches[-1].group(1)
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            return _make_result(lens_id, num_m.group(0), expected, answer_type)

    return LensResult(lens_id=lens_id, extractable=False,
                      extracted_answer=None, answer_match=False,
                      score=0.0, parse_fail_reason="no_answer_label")


# ---------------------------------------------------------------------------
# L2: final_line_numeric -- extract number from last line only
# ---------------------------------------------------------------------------

def _apply_l2(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L2: extract number from the last non-empty line only."""
    lens_id = "L2_final_line_numeric"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    cleaned = _strip_thinking_tags(raw_output)
    lines = [ln.strip() for ln in cleaned.strip().splitlines() if ln.strip()]
    if not lines:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_lines")

    last_line = lines[-1]
    nums = list(_SCI_NUMERIC_RE.finditer(last_line))
    if not nums:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_number_in_last_line")

    extracted = nums[-1].group(0)
    return _make_result(lens_id, extracted, expected, answer_type)


# ---------------------------------------------------------------------------
# L3: hashmark_gsm8k -- extract after #### marker
# ---------------------------------------------------------------------------

def _apply_l3(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L3: extract number after #### marker (GSM8K convention)."""
    lens_id = "L3_hashmark_gsm8k"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    matches = list(_GSM_HASH_RE.finditer(raw_output))
    if not matches:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_hashmark")

    extracted = matches[-1].group(1)
    return _make_result(lens_id, extracted, expected, answer_type)


# ---------------------------------------------------------------------------
# L4: boxed_latex -- extract from \boxed{...}
# ---------------------------------------------------------------------------

def _apply_l4(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L4: extract from LaTeX \\boxed{...} pattern."""
    lens_id = "L4_boxed_latex"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    cleaned = _strip_thinking_tags(raw_output)
    matches = list(_BOXED_RE.finditer(cleaned))
    if not matches:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_boxed")

    inner = matches[-1].group(1).strip()
    # For numeric, extract the number from inside the box.
    if answer_type == "numeric":
        num_m = _SCI_NUMERIC_RE.search(inner)
        if num_m:
            return _make_result(lens_id, num_m.group(0), expected, answer_type)
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=inner, answer_match=False,
                          score=0.0, parse_fail_reason="no_number_in_boxed")

    # Non-numeric: return the full boxed content.
    return _make_result(lens_id, inner, expected, answer_type)


# ---------------------------------------------------------------------------
# L5: json_answer -- extract from {"answer": ...}
# ---------------------------------------------------------------------------

_JSON_ANSWER_RE = re.compile(
    r'\{\s*"answer"\s*:\s*"?([^"}\n]+)"?\s*\}',
    re.IGNORECASE,
)


def _apply_l5(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L5: extract from JSON {"answer": ...} pattern."""
    lens_id = "L5_json_answer"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    # Try parsing the full output or finding embedded JSON.
    extracted = None

    # Strategy 1: regex match.
    m = _JSON_ANSWER_RE.search(raw_output)
    if m:
        extracted = m.group(1).strip()
    else:
        # Strategy 2: try parsing as JSON directly.
        try:
            obj = json.loads(raw_output.strip())
            if isinstance(obj, dict):
                val = obj.get("answer") or obj.get("Answer") or obj.get("ANSWER")
                if val is not None:
                    extracted = str(val).strip()
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    if extracted is None:
        # Strategy 3: look inside code blocks.
        code_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```',
                               raw_output, re.DOTALL)
        if code_match:
            try:
                obj = json.loads(code_match.group(1))
                if isinstance(obj, dict):
                    val = obj.get("answer") or obj.get("Answer")
                    if val is not None:
                        extracted = str(val).strip()
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

    if extracted is None:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_json_answer")

    return _make_result(lens_id, extracted, expected, answer_type)


# ---------------------------------------------------------------------------
# L6: xml_answer_tag -- extract from <answer>...</answer>
# ---------------------------------------------------------------------------

_XML_ANSWER_RE = re.compile(
    r'<answer>\s*(.*?)\s*</answer>',
    re.IGNORECASE | re.DOTALL,
)


def _apply_l6(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L6: extract from <answer>...</answer> XML-like tags."""
    lens_id = "L6_xml_answer_tag"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    matches = list(_XML_ANSWER_RE.finditer(raw_output))
    if not matches:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_xml_answer_tag")

    extracted = matches[-1].group(1).strip()
    if not extracted:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_xml_answer")

    return _make_result(lens_id, extracted, expected, answer_type)


# ---------------------------------------------------------------------------
# L7: last_number_with_guardrails -- reject if multiple conflicting
# ---------------------------------------------------------------------------

def _apply_l7(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L7: last number, but reject if multiple conflicting candidates
    exist and no final-answer marker clarifies the intent.

    Guardrail: if there are multiple DISTINCT numeric values and no
    ####, \\boxed{}, or "answer:" marker, return not-extractable.
    """
    lens_id = "L7_last_number_with_guardrails"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    cleaned = _strip_thinking_tags(raw_output)
    all_nums = list(_SCI_NUMERIC_RE.finditer(cleaned))
    if not all_nums:
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="no_numbers")

    # Check for final-answer markers.
    has_marker = bool(
        _GSM_HASH_RE.search(cleaned)
        or _BOXED_RE.search(cleaned)
        or _ANSWER_LABEL_RE.search(cleaned)
    )

    # Deduplicate by parsed float value.
    distinct_values = set()
    for m in all_nums:
        val = _parse_sci_number(m.group(0))
        if val is not None:
            distinct_values.add(val)

    if len(distinct_values) > 1 and not has_marker:
        return LensResult(
            lens_id=lens_id, extractable=False,
            extracted_answer=None, answer_match=False,
            score=0.0,
            parse_fail_reason="multiple_conflicting_no_marker",
        )

    # Extract last number.
    extracted = all_nums[-1].group(0)
    return _make_result(lens_id, extracted, expected, answer_type)


# ---------------------------------------------------------------------------
# L8: expression_normalized -- normalize math expressions
# ---------------------------------------------------------------------------

def _apply_l8(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L8: normalize mathematical expressions before comparison.

    Delegates to score_math_equiv_lightweight.  The 0.5 fallback from
    that scorer maps to answer_match=False (only >= 1.0 counts).
    """
    lens_id = "L8_expression_normalized"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")
    if not expected or not expected.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_expected")

    # Extract the "answer" portion from the output.
    cleaned = _strip_thinking_tags(raw_output).strip()

    # Try to isolate the answer portion.
    # Check boxed first.
    boxed_matches = list(_BOXED_RE.finditer(cleaned))
    if boxed_matches:
        answer_text = boxed_matches[-1].group(1).strip()
    elif "####" in cleaned:
        answer_text = cleaned.rsplit("####", 1)[1].strip()
    else:
        # Use last line as the expression candidate.
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        answer_text = lines[-1] if lines else cleaned

    result = score_math_equiv_lightweight(answer_text, expected)
    match = result.score >= 1.0

    return LensResult(
        lens_id=lens_id,
        extractable=True,
        extracted_answer=answer_text,
        answer_match=match,
        score=1.0 if match else 0.0,
        parse_fail_reason=None,
    )


# ---------------------------------------------------------------------------
# L9: wrapper_tolerant_numeric -- delegate to format-robust scorer
# ---------------------------------------------------------------------------

def _apply_l9(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L9: delegate to the format-robust wrapper_tolerant_numeric scorer."""
    lens_id = "L9_wrapper_tolerant_numeric"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    score = score_wrapper_tolerant_numeric(raw_output, expected)
    match = score >= 1.0

    return LensResult(
        lens_id=lens_id,
        extractable=True,
        extracted_answer=None,  # Wrapper scorer doesn't expose extraction.
        answer_match=match,
        score=1.0 if match else 0.0,
        parse_fail_reason=None,
    )


# ---------------------------------------------------------------------------
# L10: task_specific_structured -- delegate to structural_constraints
# ---------------------------------------------------------------------------

def _apply_l10(raw_output: str, expected: str, answer_type: str) -> LensResult:
    """L10: delegate to structural_constraints scorer for task-specific
    structured evaluation (sentence_count, word_count_range, etc.)."""
    lens_id = "L10_task_specific_structured"
    if not raw_output or not raw_output.strip():
        return LensResult(lens_id=lens_id, extractable=False,
                          extracted_answer=None, answer_match=False,
                          score=0.0, parse_fail_reason="empty_output")

    score = score_structural_constraints(raw_output, expected)
    match = score >= 1.0

    return LensResult(
        lens_id=lens_id,
        extractable=True,
        extracted_answer=None,
        answer_match=match,
        score=1.0 if match else 0.0,
        parse_fail_reason=None,
    )


# ---------------------------------------------------------------------------
# Lens registry and public API
# ---------------------------------------------------------------------------

LENS_LADDER: List[str] = [
    "L0_default_current",
    "L1_strict_numeric",
    "L2_final_line_numeric",
    "L3_hashmark_gsm8k",
    "L4_boxed_latex",
    "L5_json_answer",
    "L6_xml_answer_tag",
    "L7_last_number_with_guardrails",
    "L8_expression_normalized",
    "L9_wrapper_tolerant_numeric",
    "L10_task_specific_structured",
]

_LENS_FNS: Dict[str, Callable] = {
    "L0_default_current": _apply_l0,
    "L1_strict_numeric": _apply_l1,
    "L2_final_line_numeric": _apply_l2,
    "L3_hashmark_gsm8k": _apply_l3,
    "L4_boxed_latex": _apply_l4,
    "L5_json_answer": _apply_l5,
    "L6_xml_answer_tag": _apply_l6,
    "L7_last_number_with_guardrails": _apply_l7,
    "L8_expression_normalized": _apply_l8,
    "L9_wrapper_tolerant_numeric": _apply_l9,
    "L10_task_specific_structured": _apply_l10,
}


def apply_lens(
    lens_id: str,
    raw_output: str,
    expected: str,
    answer_type: str = "numeric",
) -> LensResult:
    """Apply a single lens to raw output and return a LensResult.

    Parameters
    ----------
    lens_id : str
        One of the LENS_LADDER identifiers.
    raw_output : str
        The raw model output text.
    expected : str
        The reference/gold answer.
    answer_type : str
        Type of answer: "numeric", "expression", "structured", etc.

    Returns
    -------
    LensResult
        Extraction and matching result.
    """
    fn = _LENS_FNS.get(lens_id)
    if fn is None:
        return LensResult(
            lens_id=lens_id,
            extractable=False,
            extracted_answer=None,
            answer_match=False,
            score=0.0,
            parse_fail_reason=f"unknown_lens: {lens_id}",
        )
    try:
        return fn(raw_output, expected, answer_type)
    except Exception as exc:
        return LensResult(
            lens_id=lens_id,
            extractable=False,
            extracted_answer=None,
            answer_match=False,
            score=0.0,
            parse_fail_reason=f"lens_exception: {exc}",
        )


def apply_all_lenses(
    raw_output: str,
    expected: str,
    answer_type: str = "numeric",
) -> List[LensResult]:
    """Apply all lenses in the ladder and return results.

    Excludes L0 (default_current) since it requires a scorer reference.
    Excludes L11 (LLM audit) since it is not deterministic.

    Parameters
    ----------
    raw_output : str
        The raw model output text.
    expected : str
        The reference/gold answer.
    answer_type : str
        Type of answer.

    Returns
    -------
    list[LensResult]
        One result per lens in LENS_LADDER (L0 through L10).
    """
    results = []
    for lens_id in LENS_LADDER:
        results.append(apply_lens(lens_id, raw_output, expected, answer_type))
    return results


def best_deterministic_score(
    raw_output: str,
    expected: str,
    answer_type: str = "numeric",
) -> float:
    """Return the maximum score across all deterministic lenses.

    Excludes L0 (default, scorer-dependent) and L11 (LLM audit).
    Scans L1 through L10.

    Parameters
    ----------
    raw_output : str
        The raw model output text.
    expected : str
        The reference/gold answer.
    answer_type : str
        Type of answer.

    Returns
    -------
    float
        Maximum score (0.0 or 1.0).
    """
    best = 0.0
    for lens_id in LENS_LADDER[1:]:  # Skip L0.
        result = apply_lens(lens_id, raw_output, expected, answer_type)
        if result.score > best:
            best = result.score
            if best >= 1.0:
                return 1.0  # Early exit.
    return best
