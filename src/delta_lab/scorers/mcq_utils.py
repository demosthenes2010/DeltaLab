"""Robust MCQ answer extraction utilities.

Fixes the recurring P21 issue where expected answers in ``(C)`` format
caused every model to score 0.000 because naive extraction failed on
the parenthesized form.

The :func:`extract_mcq_letter` function handles all common MCQ answer
formats and should be used instead of inline ``output[0] == expected``
comparisons.
"""
from __future__ import annotations

import re
from typing import Optional


def extract_mcq_letter(text: str) -> Optional[str]:
    """Extract an MCQ answer letter (A-Z) from various formats.

    Handles (in priority order):
      1. Parenthesized: ``(C)``, ``(B)``
      2. Bracketed: ``[C]``, ``[B]``
      3. Answer phrases: ``Answer: C``, ``answer: c``, ``Ans: B``
      4. Bare single letter with word boundary: ``C``, ``B``

    Returns the uppercase letter (``"A"`` through ``"Z"``) or ``None``
    if no answer letter can be extracted.

    P30-088 remediation: all four extraction tiers now use ``[A-Za-z]``
    (was ``[A-Ea-e]``). Variable-letter MCQ choice sets (e.g. A-G,
    A-K) are supported. A-E callers are unaffected.

    Examples
    --------
    >>> extract_mcq_letter("C")
    'C'
    >>> extract_mcq_letter("(C)")
    'C'
    >>> extract_mcq_letter("[B]")
    'B'
    >>> extract_mcq_letter("Answer: C")
    'C'
    >>> extract_mcq_letter("answer: c")
    'C'
    >>> extract_mcq_letter("The answer is (B).")
    'B'
    >>> extract_mcq_letter("F")
    'F'
    >>> extract_mcq_letter("The answer is K.")
    'K'
    >>> extract_mcq_letter("")
    >>> extract_mcq_letter("none here 123")
    >>> extract_mcq_letter("Anatomy")  # must not match 'A' in Anatomy
    """
    if not text or not text.strip():
        return None

    s = text.strip()

    # 1. Parenthesized form: (A) through (Z)
    m = re.search(r'\(([A-Za-z])\)', s)
    if m:
        return m.group(1).upper()

    # 2. Bracketed form: [A] through [Z]
    m = re.search(r'\[([A-Za-z])\]', s)
    if m:
        return m.group(1).upper()

    # 3. Answer phrases: "Answer: C", "Ans: C", "answer is C", etc.
    m = re.search(
        r'(?:answer|ans)\s*[:\-.]?\s*([A-Za-z])\b',
        s,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()

    # 4. Bare single letter with word boundary (avoids matching letters
    #    inside words like "Anatomy").
    m = re.search(r'\b([A-Za-z])\b', s)
    if m:
        return m.group(1).upper()

    return None


def normalize_mcq_expected(expected: str) -> str:
    """Normalize an MCQ expected answer to a bare uppercase letter.

    Strips parentheses, brackets, whitespace, and extracts the letter.
    Falls back to the stripped uppercase input if no letter is found.

    This is intended for use in eval suite loading / validation to
    ensure expected values are in a consistent format before scoring.

    P30-088 remediation: a multi-character fallback (e.g. ``"AA"`` or
    ``"AB"``) raises ``ValueError``. Single-letter MCQ scoring cannot
    represent choice sets larger than 26 (A-Z). Such inputs are
    rejected loudly rather than silently truncating to the first
    character.

    Examples
    --------
    >>> normalize_mcq_expected("(C)")
    'C'
    >>> normalize_mcq_expected("B")
    'B'
    >>> normalize_mcq_expected("  (a)  ")
    'A'
    >>> normalize_mcq_expected("F")
    'F'
    """
    letter = extract_mcq_letter(expected)
    if letter is not None:
        return letter
    # Fallback: strip common delimiters and uppercase.
    fallback = expected.strip().strip("()[]").upper()
    # Part B: defensive guard. Multi-character fallback is out of scope
    # for single-letter MCQ; choice_set_size > 26 (AA, AB, ...) is not
    # representable.
    if len(fallback) > 1:
        raise ValueError(
            f"normalize_mcq_expected: expected value did not contain a single "
            f"recognizable A-Z letter and fallback yielded multi-character "
            f"string {fallback!r} (choice_set_size > 26 is not supported by "
            f"single-letter MCQ scoring)."
        )
    return fallback


def validate_mcq_expected_values(
    prompts: list,
    *,
    scoring_method: str = "",
    suite_path: str = "",
) -> list:
    """Warn if any expected values contain parentheses for MCQ rails.

    Scans a list of prompt dicts for expected values that look like
    ``(C)`` when the scoring method is MCQ-related.  Returns a list
    of warning strings (empty if all clean).

    Parameters
    ----------
    prompts:
        List of dicts with at least an ``"expected"`` key.
    scoring_method:
        The scoring method name (e.g., ``"mcq_letter"``).
    suite_path:
        Path to the eval suite file (for warning messages).
    """
    if not any(kw in scoring_method.lower() for kw in ("mcq", "letter")):
        return []

    warnings = []
    for i, p in enumerate(prompts):
        exp = str(p.get("expected", ""))
        if "(" in exp or "[" in exp:
            pid = p.get("prompt_id", f"index_{i}")
            warnings.append(
                f"[MCQ format warning] {suite_path} prompt {pid}: "
                f"expected value '{exp}' contains brackets/parentheses. "
                f"The scorer will handle this, but consider normalizing "
                f"expected values to bare letters (e.g., 'C' not '(C)')."
            )
    return warnings
