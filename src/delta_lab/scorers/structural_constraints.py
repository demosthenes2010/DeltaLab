"""Structural constraint scorers for instruction-following rails.

Handles constraint types from Transfer-Hard instruction prompts:
sentence_count, word_count_range, bullet_count, numbered_list,
start_end, case, forbidden_word, json_keys.

The ``expected`` field is a JSON string encoding the constraint spec.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict


def _parse_constraint(expected: str) -> dict[str, Any]:
    try:
        return json.loads(expected)
    except (json.JSONDecodeError, TypeError):
        return {}


def _check_sentence_count(response: str, spec: Dict[str, Any]) -> bool:
    """Check if response has exactly N sentences (split on .!?)."""
    exact = spec.get("exact_count")
    if exact is None:
        return False
    sentences = [s.strip() for s in re.split(r'[.!?]+', response) if s.strip()]
    return len(sentences) == exact


def _check_word_count_range(response: str, spec: Dict[str, Any]) -> bool:
    """Check if word count falls within [min_words, max_words]."""
    lo = spec.get("min_words", 0)
    hi = spec.get("max_words", float("inf"))
    words = response.split()
    return lo <= len(words) <= hi


def _check_bullet_count(response: str, spec: Dict[str, Any]) -> bool:
    """Check if response has exactly N bullet points (- or * prefix)."""
    exact = spec.get("exact_count")
    if exact is None:
        return False
    bullets = re.findall(r'^\s*[-*]\s+', response, re.MULTILINE)
    return len(bullets) == exact


def _check_numbered_list(response: str, spec: Dict[str, Any]) -> bool:
    """Check if response has exactly N numbered list items."""
    exact = spec.get("exact_count")
    if exact is None:
        return False
    items = re.findall(r'^\s*\d+[\.)]\s+', response, re.MULTILINE)
    return len(items) == exact


def _check_start_end(response: str, spec: Dict[str, Any]) -> bool:
    """Check if response starts/ends with specified words (case-insensitive)."""
    text = response.strip()
    start_ok = True
    end_ok = True
    sw = spec.get("start_word")
    ew = spec.get("end_word")
    if sw:
        start_ok = text.lower().startswith(sw.lower())
    if ew:
        end_ok = text.lower().endswith(ew.lower())
    return start_ok and end_ok


def _check_case(response: str, spec: Dict[str, Any]) -> bool:
    """Check if response conforms to a target case (uppercase/lowercase/title)."""
    target = spec.get("target", "").lower()
    if target == "uppercase":
        alpha = [c for c in response if c.isalpha()]
        return len(alpha) > 0 and all(c.isupper() for c in alpha)
    if target == "lowercase":
        alpha = [c for c in response if c.isalpha()]
        return len(alpha) > 0 and all(c.islower() for c in alpha)
    if target == "title":
        return response == response.title()
    return False


def _check_forbidden_word(response: str, spec: Dict[str, Any]) -> bool:
    """Check that none of the forbidden words appear in the response."""
    words = spec.get("forbidden_words", [])
    lower = response.lower()
    return all(w.lower() not in lower for w in words)


def _check_json_keys(response: str, spec: Dict[str, Any]) -> bool:
    """Check that a JSON object in the response contains all required keys with truthy values.

    Tries direct JSON parse first, then falls back to extracting JSON
    from fenced code blocks (models often wrap JSON in ```json ... ```).
    """
    required = spec.get("required_keys", [])
    try:
        obj = json.loads(response.strip())
    except (json.JSONDecodeError, TypeError):
        # Fallback: models may wrap JSON in markdown code fences.
        code_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if code_match:
            try:
                obj = json.loads(code_match.group(1))
            except (json.JSONDecodeError, TypeError):
                return False
        else:
            return False
    if not isinstance(obj, dict):
        return False
    return all(k in obj and obj[k] for k in required)


_CHECKERS = {
    "sentence_count": _check_sentence_count,
    "word_count_range": _check_word_count_range,
    "bullet_count": _check_bullet_count,
    "numbered_list": _check_numbered_list,
    "start_end": _check_start_end,
    "case": _check_case,
    "forbidden_word": _check_forbidden_word,
    "json_keys": _check_json_keys,
}


def score_structural_constraints(response: str, expected: str = "") -> float:
    """Score a response against a JSON-encoded structural constraint.

    Returns 1.0 if the constraint is satisfied, 0.0 otherwise.
    Returns 0.0 for empty responses or unrecognized constraint types.
    """
    if not response or not response.strip():
        return 0.0
    spec = _parse_constraint(expected)
    ct = spec.get("constraint_type", "")
    checker = _CHECKERS.get(ct)
    if checker is None:
        return 0.0
    return 1.0 if checker(response, spec) else 0.0
