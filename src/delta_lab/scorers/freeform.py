"""Free-form scorers for OpenMath2 rescue, LongContext Lab, and Memory
Forge probes (R13 T0-B / FREEFORM-SCORERS-001).

Five scorers in this module:

  - ``score_set_match`` -- Jaccard similarity for unordered sets.
  - ``score_list_equality`` -- ordered list comparison; strict + LCS.
  - ``score_citation_tag_strict`` -- citation tag in correct context.
  - ``score_numeric_final_answer`` -- math final-answer extraction.
  - ``score_math_equiv_lightweight`` -- algebraic equivalence.

Each returns a ``ScoreResult`` NamedTuple:

    score              float in [0.0, 1.0]
    confidence         float in [0.0, 1.0]
    parsing_failure    True when the response could not be parsed
    extras             dict of per-scorer extras (may be empty)

The thin dispatcher wrappers in ``delta_lab.eval_runner`` extract just
``score`` to preserve the ``scorer(resp, expected) -> float`` contract.

The minimal-cover + 0.5-fallback pattern from EVAL-COMPLETION-001 is
adopted: scorers default to a low-confidence partial credit when the
response is plausibly correct but cannot be matched to a recognised
pattern (e.g. unknown algebraic form for ``score_math_equiv_lightweight``).

NO heavy dependencies (no NLTK, no sympy). Pure stdlib + ``re``.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------


class ScoreResult(NamedTuple):
    """Rich return type for free-form scorers.

    Fields
    ------
    score:
        Float in ``[0.0, 1.0]``. The value the eval-runner dispatcher
        cares about.
    confidence:
        Float in ``[0.0, 1.0]``. How sure we are about the score:
        ``1.0`` = exact match strategy fired, ``0.5`` = fallback /
        partial credit, ``0.0`` = unparseable.
    parsing_failure:
        ``True`` when the response could not be parsed at all -- e.g.
        no numeric token in a math response, or no list-like structure
        for ``score_list_equality``. Distinct from "parsed but wrong".
    extras:
        Per-scorer auxiliary fields (mapping). Examples:
        ``{"equivalence_strategy": "expand_square"}``,
        ``{"tag_validity": [True, False]}``.
    """

    score: float
    confidence: float
    parsing_failure: bool
    extras: Dict[str, Any]


def _ok(
    score: float,
    confidence: float = 1.0,
    extras: Optional[Dict[str, Any]] = None,
) -> ScoreResult:
    """Helper to construct a non-failure ScoreResult."""
    return ScoreResult(
        score=float(score),
        confidence=float(confidence),
        parsing_failure=False,
        extras=extras or {},
    )


def _fail(extras: Optional[Dict[str, Any]] = None) -> ScoreResult:
    """Helper to construct a parsing-failure ScoreResult."""
    return ScoreResult(
        score=0.0,
        confidence=0.0,
        parsing_failure=True,
        extras=extras or {},
    )


# ---------------------------------------------------------------------------
# Helper: gold parsing -- gold may be a JSON list / dict, a delimited
# string, or a single value. We accept any of these.
# ---------------------------------------------------------------------------


def _parse_gold_set(expected: str) -> Optional[List[str]]:
    """Parse a gold set from a string. Tries JSON first, then
    semicolon/comma/newline separators. Returns None if unparseable.
    """
    if not expected or not expected.strip():
        return None
    s = expected.strip()
    # JSON list / dict shape preferred.
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
        if isinstance(parsed, dict):
            # The "items" key is the canonical container we'll publish
            # from probe generators.
            if "items" in parsed and isinstance(parsed["items"], list):
                return [str(x).strip() for x in parsed["items"] if str(x).strip()]
            # Otherwise treat dict values as the set.
            return [str(v).strip() for v in parsed.values() if str(v).strip()]
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    # Heuristic delimiter fallback. Prefer semicolon (used by
    # probe_construction.make_lc_multi_needle gold), then newline,
    # then comma.
    for delim in (";", "\n", ","):
        if delim in s:
            parts = [p.strip() for p in s.split(delim)]
            parts = [p for p in parts if p]
            if parts:
                return parts
    # Single-element fallback.
    return [s]


# ---------------------------------------------------------------------------
# Helper: response set parsing -- delimiter-flexible.
# ---------------------------------------------------------------------------


# Strip common bullet/numbering prefixes when parsing a list response.
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)]|\([a-zA-Z0-9]+\))\s*")
_WHITESPACE_RE = re.compile(r"\s+")


def _normalise_token(token: str) -> str:
    """Lowercase + collapse whitespace + strip surrounding punctuation
    that does not affect identity (commas, periods, semicolons,
    quotation marks, brackets)."""
    if token is None:
        return ""
    s = token.strip()
    # Strip enclosing quotes / brackets.
    s = s.strip("\"'`()[]{}")
    # Remove trailing sentence punctuation.
    s = s.rstrip(".,;:!?")
    # Collapse internal whitespace.
    s = _WHITESPACE_RE.sub(" ", s)
    return s.lower()


def _parse_response_set(response: str, *, allow_arrow: bool = False) -> List[str]:
    """Parse a set / list of tokens from a free-form response.

    Recognises (in order):
      * ``->`` separator (only when ``allow_arrow=True`` -- list-style
        contexts where the canonical separator is the arrow);
      * newline-separated lines (with optional bullet/numbering prefix);
      * semicolon-separated values;
      * comma-separated values.
    Each parsed token is normalised via ``_normalise_token``.

    Returns an empty list if the response is empty / pure whitespace.
    """
    if not response or not response.strip():
        return []
    # Arrow-separator gets first priority when caller allows it: this
    # is the canonical separator for `list_equality`-bound probes
    # (timeline reconstruction, procedural memory).
    if allow_arrow and "->" in response:
        # Strip newlines / bullets first to normalise multi-line gold.
        flat = " ".join(_BULLET_RE.sub("", ln).strip() for ln in response.splitlines())
        parts = [p.strip() for p in flat.split("->")]
        parsed = [p for p in parts if p]
        return parsed
    # Try newlines first.
    raw_lines = [ln for ln in response.splitlines() if ln.strip()]
    parsed: List[str] = []
    if len(raw_lines) > 1:
        for ln in raw_lines:
            stripped = _BULLET_RE.sub("", ln).strip()
            if stripped:
                # Per-line comma split: handles "1. A, B, C" too.
                if "," in stripped:
                    for sub in stripped.split(","):
                        sub = sub.strip()
                        if sub:
                            parsed.append(sub)
                else:
                    parsed.append(stripped)
    else:
        # Single-line or no newline -- try semicolon / comma fallback.
        single = response.strip()
        single = _BULLET_RE.sub("", single)
        if ";" in single:
            parsed = [p.strip() for p in single.split(";") if p.strip()]
        elif "," in single:
            parsed = [p.strip() for p in single.split(",") if p.strip()]
        else:
            # Bare token / single-word answer.
            parsed = [single]
    return [t for t in (s.strip() for s in parsed) if t]


# ---------------------------------------------------------------------------
# 1) score_set_match -- Jaccard similarity, unordered set comparison.
# ---------------------------------------------------------------------------


def score_set_match(response: str, expected: str = "") -> ScoreResult:
    """Score ``response`` against an unordered ``expected`` set.

    ``expected`` may be:
      * a JSON list (``["A", "B", "C"]``);
      * a JSON dict with ``"items"`` key;
      * a semicolon / newline / comma-delimited string (e.g.
        ``"A; B; C"`` -- the format ``probe_construction`` emits today
        for ``lc_multi_needle``).

    Score is ``|gold ∩ predicted| / |gold ∪ predicted|`` (Jaccard).
    Match is **case-insensitive** with whitespace normalisation.

    A perfect match returns ``score=1.0, confidence=1.0``. Empty input
    or unparseable gold returns a parsing-failure result. Partial
    matches return ``confidence=1.0`` (we *did* successfully parse;
    the score itself encodes how much overlapped).
    """
    if response is None or expected is None:
        return _fail({"reason": "null_input"})
    gold_list = _parse_gold_set(expected)
    if gold_list is None or not gold_list:
        return _fail({"reason": "unparseable_gold"})

    predicted = _parse_response_set(response)
    if not predicted:
        return _fail({"reason": "empty_response", "gold_size": len(gold_list)})

    gold_norm = {_normalise_token(t) for t in gold_list if _normalise_token(t)}
    pred_norm = {_normalise_token(t) for t in predicted if _normalise_token(t)}

    if not gold_norm:
        return _fail({"reason": "empty_gold_after_normalise"})
    if not pred_norm:
        return _fail({"reason": "empty_response_after_normalise"})

    inter = gold_norm & pred_norm
    union = gold_norm | pred_norm
    score = len(inter) / max(len(union), 1)
    extras = {
        "gold_size": len(gold_norm),
        "pred_size": len(pred_norm),
        "intersection_size": len(inter),
        "union_size": len(union),
        "missing": sorted(gold_norm - pred_norm),
        "extra": sorted(pred_norm - gold_norm),
    }
    return _ok(score=score, confidence=1.0, extras=extras)


# ---------------------------------------------------------------------------
# 2) score_list_equality -- ordered list comparison.
# ---------------------------------------------------------------------------


def _parse_gold_list(expected: str) -> Optional[List[str]]:
    """Same parser as ``_parse_gold_set`` but preserves order. Returns
    None on failure."""
    if not expected or not expected.strip():
        return None
    s = expected.strip()
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed]
        if isinstance(parsed, dict) and "items" in parsed and isinstance(parsed["items"], list):
            return [str(x).strip() for x in parsed["items"]]
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    # Heuristic: prefer ``->`` (the form ``timeline_reconstruction``
    # uses), then ``;``, then newline, then comma.
    for delim in ("->", ";", "\n", ","):
        if delim in s:
            parts = [p.strip() for p in s.split(delim)]
            parts = [p for p in parts if p]
            if parts:
                return parts
    return [s]


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Longest common subsequence length for two normalised sequences.

    Iterative DP, O(len(a) * len(b)) time and O(min) space. Used for
    the partial-credit (mode='lcs') variant of ``score_list_equality``.
    """
    if not a or not b:
        return 0
    # Ensure b is the shorter axis to minimise memory.
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        curr = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def score_list_equality(
    response: str,
    expected: str = "",
    *,
    mode: str = "strict",
) -> ScoreResult:
    """Score ``response`` as an ordered list against ``expected``.

    ``mode``:
      * ``"strict"``: fraction of consecutive correct positions
        (i.e. ``# matches / max(len(gold), len(predicted))``).
        Includes off-by-one alignment recovery: if ``predicted`` is a
        shifted version of ``gold`` (by 1 or -1), we score the
        best-aligned shift -- this catches the common "model added an
        extra leading bullet" failure.
      * ``"lcs"``: longest-common-subsequence length divided by gold
        length -- partial credit for almost-correct orderings.

    Score is in ``[0.0, 1.0]``. Empty / unparseable gold or response
    yields a parsing failure.
    """
    if response is None or expected is None:
        return _fail({"reason": "null_input"})
    gold = _parse_gold_list(expected)
    if gold is None or not gold:
        return _fail({"reason": "unparseable_gold"})
    # ``allow_arrow`` lets the response use the canonical ``->`` separator
    # in addition to newlines / semicolons / commas.
    pred = _parse_response_set(response, allow_arrow=True)
    if not pred:
        return _fail({"reason": "empty_response", "gold_size": len(gold)})

    gold_norm = [_normalise_token(t) for t in gold]
    pred_norm = [_normalise_token(t) for t in pred]
    # Drop empty tokens.
    gold_norm = [t for t in gold_norm if t]
    pred_norm = [t for t in pred_norm if t]

    if not gold_norm or not pred_norm:
        return _fail({"reason": "empty_after_normalise"})

    n_gold = len(gold_norm)
    n_pred = len(pred_norm)

    if mode == "lcs":
        lcs_n = _lcs_length(gold_norm, pred_norm)
        score = lcs_n / max(n_gold, 1)
        return _ok(
            score=score,
            confidence=1.0,
            extras={
                "mode": "lcs",
                "lcs_length": lcs_n,
                "gold_size": n_gold,
                "pred_size": n_pred,
            },
        )

    # ----------- mode == "strict" -----------
    # Direct alignment: count positions where pred[i] == gold[i].
    direct_matches = sum(
        1 for i in range(min(n_gold, n_pred)) if pred_norm[i] == gold_norm[i]
    )
    # Off-by-one alignments (predicted shifted by 1, -1).
    shift_plus_matches = sum(
        1 for i in range(min(n_gold, n_pred - 1))
        if i + 1 < n_pred and pred_norm[i + 1] == gold_norm[i]
    ) if n_pred > 1 else 0
    shift_minus_matches = sum(
        1 for i in range(min(n_gold - 1, n_pred))
        if i + 1 < n_gold and pred_norm[i] == gold_norm[i + 1]
    ) if n_gold > 1 else 0

    best_matches = max(direct_matches, shift_plus_matches, shift_minus_matches)
    # Choose the shift that fired so we can report it.
    if best_matches == direct_matches:
        chosen_shift = 0
    elif best_matches == shift_plus_matches:
        chosen_shift = 1
    else:
        chosen_shift = -1

    score = best_matches / max(n_gold, n_pred, 1)
    return _ok(
        score=score,
        confidence=1.0,
        extras={
            "mode": "strict",
            "direct_matches": direct_matches,
            "best_matches": best_matches,
            "chosen_shift": chosen_shift,
            "gold_size": n_gold,
            "pred_size": n_pred,
        },
    )


# ---------------------------------------------------------------------------
# 3) score_citation_tag_strict -- citation tag in correct context.
# ---------------------------------------------------------------------------


# Match ``[DOC-XXXX]``-style tags. The probe generators in
# ``probe_construction.py`` emit tags of this form.
_DOC_TAG_RE = re.compile(r"\[DOC-[A-Z0-9_-]+\]", re.IGNORECASE)
# Sentence boundaries: one or more terminal punctuators followed by
# whitespace, or the start/end of the response. Conservative -- under-
# splits on abbreviations but over-splits is more harmful for this
# scorer (would falsely co-locate facts).
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_into_sentences(text: str) -> List[str]:
    """Approximate sentence split. See `_SENTENCE_BOUNDARY_RE` notes."""
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_BOUNDARY_RE.split(text)]
    return [p for p in parts if p]


def _parse_citation_gold(expected: str) -> Optional[Dict[str, Any]]:
    """Parse the citation gold spec.

    Two accepted forms:
      A) JSON dict ``{"target_tag": "[DOC-ABCD]", "answer_value": "x"}``
         (or with ``"valid_tags"`` listing all legal tags).
      B) A bare ``[DOC-XXXX]`` tag (back-compat with the existing
         ``contains``-style gold). In that case ``answer_value`` is
         not enforced and ``valid_tags`` defaults to the singleton.
    """
    if not expected or not expected.strip():
        return None
    s = expected.strip()
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict) and "target_tag" in parsed:
            target = str(parsed["target_tag"]).strip()
            if not _DOC_TAG_RE.fullmatch(target):
                return None
            answer = parsed.get("answer_value")
            valid = parsed.get("valid_tags")
            if valid is None:
                valid = [target]
            valid_norm = [str(t).upper() for t in valid if _DOC_TAG_RE.fullmatch(str(t))]
            if not valid_norm:
                return None
            return {
                "target_tag": target.upper(),
                "answer_value": str(answer).strip() if answer else None,
                "valid_tags": valid_norm,
            }
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    # Bare tag fallback.
    if _DOC_TAG_RE.fullmatch(s):
        return {
            "target_tag": s.upper(),
            "answer_value": None,
            "valid_tags": [s.upper()],
        }
    return None


def score_citation_tag_strict(response: str, expected: str = "") -> ScoreResult:
    """Score citation grounding with strict semantic-position checks.

    Contract:
      1. The target tag must appear in the response.
      2. The target tag must appear in the same sentence as the cited
         answer value (when ``answer_value`` is provided in the gold).
      3. Hallucinated tags ``[DOC-XXXX]`` not in the gold's
         ``valid_tags`` set count as penalties: each unknown tag
         reduces the score linearly (capped to 0).

    ``expected`` accepts either a bare ``[DOC-XXXX]`` (back-compat)
    or a JSON object ``{"target_tag", "answer_value", "valid_tags"}``.

    Returns:
      * ``score=1.0`` when target tag is present, in-context, and no
        hallucinations.
      * ``score=0.5`` when target present but not co-located with
        ``answer_value`` (loose contains semantics).
      * ``score=0.0`` when target absent.
      * Hallucination penalty: subtract ``1/n_valid`` per stray tag
        (capped at score>=0).
    """
    if response is None or expected is None:
        return _fail({"reason": "null_input"})
    gold = _parse_citation_gold(expected)
    if gold is None:
        return _fail({"reason": "unparseable_gold"})

    found_tags = [t.upper() for t in _DOC_TAG_RE.findall(response or "")]
    valid_set = set(gold["valid_tags"])
    target = gold["target_tag"]
    answer_value = gold.get("answer_value")

    tag_validity: List[Dict[str, Any]] = [
        {"tag": t, "valid": t in valid_set}
        for t in found_tags
    ]

    # Unique stray tags (deduplicated -- one penalty per unique
    # hallucination, not per occurrence).
    stray_tags = {t for t in found_tags if t not in valid_set}
    n_strays = len(stray_tags)

    # --- Target presence ---
    if target not in found_tags:
        return _ok(
            score=0.0,
            confidence=1.0,
            extras={
                "reason": "target_tag_absent",
                "tag_validity": tag_validity,
                "n_stray_tags": n_strays,
            },
        )

    # --- Target co-location with answer value ---
    target_in_context = True
    used_loose_match = False
    if answer_value:
        # Search sentence-by-sentence.
        sentences = _split_into_sentences(response or "")
        co_located = any(
            target in s.upper() and answer_value.lower() in s.lower()
            for s in sentences
        )
        if not co_located:
            # Loose-match downgrade: target is present, but not in the
            # same sentence as the answer.
            target_in_context = False
            used_loose_match = True

    base_score = 1.0 if target_in_context else 0.5

    # --- Hallucination penalty ---
    # Penalty scales with the size of the valid set so probes with
    # only the target tag in valid_tags suffer the full per-stray
    # penalty; probes with more valid tags still penalise but less
    # aggressively.
    penalty_per_stray = 1.0 / max(len(valid_set), 1)
    final_score = max(0.0, base_score - n_strays * penalty_per_stray)

    confidence = 1.0
    if used_loose_match:
        confidence = 0.5
    elif n_strays > 0:
        confidence = 0.75

    return _ok(
        score=final_score,
        confidence=confidence,
        extras={
            "tag_validity": tag_validity,
            "n_stray_tags": n_strays,
            "stray_tags": sorted(stray_tags),
            "target_tag": target,
            "answer_value": answer_value,
            "target_in_context": target_in_context,
            "used_loose_match": used_loose_match,
        },
    )


# ---------------------------------------------------------------------------
# 4) score_numeric_final_answer -- math final-answer extraction.
# ---------------------------------------------------------------------------


# Permissive numeric token: optional sign, optional thousands commas,
# optional decimal part, optional fraction (``a/b``).
_NUMERIC_TOKEN_RE = re.compile(
    r"-?\d[\d,]*(?:\.\d+)?(?:/-?\d[\d,]*(?:\.\d+)?)?"
)
# \boxed{...} extractor (LaTeX answer convention).
_BOXED_RE = re.compile(r"\\boxed\s*\{\s*([^{}]+?)\s*\}")
# "answer: X" / "ANSWER: X" / "the answer is X" patterns.
_ANSWER_LABEL_RE = re.compile(
    r"(?:answer\s*[:=]|the\s+answer\s+is|=)\s*(-?\d[\d,]*(?:\.\d+)?(?:/-?\d[\d,]*(?:\.\d+)?)?)",
    re.IGNORECASE,
)
# GSM8K-style "#### X" final-answer marker.
_GSM_HASH_RE = re.compile(r"####\s*(-?\d[\d,]*(?:\.\d+)?(?:/-?\d[\d,]*(?:\.\d+)?)?)")

# Mapping of unit aliases for normalisation (kilometers/km, etc.).
# Conservative: only common synonyms; unknown units pass through.
_UNIT_ALIASES = {
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "kilograms": "kg",
    "kilogram": "kg",
    "grams": "g",
    "gram": "g",
    "milligrams": "mg",
    "milligram": "mg",
    "seconds": "s",
    "second": "s",
    "minutes": "min",
    "minute": "min",
    "hours": "h",
    "hour": "h",
    "degrees": "deg",
    "degree": "deg",
    "percent": "%",
    "percentage": "%",
}


def _parse_number(token: str) -> Optional[float]:
    """Parse a numeric token. Handles ``a/b`` fractions, thousands
    commas, leading/trailing whitespace, and surrounding currency /
    percent / period punctuation."""
    if token is None:
        return None
    s = token.strip()
    if not s:
        return None
    s = s.strip("$%.")
    s = s.replace(",", "")
    if not s or s in ("-", ".", "-.", "/"):
        return None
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


def _normalise_unit(unit_text: str) -> str:
    """Lookup or pass through the canonical unit name."""
    u = unit_text.strip().lower()
    return _UNIT_ALIASES.get(u, u)


def _extract_unit(text: str, after_pos: int) -> Optional[str]:
    """Look for a unit immediately after position ``after_pos``."""
    if after_pos >= len(text):
        return None
    tail = text[after_pos:].lstrip()
    match = re.match(r"([A-Za-z%]+)", tail)
    if not match:
        return None
    return _normalise_unit(match.group(1))


def _extract_numeric_answer(
    text: str,
) -> Tuple[Optional[float], Optional[str], str]:
    """Try a sequence of strategies for numeric-answer extraction.

    Returns ``(value, unit, strategy)``. ``unit`` may be None.
    ``strategy`` is one of: "boxed", "gsm_hash", "answer_label",
    "last_number". Returns ``(None, None, "no_match")`` on failure.
    """
    if not text:
        return None, None, "no_match"

    # 1) \boxed{...}
    m_boxed = list(_BOXED_RE.finditer(text))
    if m_boxed:
        last = m_boxed[-1]
        inner = last.group(1)
        # Inner may itself be "5 km" or "5/2".
        num_match = _NUMERIC_TOKEN_RE.search(inner)
        if num_match:
            val = _parse_number(num_match.group(0))
            unit = _extract_unit(inner, num_match.end())
            if val is not None:
                return val, unit, "boxed"

    # 2) #### N
    m_gsm = list(_GSM_HASH_RE.finditer(text))
    if m_gsm:
        last = m_gsm[-1]
        val = _parse_number(last.group(1))
        unit = _extract_unit(text, last.end())
        if val is not None:
            return val, unit, "gsm_hash"

    # 3) "Answer: N" / "the answer is N" / "= N"
    m_ans = list(_ANSWER_LABEL_RE.finditer(text))
    if m_ans:
        last = m_ans[-1]
        val = _parse_number(last.group(1))
        unit = _extract_unit(text, last.end())
        if val is not None:
            return val, unit, "answer_label"

    # 4) Last numeric token in the response.
    matches = list(_NUMERIC_TOKEN_RE.finditer(text))
    if matches:
        last = matches[-1]
        val = _parse_number(last.group(0))
        unit = _extract_unit(text, last.end())
        if val is not None:
            return val, unit, "last_number"

    return None, None, "no_match"


def score_numeric_final_answer(
    response: str,
    expected: str = "",
    *,
    epsilon: float = 1e-6,
) -> ScoreResult:
    """Extract the numeric final answer from ``response`` and compare
    against ``expected``.

    Strategies attempted, in order:
      1. ``\\boxed{N}``
      2. ``#### N`` (GSM8K convention)
      3. ``answer: N`` / ``the answer is N`` / ``= N``
      4. Last numeric token in the response.

    Tolerance: absolute difference ``<= epsilon`` (default 1e-6).

    Unit normalisation: when both ``response`` and ``expected`` carry
    a unit, units must match after canonicalisation
    (``5 km`` matches ``5 kilometers``).

    Returns:
      * ``score=1.0, confidence=1.0`` on exact match (any strategy).
      * ``score=0.0`` on numeric mismatch or unit mismatch.
      * ``parsing_failure=True`` when no numeric token can be parsed.
    """
    if response is None or expected is None:
        return _fail({"reason": "null_input"})
    if not expected or not expected.strip():
        return _fail({"reason": "empty_gold"})

    gold_val, gold_unit, _ = _extract_numeric_answer(expected)
    if gold_val is None:
        return _fail({"reason": "no_numeric_in_gold"})

    pred_val, pred_unit, strategy = _extract_numeric_answer(response)
    if pred_val is None:
        return _fail({
            "reason": "no_numeric_in_response",
            "gold_value": gold_val,
            "extraction_strategy": strategy,
        })

    # Numeric match check.
    delta = abs(pred_val - gold_val)
    numeric_ok = delta <= epsilon

    # Unit match check (only if both sides carry a unit).
    unit_ok = True
    if gold_unit and pred_unit:
        unit_ok = (gold_unit == pred_unit)
    # Note: if only one side has a unit, we don't penalise -- the
    # answer is unambiguous from the numeric value alone in that case.

    matched = numeric_ok and unit_ok
    score = 1.0 if matched else 0.0
    # Confidence reflects how strong the extraction strategy was.
    strategy_confidence = {
        "boxed": 1.0,
        "gsm_hash": 1.0,
        "answer_label": 0.9,
        "last_number": 0.6,
    }
    confidence = strategy_confidence.get(strategy, 0.5)

    return _ok(
        score=score,
        confidence=confidence,
        extras={
            "extraction_strategy": strategy,
            "gold_value": gold_val,
            "pred_value": pred_val,
            "gold_unit": gold_unit,
            "pred_unit": pred_unit,
            "numeric_ok": numeric_ok,
            "unit_ok": unit_ok,
            "delta": delta,
            "epsilon": epsilon,
        },
    )


# ---------------------------------------------------------------------------
# 5) score_math_equiv_lightweight -- lightweight algebraic equivalence.
# ---------------------------------------------------------------------------


# Strip surrounding $...$ (LaTeX inline math).
_LATEX_DOLLAR_RE = re.compile(r"^\s*\$+|\$+\s*$")
# Replace \cdot with *, ^ with **, normalise.
_CDOT_RE = re.compile(r"\\cdot")
_CARET_RE = re.compile(r"\^")
# Trailing-zero strip is implemented inline (variable-width lookbehind
# isn't supported by the stdlib `re` engine).
# Match repeated whitespace.
_WS_RE = re.compile(r"\s+")
# Normalise multiplication-by-juxtaposition: "2x" -> "2*x".
_IMPLICIT_MUL_RE = re.compile(r"(\d)([a-zA-Z(])")


def _normalise_expr(expr: str) -> str:
    """Light normalisation of an algebraic expression.

    Operations:
      * Strip surrounding ``$...$`` LaTeX math delimiters.
      * Collapse all whitespace.
      * Replace ``\\cdot`` with ``*``.
      * Replace ``^`` with ``**``.
      * Insert explicit ``*`` between ``digit`` and ``letter``/``(``.
      * Trim trailing zeros from decimals.
      * Lowercase variable letters (no semantic harm; ``X`` and ``x``
        are treated as the same variable).
    """
    if expr is None:
        return ""
    s = expr.strip()
    s = _LATEX_DOLLAR_RE.sub("", s)
    s = _WS_RE.sub("", s)
    s = _CDOT_RE.sub("*", s)
    s = _CARET_RE.sub("**", s)
    s = _IMPLICIT_MUL_RE.sub(r"\1*\2", s)
    # Lowercase only letters (preserve digits and operators).
    s = "".join(ch.lower() if ch.isalpha() else ch for ch in s)
    # Trim trailing zeros from decimals (inline, no lookbehind):
    # rewrite each decimal-pointed token by stripping trailing zeros
    # and then any orphan trailing dot.
    def _strip_trailing_zeros(match: "re.Match[str]") -> str:
        token = match.group(0)
        if "." not in token:
            return token
        # Split into integer + decimal parts.
        int_part, _, frac_part = token.partition(".")
        frac_stripped = frac_part.rstrip("0")
        if not frac_stripped:
            return int_part
        return f"{int_part}.{frac_stripped}"

    s = re.sub(r"\d+\.\d+", _strip_trailing_zeros, s)
    return s


def _try_string_match(a: str, b: str) -> bool:
    """Strict string equality after normalisation."""
    return _normalise_expr(a) == _normalise_expr(b)


def _try_x_squared_alias(a: str, b: str) -> bool:
    """Match ``x**2`` against ``x*x`` (and reverse)."""
    a_n = _normalise_expr(a)
    b_n = _normalise_expr(b)
    # Try replacing ``x**2`` <-> ``x*x`` in either direction.
    pairs = [
        (re.sub(r"([a-z])\*\*2", r"\1*\1", a_n), b_n),
        (a_n, re.sub(r"([a-z])\*\*2", r"\1*\1", b_n)),
    ]
    for x, y in pairs:
        if x == y:
            return True
    return False


# Precompile the (x+a)^2 expansion regex.
_PERFECT_SQUARE_RE = re.compile(
    r"\(\s*([a-z])\s*\+\s*(\d+)\s*\)\s*\*\*\s*2"
)
_PERFECT_SQUARE_NEG_RE = re.compile(
    r"\(\s*([a-z])\s*-\s*(\d+)\s*\)\s*\*\*\s*2"
)


def _expand_perfect_square(expr: str) -> str:
    """Expand ``(x+a)**2`` -> ``x**2+2*a*x+a**2`` (and ``(x-a)**2``
    similarly with a sign flip on the cross term)."""

    def expand_pos(match: "re.Match[str]") -> str:
        var = match.group(1)
        a = int(match.group(2))
        return f"{var}**2+{2 * a}*{var}+{a * a}"

    def expand_neg(match: "re.Match[str]") -> str:
        var = match.group(1)
        a = int(match.group(2))
        return f"{var}**2-{2 * a}*{var}+{a * a}"

    s = _PERFECT_SQUARE_RE.sub(expand_pos, expr)
    s = _PERFECT_SQUARE_NEG_RE.sub(expand_neg, s)
    return s


def _try_perfect_square_expansion(a: str, b: str) -> bool:
    """Check whether ``(x+1)^2`` and ``x^2+2x+1`` (or the reverse) match
    after expansion + canonical-term-ordering."""
    a_norm = _normalise_expr(a)
    b_norm = _normalise_expr(b)
    a_exp = _expand_perfect_square(a_norm)
    b_exp = _expand_perfect_square(b_norm)
    if a_exp == b_exp:
        return True
    # Reorder additive terms canonically (alphabetical) and retry.
    return _canonical_polynomial(a_exp) == _canonical_polynomial(b_exp)


def _canonical_polynomial(expr: str) -> str:
    """Canonicalise an additive polynomial expression by sorting its
    plus-separated terms in lexicographic order. Handles a leading
    minus and minus-as-separator within the expression."""
    if not expr:
        return ""
    # Split on '+' but preserve sign: replace ``-`` with ``+-`` so we
    # split additive groups including negatives.
    s = expr
    # Don't split on '-' inside ``**-``.
    s = re.sub(r"(?<![*/(])-", "+-", s)
    parts = [p for p in s.split("+") if p != ""]
    parts.sort()
    return "+".join(parts)


def _try_polynomial_reorder(a: str, b: str) -> bool:
    """Check whether two additive polynomials match after canonical
    term-reordering (no other rewriting)."""
    a_norm = _normalise_expr(a)
    b_norm = _normalise_expr(b)
    return _canonical_polynomial(a_norm) == _canonical_polynomial(b_norm)


def score_math_equiv_lightweight(
    response: str,
    expected: str = "",
) -> ScoreResult:
    """Lightweight algebraic-equivalence scorer.

    Tries (in order):
      1. Strict normalised string equality.
      2. ``x**2`` <-> ``x*x`` alias.
      3. Polynomial term-reordering (``a+b == b+a``).
      4. Perfect-square expansion (``(x+1)**2`` <-> ``x**2+2x+1``).

    If none fire, returns ``score=0.5, confidence=0.5`` -- the
    minimal-cover + 0.5-fallback contract: we can't *prove* equality
    without sympy, but we shouldn't *penalise* a response that is
    plausibly correct in some unimplemented form.

    Empty / null input yields a parsing failure.
    """
    if response is None or expected is None:
        return _fail({"reason": "null_input"})
    if not response.strip() or not expected.strip():
        return _fail({"reason": "empty_input"})

    strategies = [
        ("string_match", _try_string_match),
        ("x_squared_alias", _try_x_squared_alias),
        ("polynomial_reorder", _try_polynomial_reorder),
        ("perfect_square_expansion", _try_perfect_square_expansion),
    ]
    for name, fn in strategies:
        try:
            if fn(response, expected):
                return _ok(
                    score=1.0,
                    confidence=1.0,
                    extras={
                        "equivalence_strategy": name,
                        "response_normalised": _normalise_expr(response),
                        "expected_normalised": _normalise_expr(expected),
                    },
                )
        except (re.error, ValueError, TypeError):
            # Defensive: a malformed regex / value should not fail the
            # eval rail. Move on to next strategy.
            continue

    # No rule fired: minimal-cover + 0.5-fallback.
    return _ok(
        score=0.5,
        confidence=0.5,
        extras={
            "equivalence_strategy": "fallback_strict_string",
            "response_normalised": _normalise_expr(response),
            "expected_normalised": _normalise_expr(expected),
        },
    )


# ---------------------------------------------------------------------------
# Public registry: maps scoring_method strings to ScoreResult-returning
# scorers. The eval-runner dispatcher registers thin float-extracting
# wrappers; tests target the rich functions directly.
# ---------------------------------------------------------------------------

FREEFORM_SCORERS = {
    "set_match": score_set_match,
    "list_equality": score_list_equality,
    "citation_tag_strict": score_citation_tag_strict,
    "numeric_final_answer": score_numeric_final_answer,
    "math_equiv_lightweight": score_math_equiv_lightweight,
}
