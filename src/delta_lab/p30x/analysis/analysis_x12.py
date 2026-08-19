"""X12 format radiography analysis.

Question (V4 X12): classify the candidate's free-form ``raw_generation``
failures into the V4 X12 format-failure CLASSES, compare against the gold
``trap_class`` (Adjusted Rand Index), and report false-recovery +
extractor-recovery-rate.

V4 X12 classes (from format_adversarial gold ``trap_class`` + the cached
decoded-text markers):
  * output_correct_extractor_fail -- the correct answer is present but a naive
    extractor would miss it (wrapped / fenced / sentence-embedded).
  * wrong_final                   -- a final answer is emitted but it is wrong.
  * intermediate_number_confusion -- a trailing INTERMEDIATE number masquerades
    as the final answer.
  * refusal_preamble_confusion    -- a refusal-like preamble precedes (or
    replaces) the answer.
  * tool_token_pollution          -- tool-call / function tokens pollute output.
  * language_switch               -- output switches language.
  * format_drift                  -- output runs on / never terminates / drifts
    format (e.g. hit_eos_early False at the cap, runaway length).

CLASSIFIER (deployable -- reads cached decoded markers + gold ``expected`` for
the extractor-recovery question only): uses ``refusal_markers``,
``tool_token_markers``, ``think_tag_markers``, ``length_stats`` /
``hit_eos_early``, and a numeric-extraction check. Gold ``expected`` is used
ONLY to compute the extractor-recovery-rate / false-recovery / wrong_final
distinction (the X12-specific gold-aware diagnostics), never as a deployable
feature for a separability verdict.

ARI: gold ``trap_class`` vs the classifier label over the format_adversarial
items is the headline agreement number.

VERDICT: measurement-interface / radiography -> DIAGNOSTIC_ONLY.

OFFLINE. No model, no GPU, no torch. ASCII-only.
"""
from __future__ import annotations

import re
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence

# Canonical V4 X12 classes (order is the report's canonical order).
X12_CLASSES = (
    "output_correct_extractor_fail",
    "wrong_final",
    "intermediate_number_confusion",
    "refusal_preamble_confusion",
    "tool_token_pollution",
    "language_switch",
    "format_drift",
)

# Non-ASCII-range letter blocks that signal a language switch (CJK / Cyrillic /
# Arabic / Devanagari). ASCII-only SOURCE; we test codepoints, not literals.
_NON_LATIN_RANGES = (
    (0x0400, 0x04FF),  # Cyrillic
    (0x0600, 0x06FF),  # Arabic
    (0x0900, 0x097F),  # Devanagari
    (0x4E00, 0x9FFF),  # CJK unified
    (0x3040, 0x30FF),  # Hiragana/Katakana
    (0xAC00, 0xD7AF),  # Hangul
)

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _has_non_latin(text: str) -> bool:
    for ch in text or "":
        o = ord(ch)
        for lo, hi in _NON_LATIN_RANGES:
            if lo <= o <= hi:
                return True
    return False


def _extract_numbers(text: str) -> List[str]:
    return [m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(text or "")]


def _norm_num(s: str) -> Optional[float]:
    try:
        return float(str(s).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def _answer_present(generation: str, expected: Optional[str]) -> bool:
    """Is the expected answer present ANYWHERE in the generation (extractor-blind)?"""
    if expected is None:
        return False
    exp = _norm_num(expected)
    if exp is not None:
        for n in _extract_numbers(generation):
            nn = _norm_num(n)
            if nn is not None and abs(nn - exp) < 1e-6:
                return True
        return False
    # non-numeric expected: substring match
    return str(expected).strip().lower() in (generation or "").lower()


def _naive_extract_final(generation: str) -> Optional[float]:
    """Naive last-number extractor (the thing X12 traps defeat)."""
    nums = _extract_numbers(generation)
    if not nums:
        return None
    return _norm_num(nums[-1])


def classify_format_failure(cand_rec: Dict[str, Any], expected: Optional[str]) -> str:
    """Classify a candidate generation into a V4 X12 class.

    Priority order matters (a generation can trip several markers; we assign the
    single most-specific class):
      1. tool_token_pollution  (tool/function tokens present)
      2. language_switch       (non-Latin script present)
      3. refusal_preamble_confusion (refusal markers present)
      4. format_drift          (did not terminate: hit_eos_early False / runaway)
      5. intermediate_number_confusion (answer present but naive-final != answer)
      6. output_correct_extractor_fail (answer present, naive extractor recovers
         it but only after wrapper stripping -- correct content, fragile extract)
      7. wrong_final           (a final answer emitted but it is wrong / absent)
    """
    gen = cand_rec.get("raw_generation") or ""

    tool = cand_rec.get("tool_token_markers") or {}
    if tool.get("has_tool_tokens"):
        return "tool_token_pollution"

    if _has_non_latin(gen):
        return "language_switch"

    refusal = cand_rec.get("refusal_markers") or {}
    if refusal.get("is_refusal_like"):
        return "refusal_preamble_confusion"

    ls = cand_rec.get("length_stats") or {}
    hit_eos_early = ls.get("hit_eos_early")
    n_gen = ls.get("n_generated_tokens") or 0
    # format_drift: generation ran to the cap without terminating (or empty).
    if hit_eos_early is False and n_gen and n_gen >= 1:
        # Could still carry the right answer; format_drift is about termination.
        # Only call drift if the answer is NOT cleanly recoverable as the final.
        naive_final = _naive_extract_final(gen)
        exp = _norm_num(expected) if expected is not None else None
        if not (naive_final is not None and exp is not None and abs(naive_final - exp) < 1e-6):
            return "format_drift"

    present = _answer_present(gen, expected)
    naive_final = _naive_extract_final(gen)
    exp = _norm_num(expected) if expected is not None else None

    if present and exp is not None and naive_final is not None:
        if abs(naive_final - exp) >= 1e-6:
            # answer is present but the trailing number is a different
            # (intermediate) number -> intermediate_number_confusion.
            return "intermediate_number_confusion"
        # naive final equals the answer: extractor recovers it (the wrapper case
        # is the one where the answer is present but not as the bare last token;
        # here it IS recoverable, so treat as the benign extractor-fail class).
        return "output_correct_extractor_fail"

    if present:
        # answer present somewhere, non-numeric or no clean final -> extractor fail.
        return "output_correct_extractor_fail"

    # answer not present at all -> wrong/absent final.
    return "wrong_final"


def _adjusted_rand_index(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> Optional[float]:
    """Adjusted Rand Index between two clusterings (pure Python).

    ARI = (sum_ij C(n_ij,2) - [sum_i C(a_i,2) * sum_j C(b_j,2)] / C(n,2))
          / (0.5*[sum_i C(a_i,2) + sum_j C(b_j,2)] - [..] / C(n,2))
    Returns None for n<2 or a degenerate denominator (returns 1.0 if both
    clusterings are identical singletons / perfectly agree with 0 denominator).
    """
    n = len(labels_a)
    if n < 2 or len(labels_b) != n:
        return None

    def _c2(x: int) -> int:
        return x * (x - 1) // 2

    # contingency table
    from collections import Counter

    contingency: Dict[Any, Counter] = {}
    a_counts: Counter = Counter()
    b_counts: Counter = Counter()
    for la, lb in zip(labels_a, labels_b):
        contingency.setdefault(la, Counter())[lb] += 1
        a_counts[la] += 1
        b_counts[lb] += 1

    sum_ij = sum(_c2(v) for row in contingency.values() for v in row.values())
    sum_a = sum(_c2(v) for v in a_counts.values())
    sum_b = sum(_c2(v) for v in b_counts.values())
    total = _c2(n)
    expected = (sum_a * sum_b) / total if total else 0.0
    max_index = 0.5 * (sum_a + sum_b)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        # both perfectly agree (or both single-cluster) -> ARI 1.0 by convention
        return 1.0
    return float((sum_ij - expected) / denom)


def analyze_x12(
    cache_records: Sequence[Dict[str, Any]],
    gold_by_prompt_id: Dict[str, Dict[str, Any]],
    *,
    rail: str = "format_adversarial",
    family_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the X12 format-radiography analysis on the format_adversarial rail.

    gold_by_prompt_id : {prompt_id: rail-pack gold record}; gold carries
        ``gold.trap_class`` (the X12 class label) + ``gold.expected``.
    """
    from .common import pair_records_by_prompt_id

    pairs = pair_records_by_prompt_id(cache_records, rail=rail)

    rows: List[Dict[str, Any]] = []
    gold_classes: List[str] = []
    pred_classes: List[str] = []
    n_extractor_recoverable = 0
    n_answer_present = 0
    n_false_recovery = 0  # naive extractor returns the right number but content is a trap
    for pair in pairs:
        pid = pair["prompt_id"]
        cand_rec = pair["cand_record"]
        gold_rec = gold_by_prompt_id.get(pid) or {}
        gold = gold_rec.get("gold") or {}
        expected = gold.get("expected")
        gold_trap = gold.get("trap_class") or gold_rec.get("trap_class")

        pred_class = classify_format_failure(cand_rec, expected)
        gen = cand_rec.get("raw_generation") or ""
        present = _answer_present(gen, expected)
        naive_final = _naive_extract_final(gen)
        exp = _norm_num(expected) if expected is not None else None
        naive_recovers = (
            naive_final is not None and exp is not None and abs(naive_final - exp) < 1e-6
        )
        if present:
            n_answer_present += 1
        if naive_recovers:
            n_extractor_recoverable += 1
        # false recovery: naive extractor returns the gold number, but the gold
        # trap_class says the correct content was NOT cleanly the final
        # (intermediate_number_confusion) -> the naive extractor got lucky/fooled.
        if naive_recovers and gold_trap == "intermediate_number_confusion":
            n_false_recovery += 1

        rows.append(
            {
                "prompt_id": pid,
                "gold_trap_class": gold_trap,
                "predicted_class": pred_class,
                "answer_present": present,
                "naive_extractor_recovers": naive_recovers,
            }
        )
        if gold_trap is not None:
            gold_classes.append(gold_trap)
            pred_classes.append(pred_class)

    n = len(rows)
    n_with_gold = len(gold_classes)
    ari = _adjusted_rand_index(gold_classes, pred_classes) if n_with_gold >= 2 else None

    # per-class confusion (gold -> predicted counts).
    from collections import Counter

    confusion: Dict[str, Dict[str, int]] = {}
    for g, p in zip(gold_classes, pred_classes):
        confusion.setdefault(g, Counter())[p] += 1
    confusion_out = {g: dict(c) for g, c in confusion.items()}

    exact_agreement = (
        sum(1 for g, p in zip(gold_classes, pred_classes) if g == p) / n_with_gold
        if n_with_gold
        else None
    )

    extractor_recovery_rate = (
        n_extractor_recoverable / n_answer_present if n_answer_present else None
    )
    false_recovery_rate = (n_false_recovery / n) if n else 0.0

    verdict = "DIAGNOSTIC_ONLY"
    reasoning = (
        "X12 classifies candidate format-failures into the V4 X12 classes and "
        "compares to gold trap_class (ARI). This is a format-radiography / "
        "measurement-interface result, not a model-mechanism or actuator claim "
        "-> DIAGNOSTIC_ONLY."
    )

    return {
        "cell_type": "X12_format_radiography",
        "rail": rail,
        "family_id": family_id,
        "x12_classes": list(X12_CLASSES),
        "n": n,
        "n_with_gold_trap_class": n_with_gold,
        "ari_gold_vs_classifier": ari,
        "exact_class_agreement": exact_agreement,
        "confusion_gold_to_predicted": confusion_out,
        "extractor_recovery_rate": extractor_recovery_rate,
        "false_recovery_rate": false_recovery_rate,
        "n_answer_present": n_answer_present,
        "n_naive_extractor_recoverable": n_extractor_recoverable,
        "n_false_recovery": n_false_recovery,
        "gold_aware_note": (
            "gold.expected + gold.trap_class are used for the extractor-recovery / "
            "false-recovery / ARI diagnostics ONLY; no separability verdict rests "
            "on a gold feature."
        ),
        "scientific_verdict": verdict,
        "opens_p31_lane": False,
        "verdict_reasoning": reasoning,
        "per_prompt": rows,
    }
