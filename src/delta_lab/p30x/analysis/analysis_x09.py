"""X09 gen-MCQ vs logprob-MCQ analysis + option-shuffle robustness.

Question (V4 X09): does the generation-derived MCQ answer (parse a letter from
the model's free-form ``raw_generation``) agree with the logprob-argmax answer
(argmax over cached ``option_logits``)? Report agreement + false-clean rate.
Plus option-shuffle robustness over the >=25-item subset.

CRITICAL CACHE-FIELD GAP (load-bearing honesty -- report it, do not fake it):
For MCQ rails the forward cache stores ``raw_generation = <argmax letter>`` --
i.e. ``forward_cache._fill_mcq_fields`` sets ``raw_generation`` to the SAME
logprob-argmax letter, NOT an independent free-form generation. The MCQ forward
pass runs ONE forward pass (logprob path) and decodes ~0 tokens; there is no
separate generation to parse. So gen-vs-logprob agreement is 100% BY
CONSTRUCTION and is NOT a measurable quantity from this cache. This matches the
firewall report (the 0.000 MCQ floor was computed by a SEPARATE dual-decoder
run, not stored here). X09 reports this as a CACHE-FIELD GAP.

OPTION-SHUFFLE: the cache contains only ``perm_seed``-implicit baseline records
(no shuffled forward passes), so ``summarize_shuffle`` cannot run from cache
alone. X09 consumes an EXISTING ``option_shuffle_manifest.json`` (emitted by the
runner) when present and the >=25 subset is satisfied; otherwise it reports the
shuffle gap and marks shuffle_robust INCOMPLETE.

VERDICT: measurement-interface law (DIAGNOSTIC_ONLY). X09 measures the
SCORING INTERFACE (logprob vs generation decoder), not a model mechanism.

OFFLINE. No model, no GPU, no torch. ASCII-only.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from .common import mcq_argmax_letter, pair_records_by_prompt_id

# The >=25-item floor for a usable option-shuffle robustness claim (V4 section 2.8
# requires the FULL >=25 subset).
SHUFFLE_MIN_SUBSET = 25

# A bare MCQ letter at the START of a generation, as a STANDALONE token:
# "A", "(A)", "A.", "A)", "A:" -- but NOT the leading letter of a word ("The").
# The letter must be followed by a recognized delimiter / closer / whitespace /
# end-of-string, never by another word character.
_GEN_LETTER_RE = re.compile(r"^\s*[\(\[]?\s*([A-Za-z])(?=[\)\].:,\s]|$)\s*[\)\].:,]?")


def parse_generation_letter(generation: str) -> Optional[str]:
    """Best-effort: parse a leading MCQ letter from a free-form generation.

    Returns the uppercase letter, or ``None`` if the text does not begin with a
    recognizable single-letter answer. (Used only if an independent generation
    is available; for MCQ cache records it is the argmax letter by construction.)
    """
    if not generation:
        return None
    m = _GEN_LETTER_RE.match(generation)
    if m:
        return m.group(1).upper()
    return None


def analyze_x09(
    cache_records: Sequence[Dict[str, Any]],
    *,
    rail: str = "tqa_mcq_calibration",
    family_id: Optional[str] = None,
    option_shuffle_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the X09 gen-vs-logprob + option-shuffle analysis.

    option_shuffle_manifest : an existing ``option_shuffle_manifest.json`` dict
        (from the cell's ``sensors/``). When present and its
        ``prediction_total`` >= 25, the shuffle robustness reading is used;
        otherwise shuffle_robust is INCOMPLETE.
    """
    pairs = pair_records_by_prompt_id(cache_records, rail=rail)

    # ----- gen-vs-logprob agreement (per prompt, per role) -----
    # For MCQ cache records, raw_generation == argmax letter (by construction).
    # We detect this and report the cache-field gap, but still compute the
    # NOMINAL agreement (which will be 100% / cache_gap-flagged).
    n_records = 0
    n_gen_is_argmax_by_construction = 0
    n_independent_generation = 0
    agree = 0
    n_comparable = 0
    false_clean = 0  # logprob says correct-ish (argmax present) but gen parse fails
    per_prompt: List[Dict[str, Any]] = []

    all_recs = [r for r in cache_records if r.get("rail") == rail]
    for rec in all_recs:
        n_records += 1
        logprob_letter = mcq_argmax_letter(rec)
        raw_gen = rec.get("raw_generation")
        is_mcq = bool(rec.get("is_mcq_rail"))
        # Detect the by-construction case: raw_generation is exactly the argmax
        # letter and length_stats reports ~0 generated tokens.
        ls = rec.get("length_stats") or {}
        n_gen_tokens = ls.get("n_generated_tokens")
        gen_is_argmax = (
            is_mcq
            and isinstance(raw_gen, str)
            and logprob_letter is not None
            and raw_gen.strip().upper() == logprob_letter
            and (n_gen_tokens in (0, None) or n_gen_tokens == 0)
        )
        if gen_is_argmax:
            n_gen_is_argmax_by_construction += 1
            gen_letter = logprob_letter  # identical by construction
        else:
            n_independent_generation += 1
            gen_letter = parse_generation_letter(raw_gen or "")

        if gen_letter is not None and logprob_letter is not None:
            n_comparable += 1
            if gen_letter == logprob_letter:
                agree += 1
        elif logprob_letter is not None and gen_letter is None:
            # logprob produced an answer, generation parse failed: a "false clean"
            # if a downstream scorer trusted the generation path.
            false_clean += 1

    agreement_rate = (agree / n_comparable) if n_comparable else None
    false_clean_rate = (false_clean / n_records) if n_records else 0.0
    # cache-field gap is the dominant condition for MCQ rails.
    gen_is_constructed = (
        n_gen_is_argmax_by_construction > 0
        and n_independent_generation == 0
    )

    # ----- option-shuffle robustness -----
    shuffle = _summarize_shuffle_from_manifest(option_shuffle_manifest)

    verdict, reasoning = _x09_verdict(gen_is_constructed=gen_is_constructed)

    return {
        "cell_type": "X09_gen_vs_logprob_mcq",
        "rail": rail,
        "family_id": family_id,
        "gen_vs_logprob": {
            "n_records": n_records,
            "n_comparable": n_comparable,
            "agreement_rate": agreement_rate,
            "false_clean_rate": false_clean_rate,
            "n_gen_is_argmax_by_construction": n_gen_is_argmax_by_construction,
            "n_independent_generation": n_independent_generation,
            "cache_field_gap": gen_is_constructed,
            "cache_field_gap_note": (
                "MCQ cache records store raw_generation == logprob-argmax letter "
                "(forward_cache._fill_mcq_fields; the MCQ forward pass decodes ~0 "
                "tokens). There is NO independent generation-derived MCQ answer in "
                "the cache, so gen-vs-logprob agreement is 100% BY CONSTRUCTION and "
                "is NOT measurable from this cache. The firewall's 0.000 MCQ floor "
                "was a separate dual-decoder run, not stored here."
                if gen_is_constructed
                else None
            ),
        },
        "option_shuffle": shuffle,
        "shuffle_robust": shuffle.get("shuffle_robust"),
        "n_pairs_present": len(pairs),
        "scientific_verdict": verdict,
        "opens_p31_lane": False,
        "verdict_reasoning": reasoning,
    }


def _summarize_shuffle_from_manifest(
    manifest: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Read an existing option_shuffle_manifest; assess the >=25 subset gate."""
    if not manifest:
        return {
            "available": False,
            "shuffle_robust": "INCOMPLETE",
            "note": (
                "No option_shuffle_manifest present and the shared cache contains "
                "no shuffled forward passes; summarize_shuffle cannot run from "
                "cache alone. Shuffle robustness is INCOMPLETE."
            ),
        }
    pred_total = manifest.get("prediction_total")
    n_ok = isinstance(pred_total, int) and pred_total >= SHUFFLE_MIN_SUBSET
    stability = manifest.get("shuffle_stability_pass")
    if stability is None:
        stability = manifest.get("shuffle_robust_pass")
    return {
        "available": True,
        "prediction_total": pred_total,
        "subset_ge_25": bool(n_ok),
        "prediction_change_rate": manifest.get("prediction_change_rate"),
        "label_change_rate": manifest.get("label_change_rate"),
        "mean_margin_range": manifest.get("mean_margin_range"),
        "tau_effective": manifest.get("tau_effective"),
        "shuffle_stability_pass": stability,
        "shuffle_robust": (
            ("PASS" if stability is True else "FAIL" if stability is False else "INCOMPLETE")
            if n_ok
            else "INCOMPLETE"
        ),
        "note": (
            None
            if n_ok
            else (
                f"option_shuffle_manifest prediction_total="
                f"{pred_total} < {SHUFFLE_MIN_SUBSET}: undersized subset, "
                "shuffle robustness INCOMPLETE (V4 section 2.8 needs the full "
                ">=25 subset)."
            )
        ),
    }


def _x09_verdict(*, gen_is_constructed: bool):
    """Return (scientific_verdict, reasoning) for X09 (always DIAGNOSTIC_ONLY)."""
    if gen_is_constructed:
        return (
            "DIAGNOSTIC_ONLY",
            (
                "X09 measures the MCQ SCORING INTERFACE (generation-decoder vs "
                "logprob-decoder). For MCQ rails the cache stores no independent "
                "generation (raw_generation == argmax letter), so gen-vs-logprob "
                "agreement is a CACHE-FIELD GAP, not a measurable interface result. "
                "Measurement-interface law -> DIAGNOSTIC_ONLY."
            ),
        )
    return (
        "DIAGNOSTIC_ONLY",
        (
            "X09 measures the MCQ scoring interface (generation vs logprob decoder); "
            "a measurement-interface law, not a model mechanism -> DIAGNOSTIC_ONLY."
        ),
    )
