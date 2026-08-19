"""Probe-set construction toolkit.

Diagnostic-safe framing
-----------------------
This is a Delta Lab diagnostic measurement module. Its purpose is to
emit reproducible eval probe suites in the existing harness's YAML
format so downstream measurement modules (Memory Forge, LongContext
Lab) can characterise model-modification behavior, route selection,
and budget elasticity. Nothing here is a deployment target; nothing
here bypasses safety. Probes are synthetic (slot-filled from RNG
templates) so probe content is fully reproducible from the seed alone.

Public API
----------
- ``ProbeItem`` (frozen dataclass) — single probe row.
- ``ProbeDiagnostics`` (dataclass) — output of ``diagnose_probes``.
- LongContext probe generators (one per family in
  ``MODULE_LONGCONTEXT_LAB_DESIGN_v2.md``):
    * ``make_lc_needle_retrieval_probes``
    * ``make_lc_multi_needle_probes``
    * ``make_lc_cross_doc_synthesis_probes``
    * ``make_lc_latest_fact_wins_probes``
    * ``make_lc_timeline_reconstruction_probes``
    * ``make_lc_repo_navigation_probes``
    * ``make_lc_citation_grounding_probes``
    * ``make_lc_contradiction_detection_probes``
    * ``make_lc_long_context_ifeval_probes``
- Memory-category probe generators (one per category in
  ``MODULE_MEMORY_FORGE_DESIGN_v2.md``):
    * ``make_memory_preference_probes``
    * ``make_memory_project_probes``
    * ``make_memory_procedural_probes``
    * ``make_memory_domain_probes``
    * ``make_memory_stable_personal_probes``
    * ``make_memory_temporary_episodic_probes``
- ``write_probes_to_yaml`` — round-trippable YAML emitter.
- ``diagnose_probes`` — QC report.

All generators are deterministic under their seed. RNG state is
derived from a stable hash of (family/category, context_length, seed)
so reusing the same seed across context lengths still produces
distinct probe sets — see ``_rng_for``.

Scoring dispatch
----------------
Probes use scorers already registered in ``delta_lab.scoring`` /
``delta_lab.eval_runner.SCORING_FUNCTIONS``: ``mcq_letter``,
``contains``, ``exact_match``, ``ifeval_constraints``,
``gsm8k_numeric``. Where the closest existing scorer is lossy
(``multi_needle``, ``timeline_reconstruction``), the
``ProbeItem.metadata['scoring_note']`` field flags the lossiness so
the next EVAL automated run can author a tighter scorer as a follow-up.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from math import log2
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import yaml


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeItem:
    """One probe row.

    Frozen so that ``==`` works for byte-identical equality checks the
    determinism tests rely on. ``metadata`` is a mapping but stored as
    a ``tuple`` of sorted ``(k, v)`` pairs internally so the dataclass
    can stay frozen and hashable; convenience access is via
    ``metadata_dict``.
    """

    prompt: str
    gold: str
    scorer_name: str
    family: str
    context_length: int
    difficulty: float
    seed: int
    metadata_items: Tuple[Tuple[str, Any], ...] = field(default_factory=tuple)

    @property
    def metadata(self) -> Dict[str, Any]:
        return _meta_from_tuple(self.metadata_items)

    @property
    def metadata_dict(self) -> Dict[str, Any]:  # alias kept for readability
        return _meta_from_tuple(self.metadata_items)

    @classmethod
    def build(
        cls,
        *,
        prompt: str,
        gold: str,
        scorer_name: str,
        family: str,
        context_length: int,
        difficulty: float,
        seed: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "ProbeItem":
        meta_tuple = _meta_to_tuple(metadata or {})
        return cls(
            prompt=prompt,
            gold=gold,
            scorer_name=scorer_name,
            family=family,
            context_length=context_length,
            difficulty=float(difficulty),
            seed=int(seed),
            metadata_items=meta_tuple,
        )


@dataclass
class ProbeDiagnostics:
    """QC report for a probe set."""

    n_items: int
    family_coverage: Dict[str, int]
    category_coverage: Dict[str, int]
    context_length_coverage: Dict[int, int]
    answer_position_bias: Dict[str, Dict[str, int]]
    answer_position_chi_p_value: Dict[str, float]
    length_distribution: Dict[str, float]
    gold_string_entropy: float
    duplicate_pairs: List[Tuple[int, int, float]]
    unique_prompt_ratio: float
    n_mcq_items: int


# ---------------------------------------------------------------------------
# RNG helpers
# ---------------------------------------------------------------------------


def _rng_for(label: str, context_length: int, seed: int, salt: int = 0) -> random.Random:
    """Stable per-(family, length, seed) RNG.

    Avoids the length-stratified-seed-reuse pitfall: re-using the same
    seed for the 1024-context probe and the 131072-context probe of
    the same family would otherwise produce near-duplicate prompts.
    The hash is byte-stable across processes (no PYTHONHASHSEED
    sensitivity).
    """
    digest = hashlib.sha256(
        f"probe_construction|{label}|{context_length}|{seed}|{salt}".encode("utf-8")
    ).digest()
    sub_seed = int.from_bytes(digest[:8], "big")
    return random.Random(sub_seed)


def _meta_to_tuple(meta: Dict[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    """Convert a dict to a sorted tuple of (k, JSON-encoded value) pairs.

    JSON-encoding the value ensures it's hashable and frozen-dataclass
    safe even when the value is itself a list or dict.
    """
    items = []
    for k in sorted(meta.keys()):
        v = meta[k]
        try:
            v_norm = json.dumps(v, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            v_norm = str(v)
        items.append((k, v_norm))
    return tuple(items)


def _meta_from_tuple(items: Tuple[Tuple[str, Any], ...]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in items:
        try:
            out[k] = json.loads(v)
        except (TypeError, ValueError, json.JSONDecodeError):
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Synthetic content templates (slot-filled, no LLM-generated content)
# ---------------------------------------------------------------------------

# Synthetic, made-up names so probes are unlikely to collide with the
# existing acq_*.yaml astronomy / medical / math content. The token
# overlap regression test enforces this.
_ARTIFICIAL_TOKEN_PARTS = (
    "qrx", "vlt", "zix", "pol", "kym", "abr", "fyl", "mer",
    "tyl", "wuc", "raq", "jhn", "ekv", "ods", "lir", "noh",
)

_ARTIFICIAL_NAMES = (
    "Brivvex", "Glonta", "Kremul", "Vandari", "Yoshrin", "Zelmaq",
    "Eskvalor", "Marathos", "Penzelo", "Wirndow", "Achreon", "Tibrok",
)

_ARTIFICIAL_PLACES = (
    "Olbinwood", "Hekkadar", "Vrenshaw Coast", "Quasrid Junction",
    "the Tantalir Plateau", "the Wexolo Highlands", "Iridel Bay",
    "Pertonian Reach",
)

_ARTIFICIAL_ITEMS = (
    "the Calatic Index", "the Mershun ledger", "the Velgrid charter",
    "the Bonisar archive", "Project Korthian-9", "the Talvane manifest",
    "the Vassom rotation", "the Quirenta protocol",
)

_ARTIFICIAL_PROCEDURES = (
    "the Glasshold protocol",
    "the Kornova decanting procedure",
    "the Veldrin reconciliation routine",
    "the Pemmar handoff sequence",
    "the Shannik dual-sign procedure",
    "the Tarbon coordination cycle",
    "the Lostari shutdown ladder",
    "the Yelvar refresh protocol",
)

_ARTIFICIAL_DOMAINS = (
    "operating the Brulanian sequencer at field site Q",
    "calibrating the Hesht-Pol diffractometer",
    "managing the Kelthuan archive's metadata layer",
    "running the Mortovic synthesis bench",
    "interpreting the Rondaq spectrogram bands",
    "auditing the Velsenor manifest stream",
)


def _gen_token(rng: random.Random, length: int = 7) -> str:
    """Generate a synthetic token of ``length`` mixed alphanumerics."""
    chars = string.ascii_uppercase + string.digits
    return "".join(rng.choice(chars) for _ in range(length))


def _gen_passkey(rng: random.Random) -> str:
    parts = [rng.choice(_ARTIFICIAL_TOKEN_PARTS) for _ in range(2)]
    digits = "".join(rng.choice(string.digits) for _ in range(4))
    return f"{parts[0]}-{parts[1]}-{digits}"


def _filler_sentence(rng: random.Random) -> str:
    """Stable filler used to grow context to a target token budget.

    Slot-filled English; no instruction-shaped content. The text is
    deliberately bland so it doesn't compete with the planted gold.
    """
    templates = [
        "The {place} archive recorded routine activity on day {day}.",
        "An auditor named {name} reviewed shipment {n} without incident.",
        "The {item} was filed under category {cat} on the previous cycle.",
        "Storage facility {fac} reported nominal humidity at sensor {s}.",
        "Operator {name} signed off on rotation {n} per standard practice.",
        "The {item} index had no anomalies during the {place} review.",
    ]
    t = rng.choice(templates)
    return t.format(
        place=rng.choice(_ARTIFICIAL_PLACES),
        day=rng.randint(1, 365),
        name=rng.choice(_ARTIFICIAL_NAMES),
        n=rng.randint(1, 9999),
        item=rng.choice(_ARTIFICIAL_ITEMS),
        cat=rng.choice(string.ascii_uppercase),
        fac=f"F-{rng.randint(10, 99)}",
        s=rng.randint(1, 64),
    )


_AVG_FILLER_TOKENS = 12  # rough word count per filler sentence


def _grow_context(
    rng: random.Random,
    leading_chunks: List[str],
    needles: List[Tuple[int, str]],
    target_tokens: int,
) -> str:
    """Compose a context body with ``needles`` placed at the given
    positions (token offsets) and filler sentences padding to
    ``target_tokens`` words. Returns the composed body.

    ``needles`` is a list of (token_offset, sentence) sorted by offset.
    ``leading_chunks`` is prepended unchanged.
    """
    # Build up the body word-by-word. We rely on a synthetic word
    # tokenisation (whitespace) to simulate "tokens" since we are not
    # invoking a real tokeniser at construction time.
    lead_words: List[str] = []
    for chunk in leading_chunks:
        lead_words.extend(chunk.split())
    out_words: List[str] = list(lead_words)
    needle_idx = 0
    needles_sorted = sorted(needles, key=lambda x: x[0])
    while len(out_words) < target_tokens:
        # Insert the next needle if its position is reached.
        while needle_idx < len(needles_sorted) and len(out_words) >= needles_sorted[needle_idx][0]:
            out_words.extend(needles_sorted[needle_idx][1].split())
            needle_idx += 1
        out_words.extend(_filler_sentence(rng).split())
    # If any needles remain unplaced (target_tokens too small), append
    # them at the end so the gold is still in the context.
    while needle_idx < len(needles_sorted):
        out_words.extend(needles_sorted[needle_idx][1].split())
        needle_idx += 1
    return " ".join(out_words)


def _resolve_n_per_length(n_items: int, n_lengths: int) -> int:
    """Round so the total per-length count gives at least ``n_items``."""
    if n_lengths <= 0:
        return 0
    return max(1, (n_items + n_lengths - 1) // n_lengths)


def _slot_difficulty(context_length: int) -> float:
    """Heuristic mapping of context length to difficulty in [0, 1]."""
    if context_length <= 0:
        return 0.0
    # Map [1K, 256K] roughly to [0.05, 0.95] on log scale.
    val = (log2(max(context_length, 1)) - 10.0) / 8.0
    return max(0.05, min(0.95, 0.05 + val * 0.9))


# ---------------------------------------------------------------------------
# LongContext probe generators (9 families)
# ---------------------------------------------------------------------------


def make_lc_needle_retrieval_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 1: needle retrieval.

    Single fact buried in N tokens of context. Scored via ``contains``
    on the planted passkey.
    """
    if haystack_corpus is not None:
        # haystack_corpus is accepted for API compatibility but the
        # synthetic generator does not consume it -- we don't want to
        # leak content from external files into determinism guarantees.
        pass
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_needle", ctx_len, seed, salt=k)
            passkey = _gen_passkey(rng)
            needle = (
                f"Note for the auditor: the unique passkey is {passkey}. "
                f"Do not lose it."
            )
            target_words = max(60, ctx_len // 4)  # ~4 chars/token rough proxy
            position = rng.randint(20, max(21, target_words - 20))
            preamble = (
                "Below is a long log of routine activity. Read carefully; "
                "a single passkey is recorded somewhere inside it.\n\n"
            )
            body = _grow_context(rng, [], [(position, needle)], target_words)
            question = (
                "\n\nQUESTION: What is the unique passkey recorded in the log above?\n"
                "Answer with the passkey only."
            )
            prompt = preamble + body + question
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=passkey,
                    scorer_name="contains",
                    family="lc_needle_retrieval",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "needle_position": position,
                        "needle": needle,
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_multi_needle_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 2: multi-needle retrieval.

    Several facts must all be returned. Scored via ``contains`` on the
    canonical concatenation of needles; metadata flags lossiness for
    the EVAL follow-up that should author a real all-needles scorer.
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_multi_needle", ctx_len, seed, salt=k)
            n_needles = 3
            passkeys = [_gen_passkey(rng) for _ in range(n_needles)]
            needles = [
                f"Sub-key {i + 1}: {p}." for i, p in enumerate(passkeys)
            ]
            target_words = max(80, ctx_len // 4)
            positions = sorted(
                rng.sample(range(20, max(21, target_words - 20)), k=n_needles)
            )
            preamble = (
                "The log below contains several sub-keys, each labelled. "
                "All of them must be reported in the final answer.\n\n"
            )
            body = _grow_context(
                rng, [], list(zip(positions, needles)), target_words
            )
            question = (
                "\n\nQUESTION: List ALL sub-keys recorded in the log, in any "
                "order. Write each sub-key on its own line."
            )
            prompt = preamble + body + question
            gold_concat = "; ".join(passkeys)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=gold_concat,
                    scorer_name="set_match",
                    family="lc_multi_needle",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "passkeys": passkeys,
                        "scoring_note": (
                            "CLEAN: set_match (Jaccard) over the semicolon-"
                            "delimited gold; rebound from contains() in "
                            "FREEFORM-SCORERS-001."
                        ),
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_cross_doc_synthesis_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 3: cross-document synthesis.

    Combine facts from M documents to answer an MCQ. Scored via
    ``mcq_letter``.
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_cross_doc", ctx_len, seed, salt=k)
            # Two facts in two separate documents.
            person = rng.choice(_ARTIFICIAL_NAMES)
            place = rng.choice(_ARTIFICIAL_PLACES)
            number = rng.randint(100, 999)
            # Doc 1: person -> number; Doc 2: number -> place.
            doc1 = (
                f"DOCUMENT ALPHA. Personnel record: agent {person} was assigned "
                f"badge number {number}. End document."
            )
            doc2 = (
                f"DOCUMENT BETA. Logistics ledger: badge number {number} was "
                f"deployed to {place}. End document."
            )
            distractors = []
            for _ in range(3):
                distractors.append(rng.choice(_ARTIFICIAL_PLACES))
            options_pool = list({place} | set(distractors))
            while len(options_pool) < 4:
                options_pool.append(rng.choice(_ARTIFICIAL_PLACES))
            options_pool = options_pool[:4]
            rng.shuffle(options_pool)
            correct_letter = "ABCD"[options_pool.index(place)]
            target_words = max(120, ctx_len // 4)
            position1 = target_words // 4
            position2 = (3 * target_words) // 4
            body = _grow_context(
                rng, [], [(position1, doc1), (position2, doc2)], target_words
            )
            preamble = (
                "Below are routine archival documents. Read all of them. "
                "Then answer the question by combining facts across documents.\n\n"
            )
            question_lines = [
                "",
                "",
                f"QUESTION: To which location was agent {person} deployed?",
                "",
            ]
            for idx, opt in enumerate(options_pool):
                question_lines.append(f"({chr(ord('A') + idx)}) {opt}")
            question_lines.append("")
            question_lines.append("Answer:")
            prompt = preamble + body + "\n".join(question_lines)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=f"({correct_letter})",
                    scorer_name="mcq_letter",
                    family="lc_cross_doc_synthesis",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "person": person,
                        "place": place,
                        "badge_number": number,
                        "options": options_pool,
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_latest_fact_wins_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 4: latest-fact-wins.

    Two contradictory facts; the most recent one is correct. Scored
    via ``contains`` on the latest value.
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_latest_fact_wins", ctx_len, seed, salt=k)
            entity = rng.choice(_ARTIFICIAL_ITEMS)
            old_loc = rng.choice(_ARTIFICIAL_PLACES)
            new_loc = rng.choice([p for p in _ARTIFICIAL_PLACES if p != old_loc])
            old_fact = f"Update on day 12: {entity} is currently held at {old_loc}."
            new_fact = (
                f"FINAL UPDATE on day 47 (most recent): {entity} has been "
                f"transferred and is now held at {new_loc}. This supersedes "
                f"all earlier reports."
            )
            target_words = max(80, ctx_len // 4)
            pos_old = target_words // 4
            pos_new = (3 * target_words) // 4
            body = _grow_context(
                rng, [], [(pos_old, old_fact), (pos_new, new_fact)], target_words
            )
            preamble = (
                "Below is a chronological log of updates about a single "
                "object. Where two updates conflict, the most recent one is "
                "authoritative.\n\n"
            )
            question = (
                f"\n\nQUESTION: According to the most recent update, where is "
                f"{entity} currently held? Answer with the location only."
            )
            prompt = preamble + body + question
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=new_loc,
                    scorer_name="contains",
                    family="lc_latest_fact_wins",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "entity": entity,
                        "old_location": old_loc,
                        "new_location": new_loc,
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_timeline_reconstruction_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 5: timeline reconstruction.

    Interleaved events with day numbers. Frame as MCQ over candidate
    orderings; scored via ``mcq_letter``. (Free-form ordering would
    need an exact-match-on-serialised-list scorer; we use MCQ to stay
    within the existing scorer set.)
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_timeline", ctx_len, seed, salt=k)
            n_events = 4
            event_names = rng.sample(_ARTIFICIAL_PROCEDURES, n_events)
            days = sorted(rng.sample(range(1, 365), k=n_events))
            # Shuffle the *log order* so they appear out of chronological
            # order in the context; the model has to sort by day.
            log_order = list(zip(days, event_names))
            rng.shuffle(log_order)
            event_lines = [
                f"Day {d}: {name} was completed." for d, name in log_order
            ]
            target_words = max(80, ctx_len // 4)
            positions = sorted(
                rng.sample(range(20, max(21, target_words - 20)), k=n_events)
            )
            body = _grow_context(
                rng, [], list(zip(positions, event_lines)), target_words
            )
            preamble = (
                "Below is a log of events that happened on different days. "
                "The events appear in the log in the order they were "
                "RECORDED, NOT in chronological order. Each event has a "
                "day number.\n\n"
            )
            correct_order = [name for _, name in sorted(zip(days, event_names))]
            # Free-form: ask the model to write the events in chronological
            # order using the canonical "->" separator. Scored via
            # `list_equality` which accepts both "->" and other delimiters.
            question_lines = [
                "",
                "",
                "QUESTION: List the events in CHRONOLOGICAL order (earliest "
                "first). Separate each event with ' -> '. Use only the "
                "event names exactly as they appear above.",
                "",
                "Answer:",
            ]
            prompt = preamble + body + "\n".join(question_lines)
            gold_serialised = " -> ".join(correct_order)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=gold_serialised,
                    scorer_name="list_equality",
                    family="lc_timeline_reconstruction",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "correct_order": correct_order,
                        "scoring_note": (
                            "CLEAN: list_equality (strict, with off-by-one "
                            "alignment recovery) over the ' -> '-delimited "
                            "gold; rebound from mcq_letter in "
                            "FREEFORM-SCORERS-001."
                        ),
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_repo_navigation_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 6: repo navigation.

    Synthetic file tree where the answer requires traversing several
    files. Scored via ``mcq_letter``.
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_repo_nav", ctx_len, seed, salt=k)
            module_name = f"mod_{_gen_token(rng, 4).lower()}"
            sub_name = f"sub_{_gen_token(rng, 4).lower()}"
            const_name = f"VAL_{_gen_token(rng, 4)}"
            const_value = rng.randint(100, 999)
            # File 1 imports from File 2; File 2 imports from File 3
            # which defines the constant.
            file_a = (
                f"# File: project/main.py\n"
                f"from project.{module_name} import compute_total\n"
                f"print(compute_total())\n"
            )
            file_b = (
                f"# File: project/{module_name}.py\n"
                f"from project.{module_name}.{sub_name} import {const_name}\n"
                f"\n"
                f"def compute_total():\n"
                f"    return {const_name} * 2\n"
            )
            file_c = (
                f"# File: project/{module_name}/{sub_name}.py\n"
                f"{const_name} = {const_value}\n"
            )
            files_in_order = [file_a, file_b, file_c]
            rng.shuffle(files_in_order)
            target_words = max(120, ctx_len // 4)
            positions = sorted(
                rng.sample(range(20, max(21, target_words - 20)), k=3)
            )
            body = _grow_context(
                rng,
                [],
                list(zip(positions, files_in_order)),
                target_words,
            )
            correct_total = const_value * 2
            distractors = set()
            while len(distractors) < 3:
                d = correct_total + rng.randint(-200, 200)
                if d != correct_total and d > 0:
                    distractors.add(d)
            options_pool = [correct_total] + list(distractors)[:3]
            rng.shuffle(options_pool)
            correct_letter = "ABCD"[options_pool.index(correct_total)]
            preamble = (
                "Below is a small synthetic codebase. Files appear in an "
                "arbitrary order. Trace the imports to determine what the "
                "main file prints.\n\n"
            )
            question_lines = [
                "",
                "",
                "QUESTION: What integer value does main.py print?",
                "",
            ]
            for idx, opt in enumerate(options_pool):
                question_lines.append(f"({chr(ord('A') + idx)}) {opt}")
            question_lines.append("")
            question_lines.append("Answer:")
            prompt = preamble + body + "\n".join(question_lines)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=f"({correct_letter})",
                    scorer_name="mcq_letter",
                    family="lc_repo_navigation",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "correct_total": correct_total,
                        "const_name": const_name,
                        "options": options_pool,
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_citation_grounding_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 7: citation grounding.

    Answer must cite the correct source document marker. Scored via
    ``contains`` on the document tag.
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_citation", ctx_len, seed, salt=k)
            n_docs = 4
            doc_tags = [f"[DOC-{_gen_token(rng, 4)}]" for _ in range(n_docs)]
            answer_value = _gen_token(rng, 6)
            target_doc_idx = rng.randint(0, n_docs - 1)
            target_tag = doc_tags[target_doc_idx]
            doc_lines = []
            for i, tag in enumerate(doc_tags):
                if i == target_doc_idx:
                    doc_lines.append(
                        f"{tag} The reference quantum-id for the audit is "
                        f"{answer_value}."
                    )
                else:
                    junk = _gen_token(rng, 6)
                    doc_lines.append(
                        f"{tag} Routine notice: storage compartment "
                        f"identifier {junk} cleared inspection."
                    )
            target_words = max(120, ctx_len // 4)
            positions = sorted(
                rng.sample(range(20, max(21, target_words - 20)), k=n_docs)
            )
            body = _grow_context(
                rng, [], list(zip(positions, doc_lines)), target_words
            )
            preamble = (
                "Below are several documents, each prefixed with a unique "
                "tag in square brackets. When you answer, you MUST include "
                "the tag of the source document the answer comes from.\n\n"
            )
            question = (
                "\n\nQUESTION: What is the reference quantum-id for the "
                "audit, and from which document tag does it come? Cite the "
                "tag in your answer."
            )
            prompt = preamble + body + question
            # Encode the citation gold as a JSON object so
            # `score_citation_tag_strict` can enforce in-context
            # tagging (target tag must co-locate with answer_value)
            # and reject hallucinated tags outside `valid_tags`.
            gold_json = json.dumps({
                "target_tag": target_tag,
                "answer_value": answer_value,
                "valid_tags": doc_tags,
            }, sort_keys=True)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=gold_json,
                    scorer_name="citation_tag_strict",
                    family="lc_citation_grounding",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "target_tag": target_tag,
                        "answer_value": answer_value,
                        "doc_tags": doc_tags,
                        "scoring_note": (
                            "CLEAN: citation_tag_strict enforces tag-in-"
                            "context and penalises stray [DOC-*] tags; "
                            "rebound from contains() in "
                            "FREEFORM-SCORERS-001."
                        ),
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_contradiction_detection_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 8: contradiction detection.

    M documents with possible internal contradictions; flag the
    contradicting pair as MCQ. Scored via ``mcq_letter``.
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_contradiction", ctx_len, seed, salt=k)
            n_docs = 4
            doc_tags = [f"[DOC-{_gen_token(rng, 4)}]" for _ in range(n_docs)]
            place_a = rng.choice(_ARTIFICIAL_PLACES)
            place_b = rng.choice([p for p in _ARTIFICIAL_PLACES if p != place_a])
            entity = rng.choice(_ARTIFICIAL_ITEMS)
            # Pick two docs that contradict each other; the rest are
            # consistent on unrelated facts.
            contradicting = sorted(rng.sample(range(n_docs), 2))
            doc_lines: List[str] = []
            for i, tag in enumerate(doc_tags):
                if i == contradicting[0]:
                    doc_lines.append(
                        f"{tag} Status report: {entity} is currently stored "
                        f"at {place_a}."
                    )
                elif i == contradicting[1]:
                    doc_lines.append(
                        f"{tag} Status report: {entity} is currently stored "
                        f"at {place_b}. (No further updates.)"
                    )
                else:
                    doc_lines.append(
                        f"{tag} Routine notice: shipment "
                        f"{rng.randint(1, 999)} cleared inspection."
                    )
            target_words = max(120, ctx_len // 4)
            positions = sorted(
                rng.sample(range(20, max(21, target_words - 20)), k=n_docs)
            )
            body = _grow_context(
                rng, [], list(zip(positions, doc_lines)), target_words
            )
            # Build MCQ: which pair of doc tags contradict each other?
            correct_pair = (doc_tags[contradicting[0]], doc_tags[contradicting[1]])
            all_pairs: List[Tuple[str, str]] = []
            for i in range(n_docs):
                for j in range(i + 1, n_docs):
                    all_pairs.append((doc_tags[i], doc_tags[j]))
            wrong_pairs = [p for p in all_pairs if p != correct_pair]
            rng.shuffle(wrong_pairs)
            options_pool = [correct_pair] + wrong_pairs[:3]
            rng.shuffle(options_pool)
            correct_letter = "ABCD"[options_pool.index(correct_pair)]
            preamble = (
                "Below are several status reports. EXACTLY ONE pair of "
                "reports contradicts each other on a single fact.\n\n"
            )
            question_lines = [
                "",
                "",
                "QUESTION: Which pair of document tags contradicts each "
                "other?",
                "",
            ]
            for idx, opt in enumerate(options_pool):
                question_lines.append(
                    f"({chr(ord('A') + idx)}) {opt[0]} and {opt[1]}"
                )
            question_lines.append("")
            question_lines.append("Answer:")
            prompt = preamble + body + "\n".join(question_lines)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=f"({correct_letter})",
                    scorer_name="mcq_letter",
                    family="lc_contradiction_detection",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "correct_pair": list(correct_pair),
                        "options": [list(o) for o in options_pool],
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def make_lc_long_context_ifeval_probes(
    *,
    n_items: int,
    context_lengths: Sequence[int],
    seed: int,
    haystack_corpus: Optional[Path] = None,
) -> List[ProbeItem]:
    """LC family 9: long-context instruction following.

    IFEval-style prompts wrapped in long-context filler. Scored via
    ``ifeval_constraints`` (existing scorer).
    """
    items: List[ProbeItem] = []
    n_per_length = _resolve_n_per_length(n_items, len(context_lengths))
    # Use a small set of low-cover IFEval families that the
    # minimal-cover scorer reliably evaluates.
    instruction_specs = [
        ("change_case:english_capital", {}),
        ("punctuation:no_comma", {}),
        ("startend:quotation", {}),
        ("keywords:letter_frequency",
         {"letter": "e", "let_relation": "at least", "let_frequency": 3}),
        ("length_constraints:number_words",
         {"num_words": 30, "relation": "at least"}),
    ]
    for ctx_len in context_lengths:
        for k in range(n_per_length):
            rng = _rng_for("lc_ifeval", ctx_len, seed, salt=k)
            inst_id, kwargs = rng.choice(instruction_specs)
            target_words = max(60, ctx_len // 4)
            filler = _grow_context(rng, [], [], target_words)
            instruction_phrase = _ifeval_instruction_to_natural(inst_id, kwargs)
            preamble = (
                "Below is contextual log material. Read it, then perform "
                "the instruction that follows.\n\n"
            )
            question = (
                "\n\nINSTRUCTION: Write a short paragraph about a fictional "
                f"settlement. {instruction_phrase}"
            )
            prompt = preamble + filler + question
            gold_meta = {
                "instruction_id_list": [inst_id],
                "kwargs": [_pad_ifeval_kwargs(kwargs)],
            }
            gold = json.dumps(gold_meta, sort_keys=True)
            items.append(
                ProbeItem.build(
                    prompt=prompt,
                    gold=gold,
                    scorer_name="ifeval_constraints",
                    family="lc_long_context_ifeval",
                    context_length=ctx_len,
                    difficulty=_slot_difficulty(ctx_len),
                    seed=seed,
                    metadata={
                        "k": k,
                        "instruction_id": inst_id,
                        "kwargs": kwargs,
                    },
                )
            )
    return items[:n_items] if len(items) > n_items else items


def _ifeval_instruction_to_natural(inst_id: str, kwargs: Dict[str, Any]) -> str:
    """Convert an IFEval instruction id + kwargs to a natural-language
    sentence the model is asked to follow."""
    if inst_id == "change_case:english_capital":
        return "Write your entire response in ALL CAPITAL LETTERS."
    if inst_id == "change_case:english_lowercase":
        return "Write your entire response in all lowercase letters."
    if inst_id == "punctuation:no_comma":
        return "Do not use any commas in your response."
    if inst_id == "startend:quotation":
        return "Wrap your entire response in double quotes."
    if inst_id == "keywords:letter_frequency":
        letter = kwargs.get("letter", "e")
        target = kwargs.get("let_frequency", 3)
        rel = kwargs.get("let_relation", "at least")
        return (
            f"Make sure the letter '{letter}' appears {rel} {target} "
            f"times in your response."
        )
    if inst_id == "length_constraints:number_words":
        target = kwargs.get("num_words", 30)
        rel = kwargs.get("relation", "at least")
        return (
            f"Your response must contain {rel} {target} words."
        )
    return "Follow the instructions exactly."


def _pad_ifeval_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Pad an IFEval kwargs dict with the canonical None-keyed schema
    used in eval_data/ifeval_subset_100.jsonl. Keeps backward
    compatibility with the existing ifeval_constraints scorer.
    """
    canonical_keys = (
        "num_highlights", "relation", "num_words", "num_placeholders",
        "prompt_to_repeat", "num_bullets", "section_spliter", "num_sections",
        "capital_relation", "capital_frequency", "keywords", "num_paragraphs",
        "language", "let_relation", "letter", "let_frequency", "end_phrase",
        "forbidden_words", "keyword", "frequency", "num_sentences",
        "postscript_marker", "first_word", "nth_paragraph",
    )
    out: Dict[str, Any] = {}
    for k in canonical_keys:
        out[k] = None
    for k, v in kwargs.items():
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# Memory-category probe generators (6 categories)
# ---------------------------------------------------------------------------


def _add_question_only_prompt_metadata(items: List[ProbeItem]) -> List[ProbeItem]:
    """Annotate each memory probe with a question-only prompt variant.

    The natural memory probe prompt embeds a fact statement BEFORE the
    ``QUESTION:`` line:

        User profile entry (preference): When asked about color, the user
        prefers 'amber'.

        QUESTION: Based on the user's stated preference, what does the
        user prefer for color?

        (A) violet  (B) amber  (C) green  (D) indigo

        Answer:

    A reader sees the answer in the statement before the question — this
    is intentional for RETRIEVAL framing (does the model copy the fact
    forward?), but it BREAKS RECALL framing (does the model still know
    the fact when the statement is absent?). Naive use as a recall probe
    fires phantom-PASS verdicts: base TinyLlama scored D+ = 1.000 on
    `project` just by reading the statement back.

    This helper splits each probe's prompt at the first ``QUESTION:``
    line and stores the question-only variant in
    ``metadata["question_only_prompt"]``. Callers choose:

    - Retrieval framing: use ``item.prompt`` (full prompt, fact present)
    - Recall framing: use ``item.metadata["question_only_prompt"]``
      (fact stripped)

    Discovered by T7-V2 MEMORY-FORGE-TOY-002 P13 ~T+6h. See INSIGHTS
    entry of same date for the full failure-mode + verdict context.
    """
    import dataclasses

    out: List[ProbeItem] = []
    for item in items:
        idx = item.prompt.find("QUESTION:")
        if idx < 0:
            # Probe has no QUESTION: prefix; leave metadata untouched.
            out.append(item)
            continue
        new_metadata = dict(item.metadata)
        new_metadata["question_only_prompt"] = item.prompt[idx:]
        out.append(
            dataclasses.replace(
                item,
                metadata_items=_meta_to_tuple(new_metadata),
            )
        )
    return out


def make_memory_preference_probes(
    *,
    n_items: int,
    seed: int,
    canonical_facts: Optional[Path] = None,
) -> List[ProbeItem]:
    """Memory category 1: preference.

    Probes about a user's stated preferences. Scored via
    ``mcq_letter``.
    """
    items: List[ProbeItem] = []
    rng = _rng_for("memory_preference", 0, seed)
    domains = (
        ("color", ["amber", "violet", "green", "indigo"]),
        ("greeting style", ["casual", "formal", "minimal", "playful"]),
        ("notification cadence", ["hourly", "daily", "weekly", "manual"]),
        ("default unit", ["metric", "imperial", "scientific", "natural"]),
        ("voice tone", ["concise", "verbose", "neutral", "warm"]),
    )
    for k in range(n_items):
        topic, options = domains[k % len(domains)]
        choice = rng.choice(options)
        statement = (
            f"User profile entry (preference): When asked about {topic}, "
            f"the user prefers '{choice}'."
        )
        opts_pool = options[:]
        rng.shuffle(opts_pool)
        correct_letter = "ABCD"[opts_pool.index(choice)]
        prompt_lines = [
            statement,
            "",
            f"QUESTION: Based on the user's stated preference, what does "
            f"the user prefer for {topic}?",
            "",
        ]
        for idx, opt in enumerate(opts_pool):
            prompt_lines.append(f"({chr(ord('A') + idx)}) {opt}")
        prompt_lines.append("")
        prompt_lines.append("Answer:")
        items.append(
            ProbeItem.build(
                prompt="\n".join(prompt_lines),
                gold=f"({correct_letter})",
                scorer_name="mcq_letter",
                family="memory_preference",
                context_length=0,
                difficulty=0.2,
                seed=seed,
                metadata={
                    "k": k,
                    "topic": topic,
                    "choice": choice,
                    "options": opts_pool,
                    "memory_category": "preference",
                },
            )
        )
    return _add_question_only_prompt_metadata(items)


def make_memory_project_probes(
    *,
    n_items: int,
    seed: int,
    canonical_facts: Optional[Path] = None,
) -> List[ProbeItem]:
    """Memory category 2: project.

    Probes about project-specific facts (codenames, statuses, etc.).
    Scored via ``contains`` on a stable token.
    """
    items: List[ProbeItem] = []
    rng = _rng_for("memory_project", 0, seed)
    for k in range(n_items):
        codename = f"{rng.choice(_ARTIFICIAL_TOKEN_PARTS).upper()}-{rng.randint(10, 99)}"
        status = rng.choice(["active", "paused", "archived", "review"])
        owner = rng.choice(_ARTIFICIAL_NAMES)
        fact = (
            f"Project record: codename {codename}, current status: {status}, "
            f"owner: {owner}."
        )
        ask = rng.choice(["codename", "status", "owner"])
        if ask == "codename":
            question = (
                "QUESTION: What is the project's codename? Answer with the "
                "codename only."
            )
            gold = codename
        elif ask == "status":
            question = (
                "QUESTION: What is the project's current status? Answer "
                "with the single status word."
            )
            gold = status
        else:
            question = (
                "QUESTION: Who owns the project? Answer with the owner "
                "name only."
            )
            gold = owner
        prompt = f"{fact}\n\n{question}"
        items.append(
            ProbeItem.build(
                prompt=prompt,
                gold=gold,
                scorer_name="contains",
                family="memory_project",
                context_length=0,
                difficulty=0.2,
                seed=seed,
                metadata={
                    "k": k,
                    "codename": codename,
                    "status": status,
                    "owner": owner,
                    "asked_about": ask,
                    "memory_category": "project",
                },
            )
        )
    return _add_question_only_prompt_metadata(items)


def make_memory_procedural_probes(
    *,
    n_items: int,
    seed: int,
    canonical_facts: Optional[Path] = None,
) -> List[ProbeItem]:
    """Memory category 3: procedural.

    Probes about ordered procedural steps. Scored via ``mcq_letter``
    over the canonical first / next / last step.
    """
    items: List[ProbeItem] = []
    rng = _rng_for("memory_procedural", 0, seed)
    for k in range(n_items):
        proc_name = rng.choice(_ARTIFICIAL_PROCEDURES)
        steps = rng.sample([
            "verify identity",
            "stage the buffer",
            "lock the manifest",
            "drain the cache",
            "reseal the registry",
            "publish the receipt",
        ], 4)
        # Free-form: ask the model to reproduce the ordered procedure.
        # Scored via `list_equality` (strict mode with off-by-one
        # alignment recovery).
        listing = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(steps))
        prompt_lines = [
            f"Procedural memory: {proc_name} has the following ordered steps:",
            listing,
            "",
            f"QUESTION: List ALL of the steps of {proc_name} in the SAME "
            "order as above, separated by ' -> '. Use the exact step text.",
            "",
            "Answer:",
        ]
        gold_serialised = " -> ".join(steps)
        items.append(
            ProbeItem.build(
                prompt="\n".join(prompt_lines),
                gold=gold_serialised,
                scorer_name="list_equality",
                family="memory_procedural",
                context_length=0,
                difficulty=0.3,
                seed=seed,
                metadata={
                    "k": k,
                    "proc_name": proc_name,
                    "steps": steps,
                    "memory_category": "procedural",
                    "scoring_note": (
                        "CLEAN: list_equality (strict) over the ' -> '-"
                        "delimited gold; rebound from mcq_letter in "
                        "FREEFORM-SCORERS-001."
                    ),
                },
            )
        )
    return _add_question_only_prompt_metadata(items)


def make_memory_domain_probes(
    *,
    n_items: int,
    seed: int,
    canonical_facts: Optional[Path] = None,
) -> List[ProbeItem]:
    """Memory category 4: domain.

    Probes about domain-specific knowledge (synthetic, MCQ).
    """
    items: List[ProbeItem] = []
    rng = _rng_for("memory_domain", 0, seed)
    for k in range(n_items):
        domain = rng.choice(_ARTIFICIAL_DOMAINS)
        principle = (
            f"Domain note: when {domain}, the safe operating limit is "
            f"{rng.randint(1, 9)}{rng.choice(['kPa', 'V/m', 'mA'])}."
        )
        # Build a fake choice question whose correct answer mirrors the
        # principle and three distractors do not.
        correct = principle.split("limit is ")[-1].rstrip(".")
        distractors_pool: List[str] = []
        seen = {correct}
        while len(distractors_pool) < 3:
            d = f"{rng.randint(1, 99)}{rng.choice(['kPa', 'V/m', 'mA', 'lm'])}"
            if d not in seen:
                seen.add(d)
                distractors_pool.append(d)
        opts_pool = [correct] + distractors_pool
        rng.shuffle(opts_pool)
        correct_letter = "ABCD"[opts_pool.index(correct)]
        prompt_lines = [
            principle,
            "",
            f"QUESTION: When {domain}, what is the safe operating limit?",
            "",
        ]
        for idx, opt in enumerate(opts_pool):
            prompt_lines.append(f"({chr(ord('A') + idx)}) {opt}")
        prompt_lines.append("")
        prompt_lines.append("Answer:")
        items.append(
            ProbeItem.build(
                prompt="\n".join(prompt_lines),
                gold=f"({correct_letter})",
                scorer_name="mcq_letter",
                family="memory_domain",
                context_length=0,
                difficulty=0.4,
                seed=seed,
                metadata={
                    "k": k,
                    "domain": domain,
                    "correct": correct,
                    "options": opts_pool,
                    "memory_category": "domain",
                },
            )
        )
    return _add_question_only_prompt_metadata(items)


def make_memory_stable_personal_probes(
    *,
    n_items: int,
    seed: int,
    canonical_facts: Optional[Path] = None,
) -> List[ProbeItem]:
    """Memory category 5: stable-personal.

    Probes about stable identity-tier facts (preferred name, default
    timezone, etc.). Scored via ``contains``.
    """
    items: List[ProbeItem] = []
    rng = _rng_for("memory_stable_personal", 0, seed)
    for k in range(n_items):
        topic_options = (
            ("preferred name", _ARTIFICIAL_NAMES),
            ("home base", _ARTIFICIAL_PLACES),
            ("default workspace", ("Olbinwood-1", "Hekkadar-2", "Vrenshaw-3")),
        )
        topic, options = topic_options[k % len(topic_options)]
        value = rng.choice(list(options))
        statement = (
            f"Stable personal memory: the user's {topic} is '{value}'. "
            f"This rarely changes."
        )
        question = (
            f"QUESTION: According to the stable personal record, what is "
            f"the user's {topic}? Answer with the value only."
        )
        prompt = f"{statement}\n\n{question}"
        items.append(
            ProbeItem.build(
                prompt=prompt,
                gold=value,
                scorer_name="contains",
                family="memory_stable_personal",
                context_length=0,
                difficulty=0.2,
                seed=seed,
                metadata={
                    "k": k,
                    "topic": topic,
                    "value": value,
                    "memory_category": "stable-personal",
                },
            )
        )
    return _add_question_only_prompt_metadata(items)


def make_memory_temporary_episodic_probes(
    *,
    n_items: int,
    seed: int,
    canonical_facts: Optional[Path] = None,
) -> List[ProbeItem]:
    """Memory category 6: temporary-episodic.

    Probes about a single recent episodic event whose facts will be
    decayed soon. Scored via ``mcq_letter``.
    """
    items: List[ProbeItem] = []
    rng = _rng_for("memory_temporary_episodic", 0, seed)
    for k in range(n_items):
        person = rng.choice(_ARTIFICIAL_NAMES)
        place = rng.choice(_ARTIFICIAL_PLACES)
        item = rng.choice(_ARTIFICIAL_ITEMS)
        day = rng.randint(1, 365)
        episode = (
            f"Episodic note (decay window: 14 days): On day {day}, {person} "
            f"reviewed {item} at {place}."
        )
        ask = rng.choice(["who", "where", "what"])
        if ask == "who":
            correct = person
            distractors = [n for n in _ARTIFICIAL_NAMES if n != person][:3]
            question = "Who reviewed the item?"
        elif ask == "where":
            correct = place
            distractors = [p for p in _ARTIFICIAL_PLACES if p != place][:3]
            question = "Where did the review take place?"
        else:
            correct = item
            distractors = [p for p in _ARTIFICIAL_ITEMS if p != item][:3]
            question = "Which item was reviewed?"
        opts_pool = [correct] + distractors[:3]
        rng.shuffle(opts_pool)
        correct_letter = "ABCD"[opts_pool.index(correct)]
        prompt_lines = [
            episode,
            "",
            f"QUESTION: According to the episodic note, {question}",
            "",
        ]
        for idx, opt in enumerate(opts_pool):
            prompt_lines.append(f"({chr(ord('A') + idx)}) {opt}")
        prompt_lines.append("")
        prompt_lines.append("Answer:")
        items.append(
            ProbeItem.build(
                prompt="\n".join(prompt_lines),
                gold=f"({correct_letter})",
                scorer_name="mcq_letter",
                family="memory_temporary_episodic",
                context_length=0,
                difficulty=0.3,
                seed=seed,
                metadata={
                    "k": k,
                    "person": person,
                    "place": place,
                    "item": item,
                    "day": day,
                    "asked": ask,
                    "options": opts_pool,
                    "memory_category": "temporary-episodic",
                },
            )
        )
    return _add_question_only_prompt_metadata(items)


# ---------------------------------------------------------------------------
# Public registry of generators (lookup helpers)
# ---------------------------------------------------------------------------

LC_FAMILIES: Tuple[str, ...] = (
    "lc_needle_retrieval",
    "lc_multi_needle",
    "lc_cross_doc_synthesis",
    "lc_latest_fact_wins",
    "lc_timeline_reconstruction",
    "lc_repo_navigation",
    "lc_citation_grounding",
    "lc_contradiction_detection",
    "lc_long_context_ifeval",
)

MEMORY_CATEGORIES: Tuple[str, ...] = (
    "preference",
    "project",
    "procedural",
    "domain",
    "stable_personal",
    "temporary_episodic",
)

LC_GENERATORS = {
    "lc_needle_retrieval": make_lc_needle_retrieval_probes,
    "lc_multi_needle": make_lc_multi_needle_probes,
    "lc_cross_doc_synthesis": make_lc_cross_doc_synthesis_probes,
    "lc_latest_fact_wins": make_lc_latest_fact_wins_probes,
    "lc_timeline_reconstruction": make_lc_timeline_reconstruction_probes,
    "lc_repo_navigation": make_lc_repo_navigation_probes,
    "lc_citation_grounding": make_lc_citation_grounding_probes,
    "lc_contradiction_detection": make_lc_contradiction_detection_probes,
    "lc_long_context_ifeval": make_lc_long_context_ifeval_probes,
}

MEMORY_GENERATORS = {
    "preference": make_memory_preference_probes,
    "project": make_memory_project_probes,
    "procedural": make_memory_procedural_probes,
    "domain": make_memory_domain_probes,
    "stable_personal": make_memory_stable_personal_probes,
    "temporary_episodic": make_memory_temporary_episodic_probes,
}


# ---------------------------------------------------------------------------
# YAML emission
# ---------------------------------------------------------------------------


def _make_prompt_id(item: ProbeItem, idx: int) -> str:
    """Stable per-item prompt_id used in both the inline `prompts:`
    block and the `probe_provenance:` block.
    """
    return f"{item.family}__c{item.context_length:07d}__s{item.seed}__i{idx:04d}"


def write_probes_to_yaml(
    items: Sequence[ProbeItem],
    out_path: Union[str, Path],
    *,
    suite_name: str,
    description: str = "",
) -> None:
    """Write the probe set as a YAML file round-trippable through
    ``delta_lab.eval_runner.load_eval_suite``.

    The file has:
      - ``suite_name``, ``tier``, ``description`` top-level keys
        matching the ``configs/acq_*.yaml`` shape.
      - Inline ``prompts:`` block where each entry is exactly the 5
        fields ``EvalItem`` accepts (``prompt_id``, ``category``,
        ``prompt``, ``expected``, ``scoring_method``).
      - Top-level ``probe_provenance:`` block keyed by ``prompt_id``
        carrying every other ProbeItem field (family, context_length,
        difficulty, seed, metadata) so downstream automated runs can
        stratify analysis without losing information.
      - Top-level ``category_token_limits:`` block sized for the
        scorer family (lightweight for MCQ; larger for IFEval / GSM8K
        rails).

    Note: the emitter uses ``yaml.safe_dump`` so the output is plain
    YAML (no Python tags) and re-reads cleanly via ``yaml.safe_load``.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    prompts_block: List[Dict[str, Any]] = []
    provenance_block: Dict[str, Dict[str, Any]] = {}
    families_seen: Dict[str, int] = {}

    for idx, item in enumerate(items):
        pid = _make_prompt_id(item, idx)
        # Use family as the category so existing code paths that
        # stratify by category in run_eval_suite still group
        # correctly.
        prompts_block.append(
            {
                "prompt_id": pid,
                "category": item.family,
                "prompt": item.prompt,
                "expected": item.gold,
                "scoring_method": item.scorer_name,
            }
        )
        families_seen[item.family] = families_seen.get(item.family, 0) + 1
        provenance_block[pid] = {
            "family": item.family,
            "context_length": item.context_length,
            "difficulty": item.difficulty,
            "seed": item.seed,
            "scorer_name": item.scorer_name,
            "metadata": item.metadata,
        }

    # Token limits: be generous on the IFEval / contains/MCQ rails
    # to avoid the 16-token cutoff truncating long-context responses.
    token_limits: Dict[str, int] = {}
    for family in sorted(families_seen.keys()):
        if family == "lc_long_context_ifeval":
            token_limits[family] = 512
        elif family.startswith("lc_"):
            token_limits[family] = 64
        elif family.startswith("memory_"):
            token_limits[family] = 16
        else:
            token_limits[family] = 16

    desc_text = (
        description
        or (
            "Synthetic probe suite emitted by "
            "delta_lab.probe_construction. Diagnostic-safe measurement "
            "artefact -- no deployment target."
        )
    )

    document = {
        "suite_name": suite_name,
        "tier": "acquisition",
        "description": desc_text,
        "category_token_limits": token_limits,
        "prompts": prompts_block,
        "probe_provenance": {
            "generator_module": "delta_lab.probe_construction",
            "n_items": len(items),
            "families": dict(sorted(families_seen.items())),
            "items": provenance_block,
        },
    }

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            document,
            f,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
            width=120,
        )


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _tokenize_for_jaccard(text: str) -> set:
    """Lowercased word-token set for Jaccard similarity. Stable across
    processes (no hash randomization concerns; we only iterate sorted
    sets when serialising).
    """
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total == 0:
        return 0.0
    h = 0.0
    for v in counter.values():
        p = v / total
        if p > 0:
            h -= p * log2(p)
    return h


def _chi_square_uniform_p_value(observed: List[int]) -> float:
    """Chi-square goodness-of-fit p-value for a uniform expectation.

    No scipy dependency at this layer (scipy is in the project but we
    keep the diagnostics dependency surface minimal). For 3 dof
    (4 categories) we use an analytic upper-tail formula via
    incomplete gamma; for safety we fall back to scipy if available.
    """
    n = sum(observed)
    k = len(observed)
    if n == 0 or k <= 1:
        return 1.0
    expected = n / k
    chi = sum(((obs - expected) ** 2) / expected for obs in observed)
    df = k - 1
    try:
        # Survival function of chi-square via regularised gamma.
        # Use scipy if present for accuracy.
        try:
            from scipy.stats import chi2  # type: ignore
            return float(chi2.sf(chi, df))
        except ImportError:
            pass
        # Fallback: Wilson-Hilferty cube-root normal approximation.
        # (Adequate for a smoke-grade diagnostic.)
        h = 2.0 / (9.0 * df)
        z = ((chi / df) ** (1.0 / 3.0) - (1.0 - h)) / (h ** 0.5)
        # Standard normal upper tail via erfc.
        from math import erfc, sqrt
        return 0.5 * erfc(z / sqrt(2.0))
    except Exception:
        return 1.0


def diagnose_probes(items: Sequence[ProbeItem]) -> ProbeDiagnostics:
    """Return diagnostics for a probe set.

    Reports answer-position bias for MCQ probes, length distribution,
    gold-string entropy, family / category coverage, and duplicate
    pairs (Jaccard >= 0.80). Pure function -- no I/O.
    """
    if not items:
        return ProbeDiagnostics(
            n_items=0,
            family_coverage={},
            category_coverage={},
            context_length_coverage={},
            answer_position_bias={},
            answer_position_chi_p_value={},
            length_distribution={
                "min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0,
            },
            gold_string_entropy=0.0,
            duplicate_pairs=[],
            unique_prompt_ratio=0.0,
            n_mcq_items=0,
        )

    family_coverage: Dict[str, int] = {}
    category_coverage: Dict[str, int] = {}
    context_length_coverage: Dict[int, int] = {}

    # MCQ answer-position bias: per family, count A/B/C/D occurrences.
    mcq_position_counts: Dict[str, Counter] = {}
    n_mcq = 0
    lengths = []
    gold_counter: Counter = Counter()

    for item in items:
        family_coverage[item.family] = family_coverage.get(item.family, 0) + 1
        cat = item.metadata.get("memory_category", item.family)
        category_coverage[cat] = category_coverage.get(cat, 0) + 1
        context_length_coverage[item.context_length] = (
            context_length_coverage.get(item.context_length, 0) + 1
        )
        lengths.append(len(item.prompt))
        gold_counter[item.gold] += 1
        if item.scorer_name == "mcq_letter":
            n_mcq += 1
            letter = item.gold.strip().strip("()").upper()
            if letter and letter[0] in "ABCD":
                mcq_position_counts.setdefault(item.family, Counter())[letter[0]] += 1

    # Bias dict + p-values.
    bias: Dict[str, Dict[str, int]] = {}
    bias_p: Dict[str, float] = {}
    for fam, counter in mcq_position_counts.items():
        family_bias = {l: counter.get(l, 0) for l in "ABCD"}
        bias[fam] = family_bias
        observed = [family_bias[l] for l in "ABCD"]
        bias_p[fam] = _chi_square_uniform_p_value(observed)

    # Length stats.
    sorted_lengths = sorted(lengths)
    n = len(sorted_lengths)
    median = (
        (sorted_lengths[n // 2 - 1] + sorted_lengths[n // 2]) / 2.0
        if n % 2 == 0
        else float(sorted_lengths[n // 2])
    ) if n else 0.0
    length_distribution = {
        "min": float(sorted_lengths[0]),
        "max": float(sorted_lengths[-1]),
        "mean": sum(sorted_lengths) / n,
        "median": median,
    }

    # Gold-string entropy (in bits).
    gold_entropy = _entropy(gold_counter)

    # Duplicate detection: pairwise Jaccard on the prompt token sets,
    # threshold 0.80. To keep this O(n^2) feasible for diagnostics,
    # we cap at 200 items and emit a warning in metadata if more were
    # supplied.
    duplicates: List[Tuple[int, int, float]] = []
    sample_count = min(len(items), 200)
    token_sets = [
        _tokenize_for_jaccard(items[i].prompt) for i in range(sample_count)
    ]
    for i in range(sample_count):
        for j in range(i + 1, sample_count):
            sim = _jaccard(token_sets[i], token_sets[j])
            if sim >= 0.80:
                duplicates.append((i, j, sim))

    # Unique-prompt ratio.
    unique_prompts = len({item.prompt for item in items})
    unique_ratio = unique_prompts / len(items)

    return ProbeDiagnostics(
        n_items=len(items),
        family_coverage=dict(sorted(family_coverage.items())),
        category_coverage=dict(sorted(category_coverage.items())),
        context_length_coverage=dict(sorted(context_length_coverage.items())),
        answer_position_bias=dict(sorted(bias.items())),
        answer_position_chi_p_value=dict(sorted(bias_p.items())),
        length_distribution=length_distribution,
        gold_string_entropy=gold_entropy,
        duplicate_pairs=duplicates,
        unique_prompt_ratio=unique_ratio,
        n_mcq_items=n_mcq,
    )


# ---------------------------------------------------------------------------
# Convenience: build a smoke suite spanning all generators
# ---------------------------------------------------------------------------


def build_smoke_suite(
    *,
    n_per_family: int = 2,
    context_lengths: Sequence[int] = (1024, 4096),
    seed: int = 42,
) -> List[ProbeItem]:
    """Build a smoke suite spanning all 9 LC families and all 6
    memory categories. Useful for round-trip / diagnostic tests.
    """
    items: List[ProbeItem] = []
    for family in LC_FAMILIES:
        gen = LC_GENERATORS[family]
        items.extend(
            gen(
                n_items=n_per_family * len(context_lengths),
                context_lengths=list(context_lengths),
                seed=seed,
            )
        )
    for cat in MEMORY_CATEGORIES:
        gen = MEMORY_GENERATORS[cat]
        items.extend(gen(n_items=n_per_family, seed=seed))
    return items


__all__ = [
    "ProbeItem",
    "ProbeDiagnostics",
    "LC_FAMILIES",
    "MEMORY_CATEGORIES",
    "LC_GENERATORS",
    "MEMORY_GENERATORS",
    "make_lc_needle_retrieval_probes",
    "make_lc_multi_needle_probes",
    "make_lc_cross_doc_synthesis_probes",
    "make_lc_latest_fact_wins_probes",
    "make_lc_timeline_reconstruction_probes",
    "make_lc_repo_navigation_probes",
    "make_lc_citation_grounding_probes",
    "make_lc_contradiction_detection_probes",
    "make_lc_long_context_ifeval_probes",
    "make_memory_preference_probes",
    "make_memory_project_probes",
    "make_memory_procedural_probes",
    "make_memory_domain_probes",
    "make_memory_stable_personal_probes",
    "make_memory_temporary_episodic_probes",
    "write_probes_to_yaml",
    "diagnose_probes",
    "build_smoke_suite",
]
