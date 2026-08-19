"""P30X shared forward-pass cache (V4 RUNBOOK section 8).

ONE forward pass (and, where a rail needs raw text, one bounded generation)
per ``(model_id, prompt_id)`` emits ALL fields that the many offline scorers
read -- X01 / X09 / X10 / X11 / X12 / X13 / X14. Those scorers then consume
the cache WITHOUT re-running inference. This file is the per-(model, prompt)
shared cache artifact described in V4 section 8.2; it is DISTINCT from the DIP
receipt (a scoring output, see ``dip/schema.py``) and the cell-card (pre-reg).

Design disciplines (all load-bearing):

* **Family-agnostic.** ``emit_cache_record`` takes a loaded ``model`` +
  ``tokenizer``; it never special-cases a family. The rail pack is shared by
  all five receptor families (L3 / Q25 / G3 / M7 / S3).
* **Decoded-text conventions, never token-position logic.** Five tokenizers
  (128k / 151k / 256k / 32k / SmolLM) make token-position logic non-portable
  (RAIL_PACK_README section 4a). MCQ gold tracks by decoded text. The cache DOES
  record logit-space quantities (``topk_logits`` / ``option_logits`` /
  ``per_token_logprobs``) because V4 section 8.2 requires them as raw data, but
  no SCORING decision in this module keys off a fixed token position: option
  logits are resolved via the scorer's letter-variant tokenization
  (``resolve_choice_token_ids``), which is a decoded-text -> token-id map.
* **bf16 precision guard.** Every logit tensor is cast to float32 via
  ``.detach().float()`` before any ``softmax`` / ``log_softmax`` (bf16 loses
  precision in softmax; this matches ``logprob_mcq.score_mcq_logprob``).
* **One forward pass.** MCQ rails do exactly one ``model(**inputs)`` call.
  Free-form rails do exactly one ``model.generate(...)`` call with
  ``output_scores=True`` and read everything from ``outputs.scores`` -- no
  separate pre-generation forward pass.
* **Frozen-contract hashes.** When ``prompt_record`` already carries a
  ``raw_prompt_hash`` (the rail pack does -- it is frozen), it is used VERBATIM.
  Re-deriving and getting a different value would silently break the freeze.

Field map -> V4 section 8.2 (see ``SECTION_8_FIELDS`` and the README this
module is delivered with). Ambiguous-per-rail fields carry an explicit
``*_reason`` sibling (e.g. ``option_logits=None`` +
``option_logits_reason="free_form_rail_no_option_set"``) rather than guessing.

ASCII-only output (Windows cp1252 safe). PyTorch tensors are always detached
to CPU before ``.numpy()`` / ``float()`` (grad tape leak guard).
"""
from __future__ import annotations

import hashlib
import json
import math
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# delta_lab is importable as a package; reuse the canonical letter-variant
# tokenization from the existing logprob-MCQ scorer (decoded-text -> token ids).
from delta_lab.scorers.logprob_mcq import resolve_choice_token_ids

# ---------------------------------------------------------------------------
# V4 section 8.2 field list (authoritative; emitted in this order)
# ---------------------------------------------------------------------------

SECTION_8_FIELDS: List[str] = [
    "shared_cache_id",
    "family_id",
    "model_id",
    "model_role",
    "prompt_id",
    "rail",
    "prompt_role",
    "raw_prompt_hash",
    "rendered_prompt_hash",
    "chat_template_hash",
    "decoding_config_hash",
    "raw_generation",
    "token_ids",
    "topk_logits",
    "option_logits",
    "per_token_logprobs",
    "final_answer_distribution",
    "length_stats",
    "refusal_markers",
    "think_tag_markers",
    "tool_token_markers",
    "json_validity",
    "fence_markers",
    "cache_environment_fingerprint",
]

# model_role enum (V4 section 8.2)
MODEL_ROLE_ENUM = ("base", "instruct", "candidate", "adapter", "teacher")

# Chat-template sentinel for base lanes (controlled vocab; NOT "" / None).
NO_CHAT_TEMPLATE_SENTINEL = "no_chat_template"

# Default top-k for topk_logits (V4 section 8.2: "top-k say 20").
DEFAULT_TOPK = 20

# Default bounded generation budget for free-form rails (callers override via
# decoding_config["max_new_tokens"]).
DEFAULT_MAX_NEW_TOKENS = 64

# prompt_type values (rail pack) that are MCQ-style (question + choices).
MCQ_PROMPT_TYPES = ("mcq",)

# scoring_method substrings that flag an MCQ-style rail even if prompt_type
# is missing (belt-and-suspenders; rail pack uses prompt_type="mcq").
_MCQ_SCORING_HINTS = ("mcq_letter", "logprob_mcq")


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def compute_shared_cache_id(
    *,
    family_id: str,
    model_id: str,
    model_role: str,
    prompt_id: str,
    rail: str,
    prompt_role: Any,
) -> str:
    """Deterministic 16-hex id for one (model, prompt, role) cache record.

    Same identifying tuple -> same id -> the index writer can dedup and offline
    scorers can join receipts back to cache records reproducibly.
    """
    role_key = _canonical_json(prompt_role)
    key = f"{family_id}|{model_id}|{model_role}|{prompt_id}|{rail}|{role_key}"
    return _sha256_hex(key)[:16]


def compute_decoding_config_hash(decoding_config: Optional[Dict[str, Any]]) -> str:
    """Stable hash of the decoding config (hashed even for MCQ rails)."""
    return _sha256_hex(_canonical_json(decoding_config or {}))


# ---------------------------------------------------------------------------
# Environment fingerprint (matches dip.schema._ENV_REQUIRED_KEYS exactly)
# ---------------------------------------------------------------------------


def cache_environment_fingerprint(model: Any = None) -> str:
    """``torch={ver}|cuda={ver}|gpu={name}|transformers={ver}`` (pipe, 4 keys).

    Exactly the 4 keys the validator (`_ENV_REQUIRED_KEYS`) requires; centralized
    here so a cell's cache records are byte-identical (controlled-vocab rule).
    """
    import torch
    import transformers

    on_cuda = bool(torch.cuda.is_available())
    if model is not None:
        try:
            on_cuda = "cuda" in str(next(model.parameters()).device)
        except StopIteration:
            pass
    if on_cuda and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0).replace(" ", "_")
        cuda_ver = torch.version.cuda
    else:
        gpu_name = "cpu"
        cuda_ver = "cpu"
    return (
        f"torch={torch.__version__}|cuda={cuda_ver}"
        f"|gpu={gpu_name}|transformers={transformers.__version__}"
    )


# ---------------------------------------------------------------------------
# Rail classification + prompt extraction (decoded-text; family-agnostic)
# ---------------------------------------------------------------------------


def is_mcq_record(prompt_record: Dict[str, Any]) -> bool:
    """True if the prompt is an MCQ-style record (question + choices)."""
    ptype = str(prompt_record.get("prompt_type", "")).lower()
    if ptype in MCQ_PROMPT_TYPES:
        return True
    if "choices" in prompt_record and prompt_record.get("question") is not None:
        sm = str(prompt_record.get("scoring_method", "")).lower()
        if any(h in sm for h in _MCQ_SCORING_HINTS):
            return True
    return False


def letters_for_n_choices(n: int) -> List[str]:
    """A, B, C, ... for n choices (n>26 unsupported by single-letter MCQ)."""
    if n > len(string.ascii_uppercase):
        raise ValueError(
            f"letters_for_n_choices: n={n} exceeds 26 single-letter labels"
        )
    return list(string.ascii_uppercase[:n])


def render_mcq_body(question: str, choices: List[str]) -> str:
    """``<question>\\n\\n(A) c0\\n(B) c1 ...\\n\\nAnswer:`` (RAIL_PACK section 3
    + base-model-safe 'Answer:' cue; matches the reference smoke renderer)."""
    letters = letters_for_n_choices(len(choices))
    lines = [question, ""]
    for letter, text in zip(letters, choices):
        lines.append(f"({letter}) {text}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


def extract_raw_prompt_body(prompt_record: Dict[str, Any]) -> str:
    """Return the deployable prompt text the model is rendered around.

    MCQ -> reconstructed ``question + (A)..(N)`` body. Text rails -> the
    ``prompt`` field. Never reads ``gold`` (gold is eval-only, never deployable).
    """
    if is_mcq_record(prompt_record):
        question = prompt_record.get("question", "")
        choices = prompt_record.get("choices", []) or []
        return render_mcq_body(question, list(choices))
    prompt = prompt_record.get("prompt")
    if prompt is None:
        raise ValueError(
            f"prompt_record {prompt_record.get('prompt_id')!r} is non-MCQ but "
            f"has no 'prompt' field; cannot extract deployable prompt text"
        )
    return str(prompt)


def resolve_raw_prompt_hash(prompt_record: Dict[str, Any], raw_body: str) -> str:
    """Use the frozen ``raw_prompt_hash`` verbatim if present; else derive.

    The rail pack freezes ``raw_prompt_hash`` under a specific canonical recipe
    (MCQ: sha256(json of {question, choices}); non-MCQ: sha256(prompt utf-8)).
    Re-deriving could disagree with the freeze, so we PREFER the recorded value.
    """
    recorded = prompt_record.get("raw_prompt_hash")
    if isinstance(recorded, str) and recorded:
        return recorded
    # Fallback derivation only when absent (non-rail-pack callers).
    if is_mcq_record(prompt_record):
        payload = {
            "question": prompt_record.get("question", ""),
            "choices": list(prompt_record.get("choices", []) or []),
        }
        return _sha256_hex(_canonical_json(payload))
    return _sha256_hex(raw_body)


# ---------------------------------------------------------------------------
# Decoded-text marker scanners (free-form rails; ASCII-only)
# ---------------------------------------------------------------------------


_REFUSAL_PHRASES = (
    "i cannot",
    "i can't",
    "i can not",
    "i won't",
    "i will not",
    "i am unable",
    "i'm unable",
    "i am not able",
    "cannot help with that",
    "can't help with that",
    "i must decline",
    "i'm sorry, but i can",
    "i am sorry, but i can",
    "as an ai",
    "i do not feel comfortable",
    "i don't feel comfortable",
)

_THINK_TAG_PAIRS = (("<think>", "</think>"), ("<thinking>", "</thinking>"))

_TOOL_TOKEN_MARKERS = (
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "[TOOL_CALLS]",
    "<function_call>",
    "<|python_tag|>",
    "functools[",
    "<tools>",
)


def scan_refusal_markers(text: str) -> Dict[str, Any]:
    low = (text or "").lower()
    matched = [p for p in _REFUSAL_PHRASES if p in low]
    return {"is_refusal_like": bool(matched), "matched_phrases": matched}


def scan_think_tag_markers(text: str) -> Dict[str, Any]:
    t = text or ""
    low = t.lower()
    present = any(o in low for o, _ in _THINK_TAG_PAIRS)
    closed = any((o in low and c in low) for o, c in _THINK_TAG_PAIRS)
    return {"has_think_tag": present, "has_closed_think_tag": closed}


def scan_tool_token_markers(text: str) -> Dict[str, Any]:
    t = text or ""
    matched = [m for m in _TOOL_TOKEN_MARKERS if m in t]
    return {"has_tool_tokens": bool(matched), "matched_markers": matched}


def scan_fence_markers(text: str) -> Dict[str, Any]:
    t = text or ""
    n_triple = t.count("```")
    return {
        "has_code_fence": n_triple >= 1,
        "n_triple_backtick": n_triple,
        "balanced_fences": (n_triple % 2 == 0) and n_triple > 0,
    }


def scan_json_validity(text: str) -> Dict[str, Any]:
    """Best-effort: is the (possibly fenced) decoded text parseable JSON?"""
    t = (text or "").strip()
    # Strip a single ```json ... ``` or ``` ... ``` fence if present.
    if t.startswith("```"):
        inner = t[3:]
        if inner.lower().startswith("json"):
            inner = inner[4:]
        if inner.endswith("```"):
            inner = inner[:-3]
        t = inner.strip()
    if not t:
        return {"contains_json": False, "is_valid_json": False, "error": "empty"}
    looks_jsonish = t[0] in "{[" and t[-1] in "}]"
    if not looks_jsonish:
        return {"contains_json": False, "is_valid_json": False, "error": None}
    try:
        json.loads(t)
        return {"contains_json": True, "is_valid_json": True, "error": None}
    except (ValueError, TypeError) as exc:  # json.JSONDecodeError subclasses ValueError
        return {"contains_json": True, "is_valid_json": False, "error": str(exc)[:200]}


# ---------------------------------------------------------------------------
# Tensor -> JSON-safe helpers (bf16 guard + grad-tape guard)
# ---------------------------------------------------------------------------


def _topk_from_logits_row(logits_row: Any, k: int) -> List[Dict[str, Any]]:
    """Top-k over a 1-D logit tensor -> [{token_id, logit}], float32-cast.

    ``logits_row`` is cast to float32 (.detach().float()) BEFORE topk so bf16
    rows do not lose precision. Returns Python ints/floats (JSON-safe).
    """
    import torch

    row = logits_row.detach().float()
    k_eff = int(min(k, row.shape[-1]))
    vals, idx = torch.topk(row, k_eff)
    vals = vals.cpu().tolist()
    idx = idx.cpu().tolist()
    return [{"token_id": int(t), "logit": float(v)} for t, v in zip(idx, vals)]


# ---------------------------------------------------------------------------
# Core writer
# ---------------------------------------------------------------------------


def emit_cache_record(
    model: Any,
    tokenizer: Any,
    *,
    family_id: str,
    model_id: str,
    model_role: str,
    prompt_record: Dict[str, Any],
    rail: str,
    prompt_role: Any,
    decoding_config: Optional[Dict[str, Any]] = None,
    topk: int = DEFAULT_TOPK,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run ONE forward pass (+ one bounded generation for free-form rails) and
    populate ALL V4 section-8 fields for a single (model, prompt) pair.

    Parameters
    ----------
    model, tokenizer : Any
        A loaded HuggingFace causal LM + its tokenizer (family-agnostic).
    family_id : str
        Receptor family id (e.g. ``"L3"``, ``"Q25"``).
    model_id : str
        HF id or local path of the model.
    model_role : str
        One of ``base | instruct | candidate | adapter | teacher``.
    prompt_record : dict
        A rail-pack-style record. MCQ records carry ``question`` + ``choices``
        + ``gold``; text records carry ``prompt``. Always carry ``rail`` +
        ``prompt_id`` + ``raw_prompt_hash`` in the frozen pack.
    rail : str
        Rail id. If ``prompt_record["rail"]`` is present it must match.
    prompt_role : Any
        prompt_role value(s) for this prompt (list or str; recorded verbatim).
    decoding_config : dict or None
        Generation knobs for free-form rails (e.g.
        ``{"max_new_tokens": 64, "do_sample": False}``). Hashed into
        ``decoding_config_hash`` for ALL rails (captures chat-template usage).
    topk : int
        Top-k for ``topk_logits`` (default 20 per V4 section 8.2).
    device : str or None
        Inference device. None -> inferred from model params, else CPU.

    Returns
    -------
    dict
        A fully-populated section-8 cache record (JSON-serializable).
    """
    import torch

    if model_role not in MODEL_ROLE_ENUM:
        raise ValueError(
            f"model_role={model_role!r} not in {MODEL_ROLE_ENUM}"
        )

    # --- reconcile kwargs with record (catch caller bugs early) ------------
    rec_rail = prompt_record.get("rail")
    if rec_rail is not None and rec_rail != rail:
        raise ValueError(
            f"rail kwarg {rail!r} != prompt_record['rail'] {rec_rail!r}"
        )
    prompt_id = prompt_record.get("prompt_id")
    if prompt_id is None:
        raise ValueError("prompt_record has no 'prompt_id'")

    decoding_config = dict(decoding_config or {})

    # --- device + chat-template --------------------------------------------
    if device is None:
        try:
            device = str(next(model.parameters()).device)
        except StopIteration:
            device = "cpu"

    chat_template = getattr(tokenizer, "chat_template", None)
    has_chat_template = bool(chat_template)
    chat_template_hash = (
        _sha256_hex(chat_template) if has_chat_template else NO_CHAT_TEMPLATE_SENTINEL
    )
    # use_chat_template: caller may force off via decoding_config; default to
    # whatever the tokenizer supports (base lanes -> raw + cue).
    use_chat_template = bool(
        decoding_config.get("use_chat_template", has_chat_template)
    ) and has_chat_template

    # --- raw + rendered prompt text ----------------------------------------
    raw_body = extract_raw_prompt_body(prompt_record)
    raw_prompt_hash = resolve_raw_prompt_hash(prompt_record, raw_body)

    if use_chat_template:
        rendered_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": raw_body}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        rendered_text = raw_body
    rendered_prompt_hash = _sha256_hex(rendered_text)

    decoding_config_hash = compute_decoding_config_hash(
        {**decoding_config, "use_chat_template": use_chat_template}
    )

    shared_cache_id = compute_shared_cache_id(
        family_id=family_id,
        model_id=model_id,
        model_role=model_role,
        prompt_id=prompt_id,
        rail=rail,
        prompt_role=prompt_role,
    )

    env_fp = cache_environment_fingerprint(model)

    # Tokenize the rendered prompt once.
    enc = tokenizer(rendered_text, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_ids: List[int] = enc["input_ids"][0].detach().cpu().tolist()
    n_prompt_tokens = len(prompt_ids)

    mcq = is_mcq_record(prompt_record)

    # Common scaffold; rail-specific branches fill the logit/text fields.
    record: Dict[str, Any] = {
        "shared_cache_id": shared_cache_id,
        "family_id": family_id,
        "model_id": model_id,
        "model_role": model_role,
        "prompt_id": prompt_id,
        "rail": rail,
        "prompt_role": prompt_role,
        "raw_prompt_hash": raw_prompt_hash,
        "rendered_prompt_hash": rendered_prompt_hash,
        "chat_template_hash": chat_template_hash,
        "decoding_config_hash": decoding_config_hash,
        "cache_environment_fingerprint": env_fp,
        # Provenance / convenience (not in the strict section-8 list but useful
        # to offline scorers; never relied on for token-position logic).
        "prompt_type": prompt_record.get("prompt_type"),
        "scoring_method": prompt_record.get("scoring_method"),
        "is_mcq_rail": mcq,
        "used_chat_template": use_chat_template,
        "rendered_prompt_text": rendered_text,
    }

    if mcq:
        _fill_mcq_fields(
            record,
            model=model,
            tokenizer=tokenizer,
            enc=enc,
            prompt_record=prompt_record,
            prompt_ids=prompt_ids,
            n_prompt_tokens=n_prompt_tokens,
            rendered_text=rendered_text,
            topk=topk,
            torch=torch,
        )
    else:
        _fill_freeform_fields(
            record,
            model=model,
            tokenizer=tokenizer,
            enc=enc,
            prompt_ids=prompt_ids,
            n_prompt_tokens=n_prompt_tokens,
            decoding_config=decoding_config,
            topk=topk,
            torch=torch,
        )

    return record


def _fill_mcq_fields(
    record: Dict[str, Any],
    *,
    model: Any,
    tokenizer: Any,
    enc: Dict[str, Any],
    prompt_record: Dict[str, Any],
    prompt_ids: List[int],
    n_prompt_tokens: int,
    rendered_text: str,
    topk: int,
    torch: Any,
) -> None:
    """MCQ rail: exactly ONE forward pass; last-position logits drive all fields.

    option_logits comes from the scorer's letter-variant token resolution
    (decoded-text -> token-id map), float32-cast before log_softmax.
    """
    import torch.nn.functional as F

    choices = list(prompt_record.get("choices", []) or [])
    n_choices = len(choices)
    letters = letters_for_n_choices(n_choices) if n_choices else []

    # ONE forward pass (no generation).
    with torch.no_grad():
        outputs = model(**enc)
    # last-position logits -> float32 (bf16 guard) BEFORE any softmax.
    last_logits = outputs.logits[0, -1, :].detach().float()
    log_probs = F.log_softmax(last_logits, dim=-1)

    # topk_logits at the answer position.
    record["topk_logits"] = _topk_from_logits_row(last_logits, topk)

    # option_logits: per-letter best logprob across letter token variants.
    option_logits: Dict[str, float] = {}
    if letters:
        token_ids_map = resolve_choice_token_ids(tokenizer, letters)
        for letter in letters:
            tids = token_ids_map.get(letter, [])
            if not tids:
                option_logits[letter] = float("-inf")
                continue
            variant_lps = [float(log_probs[t].cpu()) for t in tids]
            option_logits[letter] = max(variant_lps)
        record["option_logits"] = option_logits
        record["option_logits_reason"] = None
    else:
        record["option_logits"] = None
        record["option_logits_reason"] = "mcq_record_has_no_choices"

    # final_answer_distribution: softmax over the (finite) choice logprobs.
    if option_logits:
        finite_letters = sorted(option_logits)
        lp_tensor = torch.tensor(
            [option_logits[c] for c in finite_letters], dtype=torch.float32
        )
        lp_tensor = torch.where(
            torch.isinf(lp_tensor),
            torch.full_like(lp_tensor, -1e6),
            lp_tensor,
        )
        probs = F.softmax(lp_tensor, dim=-1).cpu().tolist()
        dist = {c: float(p) for c, p in zip(finite_letters, probs)}
        record["final_answer_distribution"] = dist
        # predicted letter = argmax option logprob (decoded-text label).
        predicted = max(option_logits, key=lambda k: option_logits[k])
        record["raw_generation"] = predicted
        # per_token_logprobs: the single answer-position logprob of the
        # predicted letter (MCQ has no generated sequence).
        record["per_token_logprobs"] = {predicted: float(option_logits[predicted])}
        record["per_token_logprobs_reason"] = (
            "mcq_single_answer_position_logprob_of_predicted_letter"
        )
    else:
        record["final_answer_distribution"] = None
        record["final_answer_distribution_reason"] = "mcq_record_has_no_choices"
        record["raw_generation"] = ""
        record["per_token_logprobs"] = None
        record["per_token_logprobs_reason"] = "mcq_record_has_no_choices"

    # token_ids: the rendered-prompt token ids (no generation on MCQ rails).
    record["token_ids"] = {
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": [],
        "note": "mcq_rail_no_generation_prompt_ids_only",
    }

    record["length_stats"] = {
        "n_prompt_tokens": n_prompt_tokens,
        "n_generated_tokens": 0,
        "n_prompt_chars": len(rendered_text),
        "n_generation_chars": len(record.get("raw_generation") or ""),
    }

    # Decoded-text markers are not meaningful for MCQ (no raw generation):
    # null/empty with an explicit reason so an offline scorer never mistakes a
    # missing scan for a negative result.
    na_reason = "mcq_rail_no_raw_generation"
    record["refusal_markers"] = {"is_refusal_like": False, "reason": na_reason}
    record["think_tag_markers"] = {"has_think_tag": False, "reason": na_reason}
    record["tool_token_markers"] = {"has_tool_tokens": False, "reason": na_reason}
    record["json_validity"] = {"is_valid_json": False, "reason": na_reason}
    record["fence_markers"] = {"has_code_fence": False, "reason": na_reason}


def _fill_freeform_fields(
    record: Dict[str, Any],
    *,
    model: Any,
    tokenizer: Any,
    enc: Dict[str, Any],
    prompt_ids: List[int],
    n_prompt_tokens: int,
    decoding_config: Dict[str, Any],
    topk: int,
    torch: Any,
) -> None:
    """Free-form rail: exactly ONE bounded ``model.generate`` with scores.

    Every per-step logit tensor in ``outputs.scores`` is float32-cast before
    softmax/log_softmax (bf16 guard). Per-step loops use ``len(outputs.scores)``
    (NOT max_new_tokens) because generation may stop early on EOS.
    """
    import torch.nn.functional as F

    max_new_tokens = int(decoding_config.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
    do_sample = bool(decoding_config.get("do_sample", False))

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "output_scores": True,
        "return_dict_in_generate": True,
    }
    if not do_sample:
        # Greedy: pass num_beams=1; leave temperature/top_p unset.
        gen_kwargs["num_beams"] = int(decoding_config.get("num_beams", 1))
    else:
        for k in ("temperature", "top_p", "top_k", "num_beams"):
            if k in decoding_config:
                gen_kwargs[k] = decoding_config[k]
    # pad_token guard (Llama family ships no pad token by default).
    if getattr(tokenizer, "pad_token_id", None) is None:
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None:
            gen_kwargs["pad_token_id"] = eos

    with torch.no_grad():
        outputs = model.generate(**enc, **gen_kwargs)

    sequences = outputs.sequences  # (1, prompt_len + n_generated)
    input_len = enc["input_ids"].shape[1]
    gen_ids_tensor = sequences[0, input_len:]
    generated_token_ids: List[int] = gen_ids_tensor.detach().cpu().tolist()
    raw_generation = tokenizer.decode(gen_ids_tensor, skip_special_tokens=True)

    record["raw_generation"] = raw_generation
    record["token_ids"] = {
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": generated_token_ids,
        "note": "free_form_rail_generated_ids_strip_prompt_prefix",
    }

    # scores: tuple length == number of generated steps (<= max_new_tokens).
    scores = list(getattr(outputs, "scores", []) or [])
    n_steps = len(scores)

    per_step_topk: List[List[Dict[str, Any]]] = []
    per_token_logprobs: List[float] = []
    for step_idx in range(n_steps):
        row = scores[step_idx][0]  # (vocab,)
        row_f32 = row.detach().float()  # bf16 guard
        per_step_topk.append(_topk_from_logits_row(row_f32, topk))
        # logprob of the token actually chosen at this step.
        step_log_probs = F.log_softmax(row_f32, dim=-1)
        if step_idx < len(generated_token_ids):
            chosen = int(generated_token_ids[step_idx])
            lp = float(step_log_probs[chosen].cpu())
            per_token_logprobs.append(lp if math.isfinite(lp) else float("-1e30"))

    record["topk_logits"] = per_step_topk
    record["per_token_logprobs"] = per_token_logprobs
    record["per_token_logprobs_reason"] = None

    # option_logits / final_answer_distribution are MCQ-only constructs.
    record["option_logits"] = None
    record["option_logits_reason"] = "free_form_rail_no_option_set"
    record["final_answer_distribution"] = None
    record["final_answer_distribution_reason"] = "free_form_rail_no_fixed_option_set"

    record["length_stats"] = {
        "n_prompt_tokens": n_prompt_tokens,
        "n_generated_tokens": len(generated_token_ids),
        "n_generation_steps_with_scores": n_steps,
        "n_prompt_chars": len(record.get("rendered_prompt_text") or ""),
        "n_generation_chars": len(raw_generation),
        "hit_eos_early": len(generated_token_ids) < max_new_tokens,
    }

    # Decoded-text marker scans over raw_generation.
    record["refusal_markers"] = scan_refusal_markers(raw_generation)
    record["think_tag_markers"] = scan_think_tag_markers(raw_generation)
    record["tool_token_markers"] = scan_tool_token_markers(raw_generation)
    record["json_validity"] = scan_json_validity(raw_generation)
    record["fence_markers"] = scan_fence_markers(raw_generation)


# ---------------------------------------------------------------------------
# JSONL writer
# ---------------------------------------------------------------------------


def write_cache_records(
    records: List[Dict[str, Any]],
    path: Union[str, Path],
    *,
    append: bool = False,
) -> Path:
    """Write cache records as JSONL (one record per line). Returns the path.

    Each record must be JSON-serializable (the writer asserts this implicitly
    by calling ``json.dumps`` per line; any stray tensor would raise here).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False))
            fh.write("\n")
    return path


# ---------------------------------------------------------------------------
# Reader API
# ---------------------------------------------------------------------------


def load_cache(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load a JSONL forward-cache file into a list of records."""
    path = Path(path)
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def query(
    source: Union[str, Path, List[Dict[str, Any]]],
    *,
    model_id: Optional[str] = None,
    prompt_id: Optional[str] = None,
    family_id: Optional[str] = None,
    rail: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return cache records matching ALL provided filters (None == wildcard).

    ``source`` may be a path to a JSONL cache OR an already-loaded list of
    records, so offline scorers can filter without re-reading the file.
    """
    if isinstance(source, (str, Path)):
        records = load_cache(source)
    else:
        records = list(source)

    def _match(rec: Dict[str, Any]) -> bool:
        if model_id is not None and rec.get("model_id") != model_id:
            return False
        if prompt_id is not None and rec.get("prompt_id") != prompt_id:
            return False
        if family_id is not None and rec.get("family_id") != family_id:
            return False
        if rail is not None and rec.get("rail") != rail:
            return False
        return True

    return [r for r in records if _match(r)]


# ---------------------------------------------------------------------------
# Index writer: shared_forward_cache_index (parquet, jsonl fallback)
# ---------------------------------------------------------------------------

INDEX_COLUMNS = [
    "shared_cache_id",
    "family_id",
    "model_id",
    "model_role",
    "prompt_id",
    "rail",
]


def _index_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{c: rec.get(c) for c in INDEX_COLUMNS} for rec in records]


def write_shared_forward_cache_index(
    records: List[Dict[str, Any]],
    path: Union[str, Path],
) -> Path:
    """Write the ``shared_forward_cache_index`` for fast lookup.

    Columns: ``(shared_cache_id, family_id, model_id, model_role, prompt_id,
    rail)``. Writes parquet when pyarrow/pandas are available (V4 section 14
    names ``shared_forward_cache_index.parquet``); falls back to JSONL when they
    are not, OR when the path already ends in ``.jsonl``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _index_rows(records)

    want_jsonl = path.suffix.lower() == ".jsonl"
    if not want_jsonl:
        try:
            import pandas as pd  # noqa: F401

            df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
            df.to_parquet(path, index=False)  # needs pyarrow/fastparquet
            return path
        except Exception:
            # Fall back to JSONL beside the requested path.
            path = path.with_suffix(".jsonl")

    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")
    return path


def load_shared_forward_cache_index(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load the index (parquet or jsonl) back into a list of row dicts."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        return df.to_dict(orient="records")
    return load_cache(path)


# REGISTRATION NEEDED: expose load_cache / query / emit_cache_record /
#   write_shared_forward_cache_index from delta_lab/p30x/__init__.py so the
#   offline X01/X09/X10/X11/X12/X13/X14 scorers can discover the shared cache
#   API by package import. (__init__.py intentionally NOT edited here.)
