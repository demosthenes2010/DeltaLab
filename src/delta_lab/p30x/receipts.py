"""P30X shared DIP receipt emitter (Gap from L3-validation).

Every P30X cell that scores prompts emits one JSONL line per scored prompt
that conforms to ``dip/schema.py::DIPReceipt`` (the strict-14 required +
optional fields).  This module is the SINGLE place that:

  * computes the canonical environment fingerprint (the 4-key form the DIP
    validator requires: ``torch=...|cuda=...|gpu=...|transformers=...``),
  * builds a DIPReceipt, validates it FAIL-CLOSED (raises on any empty
    required field -- the schema validator only checks key *presence*, so
    emptiness is enforced here), and
  * writes pre-merged receipt+extras dicts to a JSONL file.

The strict-14 fields are what the validator checks.  X10/X11
direction-blindness analysis (and the real P30-134 emitter, which carries
~9 extras) needs additional per-prompt diagnostics -- choice_logprobs,
confidence, top_margin, predicted_choice, choice_set, peer_candidate_id,
kl_peer_to_this, kl_this_to_peer, ...  Those ride along as ``extras`` on the
emitted JSONL line BEYOND the strict-14.  The DIP validator ignores unknown
keys, so extras never break validation.

env fingerprint format (P30X_CONTROLLED_VOCAB.md "env fingerprint format"):
    torch={ver}|cuda={ver}|gpu={name}|transformers={ver}
exactly these 4 keys, pipe-delimited (validator ``_ENV_REQUIRED_KEYS``).
Computed once per run via ``p30x_env_fingerprint()``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

from dip.schema import DIPReceipt, validate_receipt

__all__ = [
    "p30x_env_fingerprint",
    "emit_receipt",
    "write_receipts_jsonl",
    "sha256_text",
]

# ---------------------------------------------------------------------------
# Hashing helper
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    """Lowercase hex SHA-256 of a UTF-8 string (matches DIP ``_is_hex64``)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Environment fingerprint -- compute once per run
# ---------------------------------------------------------------------------

# Cached module-level fingerprint so a long run pays the import/probe cost once
# and every receipt in the run carries a byte-identical string.
_ENV_FINGERPRINT_CACHE: Optional[str] = None


def p30x_env_fingerprint() -> str:
    """Return EXACTLY ``torch={ver}|cuda={ver}|gpu={name}|transformers={ver}``.

    Four keys, pipe-delimited, in this order.  These are the keys the DIP
    validator's ``_ENV_REQUIRED_KEYS`` set demands.  Values degrade to
    ``unknown`` / ``none`` if a probe fails, but the 4 keys are ALWAYS
    present so the receipt validates.  Computed once and cached for the
    lifetime of the process.
    """
    global _ENV_FINGERPRINT_CACHE
    if _ENV_FINGERPRINT_CACHE is not None:
        return _ENV_FINGERPRINT_CACHE

    torch_ver = "unknown"
    cuda_ver = "none"
    gpu_name = "none"
    transformers_ver = "unknown"

    try:
        import torch  # type: ignore

        torch_ver = str(getattr(torch, "__version__", "unknown"))
        cuda_attr = getattr(getattr(torch, "version", None), "cuda", None)
        if cuda_attr:
            cuda_ver = str(cuda_attr)
        try:
            if torch.cuda.is_available():  # type: ignore[attr-defined]
                gpu_name = str(torch.cuda.get_device_name(0))  # type: ignore[attr-defined]
        except Exception:
            gpu_name = "none"
    except Exception:
        pass

    try:
        import transformers  # type: ignore

        transformers_ver = str(getattr(transformers, "__version__", "unknown"))
    except Exception:
        pass

    # Sanitize: pipes / equals inside a value would corrupt the key parse the
    # validator does (``part.split("=", 1)``).  Replace them defensively.
    def _clean(v: str) -> str:
        return v.replace("|", "_").replace("=", "_")

    _ENV_FINGERPRINT_CACHE = (
        f"torch={_clean(torch_ver)}"
        f"|cuda={_clean(cuda_ver)}"
        f"|gpu={_clean(gpu_name)}"
        f"|transformers={_clean(transformers_ver)}"
    )
    return _ENV_FINGERPRINT_CACHE


# ---------------------------------------------------------------------------
# Receipt emitter
# ---------------------------------------------------------------------------

# Required string fields that MUST be non-empty (fail-closed).  The DIP
# validator checks presence only; this list enforces emptiness here so a
# run errors rather than silently emitting a legacy-grade receipt.
_REQUIRED_NONEMPTY_STR = (
    "run_id",
    "candidate_id",
    "route_id",
    "prompt_id",
    "scorer_name",
    "scorer_version",
    "environment_fingerprint",
    "raw_prompt_text",
    "raw_response_text",
)


def emit_receipt(
    *,
    run_id: str,
    candidate_id: str,
    route_id: str,
    scorer_name: str,
    scorer_version: str,
    scorer_config_hash: str,
    environment_fingerprint: str,
    rail_contribution: str,
    prompt_id: str,
    raw_prompt_text: str,
    raw_prompt_sha256: str,
    expected_constraints_or_gold: Any,
    raw_response_text: str,
    score: float,
    extras: Optional[Mapping[str, Any]] = None,
) -> DIPReceipt:
    """Build + validate a DIPReceipt FAIL-CLOSED; return the dataclass.

    Parameter -> field-name mapping notes:
      * ``raw_prompt_sha256`` (the prompt's precomputed SHA) populates the
        schema field ``prompt_text_sha256_full``.
      * ``raw_response_sha256_full`` and ``timestamp`` are computed INTERNALLY
        (the caller never supplies them).

    ``extras`` are NOT placed on the dataclass (the strict schema has no slot
    for them).  They are returned to the caller via the dataclass only insofar
    as the caller merges them at write time -- see ``write_receipts_jsonl``.
    The X10/X11 direction-blindness analysis needs them (choice_logprobs,
    confidence, top_margin, predicted_choice, choice_set, peer_candidate_id,
    kl_peer_to_this, kl_this_to_peer, ...); they survive onto the JSONL line
    beyond the strict-14.

    Raises
    ------
    ValueError
        If any required string field is empty/blank, or if the assembled
        receipt fails ``validate_receipt`` (fail-closed).
    """
    # 1. Fail-closed emptiness checks BEFORE building (validator won't catch
    #    empty strings -- it only checks key presence).
    local_required = {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "route_id": route_id,
        "prompt_id": prompt_id,
        "scorer_name": scorer_name,
        "scorer_version": scorer_version,
        "environment_fingerprint": environment_fingerprint,
        "raw_prompt_text": raw_prompt_text,
        "raw_response_text": raw_response_text,
    }
    for fname in _REQUIRED_NONEMPTY_STR:
        val = local_required[fname]
        if not isinstance(val, str) or val.strip() == "":
            raise ValueError(
                f"emit_receipt fail-closed: required field {fname!r} is empty "
                f"or not a non-empty string (got {val!r})"
            )

    if expected_constraints_or_gold is None:
        raise ValueError(
            "emit_receipt fail-closed: expected_constraints_or_gold is required "
            "(pass the gold/constraints payload, never None)"
        )

    # 2. Internal-computed fields.
    raw_response_sha256_full = sha256_text(raw_response_text)
    timestamp = datetime.now(timezone.utc).isoformat()

    # 3. Build the dataclass.
    receipt = DIPReceipt(
        run_id=run_id,
        candidate_id=candidate_id,
        route_id=route_id,
        prompt_id=prompt_id,
        prompt_text_sha256_full=raw_prompt_sha256,
        raw_prompt_text=raw_prompt_text,
        raw_response_text=raw_response_text,
        raw_response_sha256_full=raw_response_sha256_full,
        scorer_name=scorer_name,
        scorer_version=scorer_version,
        expected_constraints_or_gold=expected_constraints_or_gold,
        score=float(score),
        environment_fingerprint=environment_fingerprint,
        timestamp=timestamp,
        scorer_config_hash=(scorer_config_hash or None),
        rail_contribution=(rail_contribution or None),
    )

    # 4. Validate fail-closed against the DIP schema.
    valid, errors = validate_receipt(dataclasses.asdict(receipt))
    if not valid:
        raise ValueError(
            f"emit_receipt fail-closed: DIPReceipt failed validate_receipt for "
            f"prompt_id={prompt_id!r}, candidate_id={candidate_id!r}: {errors}"
        )

    return receipt


# ---------------------------------------------------------------------------
# JSONL writer
# ---------------------------------------------------------------------------


def _to_line_dict(item: Any, extras: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Normalize an emit item to a flat dict: strict-14 (+optional) plus extras.

    ``item`` may be:
      * a ``DIPReceipt`` (dataclass), optionally with separate ``extras``;
      * a ``(DIPReceipt, extras_dict)`` tuple; or
      * an already-merged ``dict`` (the validator ignores unknown keys).
    """
    item_extras: Dict[str, Any] = dict(extras) if extras else {}
    if isinstance(item, tuple) and len(item) == 2:
        receipt_obj, tuple_extras = item
        if tuple_extras:
            item_extras.update(tuple_extras)
        item = receipt_obj

    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        base = dataclasses.asdict(item)
    elif isinstance(item, Mapping):
        base = dict(item)
    else:
        raise TypeError(
            f"write_receipts_jsonl: unsupported receipt item type {type(item).__name__}"
        )

    # Extras ride along BEYOND the strict-14.  Strict fields win on a name clash
    # (extras must never overwrite a validated field).
    merged = {**item_extras, **base}
    return merged


def write_receipts_jsonl(
    receipts_with_extras: Iterable[Any],
    path: Any,
) -> int:
    """Write receipts (with their extras) to ``path`` as JSONL; return count.

    Each element of ``receipts_with_extras`` is one of:
      * a ``DIPReceipt`` dataclass,
      * a ``(DIPReceipt, extras_dict)`` tuple, or
      * a pre-merged ``dict``.

    Strict-14 (+optional) fields always land; ``extras`` keys are appended on
    the same line beyond the strict-14 (the DIP validator ignores them but
    X10/X11 direction-blindness analysis consumes them).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for item in receipts_with_extras:
            line_dict = _to_line_dict(item)
            f.write(json.dumps(line_dict, ensure_ascii=False) + "\n")
            count += 1
    return count


# REGISTRATION NEEDED:
#   Symbols to re-export from delta_lab/p30x/__init__.py so cells can do
#   `from delta_lab.p30x import emit_receipt, p30x_env_fingerprint,
#    write_receipts_jsonl`:
#       - p30x_env_fingerprint
#       - emit_receipt
#       - write_receipts_jsonl
#   Add to delta_lab/p30x/__init__.py:
#       from .receipts import (
#           emit_receipt,
#           p30x_env_fingerprint,
#           write_receipts_jsonl,
#       )
#   (This file does NOT edit __init__.py itself per the build's "new files
#    only; markers not edits" rule.)
