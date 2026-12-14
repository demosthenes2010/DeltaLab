"""DIP Receipt Schema v0.1 -- validation and dataclass definition.

Mirrors DIP_RECEIPT_SCHEMA_V0_1.yaml from P27 Lane 7.  Every P27+ run
MUST emit one JSONL line per scored prompt conforming to this schema.
The fail-closed rule applies: if any required field cannot be populated,
the run MUST error rather than silently emitting a legacy-grade receipt.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Field catalogues (derived from DIP_RECEIPT_SCHEMA_V0_1.yaml at design time)
# ---------------------------------------------------------------------------

REQUIRED_FIELDS: Tuple[str, ...] = (
    "run_id",
    "candidate_id",
    "route_id",
    "prompt_id",
    "prompt_text_sha256_full",
    "raw_prompt_text",
    "raw_response_text",
    "raw_response_sha256_full",
    "scorer_name",
    "scorer_version",
    "expected_constraints_or_gold",
    "score",
    "environment_fingerprint",
    "timestamp",
)

OPTIONAL_FIELDS: Tuple[str, ...] = (
    "scorer_config_hash",
    "per_constraint_scores",
    "fallback_flags",
    "rail_contribution",
)

# ---------------------------------------------------------------------------
# Compiled patterns for validation
# ---------------------------------------------------------------------------

_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_ENV_REQUIRED_KEYS = {"torch", "cuda", "gpu", "transformers"}
# Loose ISO 8601 check: YYYY-MM-DDThh:mm:ss with optional fractional
# seconds and a timezone designator (Z or +/-HH:MM).
_ISO8601_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
    r"(\.\d+)?"
    r"(Z|[+\-]\d{2}:\d{2})$"
)


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class DIPReceipt:
    """Mirrors DIP_RECEIPT_SCHEMA_V0_1 required + optional fields."""

    run_id: str
    candidate_id: str
    route_id: str
    prompt_id: str
    prompt_text_sha256_full: str
    raw_prompt_text: str
    raw_response_text: str
    raw_response_sha256_full: str
    scorer_name: str
    scorer_version: str
    expected_constraints_or_gold: Any
    score: float
    environment_fingerprint: str
    timestamp: str

    # Optional fields
    scorer_config_hash: Optional[str] = None
    per_constraint_scores: Optional[Dict[str, Any]] = None
    fallback_flags: Optional[List[str]] = field(default_factory=list)
    rail_contribution: Optional[str] = None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_receipt(data: dict) -> Tuple[bool, List[str]]:
    """Validate a dict against DIP_RECEIPT_SCHEMA_V0_1.

    Returns
    -------
    (valid, errors) where *valid* is True when errors is empty.
    """
    errors: List[str] = []

    # 1. Required-field presence
    for f in REQUIRED_FIELDS:
        if f not in data:
            errors.append(f"missing required field: {f}")

    # Short-circuit: if key fields are absent further checks are meaningless
    if errors:
        return (False, errors)

    # 2. score must be a number in [0.0, 1.0]
    score = data["score"]
    if not isinstance(score, (int, float)):
        errors.append(f"score must be a number, got {type(score).__name__}")
    elif not (0.0 <= float(score) <= 1.0):
        errors.append(f"score must be in [0.0, 1.0], got {score}")

    # 3. SHA-256 fields: 64 hex characters AND content digest verification
    for sha_field, text_field in (
        ("prompt_text_sha256_full", "raw_prompt_text"),
        ("raw_response_sha256_full", "raw_response_text"),
    ):
        val = data.get(sha_field, "")
        if not isinstance(val, str) or not _SHA256_PATTERN.match(val):
            errors.append(
                f"{sha_field} must be a 64-character hex SHA-256 digest"
            )
        else:
            raw_text = data.get(text_field)
            if isinstance(raw_text, str):
                computed = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
                if computed != val.lower():
                    errors.append(
                        f"{sha_field} does not match sha256({text_field}): "
                        f"claimed {val}, computed {computed}"
                    )

    # Optional scorer_config_hash, if present, must also be valid SHA-256
    cfg_hash = data.get("scorer_config_hash")
    if cfg_hash is not None:
        if not isinstance(cfg_hash, str) or not _SHA256_PATTERN.match(cfg_hash):
            errors.append(
                "scorer_config_hash, when present, must be a 64-character "
                "hex SHA-256 digest"
            )

    # 4. environment_fingerprint must contain required keys
    env_fp = data.get("environment_fingerprint", "")
    if isinstance(env_fp, str):
        present_keys = set()
        for part in env_fp.split("|"):
            if "=" in part:
                present_keys.add(part.split("=", 1)[0].strip())
        missing_env = _ENV_REQUIRED_KEYS - present_keys
        if missing_env:
            errors.append(
                f"environment_fingerprint missing required keys: "
                f"{sorted(missing_env)}"
            )
    else:
        errors.append("environment_fingerprint must be a string")

    # 5. timestamp must be ISO 8601 with timezone
    ts = data.get("timestamp", "")
    if not isinstance(ts, str) or not _ISO8601_PATTERN.match(ts):
        errors.append(
            "timestamp must be ISO 8601 with timezone designator "
            "(e.g. 2026-05-26T14:30:00+00:00)"
        )

    # 6. String-type checks on all string required fields
    for str_field in (
        "run_id", "candidate_id", "route_id", "prompt_id",
        "raw_prompt_text", "raw_response_text",
        "scorer_name", "scorer_version",
    ):
        val = data.get(str_field)
        if val is not None and not isinstance(val, str):
            errors.append(f"{str_field} must be a string")

    # 7. fallback_flags, if present, must be a list of strings
    ff = data.get("fallback_flags")
    if ff is not None:
        if not isinstance(ff, list):
            errors.append("fallback_flags must be a list")
        elif not all(isinstance(f, str) for f in ff):
            errors.append("fallback_flags entries must be strings")

    return (len(errors) == 0, errors)
