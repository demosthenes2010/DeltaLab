"""Small config parsing primitives shared by framework entrypoints."""
from __future__ import annotations

from typing import Any


def parse_bool(value: Any, *, field_name: str) -> bool:
    """Parse boolean config values without Python truthiness surprises.

    YAML booleans arrive as ``bool`` already, but CLI/env-generated configs
    sometimes pass ``"false"`` as a string. ``bool("false")`` is ``True``,
    so framework code should use this helper at config boundaries.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    raise TypeError(
        f"{field_name} must be a boolean or boolean string, "
        f"got {value!r}"
    )


def parse_int(value: Any, *, field_name: str) -> int:
    """Parse an integer config value without accepting bools or floats.

    ``int(True) == 1`` and ``int(10.5) == 10`` are both bad config-boundary
    behaviors for run sizing. Strings are accepted only when they spell an
    integer exactly, which keeps generated YAML/JSON configs usable.
    """
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer, got boolean {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if normalized and normalized.lstrip("+-").isdigit():
            return int(normalized)
    raise TypeError(f"{field_name} must be an integer, got {value!r}")


def parse_positive_int(value: Any, *, field_name: str) -> int:
    """Parse an integer config value that must be >= 1."""
    parsed = parse_int(value, field_name=field_name)
    if parsed < 1:
        raise ValueError(f"{field_name} must be >= 1, got {parsed}")
    return parsed


def parse_nonnegative_int(value: Any, *, field_name: str) -> int:
    """Parse an integer config value that must be >= 0."""
    parsed = parse_int(value, field_name=field_name)
    if parsed < 0:
        raise ValueError(f"{field_name} must be >= 0, got {parsed}")
    return parsed
