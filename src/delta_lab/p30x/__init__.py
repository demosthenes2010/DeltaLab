"""P30X cross-receptor canon shared package (receipts, forward cache, gate0, scorers glue)."""
from __future__ import annotations

# P30X integration pass: re-export the shared receipt + forward-cache APIs so
# cells can do ``from delta_lab.p30x import emit_receipt, ...`` /
# ``from delta_lab.p30x import emit_cache_record, ...`` per the per-module
# ``# REGISTRATION NEEDED:`` markers in receipts.py and forward_cache.py.
from .receipts import (  # noqa: F401
    emit_receipt,
    p30x_env_fingerprint,
    write_receipts_jsonl,
)
from .forward_cache import (  # noqa: F401
    emit_cache_record,
    load_cache,
    query,
    write_shared_forward_cache_index,
)

__all__ = [
    # receipts (DIP receipt emitter; strict-14 + extras)
    "emit_receipt",
    "p30x_env_fingerprint",
    "write_receipts_jsonl",
    # forward_cache (V4 section 8 shared forward-pass cache)
    "emit_cache_record",
    "load_cache",
    "query",
    "write_shared_forward_cache_index",
]
