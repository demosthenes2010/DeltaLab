"""Retention-Safe Delta Lab v0.1 — same-parent model delta triage and merge harness."""

__version__ = "0.1.0"

# PROBE-TOOLKIT-001: re-export probe_construction so downstream
# modules (Memory Forge, LongContext Lab) can import via the
# package root.
from . import probe_construction  # noqa: F401
