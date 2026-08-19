"""Compute SHA-256 hashes of source files for the run audit trail.

R8 §C3 requirement: every run must log "Script git hash or file hash"
so that, when interpreting an old run, the analyst can verify the
exact code version that produced the artifacts.

This module hashes every Python file under ``scripts/`` and
``delta_lab/`` (the two directories the framework's behavior depends
on). Tests, configs, docs, and data files are excluded — they don't
affect the producer's output schema.

The hashes are deterministic (file content only, no metadata) and
fast (SHA-256 over a few hundred KB of source ~ 5 ms).

Use from ``run_stage_e.main()``::

    from delta_lab.script_hashes import compute_script_hashes
    ledger.log("script_hashes", compute_script_hashes(project_root))

The resulting hashes also propagate into ``run_summary.json`` via the
``RunSummary.environment`` dict.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable


# Directories whose Python files affect producer behavior.
DEFAULT_HASH_DIRS = ("scripts", "delta_lab")


def hash_file(path: Path) -> str:
    """SHA-256 hex digest of a single file's content."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_script_hashes(
    project_root: Path,
    *,
    dirs: Iterable[str] = DEFAULT_HASH_DIRS,
    glob_pattern: str = "*.py",
) -> Dict[str, str]:
    """Return a dict mapping relative path -> sha256 hex digest.

    Walks each directory under `project_root` and hashes every file
    matching `glob_pattern`. Paths in the result are POSIX-relative to
    `project_root` so they're stable across OSes.

    Used at the top of `run_stage_e.main()` to log the producer's
    code identity. The full-tree hash is also derivable from this dict
    by hashing its sorted JSON serialization, but typically you want
    the per-file dict so a diff between runs identifies which file
    changed.
    """
    out: Dict[str, str] = {}
    project_root = Path(project_root).resolve()
    for d in dirs:
        base = project_root / d
        if not base.is_dir():
            continue
        for f in sorted(base.rglob(glob_pattern)):
            if not f.is_file():
                continue
            # Skip __pycache__ and other auto-generated files
            if "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            rel = f.relative_to(project_root).as_posix()
            out[rel] = hash_file(f)
    return out


def aggregate_hash(hashes: Dict[str, str]) -> str:
    """Single SHA-256 digest summarizing the whole hash dict.

    Useful as a one-line "code version identity" in run_summary or
    operator logs. Computed by hashing the canonical JSON of the
    sorted (path, digest) pairs so it's deterministic across runs.
    """
    import json
    canonical = json.dumps(sorted(hashes.items()), separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
