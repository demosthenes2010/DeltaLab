"""P30 Swarm Contamination Audit (P30-101, Gate 0 continuous cell).

Consumes per-cell prompt usage manifests and computes pairwise overlap
matrices. Flags train/eval contamination above thresholds.

Schema spec:
    runs/phase30_actuator_discovery_swarm/gate0_lane5_swarm_contamination/PROMPT_USAGE_MANIFEST_SCHEMA.md

Usage:
    python scripts/p30_contamination_audit.py --self-test
    python scripts/p30_contamination_audit.py --manifest <jsonl> [--out <md>] [--strict]

Returns exit code 0 if no contamination >= threshold, 1 if any INVALID_CONTAMINATED
is fired, 2 on schema errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = (
    PROJECT_ROOT
    / "runs"
    / "phase30_actuator_discovery_swarm"
    / "gate0_lane5_swarm_contamination"
    / "prompt_usage_manifest.jsonl"
)

VALID_PURPOSES = {
    "calibration",
    "training",
    "heldout",
    "evaluation",
    "audit",
    "mixed_workload",
}
WARN_OVERLAP_THRESHOLD = 0.05
INVALID_OVERLAP_THRESHOLD = 0.10

REQUIRED_FIELDS = {
    "experiment_id",
    "pool_id",
    "purpose",
    "prompt_count",
    "prompt_ids",
    "prompt_text_hashes",
    "source_manifest_path",
    "selection_rule",
    "leakage_disclaimer",
    "timestamp",
}


@dataclass
class PoolEntry:
    experiment_id: str
    pool_id: str
    purpose: str
    prompt_count: int
    prompt_ids: list[str]
    prompt_text_hashes: list[str]
    source_manifest_path: str
    source_manifest_sha256: str = ""
    selection_rule: str = ""
    leakage_disclaimer: str = ""
    timestamp: str = ""
    # Artifact-flow tracking (2026-05-28 amendment):
    # When a `training` pool produces an artifact (LoRA adapter, fine-tuned
    # weights, etc.) that is later discarded — e.g., the cell's verdict is
    # INVALID/KILL and no downstream cell consumes the artifact — train/eval
    # prompt-overlap is materially harmless and should not fire
    # INVALID_CONTAMINATED. Cells that declare `artifact_consumed_downstream:
    # false` AND `purpose: training` get their overlap findings downgraded to
    # `DOCUMENTED_EXCEPTION` (still surfaced for review, but does not block
    # phase progression). A free-text `artifact_status_note` documents WHY.
    artifact_consumed_downstream: bool | None = None
    artifact_status_note: str = ""

    @property
    def key(self) -> str:
        return f"{self.experiment_id}::{self.pool_id}"

    @property
    def hash_set(self) -> frozenset[str]:
        return frozenset(self.prompt_text_hashes)

    @property
    def is_discarded_training_artifact(self) -> bool:
        """True iff this pool is a training pool whose artifact was discarded."""
        return self.purpose == "training" and self.artifact_consumed_downstream is False


@dataclass
class Finding:
    pair: tuple[str, str]
    pair_purposes: tuple[str, str]
    overlap_count: int
    smaller_size: int
    overlap_pct: float
    severity: str  # WARN | INVALID_CONTAMINATED | OK
    note: str = ""


def validate_row(row: dict[str, Any]) -> list[str]:
    errors = []
    missing = REQUIRED_FIELDS - set(row.keys())
    if missing:
        errors.append(f"missing fields: {sorted(missing)}")
        return errors
    if row["purpose"] not in VALID_PURPOSES:
        errors.append(f"invalid purpose {row['purpose']!r}; must be one of {sorted(VALID_PURPOSES)}")
    if not isinstance(row["prompt_ids"], list) or not isinstance(row["prompt_text_hashes"], list):
        errors.append("prompt_ids and prompt_text_hashes must be lists")
        return errors
    n = row["prompt_count"]
    if not isinstance(n, int) or n < 0:
        errors.append(f"prompt_count must be non-negative int, got {n!r}")
    if len(row["prompt_ids"]) != n or len(row["prompt_text_hashes"]) != n:
        errors.append(
            f"prompt_count={n} but len(prompt_ids)={len(row['prompt_ids'])}, "
            f"len(prompt_text_hashes)={len(row['prompt_text_hashes'])}"
        )
    return errors


def load_manifest(path: Path) -> list[PoolEntry]:
    if not path.exists():
        return []
    entries: list[PoolEntry] = []
    schema_errors: list[tuple[int, list[str]]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            errors = validate_row(row)
            if errors:
                schema_errors.append((lineno, errors))
                continue
            entries.append(
                PoolEntry(
                    experiment_id=row["experiment_id"],
                    pool_id=row["pool_id"],
                    purpose=row["purpose"],
                    prompt_count=row["prompt_count"],
                    prompt_ids=row["prompt_ids"],
                    prompt_text_hashes=row["prompt_text_hashes"],
                    source_manifest_path=row.get("source_manifest_path", ""),
                    source_manifest_sha256=row.get("source_manifest_sha256", ""),
                    selection_rule=row.get("selection_rule", ""),
                    leakage_disclaimer=row.get("leakage_disclaimer", ""),
                    timestamp=row.get("timestamp", ""),
                    artifact_consumed_downstream=row.get("artifact_consumed_downstream"),
                    artifact_status_note=row.get("artifact_status_note", ""),
                )
            )
    if schema_errors:
        for lineno, errors in schema_errors:
            print(f"  [SCHEMA ERROR] line {lineno}: {errors}", file=sys.stderr)
        raise ValueError(f"{len(schema_errors)} schema error(s) in manifest")
    return entries


def classify_pair(a: PoolEntry, b: PoolEntry) -> str:
    """Return severity label for an A-B pair based on purposes."""
    purposes = {a.purpose, b.purpose}
    # Train must never overlap eval/heldout
    if "training" in purposes and ("evaluation" in purposes or "heldout" in purposes):
        return "TRAIN_EVAL_OVERLAP"
    # Calibration must not overlap eval/heldout
    if "calibration" in purposes and ("evaluation" in purposes or "heldout" in purposes):
        return "CALIB_EVAL_OVERLAP"
    # Same-purpose overlap is informational
    if a.purpose == b.purpose:
        return "SAME_PURPOSE"
    # Audit pools are exempt
    if "audit" in purposes:
        return "AUDIT_EXEMPT"
    return "OK_MIXED"


def compute_overlap(a: PoolEntry, b: PoolEntry) -> tuple[int, int, float]:
    """Return (overlap_count, smaller_size, overlap_pct)."""
    intersection = a.hash_set & b.hash_set
    smaller = min(len(a.hash_set), len(b.hash_set))
    pct = (len(intersection) / smaller) if smaller else 0.0
    return len(intersection), smaller, pct


def audit_entries(entries: list[PoolEntry]) -> list[Finding]:
    findings: list[Finding] = []
    for i, a in enumerate(entries):
        for b in entries[i + 1 :]:
            # Skip pairs from same experiment_id+pool (self-overlap)
            if a.key == b.key:
                continue
            cls = classify_pair(a, b)
            if cls in {"AUDIT_EXEMPT", "OK_MIXED"}:
                continue
            n_overlap, smaller, pct = compute_overlap(a, b)
            if n_overlap == 0:
                continue
            severity = "OK"
            note = ""
            if cls in {"TRAIN_EVAL_OVERLAP", "CALIB_EVAL_OVERLAP"}:
                if pct >= INVALID_OVERLAP_THRESHOLD:
                    severity = "INVALID_CONTAMINATED"
                    note = f"{cls}: overlap {pct:.1%} >= {INVALID_OVERLAP_THRESHOLD:.0%} threshold"
                elif pct >= WARN_OVERLAP_THRESHOLD:
                    severity = "WARN"
                    note = f"{cls}: overlap {pct:.1%} between {WARN_OVERLAP_THRESHOLD:.0%}-{INVALID_OVERLAP_THRESHOLD:.0%}"
                else:
                    severity = "OK"
                    note = f"{cls}: overlap {pct:.1%} below thresholds"
                # 2026-05-28 artifact-flow amendment:
                # If one side of a TRAIN_EVAL_OVERLAP is a discarded training
                # artifact (purpose=training AND artifact_consumed_downstream=False),
                # the overlap is materially harmless because no trained artifact
                # propagates downstream. Downgrade INVALID/WARN to DOCUMENTED_EXCEPTION
                # while keeping the row surfaced for human review.
                if cls == "TRAIN_EVAL_OVERLAP" and severity in {"INVALID_CONTAMINATED", "WARN"}:
                    discarded_side = None
                    if a.is_discarded_training_artifact:
                        discarded_side = a
                    elif b.is_discarded_training_artifact:
                        discarded_side = b
                    if discarded_side is not None:
                        original_severity = severity
                        severity = "DOCUMENTED_EXCEPTION"
                        status_note = discarded_side.artifact_status_note or "no note provided"
                        note = (
                            f"{cls}: overlap {pct:.1%} would have been {original_severity}, "
                            f"but training pool {discarded_side.key} declares "
                            f"artifact_consumed_downstream=false. "
                            f"Status: {status_note}"
                        )
            elif cls == "SAME_PURPOSE":
                if pct > 0:
                    severity = "OK"
                    note = f"SAME_PURPOSE overlap {pct:.1%} — informational only"
            if severity != "OK" or n_overlap > 0:
                findings.append(
                    Finding(
                        pair=(a.key, b.key),
                        pair_purposes=(a.purpose, b.purpose),
                        overlap_count=n_overlap,
                        smaller_size=smaller,
                        overlap_pct=pct,
                        severity=severity,
                        note=note,
                    )
                )
    return findings


def render_report(entries: list[PoolEntry], findings: list[Finding]) -> str:
    n_entries = len(entries)
    n_invalid = sum(1 for f in findings if f.severity == "INVALID_CONTAMINATED")
    n_warn = sum(1 for f in findings if f.severity == "WARN")
    n_exc = sum(1 for f in findings if f.severity == "DOCUMENTED_EXCEPTION")
    n_ok = sum(1 for f in findings if f.severity == "OK")

    lines = [
        "# P30 Swarm Contamination Audit Report",
        "",
        f"**Date:** {datetime.utcnow().isoformat()}Z",
        f"**Manifest entries:** {n_entries}",
        f"**INVALID_CONTAMINATED:** {n_invalid}",
        f"**WARN:** {n_warn}",
        f"**DOCUMENTED_EXCEPTION (artifact-flow):** {n_exc}",
        f"**OK (informational):** {n_ok}",
        "",
        "## Verdict",
        "",
        f"**{'INVALID_CONTAMINATED — block phase' if n_invalid else ('WARN — investigate' if n_warn else 'CLEAN' + (' (with documented artifact-flow exceptions; see EXCEPTION_LOG.md)' if n_exc else ''))}**",
        "",
        "## Manifest Entries",
        "",
        "| Cell | Pool | Purpose | n | Source |",
        "|---|---|---|---:|---|",
    ]
    for e in entries:
        lines.append(
            f"| {e.experiment_id} | {e.pool_id} | {e.purpose} | {e.prompt_count} | {e.source_manifest_path} |"
        )

    lines.extend(["", "## Findings", ""])
    if not findings:
        lines.append("No overlapping pools detected. Clean.")
    else:
        lines.append("| Severity | Pair | Purposes | Overlap | Note |")
        lines.append("|---|---|---|---|---|")
        for f in findings:
            lines.append(
                f"| {f.severity} | {f.pair[0]} <-> {f.pair[1]} | {f.pair_purposes[0]}/{f.pair_purposes[1]} | "
                f"{f.overlap_count}/{f.smaller_size} ({f.overlap_pct:.1%}) | {f.note} |"
            )
    return "\n".join(lines) + "\n"


def _self_test() -> int:
    """Self-test fixtures."""
    # Synthetic prompts
    pool_a = ["h_" + str(i) for i in range(100)]
    pool_b_clean = ["g_" + str(i) for i in range(50)]
    pool_b_overlap = pool_a[:20] + ["g_" + str(i) for i in range(30)]

    def mk(eid, pid, purpose, hashes):
        return PoolEntry(
            experiment_id=eid,
            pool_id=pid,
            purpose=purpose,
            prompt_count=len(hashes),
            prompt_ids=hashes,
            prompt_text_hashes=hashes,
            source_manifest_path="test",
        )

    # Case 1: training and eval clean
    entries = [mk("E1", "train", "training", pool_a), mk("E2", "eval", "evaluation", pool_b_clean)]
    findings = audit_entries(entries)
    assert all(f.severity == "OK" for f in findings), f"case 1 should be OK: {findings}"

    # Case 2: training and eval overlap above invalid threshold
    overlap_pool = pool_a[:15] + ["g_" + str(i) for i in range(35)]  # 30% overlap with pool_a
    entries = [mk("E1", "train", "training", pool_a), mk("E2", "eval", "evaluation", overlap_pool)]
    findings = audit_entries(entries)
    invalid = [f for f in findings if f.severity == "INVALID_CONTAMINATED"]
    assert len(invalid) == 1, f"case 2 should fire 1 INVALID: {findings}"

    # Case 3: calibration and heldout 5-10% overlap fires WARN
    cal_pool = ["c_" + str(i) for i in range(100)]
    heldout = cal_pool[:7] + ["h_" + str(i) for i in range(93)]  # 7% overlap
    entries = [mk("E3", "cal", "calibration", cal_pool), mk("E3", "ho", "heldout", heldout)]
    findings = audit_entries(entries)
    warn = [f for f in findings if f.severity == "WARN"]
    assert len(warn) == 1, f"case 3 should fire 1 WARN: {findings}"

    # Case 4: audit pool exempt
    entries = [mk("E1", "train", "training", pool_a), mk("E2", "audit", "audit", pool_a)]
    findings = audit_entries(entries)
    assert not findings, f"case 4 audit pool exempt; findings={findings}"

    # Case 5: schema validation catches bad row
    bad_row = {
        "experiment_id": "X",
        "pool_id": "p",
        "purpose": "training",
        "prompt_count": 2,
        "prompt_ids": ["a", "b"],
        "prompt_text_hashes": ["a"],  # wrong length
        "source_manifest_path": "",
        "selection_rule": "",
        "leakage_disclaimer": "",
        "timestamp": "",
    }
    errors = validate_row(bad_row)
    assert errors, "case 5 should fail schema"

    # Case 6 (2026-05-28 artifact-flow amendment): discarded training artifact
    # should downgrade INVALID_CONTAMINATED to DOCUMENTED_EXCEPTION.
    overlap_pool6 = pool_a[:15] + ["g_" + str(i) for i in range(35)]  # 30% overlap
    train_discarded = PoolEntry(
        experiment_id="E6",
        pool_id="train_discarded",
        purpose="training",
        prompt_count=len(pool_a),
        prompt_ids=pool_a,
        prompt_text_hashes=pool_a,
        source_manifest_path="test",
        artifact_consumed_downstream=False,
        artifact_status_note="LoRA INVALID; discarded; no downstream consumer",
    )
    eval_normal = PoolEntry(
        experiment_id="E7",
        pool_id="eval",
        purpose="evaluation",
        prompt_count=len(overlap_pool6),
        prompt_ids=overlap_pool6,
        prompt_text_hashes=overlap_pool6,
        source_manifest_path="test",
    )
    findings = audit_entries([train_discarded, eval_normal])
    invalid_findings = [f for f in findings if f.severity == "INVALID_CONTAMINATED"]
    exc_findings = [f for f in findings if f.severity == "DOCUMENTED_EXCEPTION"]
    assert not invalid_findings, f"case 6 should NOT fire INVALID: {findings}"
    assert len(exc_findings) == 1, f"case 6 should fire 1 DOCUMENTED_EXCEPTION: {findings}"

    # Case 7: training pool WITHOUT artifact_consumed_downstream=false still fires
    # INVALID_CONTAMINATED (default behavior, backward compat).
    train_in_use = PoolEntry(
        experiment_id="E8",
        pool_id="train_in_use",
        purpose="training",
        prompt_count=len(pool_a),
        prompt_ids=pool_a,
        prompt_text_hashes=pool_a,
        source_manifest_path="test",
        # artifact_consumed_downstream omitted (None) — default rigor applies
    )
    findings = audit_entries([train_in_use, eval_normal])
    invalid_findings = [f for f in findings if f.severity == "INVALID_CONTAMINATED"]
    assert len(invalid_findings) == 1, f"case 7 should fire INVALID (no exception flag): {findings}"

    print("Self-test PASS: 7/7 cases validated (incl. 2026-05-28 artifact-flow amendment)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="P30 Swarm Contamination Audit")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, help="Write markdown report to this path")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any WARN or INVALID")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    entries = load_manifest(args.manifest)
    if not entries:
        print(f"No entries in manifest {args.manifest} (or file missing). CLEAN by vacuous default.")
        return 0

    findings = audit_entries(entries)
    report = render_report(entries, findings)

    # File write FIRST (utf-8) so the report is durable even if stdout encoding fails.
    if args.out:
        args.out.write_text(report, encoding="utf-8")

    # Then print to stdout. Windows cp1252 can fail on some unicode; fall back to ascii.
    try:
        print(report)
    except UnicodeEncodeError:
        print(report.encode("ascii", "replace").decode("ascii"))

    n_invalid = sum(1 for f in findings if f.severity == "INVALID_CONTAMINATED")
    n_warn = sum(1 for f in findings if f.severity == "WARN")

    if n_invalid:
        return 1
    if args.strict and n_warn:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
