"""DIP Auditor -- audit a route card against rails and evidence.

The auditor checks that:
1. All claimed rails in the route card have evidence paths.
2. All evidence receipt files actually exist on disk.
3. All top-level gates are valid DIP gate labels.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .route_card import VALID_GATES, validate_route_card
from .schema import validate_receipt


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class AuditResult:
    """Result of auditing a route card against its evidence."""

    passed: bool = True
    route_card_valid: bool = True
    route_card_errors: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    hash_mismatches: List[str] = field(default_factory=list)
    invalid_receipts: List[Tuple[str, List[str]]] = field(default_factory=list)
    invalid_gates: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._recompute()

    def _recompute(self) -> None:
        """Recompute passed flag from sub-checks."""
        self.passed = (
            self.route_card_valid
            and not self.missing_evidence
            and not self.hash_mismatches
            and not self.invalid_receipts
            and not self.invalid_gates
        )


# ---------------------------------------------------------------------------
# Evidence path extraction
# ---------------------------------------------------------------------------

_SHA256_KEYS = ("evidence_sha256", "file_sha256", "sha256_full", "sha256")


def _sha256_file(path: str) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_evidence_entries(card: dict) -> List[Tuple[str, Optional[str]]]:
    """Extract all (evidence_path, optional_expected_sha256) pairs from a route card."""
    entries: List[Tuple[str, Optional[str]]] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            ep = obj.get("evidence_path")
            if isinstance(ep, str) and ep:
                expected_sha: Optional[str] = None
                for k in _SHA256_KEYS:
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        expected_sha = v.strip().lower()
                        break
                entries.append((ep, expected_sha))
            for key, val in obj.items():
                if key != "evidence_path":
                    _walk(val)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(card)
    return entries


def _extract_evidence_paths(card: dict) -> List[str]:
    """Extract all evidence_path values from a route card dict."""
    return [ep for ep, _sha in _extract_evidence_entries(card)]


def _extract_gate_verdicts(card: dict) -> List[Tuple[str, str]]:
    """Extract all gate/gate_verdict fields with their context.

    Returns list of (context_description, gate_value) tuples.
    Only checks top-level gate_verdict and named DIP gates
    (excludes per-rail PASS/FAIL which use a different vocabulary).
    """
    results: List[Tuple[str, str]] = []

    # Top-level gate_verdict
    gv = card.get("gate_verdict")
    if gv:
        results.append(("top-level gate_verdict", gv))

    # Named section-level gates that use DIP vocabulary
    # (acquisition.gate, cold_rebuild.rebuild_status_code, cross_rail_profile.gate)
    for section_name in ("acquisition", "cross_rail_profile"):
        section = card.get(section_name)
        if isinstance(section, dict):
            gate = section.get("gate")
            if gate and gate not in ("PASS", "FAIL"):
                results.append((f"{section_name}.gate", gate))

    cold = card.get("cold_rebuild")
    if isinstance(cold, dict):
        rsc = cold.get("rebuild_status_code")
        if rsc:
            results.append(("cold_rebuild.rebuild_status_code", rsc))

    return results


# ---------------------------------------------------------------------------
# Main audit function
# ---------------------------------------------------------------------------

def audit_route_card(
    card_path: str,
    rails_yaml: str = "",
    evidence_dir: str = "",
) -> AuditResult:
    """Audit a route card against its claimed evidence.

    Parameters
    ----------
    card_path : str
        Path to the route card JSON file.
    rails_yaml : str, optional
        Path to rails definition YAML (reserved for future use in v0.1).
    evidence_dir : str, optional
        Base directory to resolve relative evidence paths against.
        If empty, uses the route card's parent directory.

    Returns
    -------
    AuditResult with detailed findings.
    """
    result = AuditResult()

    # Load and validate route card structure
    try:
        with open(card_path, "r", encoding="utf-8") as f:
            card_data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        result.route_card_valid = False
        result.route_card_errors.append(f"Failed to load route card: {exc}")
        result._recompute()
        return result

    valid, errors = validate_route_card(card_data)
    if not valid:
        result.route_card_valid = False
        result.route_card_errors = errors
        result._recompute()
        return result

    # Determine base directory for evidence path resolution
    if not evidence_dir:
        evidence_dir = os.path.dirname(os.path.abspath(card_path))

    # Check evidence paths exist and verify SHA-256 digests when provided
    evidence_entries = _extract_evidence_entries(card_data)
    for ep, expected_sha in evidence_entries:
        resolved = ep if os.path.isabs(ep) else os.path.join(evidence_dir, ep)
        if not os.path.exists(resolved):
            result.missing_evidence.append(ep)
            continue
        if expected_sha is not None and os.path.isfile(resolved):
            actual_sha = _sha256_file(resolved)
            if actual_sha != expected_sha:
                result.hash_mismatches.append(
                    f"{ep}: claimed sha256 {expected_sha}, computed {actual_sha}"
                )

    # Validate DIP gate labels
    gate_items = _extract_gate_verdicts(card_data)
    for context, gate_val in gate_items:
        if gate_val not in VALID_GATES:
            result.invalid_gates.append(
                f"{context}: '{gate_val}' is not a valid DIP gate"
            )

    result._recompute()
    return result


# ---------------------------------------------------------------------------
# Certification
# ---------------------------------------------------------------------------

def certify_route_card(
    card_path: str,
    evidence_dir: str,
) -> Dict[str, Any]:
    """Run full certification on a route card + evidence directory.

    Loads the route card, finds all receipt files (*.jsonl) in the
    evidence directory, validates each line against DIP_RECEIPT_SCHEMA_V0_1,
    checks all gates, and emits a pass/fail certification dict.

    Parameters
    ----------
    card_path : str
        Path to route card JSON.
    evidence_dir : str
        Directory containing receipt JSONL files as evidence.

    Returns
    -------
    dict with keys: certified (bool), route_card_path, evidence_dir,
    receipt_files_found, receipt_errors, audit_result_summary.
    """
    cert: Dict[str, Any] = {
        "certified": False,
        "route_card_path": card_path,
        "evidence_dir": evidence_dir,
        "receipt_files_found": 0,
        "receipt_errors": [],
        "audit_result_summary": {},
    }

    # Step 1: Audit the route card itself
    audit = audit_route_card(card_path, evidence_dir=evidence_dir)
    cert["audit_result_summary"] = {
        "route_card_valid": audit.route_card_valid,
        "route_card_errors": audit.route_card_errors,
        "missing_evidence": audit.missing_evidence,
        "hash_mismatches": audit.hash_mismatches,
        "invalid_gates": audit.invalid_gates,
    }

    if not audit.route_card_valid:
        return cert

    # Step 2: Find receipt JSONL files in evidence_dir
    receipt_files: List[str] = []
    if os.path.isdir(evidence_dir):
        for root, _dirs, files in os.walk(evidence_dir):
            for fname in files:
                if fname.endswith(".jsonl"):
                    receipt_files.append(os.path.join(root, fname))

    cert["receipt_files_found"] = len(receipt_files)

    # Step 3: Validate each receipt line
    all_valid = True
    for rpath in receipt_files:
        try:
            with open(rpath, "r", encoding="utf-8") as rf:
                for line_no, line in enumerate(rf, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        receipt_data = json.loads(line)
                    except json.JSONDecodeError as jde:
                        cert["receipt_errors"].append(
                            f"{rpath}:{line_no}: invalid JSON: {jde}"
                        )
                        all_valid = False
                        continue

                    valid, errs = validate_receipt(receipt_data)
                    if not valid:
                        for err in errs:
                            cert["receipt_errors"].append(
                                f"{rpath}:{line_no}: {err}"
                            )
                        all_valid = False
        except OSError as exc:
            cert["receipt_errors"].append(f"Cannot read {rpath}: {exc}")
            all_valid = False

    # Step 4: Final certification
    cert["certified"] = (
        audit.passed
        and all_valid
        and cert["receipt_files_found"] > 0
    )

    return cert
