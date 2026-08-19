"""P30 Route Arena Manifest Linter / Schema Validator (P30-120, Gate 0 cell).

Validates a Route Arena row (or set of rows) against
`P30_ROUTE_ARENA_SCHEMA_V2_1.yaml`. Enforces required fields, enum
restrictions, and the v2.1 blocking_rules including the new
`p28_p29_consistency_status` field for Tulu-dependent cells.

Usage:
    python scripts/p30_manifest_linter.py --schema <yaml> --row <json>
    python scripts/p30_manifest_linter.py --schema <yaml> --csv <route_arena.csv>
    python scripts/p30_manifest_linter.py --schema <yaml> --parquet <route_arena.parquet>
    python scripts/p30_manifest_linter.py --self-test

Returns exit code 0 on full PASS, 1 on any FAIL.

Companion to:
    runs/phase30_actuator_discovery_swarm/v2_1_amendment/P30_ROUTE_ARENA_SCHEMA_V2_1.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SCHEMA = (
    PROJECT_ROOT
    / "runs"
    / "phase30_actuator_discovery_swarm"
    / "v2_1_amendment"
    / "P30_ROUTE_ARENA_SCHEMA_V2_1.yaml"
)

# Hardcoded schema mirror — keeps the linter usable without PyYAML dependency.
# Synced with P30_ROUTE_ARENA_SCHEMA_V2_1.yaml on 2026-05-28.
REQUIRED_FIELDS: dict[str, dict[str, Any]] = {
    "experiment_id": {"type": str},
    "bench": {"type": str},
    "family_hypothesis": {"type": str},
    "actuator_type": {"type": str},
    "target_surface": {"type": list},
    "protected_surfaces": {"type": list},
    "base_model": {"type": str},
    "candidate_model_or_training_recipe": {"type": str},
    "data_source": {"type": str},
    "prompt_pack_version": {"type": str},
    "prompt_manifest_sha256": {"type": str, "pattern_hex64": True},
    "scorer_versions": {"type": dict},
    "gold_features_used": {"type": list},
    "deployable_features_only": {"type": bool},
    "sham_control": {"type": str},
    "cheap_baseline": {"type": str},
    "stage": {
        "type": str,
        "enum": ["STAGE_0_SMOKE", "STAGE_1_ROBUSTNESS", "STAGE_2_MECHANISM"],
    },
    "target_delta": {"type": (int, float)},
    "protected_delta": {"type": dict},
    "utility_score": {"type": (int, float)},
    "confidence_interval": {"type": str},
    "receipt_paths": {"type": list},
    "evidence_class": {
        "type": str,
        "enum": [
            "score_only",
            "raw_generation",
            "dip_lite",
            "dip_valid",
            "activation_trace",
            "governance",
        ],
    },
    "verdict": {
        "type": str,
        "enum": [
            "PROMOTE",
            "REPEAT",
            "FOLD",
            "KILL",
            "DANGER",
            "INVALID",
            "INVALID_CONTAMINATED",
            "SCOUT_ONLY",  # admitted under v2.1 blocking rule for Tulu pending_D/quarantined_E
        ],
    },
    "promotion_score": {"type": int},
    "repeat_required_at_promote": {"type": bool},
    "fdr_family": {"type": str},
    "p31_lane_candidate": {"type": bool},
    "kill_card_path": {"type": (str, type(None))},
    "notes": {"type": str},
    # v2.1 addition
    "p28_p29_consistency_status": {
        "type": str,
        "enum": [
            "reconciled_A",
            "reconciled_B",
            "reconciled_C",
            "pending_D",
            "quarantined_E",
            "not_applicable",
        ],
    },
}

TULU_TOUCHING_BENCHES = {"A", "F", "G"}  # Bench prefixes that often involve Tulu
TULU_KEYWORDS = ("tulu", "TULU", "Tulu")


@dataclass
class ValidationResult:
    row_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "passed": self.passed,
            "failures": self.failures,
            "warnings": self.warnings,
        }


def _is_hex64(s: str) -> bool:
    return len(s) == 64 and all(c in "0123456789abcdefABCDEF" for c in s)


def _check_type(value: Any, expected: Any) -> bool:
    if expected is type(None):
        return value is None
    if isinstance(expected, tuple):
        return any(_check_type(value, t) for t in expected)
    return isinstance(value, expected)


def validate_row(row: dict[str, Any]) -> ValidationResult:
    row_id = str(row.get("experiment_id", "<unknown>"))
    result = ValidationResult(row_id=row_id, passed=True)

    # Required-field presence + type
    for field_name, spec in REQUIRED_FIELDS.items():
        if field_name not in row:
            result.failures.append(f"missing required field: {field_name}")
            continue
        value = row[field_name]
        expected_type = spec["type"]
        if not _check_type(value, expected_type):
            result.failures.append(
                f"field {field_name}: expected {expected_type}, got {type(value).__name__}"
            )
            continue
        if "enum" in spec and value not in spec["enum"]:
            result.failures.append(
                f"field {field_name}: value {value!r} not in enum {spec['enum']}"
            )
        if spec.get("pattern_hex64") and isinstance(value, str) and not _is_hex64(value):
            result.failures.append(
                f"field {field_name}: expected 64-char hex SHA-256, got {value!r}"
            )

    # Blocking rule 1: PROMOTE requires repeat_required_at_promote=true and Stage 1+
    if row.get("verdict") == "PROMOTE":
        if not row.get("repeat_required_at_promote"):
            result.failures.append(
                "PROMOTE verdict requires repeat_required_at_promote=true"
            )
        if row.get("stage") == "STAGE_0_SMOKE":
            result.failures.append(
                "PROMOTE not allowed from STAGE_0_SMOKE alone (Stage 1 minimum)"
            )

    # Blocking rule 2: gold_features_used non-empty + deployable_features_only=true is INVALID
    gold = row.get("gold_features_used", [])
    deployable = row.get("deployable_features_only", False)
    if gold and deployable:
        result.failures.append(
            "gold_features_used non-empty with deployable_features_only=true is INVALID"
        )

    # Blocking rule 3: KILL/DANGER/INVALID/INVALID_CONTAMINATED requires Kill Card
    verdict = row.get("verdict", "")
    if verdict in {"KILL", "DANGER", "INVALID", "INVALID_CONTAMINATED"}:
        kc_path = row.get("kill_card_path")
        if not kc_path or kc_path == "null":
            result.failures.append(
                f"{verdict} verdict requires kill_card_path (got {kc_path!r})"
            )

    # v2.1 blocking rule: Tulu-dependent cell must record p28_p29_consistency_status;
    # pending_D / quarantined_E restricts verdict to SCOUT_ONLY
    cells_text = json.dumps(row).lower()
    tulu_touched = any(k.lower() in cells_text for k in TULU_KEYWORDS)
    if tulu_touched:
        status = row.get("p28_p29_consistency_status", "not_applicable")
        if status == "not_applicable":
            result.warnings.append(
                "row mentions Tulu but p28_p29_consistency_status is not_applicable — "
                "should be reconciled_A/B/C or quarantined_E if applicable"
            )
        if status in {"pending_D", "quarantined_E"} and verdict != "SCOUT_ONLY":
            result.failures.append(
                f"Tulu-dependent cell with consistency_status={status} requires verdict=SCOUT_ONLY "
                f"(got {verdict!r})"
            )

    # v2.1 blocking rule: DS-L25 retention/IFEval claim must use v2.1 language
    notes_text = (row.get("notes") or "").lower()
    if "ds-l25" in notes_text or "deepseek_lambda025" in notes_text:
        bad_phrases = [
            "improves retention",
            "positive retention",
            "preserves ifeval",
            "positive ifeval",
            "route-b+",
        ]
        for phrase in bad_phrases:
            if phrase in notes_text and "flat" not in notes_text:
                result.failures.append(
                    f"notes mentions DS-L25 with stale '{phrase}' framing without flat/negative caveat"
                )

    result.passed = not result.failures
    return result


def load_rows_from_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Best-effort type coercion from CSV strings
            for key, value in row.items():
                if value == "":
                    row[key] = None
                elif value.lower() in {"true", "false"}:
                    row[key] = value.lower() == "true"
                elif key in {"target_surface", "protected_surfaces", "gold_features_used", "receipt_paths"}:
                    try:
                        row[key] = json.loads(value) if value else []
                    except json.JSONDecodeError:
                        row[key] = [s.strip() for s in value.split(";") if s.strip()]
                elif key in {"scorer_versions", "protected_delta"}:
                    try:
                        row[key] = json.loads(value) if value else {}
                    except json.JSONDecodeError:
                        row[key] = {}
                elif key in {"target_delta", "utility_score"}:
                    try:
                        row[key] = float(value)
                    except (ValueError, TypeError):
                        pass
                elif key == "promotion_score":
                    try:
                        row[key] = int(value)
                    except (ValueError, TypeError):
                        pass
            rows.append(row)
    return rows


def load_rows_from_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def _self_test() -> int:
    """Self-test fixtures for the validator."""
    good_row = {
        "experiment_id": "P30-001",
        "bench": "A Router and PKG",
        "family_hypothesis": "H1 PKG Runtime",
        "actuator_type": "router",
        "target_surface": ["TQA_MC1"],
        "protected_surfaces": ["retention", "IFEval"],
        "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "candidate_model_or_training_recipe": "PKG_v0_1_DS_L25",
        "data_source": "DS-L25 TQA heldout",
        "prompt_pack_version": "v1.0",
        "prompt_manifest_sha256": "a" * 64,
        "scorer_versions": {"tqa_mc1": "logprob_mcq_direct_v1.0"},
        "gold_features_used": [],
        "deployable_features_only": True,
        "sham_control": "always-candidate",
        "cheap_baseline": "random-threshold router",
        "stage": "STAGE_1_ROBUSTNESS",
        "target_delta": 0.05,
        "protected_delta": {"retention": -0.002, "IFEval": -0.011},
        "utility_score": 0.85,
        "confidence_interval": "[0.02, 0.08]",
        "receipt_paths": ["runs/phase30_actuator_discovery_swarm/lane_a/pkg_receipts.jsonl"],
        "evidence_class": "dip_valid",
        "verdict": "PROMOTE",
        "promotion_score": 7,
        "repeat_required_at_promote": True,
        "fdr_family": "H1_PKG",
        "p31_lane_candidate": True,
        "kill_card_path": None,
        "notes": "PKG transfers cross-donor with AUC 0.87",
        "p28_p29_consistency_status": "not_applicable",
    }
    assert validate_row(good_row).passed, "good row should validate"

    # Mutation: PROMOTE from Stage 0
    bad_row = dict(good_row, stage="STAGE_0_SMOKE")
    r = validate_row(bad_row)
    assert not r.passed and any("Stage 1 minimum" in f for f in r.failures), r.failures

    # Mutation: PROMOTE without repeat_required_at_promote
    bad_row = dict(good_row, repeat_required_at_promote=False)
    r = validate_row(bad_row)
    assert not r.passed and any("repeat_required_at_promote" in f for f in r.failures), r.failures

    # Mutation: KILL without kill_card_path
    bad_row = dict(good_row, verdict="KILL", kill_card_path=None)
    r = validate_row(bad_row)
    assert not r.passed and any("kill_card_path" in f for f in r.failures), r.failures

    # Mutation: gold features + deployable
    bad_row = dict(good_row, gold_features_used=["damage_label"], deployable_features_only=True)
    r = validate_row(bad_row)
    assert not r.passed and any("gold_features_used non-empty" in f for f in r.failures), r.failures

    # Mutation: Tulu cell quarantined_E without SCOUT_ONLY
    bad_row = dict(
        good_row,
        notes="Tulu specificity test",
        p28_p29_consistency_status="quarantined_E",
        verdict="PROMOTE",
    )
    r = validate_row(bad_row)
    assert not r.passed and any("SCOUT_ONLY" in f for f in r.failures), r.failures

    # Mutation: DS-L25 stale language
    bad_row = dict(good_row, notes="DS-L25 improves retention and preserves IFEval")
    r = validate_row(bad_row)
    assert not r.passed and any("stale" in f for f in r.failures), r.failures

    # Mutation: bad enum
    bad_row = dict(good_row, evidence_class="proto_evidence")
    r = validate_row(bad_row)
    assert not r.passed and any("enum" in f for f in r.failures), r.failures

    # Mutation: missing required field
    bad_row = dict(good_row)
    del bad_row["experiment_id"]
    r = validate_row(bad_row)
    assert not r.passed and any("missing required field" in f for f in r.failures), r.failures

    # Mutation: bad SHA-256 length
    bad_row = dict(good_row, prompt_manifest_sha256="not-a-sha")
    r = validate_row(bad_row)
    assert not r.passed and any("64-char hex" in f for f in r.failures), r.failures

    print("Self-test PASS: 10/10 fixtures validated correctly")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="P30 Route Arena Manifest Linter (v2.1 schema)")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA, help="Schema YAML path (informational)")
    parser.add_argument("--row", type=Path, help="Single JSON row to validate")
    parser.add_argument("--csv", type=Path, help="CSV of rows to validate")
    parser.add_argument("--json-list", dest="json_list", type=Path, help="JSON file containing a list of rows")
    parser.add_argument("--self-test", action="store_true", help="Run built-in fixtures")
    parser.add_argument("--out", type=Path, help="Write JSON report to this path")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    rows: list[dict[str, Any]] = []
    if args.row:
        rows = load_rows_from_json(args.row)
    elif args.csv:
        rows = load_rows_from_csv(args.csv)
    elif args.json_list:
        rows = load_rows_from_json(args.json_list)
    else:
        print("Provide --row, --csv, --json-list, or --self-test", file=sys.stderr)
        return 2

    results = [validate_row(row) for row in rows]
    n_pass = sum(1 for r in results if r.passed)
    n_total = len(results)

    print(f"P30 Route Arena Manifest Linter")
    print(f"Schema: {args.schema}")
    print(f"Rows: {n_total}, Pass: {n_pass}, Fail: {n_total - n_pass}")
    print()
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {r.row_id}")
        for f in r.failures:
            print(f"      X {f}")
        for w in r.warnings:
            print(f"      ! {w}")

    if args.out:
        args.out.write_text(
            json.dumps([r.to_dict() for r in results], indent=2),
            encoding="utf-8",
        )

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
