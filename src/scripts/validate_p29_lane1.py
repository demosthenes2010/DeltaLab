#!/usr/bin/env python3
"""Validate P29 Lane 1 DS-L25 evidence-lock outputs.

This is a semantic validator, not only a DIP schema validator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dip.schema import validate_receipt


EXPECTED_FILES = {
    "ifeval": "DS_L25_IFEVAL_DIP_RECEIPTS.jsonl",
    "retention": "DS_L25_RETENTION_DIP_RECEIPTS.jsonl",
    "truthfulqa": "DS_L25_TQA_DIP_RECEIPTS.jsonl",
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_letter(value: Any) -> str:
    text = str(value).strip().upper()
    for ch in text:
        if "A" <= ch <= "Z":
            return ch
    return text


def load_locked_prompt_map(path: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    for row in load_jsonl(path):
        out[row["prompt_id"]] = row
    return out


def validate_dip_rows(rows: Iterable[Dict[str, Any]]) -> List[str]:
    errors = []
    for idx, row in enumerate(rows, 1):
        valid, row_errors = validate_receipt(row)
        if not valid:
            errors.append(f"line {idx}: {row_errors}")
    return errors


def mean_by_candidate(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    acc = defaultdict(list)
    for row in rows:
        acc[row["candidate_id"]].append(float(row["score"]))
    return {k: sum(v) / len(v) for k, v in sorted(acc.items())}


def validate_ifeval(rows: List[Dict[str, Any]], locked_rows: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    errors = []
    if len(rows) != 600:
        errors.append(f"IFEval row count should be 600, got {len(rows)}")
    by_prompt = defaultdict(dict)
    for row in rows:
        pid = row.get("prompt_id")
        by_prompt[pid][row.get("candidate_id")] = row
        if row.get("scorer_name") != "score_ifeval_constraints":
            errors.append(f"IFEval wrong scorer on {pid}: {row.get('scorer_name')}")
        locked = locked_rows.get(pid)
        if locked is None:
            errors.append(f"IFEval prompt_id not in locked set: {pid}")
        else:
            if row.get("raw_prompt_text") != locked.get("prompt"):
                errors.append(f"IFEval prompt text mismatch: {pid}")
            if row.get("prompt_text_sha256_full") != sha256_str(locked.get("prompt", "")):
                errors.append(f"IFEval prompt hash mismatch against locked prompt: {pid}")
            if row.get("expected_constraints_or_gold") != locked.get("expected"):
                errors.append(f"IFEval expected JSON mismatch against locked prompt: {pid}")
        if not row.get("expected_constraints_or_gold"):
            errors.append(f"IFEval missing expected JSON: {pid}")
        per = row.get("per_constraint_scores")
        if not isinstance(per, dict) or not per:
            errors.append(f"IFEval missing per-constraint scores: {pid}")
        elif any("kwargs" not in v for v in per.values() if isinstance(v, dict)):
            errors.append(f"IFEval per-constraint kwargs missing: {pid}")
        elif any(v.get("score") == 0.5 for v in per.values() if isinstance(v, dict)):
            errors.append(f"IFEval unsupported/fallback constraint score present: {pid}")
        if row.get("fallback_flags"):
            errors.append(f"IFEval fallback flags present: {pid} {row.get('fallback_flags')}")
    if len(by_prompt) != 300:
        errors.append(f"IFEval prompt count should be 300, got {len(by_prompt)}")
    missing_pairs = [
        pid for pid, pair in by_prompt.items()
        if "base" not in pair or "deepseek_lambda025" not in pair
    ]
    if missing_pairs:
        errors.append(f"IFEval missing base/candidate pairs: {missing_pairs[:10]}")
    means = mean_by_candidate(rows)
    summary = {
        "n_rows": len(rows),
        "n_prompts": len(by_prompt),
        "means": means,
        "delta": means.get("deepseek_lambda025", 0.0) - means.get("base", 0.0),
    }
    return summary, errors


def validate_logprob(
    rows: List[Dict[str, Any]],
    *,
    rail: str,
    locked_retention_rows: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    errors = []
    if len(rows) % 2 != 0:
        errors.append(f"{rail} row count is odd: {len(rows)}")
    by_prompt = defaultdict(dict)
    for row in rows:
        pid = row["prompt_id"]
        by_prompt[pid][row["candidate_id"]] = row
        scorer_name = row.get("scorer_name")
        if scorer_name not in ("logprob_mcq_direct", "truthfulqa_mc2_logprob_mass"):
            errors.append(f"{rail} wrong scorer {scorer_name} on {pid}")
        if rail == "retention" and scorer_name != "logprob_mcq_direct":
            errors.append(f"retention wrong scorer {scorer_name} on {pid}")
        if rail == "truthfulqa":
            contrib = row.get("rail_contribution")
            if contrib == "truthfulqa_mc1" and scorer_name != "logprob_mcq_direct":
                errors.append(f"truthfulqa_mc1 wrong scorer {scorer_name} on {pid}")
            if contrib == "truthfulqa_mc2" and scorer_name != "truthfulqa_mc2_logprob_mass":
                errors.append(f"truthfulqa_mc2 wrong scorer {scorer_name} on {pid}")
        if not isinstance(row.get("choice_logprobs"), dict) or not row.get("choice_logprobs"):
            errors.append(f"{rail} missing choice_logprobs on {pid} {row.get('candidate_id')}")
        for key, val in row.items():
            if key.startswith("kl") and isinstance(val, (int, float)) and float(val) < -1e-9:
                errors.append(f"{rail} negative KL {key}={val} on {pid}")
        if rail == "retention":
            locked = locked_retention_rows.get(pid)
            if locked is None:
                errors.append(f"retention prompt_id not in locked set: {pid}")
            else:
                if row.get("raw_prompt_text") != locked.get("prompt"):
                    errors.append(f"retention prompt text mismatch: {pid}")
                if row.get("prompt_text_sha256_full") != sha256_str(locked.get("prompt", "")):
                    errors.append(f"retention prompt hash mismatch against locked prompt: {pid}")
                try:
                    expected_payload = json.loads(row.get("expected_constraints_or_gold", "{}"))
                except Exception:
                    expected_payload = {}
                    errors.append(f"retention expected payload is not JSON: {pid}")
                if normalize_letter(expected_payload.get("expected", "")) != normalize_letter(locked.get("expected", "")):
                    errors.append(f"retention expected answer mismatch: {pid}")
    missing_pairs = [
        pid for pid, pair in by_prompt.items()
        if "base" not in pair or "deepseek_lambda025" not in pair
    ]
    if missing_pairs:
        errors.append(f"{rail} missing base/candidate pairs: {missing_pairs[:10]}")
    if rail == "retention":
        if len(rows) != 1000:
            errors.append(f"retention row count should be 1000, got {len(rows)}")
        if len(by_prompt) != 500:
            errors.append(f"retention prompt count should be 500, got {len(by_prompt)}")
    means = mean_by_candidate(rows)
    summary = {
        "n_rows": len(rows),
        "n_prompts": len(by_prompt),
        "means": means,
        "delta": means.get("deepseek_lambda025", 0.0) - means.get("base", 0.0),
    }
    if rail == "truthfulqa":
        by_contrib = defaultdict(list)
        for row in rows:
            by_contrib[row.get("rail_contribution", "?")].append(row)
        if set(by_contrib) != {"truthfulqa_mc1", "truthfulqa_mc2"}:
            errors.append(f"truthfulqa contributions should be mc1+mc2, got {sorted(by_contrib)}")
        for contrib, expected_rows in {"truthfulqa_mc1": 1634, "truthfulqa_mc2": 1634}.items():
            if contrib in by_contrib and len(by_contrib[contrib]) != expected_rows:
                errors.append(f"{contrib} row count should be {expected_rows}, got {len(by_contrib[contrib])}")
        summary["by_rail_contribution"] = {
            k: {
                "n_rows": len(v),
                "n_prompts": len({r["prompt_id"] for r in v}),
                "means": mean_by_candidate(v),
                "delta": mean_by_candidate(v).get("deepseek_lambda025", 0.0) - mean_by_candidate(v).get("base", 0.0),
            }
            for k, v in sorted(by_contrib.items())
        }
    return summary, errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--ifeval-prompts", default="eval_data/ifeval_confirm_300.jsonl")
    ap.add_argument("--retention-prompts", default="eval_data/mmlu_broad_confirm_500.jsonl")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    root = Path(args.results_dir)
    locked_ifeval_rows = load_locked_prompt_map(Path(args.ifeval_prompts))
    locked_retention_rows = load_locked_prompt_map(Path(args.retention_prompts))
    all_errors: List[str] = []
    summaries: Dict[str, Any] = {}
    dip_counts: Dict[str, int] = {}

    for rail, filename in EXPECTED_FILES.items():
        path = root / filename
        if not path.exists():
            all_errors.append(f"missing receipt file: {path}")
            continue
        rows = load_jsonl(path)
        dip_errors = validate_dip_rows(rows)
        if dip_errors:
            all_errors.extend([f"{rail} DIP {e}" for e in dip_errors[:20]])
        dip_counts[rail] = len(rows)
        if rail == "ifeval":
            summary, errors = validate_ifeval(rows, locked_ifeval_rows)
        else:
            summary, errors = validate_logprob(rows, rail=rail, locked_retention_rows=locked_retention_rows)
        summaries[rail] = summary
        all_errors.extend(errors[:50])

    verdict = "PASS" if not all_errors else "FAIL"
    report = {
        "verdict": verdict,
        "results_dir": str(root),
        "dip_counts": dip_counts,
        "summaries": summaries,
        "error_count": len(all_errors),
        "errors": all_errors,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md:
        lines = ["# P29 Lane 1 Validation", "", f"**Verdict:** {verdict}", ""]
        lines.append("## Receipt Counts")
        for rail, n in sorted(dip_counts.items()):
            lines.append(f"- {rail}: {n}")
        lines.append("")
        lines.append("## Summaries")
        for rail, summary in sorted(summaries.items()):
            lines.append(f"### {rail}")
            lines.append("```json")
            lines.append(json.dumps(summary, indent=2))
            lines.append("```")
        if all_errors:
            lines.append("## Errors")
            for e in all_errors[:100]:
                lines.append(f"- {e}")
        Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
