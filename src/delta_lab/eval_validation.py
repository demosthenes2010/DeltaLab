"""Eval validation framework -- pre-run and post-run checks.

Catches configuration and result issues BEFORE they waste compute (preflight)
and AFTER they produce results (post-run validation).  This module addresses
recurring failure classes from P17-P21:

  - MCQ format bugs (P21: ``(C)`` expected values scoring zero)
  - Scorer mismatches (wrong scorer for data type)
  - Missing raw outputs (summary-only mode loses evidence)
  - VRAM OOM (model too large for available GPU)
  - All-zero / all-one score patterns (broken scorer or saturated suite)

Usage::

    from delta_lab.eval_validation import EvalPreflightChecker, PostRunValidator

    # Before running
    checker = EvalPreflightChecker()
    issues = checker.check_all(config)
    blockers = [i for i in issues if i.severity == "BLOCKER"]
    if blockers:
        for b in blockers:
            print(f"  BLOCKER: {b.message}")
        sys.exit(1)

    # After running
    validator = PostRunValidator()
    issues = validator.validate(output_dir)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence


# ---------------------------------------------------------------------------
# Issue dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PreflightIssue:
    """A single preflight check finding."""
    severity: Literal["BLOCKER", "WARNING"]
    check: str
    message: str


@dataclass
class ValidationIssue:
    """A single post-run validation finding."""
    severity: Literal["BLOCKER", "WARNING"]
    check: str
    message: str


# ---------------------------------------------------------------------------
# Preflight checker
# ---------------------------------------------------------------------------

class EvalPreflightChecker:
    """Run before any evaluation to catch configuration issues.

    Checks prompt format, scorer compatibility, expected value format,
    output directory writability, GPU VRAM, and raw output preservation.
    """

    def check_all(self, config: dict) -> List[PreflightIssue]:
        """Run all checks, return list of issues (warnings + blockers)."""
        issues: List[PreflightIssue] = []
        issues += self.check_prompt_format(config)
        issues += self.check_scorer_compatibility(config)
        issues += self.check_expected_value_format(config)
        issues += self.check_output_dir_writable(config)
        issues += self.check_gpu_vram(config)
        issues += self.check_raw_output_preservation(config)
        return issues

    def check_prompt_format(self, config: dict) -> List[PreflightIssue]:
        """Validate prompt structure: IDs unique, expected present, text non-empty."""
        issues: List[PreflightIssue] = []
        prompts = config.get("prompts", [])
        if not prompts:
            issues.append(PreflightIssue(
                severity="WARNING", check="prompt_format",
                message="No prompts found in config.",
            ))
            return issues

        seen_ids: Dict[str, int] = {}
        for i, p in enumerate(prompts):
            pid = p.get("prompt_id", "")
            # Unique prompt_id check
            if not pid:
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="prompt_format",
                    message=f"Prompt at index {i} has no prompt_id.",
                ))
            elif pid in seen_ids:
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="prompt_format",
                    message=(
                        f"Duplicate prompt_id '{pid}' at indices "
                        f"{seen_ids[pid]} and {i}."
                    ),
                ))
            else:
                seen_ids[pid] = i

            # Expected value present
            expected = p.get("expected", "")
            if not str(expected).strip():
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="prompt_format",
                    message=f"Prompt '{pid}' has empty expected value.",
                ))

            # Non-empty prompt text
            text = p.get("prompt", "")
            if not str(text).strip():
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="prompt_format",
                    message=f"Prompt '{pid}' has empty prompt text.",
                ))

        return issues

    def check_scorer_compatibility(self, config: dict) -> List[PreflightIssue]:
        """Check that named scorer exists and is compatible with data."""
        from .eval_runner import SCORING_FUNCTIONS

        issues: List[PreflightIssue] = []
        prompts = config.get("prompts", [])

        # Collect all scoring methods used
        methods_used: set = set()
        for p in prompts:
            method = p.get("scoring_method", "exact_match")
            methods_used.add(method)

        for method in methods_used:
            if method not in SCORING_FUNCTIONS:
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="scorer_compatibility",
                    message=(
                        f"Scoring method '{method}' not found in "
                        f"SCORING_FUNCTIONS registry. Available: "
                        f"{sorted(SCORING_FUNCTIONS.keys())}"
                    ),
                ))

        # MCQ-specific warnings
        mcq_keywords = ("mcq", "letter", "logprob_mcq")
        for p in prompts:
            method = p.get("scoring_method", "exact_match").lower()
            expected = str(p.get("expected", ""))
            pid = p.get("prompt_id", "?")
            if any(kw in method for kw in mcq_keywords):
                if "(" in expected or "[" in expected:
                    issues.append(PreflightIssue(
                        severity="WARNING", check="scorer_compatibility",
                        message=(
                            f"Prompt '{pid}': MCQ expected value "
                            f"'{expected}' contains brackets/parentheses. "
                            f"Scorers handle this, but consider normalizing "
                            f"to bare letters (e.g., 'C' not '(C)')."
                        ),
                    ))

        # Numeric-specific warnings
        numeric_keywords = ("numeric", "gsm8k", "final_number", "wrapper_tolerant")
        for p in prompts:
            method = p.get("scoring_method", "exact_match").lower()
            expected = str(p.get("expected", ""))
            pid = p.get("prompt_id", "?")
            if any(kw in method for kw in numeric_keywords):
                # Check that expected is actually numeric
                cleaned = expected.strip().strip("$%").replace(",", "")
                try:
                    float(cleaned)
                except (ValueError, TypeError):
                    # Could be valid if it's #### N format
                    if "####" not in expected:
                        issues.append(PreflightIssue(
                            severity="WARNING", check="scorer_compatibility",
                            message=(
                                f"Prompt '{pid}': numeric scorer "
                                f"'{method}' but expected value "
                                f"'{expected}' is non-numeric."
                            ),
                        ))

        return issues

    def check_expected_value_format(self, config: dict) -> List[PreflightIssue]:
        """Validate expected values match scorer expectations."""
        issues: List[PreflightIssue] = []
        prompts = config.get("prompts", [])

        for p in prompts:
            method = p.get("scoring_method", "exact_match").lower()
            expected = str(p.get("expected", ""))
            pid = p.get("prompt_id", "?")

            # MCQ expected: should be bare letter A-E
            if any(kw in method for kw in ("mcq", "letter")):
                bare = expected.strip().strip("()[] ").upper()
                if bare and len(bare) == 1 and bare in "ABCDE":
                    # Valid MCQ expected
                    pass
                elif expected.strip():
                    issues.append(PreflightIssue(
                        severity="WARNING", check="expected_value_format",
                        message=(
                            f"Prompt '{pid}': MCQ expected '{expected}' "
                            f"does not normalize to a single letter A-E."
                        ),
                    ))

            # Structural constraint: should be valid JSON
            if "structural" in method or "ifeval" in method:
                if expected.strip():
                    try:
                        parsed = json.loads(expected)
                        if not isinstance(parsed, dict):
                            issues.append(PreflightIssue(
                                severity="WARNING",
                                check="expected_value_format",
                                message=(
                                    f"Prompt '{pid}': structural expected "
                                    f"parses as {type(parsed).__name__}, "
                                    f"not dict."
                                ),
                            ))
                    except (json.JSONDecodeError, ValueError):
                        issues.append(PreflightIssue(
                            severity="BLOCKER",
                            check="expected_value_format",
                            message=(
                                f"Prompt '{pid}': structural expected is "
                                f"not valid JSON: '{expected[:80]}...'"
                            ),
                        ))

        return issues

    def check_output_dir_writable(self, config: dict) -> List[PreflightIssue]:
        """Check output directory exists and is writable."""
        issues: List[PreflightIssue] = []
        output_dir = config.get("output_dir", "")
        if not output_dir:
            return issues

        p = Path(output_dir)
        if p.exists():
            # Check writable
            if not os.access(str(p), os.W_OK):
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="output_dir",
                    message=f"Output directory '{output_dir}' is not writable.",
                ))
            # Check for existing results (overwrite risk)
            force = config.get("force", False)
            if not force:
                jsonl_files = list(p.glob("*_raw.jsonl"))
                if jsonl_files:
                    issues.append(PreflightIssue(
                        severity="WARNING", check="output_dir",
                        message=(
                            f"Output directory '{output_dir}' already contains "
                            f"{len(jsonl_files)} raw JSONL file(s). Use "
                            f"--force to overwrite."
                        ),
                    ))
        else:
            # Check parent is writable
            parent = p.parent
            if parent.exists() and not os.access(str(parent), os.W_OK):
                issues.append(PreflightIssue(
                    severity="BLOCKER", check="output_dir",
                    message=(
                        f"Parent of output directory '{output_dir}' "
                        f"is not writable."
                    ),
                ))

        return issues

    def check_gpu_vram(self, config: dict) -> List[PreflightIssue]:
        """Check GPU VRAM is sufficient for the model configuration."""
        from .remote_utils import VRAM_REQUIREMENTS

        issues: List[PreflightIssue] = []
        vram_key = config.get("vram_config_key", "")
        if not vram_key:
            # Infer from model config if possible
            dtype = config.get("dtype", "bfloat16")
            model_size = config.get("model_size", "")
            if "8b" in model_size.lower():
                if "fp32" in dtype or "float32" in dtype:
                    vram_key = "8b_fp32"
                else:
                    vram_key = "8b_bf16"
            elif "70b" in model_size.lower():
                vram_key = "70b_bf16"

        if not vram_key:
            return issues

        req = VRAM_REQUIREMENTS.get(vram_key)
        if req is None:
            issues.append(PreflightIssue(
                severity="WARNING", check="gpu_vram",
                message=(
                    f"Unknown VRAM config key '{vram_key}'. "
                    f"Known keys: {sorted(VRAM_REQUIREMENTS.keys())}"
                ),
            ))
            return issues

        try:
            import torch
            if not torch.cuda.is_available():
                return issues
            device = torch.cuda.current_device()
            total_bytes = torch.cuda.get_device_properties(device).total_memory
            total_gb = total_bytes / (1024 ** 3)
            required_gb = req["total"]
            if total_gb < required_gb:
                issues.append(PreflightIssue(
                    severity="WARNING", check="gpu_vram",
                    message=(
                        f"GPU has {total_gb:.1f} GB VRAM but "
                        f"'{vram_key}' requires {required_gb} GB. "
                        f"Minimum recommended: {req['minimum_gpu']}."
                    ),
                ))
        except ImportError:
            pass

        return issues

    def check_raw_output_preservation(self, config: dict) -> List[PreflightIssue]:
        """Warn if raw JSONL output is not configured."""
        issues: List[PreflightIssue] = []
        output_dir = config.get("output_dir", "")
        summary_only = config.get("summary_only", False)

        if summary_only:
            issues.append(PreflightIssue(
                severity="WARNING", check="raw_output",
                message=(
                    "Running in summary-only mode. Raw JSONL outputs "
                    "will NOT be preserved. This makes rescoring and "
                    "debugging impossible."
                ),
            ))

        if not output_dir:
            issues.append(PreflightIssue(
                severity="WARNING", check="raw_output",
                message=(
                    "No output_dir configured. Raw JSONL outputs "
                    "will NOT be preserved."
                ),
            ))

        return issues


# ---------------------------------------------------------------------------
# Post-run validator
# ---------------------------------------------------------------------------

class PostRunValidator:
    """Run after evaluation to verify results are valid."""

    def validate(
        self,
        results_dir: str,
        *,
        expected_row_count: Optional[int] = None,
        base_score_range: tuple = (0.05, 0.95),
        min_rows_for_all_zero_blocker: int = 20,
    ) -> List[ValidationIssue]:
        """Run all post-run checks on a results directory.

        Parameters
        ----------
        results_dir:
            Path to directory containing raw JSONL and summary files.
        expected_row_count:
            If set, verify JSONL has this many rows.
        base_score_range:
            (min, max) expected composite score for the base model.
        min_rows_for_all_zero_blocker:
            Minimum prompt count before all-zero triggers BLOCKER
            (below this, it is only a WARNING -- small hard suites
            can legitimately score zero).
        """
        issues: List[ValidationIssue] = []
        issues += self.check_raw_jsonl_exists(results_dir)
        issues += self.check_row_count_matches(results_dir, expected_row_count)
        issues += self.check_scores_not_all_zero(
            results_dir, min_rows=min_rows_for_all_zero_blocker,
        )
        issues += self.check_scores_not_all_one(results_dir)
        issues += self.check_base_in_expected_range(results_dir, base_score_range)
        issues += self.check_scorer_receipts(results_dir)
        return issues

    def _find_raw_jsonls(self, results_dir: str) -> List[Path]:
        """Find all raw JSONL files in results_dir."""
        p = Path(results_dir)
        if not p.exists():
            return []
        return sorted(p.glob("*_raw.jsonl"))

    def _load_jsonl(self, path: Path) -> List[dict]:
        """Load a JSONL file into a list of dicts."""
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return rows

    def check_raw_jsonl_exists(self, results_dir: str) -> List[ValidationIssue]:
        """Verify at least one raw JSONL file exists."""
        issues: List[ValidationIssue] = []
        jsonls = self._find_raw_jsonls(results_dir)
        if not jsonls:
            p = Path(results_dir)
            if not p.exists():
                issues.append(ValidationIssue(
                    severity="BLOCKER", check="raw_jsonl_exists",
                    message=f"Results directory '{results_dir}' does not exist.",
                ))
            else:
                issues.append(ValidationIssue(
                    severity="BLOCKER", check="raw_jsonl_exists",
                    message=(
                        f"No *_raw.jsonl files found in '{results_dir}'. "
                        f"Raw outputs were not preserved."
                    ),
                ))
        return issues

    def check_row_count_matches(
        self,
        results_dir: str,
        expected_count: Optional[int] = None,
    ) -> List[ValidationIssue]:
        """Verify JSONL row count matches expected."""
        issues: List[ValidationIssue] = []
        if expected_count is None:
            return issues
        for jsonl_path in self._find_raw_jsonls(results_dir):
            rows = self._load_jsonl(jsonl_path)
            if len(rows) != expected_count:
                issues.append(ValidationIssue(
                    severity="BLOCKER", check="row_count",
                    message=(
                        f"{jsonl_path.name}: expected {expected_count} rows, "
                        f"found {len(rows)}."
                    ),
                ))
        return issues

    def check_scores_not_all_zero(
        self,
        results_dir: str,
        min_rows: int = 20,
    ) -> List[ValidationIssue]:
        """Detect all-zero scores (catches P21 MCQ format bug)."""
        issues: List[ValidationIssue] = []
        for jsonl_path in self._find_raw_jsonls(results_dir):
            rows = self._load_jsonl(jsonl_path)
            if not rows:
                continue
            scores = [r.get("score", -1) for r in rows]
            if all(s == 0.0 for s in scores):
                severity = "BLOCKER" if len(rows) >= min_rows else "WARNING"
                issues.append(ValidationIssue(
                    severity=severity, check="all_zero_scores",
                    message=(
                        f"{jsonl_path.name}: ALL {len(rows)} scores are 0.0. "
                        f"This likely indicates a broken scorer or format "
                        f"mismatch (e.g., the P21 MCQ bug where '(C)' "
                        f"expected values caused zero-scoring)."
                    ),
                ))
        return issues

    def check_scores_not_all_one(
        self, results_dir: str,
    ) -> List[ValidationIssue]:
        """Detect ceiling saturation (all scores 1.0)."""
        issues: List[ValidationIssue] = []
        for jsonl_path in self._find_raw_jsonls(results_dir):
            rows = self._load_jsonl(jsonl_path)
            if not rows or len(rows) < 5:
                continue
            scores = [r.get("score", -1) for r in rows]
            if all(s == 1.0 for s in scores):
                issues.append(ValidationIssue(
                    severity="WARNING", check="all_one_scores",
                    message=(
                        f"{jsonl_path.name}: ALL {len(rows)} scores are 1.0. "
                        f"Suite may be saturated -- no discriminative power "
                        f"between base and candidate."
                    ),
                ))
        return issues

    def check_base_in_expected_range(
        self,
        results_dir: str,
        score_range: tuple = (0.05, 0.95),
    ) -> List[ValidationIssue]:
        """Verify base model composite score is in expected range."""
        issues: List[ValidationIssue] = []
        lo, hi = score_range
        for jsonl_path in self._find_raw_jsonls(results_dir):
            # Only check files that look like base model results
            name = jsonl_path.name.lower()
            if "base" not in name:
                continue
            rows = self._load_jsonl(jsonl_path)
            if not rows:
                continue
            scores = [r.get("score", 0) for r in rows]
            composite = sum(scores) / max(len(scores), 1)
            if composite < lo:
                issues.append(ValidationIssue(
                    severity="WARNING", check="base_score_range",
                    message=(
                        f"{jsonl_path.name}: base composite {composite:.3f} "
                        f"is below expected minimum {lo}. This may indicate "
                        f"a broken scorer or wrong eval suite."
                    ),
                ))
            elif composite > hi:
                issues.append(ValidationIssue(
                    severity="WARNING", check="base_score_range",
                    message=(
                        f"{jsonl_path.name}: base composite {composite:.3f} "
                        f"exceeds expected maximum {hi}. Suite may lack "
                        f"discriminative power."
                    ),
                ))
        return issues

    def check_scorer_receipts(
        self, results_dir: str,
    ) -> List[ValidationIssue]:
        """Verify scoring_method is logged consistently in raw outputs."""
        issues: List[ValidationIssue] = []
        for jsonl_path in self._find_raw_jsonls(results_dir):
            rows = self._load_jsonl(jsonl_path)
            if not rows:
                continue

            methods_seen: set = set()
            missing_method_count = 0
            for r in rows:
                method = r.get("scoring_method")
                if method:
                    methods_seen.add(method)
                else:
                    missing_method_count += 1

            if missing_method_count > 0:
                issues.append(ValidationIssue(
                    severity="WARNING", check="scorer_receipts",
                    message=(
                        f"{jsonl_path.name}: {missing_method_count} of "
                        f"{len(rows)} rows missing 'scoring_method' field. "
                        f"Scorer version traceability is incomplete."
                    ),
                ))

            if len(methods_seen) > 3:
                issues.append(ValidationIssue(
                    severity="WARNING", check="scorer_receipts",
                    message=(
                        f"{jsonl_path.name}: {len(methods_seen)} distinct "
                        f"scoring methods used ({sorted(methods_seen)}). "
                        f"Verify this is intentional (e.g., smart_dispatch)."
                    ),
                ))

        return issues


# ---------------------------------------------------------------------------
# Convenience helper for experiment scripts
# ---------------------------------------------------------------------------

def preflight_check_eval_items(
    items: Sequence,
    *,
    output_dir: str = "",
    vram_config_key: str = "",
) -> List[PreflightIssue]:
    """Validate a list of EvalItem objects (or dicts with the same fields).

    This is the adapter for experiment scripts that load prompts via
    ``load_eval_suite()`` rather than passing raw config dicts.  Converts
    EvalItem objects into the dict format expected by EvalPreflightChecker.

    Parameters
    ----------
    items:
        List of EvalItem objects or dicts with prompt_id, prompt,
        expected, scoring_method fields.
    output_dir:
        Path to the output directory (for writable/overwrite checks).
    vram_config_key:
        VRAM requirement key (e.g., "8b_bf16") for GPU check.

    Returns
    -------
    list[PreflightIssue]
        All issues found.
    """
    prompts = []
    for item in items:
        if hasattr(item, "prompt_id"):
            # EvalItem object
            prompts.append({
                "prompt_id": item.prompt_id,
                "prompt": item.prompt,
                "expected": item.expected,
                "scoring_method": item.scoring_method,
            })
        elif isinstance(item, dict):
            prompts.append(item)

    config = {
        "prompts": prompts,
        "output_dir": output_dir,
        "vram_config_key": vram_config_key,
    }
    checker = EvalPreflightChecker()
    return checker.check_all(config)


def run_preflight_or_exit(config: dict, *, exit_on_blocker: bool = True) -> List[PreflightIssue]:
    """Run all preflight checks; print results; optionally exit on blockers.

    One-liner for experiment scripts::

        from delta_lab.eval_validation import run_preflight_or_exit
        run_preflight_or_exit(config)

    For scripts that use ``load_eval_suite()`` to get EvalItem lists, use
    ``preflight_check_eval_items()`` instead (or pass the items through
    this helper after converting to the config dict format).

    Returns the list of issues for programmatic use.
    """
    import sys

    checker = EvalPreflightChecker()
    issues = checker.check_all(config)

    warnings = [i for i in issues if i.severity == "WARNING"]
    blockers = [i for i in issues if i.severity == "BLOCKER"]

    for w in warnings:
        print(f"  WARNING [{w.check}]: {w.message}")

    if blockers:
        print("PREFLIGHT FAILED:")
        for b in blockers:
            print(f"  BLOCKER [{b.check}]: {b.message}")
        if exit_on_blocker:
            sys.exit(1)

    return issues
