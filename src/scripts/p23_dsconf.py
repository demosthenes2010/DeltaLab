#!/usr/bin/env python3
"""P23 Lane 1: DS lambda=0.25 General Route Confirmation (DSCONF).

Runs base + deepseek_lambda025 (+ optional om2_lambda050 reference)
on the P23 fresh n=200 numeric holdout (seed=100, disjoint from all
prior sets).

Scores with BOTH strict (score_numeric_final_answer) AND L9v3
(score_wrapper_tolerant_numeric_v3).

Saves full scorer receipts per P23_SCORER_RECEIPT_SCHEMA.yaml.
Computes delta, bootstrap 95% CI, and DSCONF-A/B/C/D gate.

Pre-reg: P23_DSCONF_PRE_REG.md
Pre-reg SHA-256: d477bab54d1411300ad227fc33c368fe067ce7a84b2f7f51e42723160945b039
Holdout SHA-256: e6a2a7fb3134006c275f5ec3cb3d42d3117fb50c0e9986e987e01abaffd1d994

Usage (cloud):
    PYTHONUNBUFFERED=1 python3 scripts/p23_dsconf.py --device cuda:0
    PYTHONUNBUFFERED=1 python3 scripts/p23_dsconf.py --device cuda:0 --max-prompts 5  # smoke test
"""
from __future__ import annotations

# -- IPv4 monkey-patch: must precede ALL HuggingFace imports --
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only(*a, **k):
    r = _orig_getaddrinfo(*a, **k)
    return [x for x in r if x[0] == socket.AF_INET] or r
socket.getaddrinfo = _ipv4_only

# Force unbuffered stdout for remote monitoring (nohup/redirect)
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
from delta_lab.remote_utils import setup_unbuffered_output
setup_unbuffered_output()

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# -- HF token: env var or huggingface-cli cached token --
if not os.environ.get("HF_TOKEN"):
    _hf_token_path = Path.home() / ".cache" / "huggingface" / "token"
    if _hf_token_path.exists():
        os.environ["HF_TOKEN"] = _hf_token_path.read_text(encoding="utf-8").strip()
    else:
        raise RuntimeError(
            "HF_TOKEN environment variable must be set, or run `huggingface-cli login`."
        )
os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch

# -- Project imports --
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scorers.freeform import score_numeric_final_answer
from delta_lab.scorers.format_robust import score_wrapper_tolerant_numeric_v3

# Lazy import to avoid circular at module level
_load_model_for_inference = None
_unload_model_fn = None


def _get_model_fns():
    global _load_model_for_inference, _unload_model_fn
    if _load_model_for_inference is None:
        from delta_lab.eval_runner import (
            load_model_for_eval,
            unload_model,
        )
        _load_model_for_inference = load_model_for_eval
        _unload_model_fn = unload_model
    return _load_model_for_inference, _unload_model_fn


def _generate_response(model, tokenizer, text, max_new_tokens, temperature):
    from delta_lab.eval_runner import generate_response_with_metadata
    return generate_response_with_metadata(
        model, tokenizer, text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RUN_ID = "p23_dsconf_lane1_001"
RAIL_ID = "acq_transfer_hard_v2_p23_holdout"

# P20 anchor (L9v3-scored)
P20_ANCHOR_DELTA = 0.070

# DSCONF gate thresholds
DSCONF_MIN_A = 0.05
DSCONF_MIN_B = 0.03
DSCONF_ANCHOR_TOLERANCE = 0.03

# Holdout
HOLDOUT_PATH = PROJECT_ROOT / "data" / "transfer_hard_v2" / "th_v2_p23_holdout.jsonl"
HOLDOUT_SHA256 = "e6a2a7fb3134006c275f5ec3cb3d42d3117fb50c0e9986e987e01abaffd1d994"

# Pre-reg
PREREG_SHA256 = "d477bab54d1411300ad227fc33c368fe067ce7a84b2f7f51e42723160945b039"

# Model repos
BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"
DONORS = {
    "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "openmath2": "nvidia/OpenMath2-Llama3.1-8B",
}

# Model definitions
MODEL_DEFS = {
    "base": {"type": "direct"},
    "deepseek_lambda025": {"type": "blend", "donor_key": "deepseek", "lam": 0.25},
    "om2_lambda050": {"type": "blend", "donor_key": "openmath2", "lam": 0.50},
}

# Which models to run (om2_lambda050 is optional reference)
REQUIRED_MODELS = ["base", "deepseek_lambda025"]
OPTIONAL_MODELS = ["om2_lambda050"]

# Generation parameters (must match P23 measurement contract)
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0

# Output directory
OUTPUT_DIR = (
    PROJECT_ROOT / "runs" / "phase23_general_confirmation" / "lane_1_ds_confirmation"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_prompts(path: Path, max_prompts: int = 0) -> List[Dict[str, Any]]:
    """Load prompts from a JSONL file."""
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prompts.append(json.loads(line))
    if max_prompts > 0:
        prompts = prompts[:max_prompts]
    return prompts


def verify_holdout_hash(path: Path, expected_sha: str) -> bool:
    """Verify holdout file SHA-256 matches expected."""
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha:
        print("ABORT: Holdout SHA mismatch!")
        print("  Expected: %s" % expected_sha)
        print("  Actual:   %s" % actual)
        return False
    print("  Holdout SHA-256 verified: %s" % actual[:16] + "...")
    return True


def load_existing_generations(path: Path) -> Set[Tuple[str, str]]:
    """Load (model_id, prompt_id) pairs from existing generations file."""
    done: Set[Tuple[str, str]] = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add((row["model_id"], row["prompt_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def resolve_model_path_with_fallback(
    repo: str, fallback_repo: Optional[str] = None,
) -> Path:
    """Download/resolve a model path, trying fallback if primary fails."""
    try:
        return download_or_cache(repo)
    except Exception as exc:
        if fallback_repo:
            print("  [warn] Primary repo %s failed (%s), trying fallback %s" % (
                repo, exc, fallback_repo))
            return download_or_cache(fallback_repo)
        raise


def cleanup_model(model, tokenizer, temp_dir: Optional[Path]) -> None:
    """Unload model and clean up any temporary directories."""
    _, unload_fn = _get_model_fns()
    unload_fn(model, tokenizer)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    if temp_dir is not None and temp_dir.exists():
        print("  Cleaning up temp dir %s ..." % temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p_hat = k / n
    denom = 1 + z * z / n
    centre = (p_hat + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p_hat * (1 - p_hat) + z * z / (4 * n)) / n) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def bootstrap_delta_ci(
    scores_a: List[float],
    scores_b: List[float],
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap CI on mean(scores_a) - mean(scores_b).

    Returns (point_estimate, ci_lower, ci_upper).
    """
    rng = random.Random(seed)
    n = len(scores_a)
    assert n == len(scores_b), "Paired scores must have same length"
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    point = sum(diffs) / n

    boot_means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()

    alpha = (1 - ci) / 2
    lo_idx = int(n_boot * alpha)
    hi_idx = int(n_boot * (1 - alpha))
    return (point, boot_means[lo_idx], boot_means[min(hi_idx, n_boot - 1)])


def score_strict(raw_output: str, expected: str) -> Tuple[float, str, str]:
    """Score using strict numeric_final_answer. Returns (score, extracted, strategy)."""
    result = score_numeric_final_answer(raw_output, expected)
    return (float(result.score), str(getattr(result, 'extracted', '')), "strict_priority")


def score_l9v3(raw_output: str, expected: str) -> Tuple[float, str, str]:
    """Score using L9v3. Returns (score, extracted, strategy)."""
    score_val = float(score_wrapper_tolerant_numeric_v3(raw_output, expected))
    # L9v3 is a float scorer; extraction strategy is its internal pipeline
    return (score_val, "", "l9v3_pipeline")


def make_scorer_receipt(
    prompt_id: str,
    candidate_id: str,
    raw_output: str,
    gold: str,
    scorer_id: str,
    scorer_version: str,
    score_val: float,
    extracted_value: str,
    extraction_strategy: str,
    normalized_gold: str,
    fail_reason: str = "",
) -> Dict[str, Any]:
    """Build a scorer receipt per P23_SCORER_RECEIPT_SCHEMA.yaml."""
    receipt = {
        "prompt_id": prompt_id,
        "candidate_id": candidate_id,
        "raw_output": raw_output,
        "gold": gold,
        "scorer_id": scorer_id,
        "scorer_version": scorer_version,
        "extraction_strategy": extraction_strategy,
        "extracted_value": extracted_value,
        "normalized_gold": normalized_gold,
        "score": score_val,
    }
    if score_val == 0.0 and fail_reason:
        receipt["fail_reason"] = fail_reason
    elif score_val == 0.0:
        if not extracted_value:
            receipt["fail_reason"] = "extraction_failed"
        else:
            receipt["fail_reason"] = "value_mismatch"
    return receipt


def compute_dsconf_gate(
    delta: float,
    ci_lower: float,
    ci_upper: float,
    p20_anchor: float,
) -> str:
    """Compute DSCONF gate verdict per pre-reg section 4."""
    in_anchor_band = (p20_anchor - DSCONF_ANCHOR_TOLERANCE) <= delta <= (p20_anchor + DSCONF_ANCHOR_TOLERANCE)

    if delta >= DSCONF_MIN_A and ci_lower > 0 and in_anchor_band:
        return "DSCONF-A"
    elif delta >= DSCONF_MIN_B and ci_lower >= 0 and not in_anchor_band:
        return "DSCONF-B"
    elif delta > 0 and ci_lower < 0:
        return "DSCONF-C"
    else:
        # delta < +0.03 or negative
        return "DSCONF-D"


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------


def run_preflight(args) -> bool:
    """Run all preflight checks before any model loading."""
    print("=" * 60)
    print("P23 DSCONF PREFLIGHT CHECKS")
    print("=" * 60)

    # 1. Holdout exists
    if not HOLDOUT_PATH.exists():
        print("ABORT: Holdout not found at %s" % HOLDOUT_PATH)
        return False
    print("  [OK] Holdout file exists")

    # 2. Holdout hash
    if not verify_holdout_hash(HOLDOUT_PATH, HOLDOUT_SHA256):
        return False
    print("  [OK] Holdout SHA verified")

    # 3. GPU check
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print("  [OK] GPU: %s (%.1f GB)" % (gpu_name, gpu_mem))
        if gpu_mem < 30:
            print("  [WARN] GPU VRAM < 30 GB; 8B bf16 models need ~32 GB with overhead")
    else:
        print("  [WARN] No CUDA GPU detected")

    # 4. HF token
    token = os.environ.get("HF_TOKEN", "")
    if token:
        print("  [OK] HF_TOKEN set (%d chars)" % len(token))
    else:
        print("  [WARN] HF_TOKEN not set")

    # 5. Output dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("  [OK] Output dir: %s" % OUTPUT_DIR)

    # 6. Prompt count
    prompts = load_prompts(HOLDOUT_PATH, max_prompts=args.max_prompts)
    print("  [OK] Will evaluate %d prompts" % len(prompts))

    print("=" * 60)
    print("PREFLIGHT COMPLETE - all checks passed")
    print("=" * 60)
    return True


# ---------------------------------------------------------------------------
# Main generation + scoring loop
# ---------------------------------------------------------------------------


def run_evaluation(args):
    """Main evaluation loop."""
    t_start = time.time()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Determine which models to run
    models_to_run = list(REQUIRED_MODELS)
    if args.include_reference:
        models_to_run.extend(OPTIONAL_MODELS)
    print("\nModels to evaluate: %s" % models_to_run)

    # Load prompts
    prompts = load_prompts(HOLDOUT_PATH, max_prompts=args.max_prompts)
    n_prompts = len(prompts)
    print("Loaded %d prompts from holdout" % n_prompts)

    # Output paths
    raw_jsonl_path = OUTPUT_DIR / "P23_DSCONF_RAW.jsonl"
    receipts_jsonl_path = OUTPUT_DIR / "P23_DSCONF_SCORER_RECEIPTS.jsonl"
    bootstrap_path = OUTPUT_DIR / "P23_DSCONF_BOOTSTRAP.json"
    results_path = OUTPUT_DIR / "P23_DSCONF_RESULTS.md"

    # Existing generation tracking (for resume)
    existing_done = load_existing_generations(raw_jsonl_path)
    if existing_done:
        print("Found %d existing generations (resume mode)" % len(existing_done))

    # Download base model
    print("\n--- Downloading base model ---")
    base_dir = resolve_model_path_with_fallback(BASE_REPO, BASE_FALLBACK)
    print("  Base resolved: %s" % base_dir)

    # Download donors
    donor_dirs = {}
    for dk, repo in DONORS.items():
        if any(MODEL_DEFS[m].get("donor_key") == dk for m in models_to_run if MODEL_DEFS[m]["type"] == "blend"):
            print("  Downloading donor: %s -> %s" % (dk, repo))
            donor_dirs[dk] = download_or_cache(repo)
            print("  Donor %s resolved: %s" % (dk, donor_dirs[dk]))

    # Per-model scoring results (for bootstrap)
    all_scores = {}  # model_id -> list of (prompt_id, strict_score, l9v3_score)

    for model_id in models_to_run:
        model_def = MODEL_DEFS[model_id]
        print("\n" + "=" * 60)
        print("MODEL: %s" % model_id)
        print("=" * 60)

        # Check how many prompts still need generation
        pending = [p for p in prompts if (model_id, p["prompt_id"]) not in existing_done]
        if not pending:
            print("  All %d prompts already generated, loading from disk..." % n_prompts)
            # Load existing rows for this model
            rows = []
            with open(raw_jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if row.get("model_id") == model_id:
                        rows.append(row)
        else:
            # Load/materialize the model
            load_fn, _ = _get_model_fns()
            temp_dir = None

            if model_def["type"] == "direct":
                print("  Loading base model directly...")
                model, tokenizer = load_fn(str(base_dir), device_map=args.device)
            elif model_def["type"] == "blend":
                donor_key = model_def["donor_key"]
                lam = model_def["lam"]
                donor_dir = donor_dirs[donor_key]
                print("  Materializing blend: base + %s (lambda=%.3f)..." % (donor_key, lam))
                temp_dir = Path(tempfile.mkdtemp(prefix="p23_%s_" % model_id))
                stream_interpolate(
                    base_dir, donor_dir, lam, temp_dir,
                    output_dtype=torch.bfloat16,
                )
                model, tokenizer = load_fn(str(temp_dir), device_map=args.device)
            else:
                raise ValueError("Unknown model type: %s" % model_def["type"])

            # Generate responses
            rows = []
            # Load already-done rows from file for this model
            if raw_jsonl_path.exists():
                with open(raw_jsonl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if row.get("model_id") == model_id:
                            rows.append(row)

            print("  Generating %d/%d prompts..." % (len(pending), n_prompts))
            with open(raw_jsonl_path, "a", encoding="utf-8") as gf:
                for pidx, prompt_data in enumerate(pending, 1):
                    prompt_id = prompt_data["prompt_id"]
                    input_text = prompt_data["prompt"]
                    expected = str(prompt_data.get("expected", ""))
                    category = prompt_data.get("category", "unknown")

                    if pidx % 10 == 1 or pidx == len(pending):
                        print("    prompt %d/%d (%s) ..." % (pidx, len(pending), prompt_id))

                    t0 = time.time()
                    raw_output, telemetry = _generate_response(
                        model, tokenizer, input_text,
                        max_new_tokens=MAX_NEW_TOKENS,
                        temperature=TEMPERATURE,
                    )
                    gen_time = time.time() - t0
                    tokens_generated = telemetry.get("output_tokens", 0)

                    row = {
                        "run_id": RUN_ID,
                        "model_id": model_id,
                        "prompt_id": prompt_id,
                        "rail_id": RAIL_ID,
                        "category": category,
                        "input_text": input_text,
                        "raw_output_text": raw_output,
                        "reference_answer": expected,
                        "tokens_generated": tokens_generated,
                        "device": args.device,
                        "gen_time_s": round(gen_time, 3),
                        "max_new_tokens": MAX_NEW_TOKENS,
                        "temperature": TEMPERATURE,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    gf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows.append(row)
                    existing_done.add((model_id, prompt_id))

                    if pidx % 5 == 0:
                        gf.flush()

            # Cleanup model
            print("  Unloading model %s..." % model_id)
            cleanup_model(model, tokenizer, temp_dir)

        # Score all rows for this model
        print("  Scoring %d rows (strict + L9v3)..." % len(rows))
        model_scores = []
        with open(receipts_jsonl_path, "a", encoding="utf-8") as rf:
            for row in rows:
                raw = row["raw_output_text"]
                expected = row["reference_answer"]
                prompt_id = row["prompt_id"]

                # Strict scorer
                s_strict, ext_strict, strat_strict = score_strict(raw, expected)
                receipt_strict = make_scorer_receipt(
                    prompt_id=prompt_id,
                    candidate_id=model_id,
                    raw_output=raw,
                    gold=expected,
                    scorer_id="score_numeric_final_answer",
                    scorer_version="strict_v1",
                    score_val=s_strict,
                    extracted_value=ext_strict,
                    extraction_strategy=strat_strict,
                    normalized_gold=expected,
                )
                rf.write(json.dumps(receipt_strict, ensure_ascii=False) + "\n")

                # L9v3 scorer
                s_l9v3, ext_l9v3, strat_l9v3 = score_l9v3(raw, expected)
                receipt_l9v3 = make_scorer_receipt(
                    prompt_id=prompt_id,
                    candidate_id=model_id,
                    raw_output=raw,
                    gold=expected,
                    scorer_id="wrapper_tolerant_numeric_v3",
                    scorer_version="L9v3",
                    score_val=s_l9v3,
                    extracted_value=ext_l9v3,
                    extraction_strategy=strat_l9v3,
                    normalized_gold=expected,
                )
                rf.write(json.dumps(receipt_l9v3, ensure_ascii=False) + "\n")

                model_scores.append({
                    "prompt_id": prompt_id,
                    "category": row.get("category", "unknown"),
                    "strict_score": s_strict,
                    "l9v3_score": s_l9v3,
                })

        all_scores[model_id] = model_scores

        # Per-model summary
        strict_acc = sum(s["strict_score"] for s in model_scores) / len(model_scores)
        l9v3_acc = sum(s["l9v3_score"] for s in model_scores) / len(model_scores)
        print("  %s: strict=%.3f, L9v3=%.3f (n=%d)" % (model_id, strict_acc, l9v3_acc, len(model_scores)))

    # -----------------------------------------------------------------------
    # Compute deltas and bootstrap CIs
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("COMPUTING GATES")
    print("=" * 60)

    base_l9v3 = [s["l9v3_score"] for s in all_scores["base"]]
    base_strict = [s["strict_score"] for s in all_scores["base"]]
    base_acc_l9v3 = sum(base_l9v3) / len(base_l9v3)
    base_acc_strict = sum(base_strict) / len(base_strict)

    # Base accuracy in-range check (pre-reg section 6)
    print("\nBase accuracy check (target: [0.35, 0.65]):")
    print("  L9v3: %.3f %s" % (base_acc_l9v3, "IN RANGE" if 0.35 <= base_acc_l9v3 <= 0.65 else "OUT OF RANGE"))
    print("  Strict: %.3f %s" % (base_acc_strict, "IN RANGE" if 0.35 <= base_acc_strict <= 0.65 else "OUT OF RANGE"))

    bootstrap_results = {}

    for model_id in models_to_run:
        if model_id == "base":
            continue

        cand_l9v3 = [s["l9v3_score"] for s in all_scores[model_id]]
        cand_strict = [s["strict_score"] for s in all_scores[model_id]]

        # L9v3 delta (primary)
        delta_l9v3, ci_lo_l9v3, ci_hi_l9v3 = bootstrap_delta_ci(cand_l9v3, base_l9v3)
        # Strict delta (secondary)
        delta_strict, ci_lo_strict, ci_hi_strict = bootstrap_delta_ci(cand_strict, base_strict)

        cand_acc_l9v3 = sum(cand_l9v3) / len(cand_l9v3)
        cand_acc_strict = sum(cand_strict) / len(cand_strict)

        # DSCONF gate (L9v3 is primary per measurement contract)
        gate = compute_dsconf_gate(delta_l9v3, ci_lo_l9v3, ci_hi_l9v3, P20_ANCHOR_DELTA)

        # Per-category breakdown
        cats = defaultdict(lambda: {"base_l9v3": [], "cand_l9v3": []})
        for b_s, c_s in zip(all_scores["base"], all_scores[model_id]):
            cat = b_s["category"]
            cats[cat]["base_l9v3"].append(b_s["l9v3_score"])
            cats[cat]["cand_l9v3"].append(c_s["l9v3_score"])

        print("\n--- %s ---" % model_id)
        print("  L9v3:   cand=%.3f, base=%.3f, delta=%+.3f, CI=[%+.3f, %+.3f]" % (
            cand_acc_l9v3, base_acc_l9v3, delta_l9v3, ci_lo_l9v3, ci_hi_l9v3))
        print("  Strict: cand=%.3f, base=%.3f, delta=%+.3f, CI=[%+.3f, %+.3f]" % (
            cand_acc_strict, base_acc_strict, delta_strict, ci_lo_strict, ci_hi_strict))
        print("  DSCONF gate: %s" % gate)
        print("  P20 anchor: %+.3f, distance from anchor: %+.3f" % (
            P20_ANCHOR_DELTA, delta_l9v3 - P20_ANCHOR_DELTA))

        print("  Per-category L9v3 deltas:")
        for cat in sorted(cats.keys()):
            b_mean = sum(cats[cat]["base_l9v3"]) / len(cats[cat]["base_l9v3"])
            c_mean = sum(cats[cat]["cand_l9v3"]) / len(cats[cat]["cand_l9v3"])
            print("    %s: base=%.3f, cand=%.3f, delta=%+.3f (n=%d)" % (
                cat, b_mean, c_mean, c_mean - b_mean, len(cats[cat]["base_l9v3"])))

        bootstrap_results[model_id] = {
            "candidate_id": model_id,
            "n_prompts": len(cand_l9v3),
            "rail_id": RAIL_ID,
            "primary_scorer": "wrapper_tolerant_numeric_v3",
            "primary_scorer_version": "L9v3",
            "base_accuracy_l9v3": round(base_acc_l9v3, 4),
            "candidate_accuracy_l9v3": round(cand_acc_l9v3, 4),
            "delta_l9v3": round(delta_l9v3, 4),
            "ci_lower_l9v3": round(ci_lo_l9v3, 4),
            "ci_upper_l9v3": round(ci_hi_l9v3, 4),
            "base_accuracy_strict": round(base_acc_strict, 4),
            "candidate_accuracy_strict": round(cand_acc_strict, 4),
            "delta_strict": round(delta_strict, 4),
            "ci_lower_strict": round(ci_lo_strict, 4),
            "ci_upper_strict": round(ci_hi_strict, 4),
            "bootstrap_n": 10000,
            "bootstrap_ci_level": 0.95,
            "bootstrap_seed": 42,
            "dsconf_gate": gate,
            "p20_anchor_delta": P20_ANCHOR_DELTA,
            "anchor_distance": round(delta_l9v3 - P20_ANCHOR_DELTA, 4),
            "holdout_sha256": HOLDOUT_SHA256,
            "prereg_sha256": PREREG_SHA256,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # Save bootstrap results
    with open(bootstrap_path, "w", encoding="utf-8") as f:
        json.dump(bootstrap_results, f, indent=2, ensure_ascii=False)
    print("\nBootstrap results saved: %s" % bootstrap_path)

    # -----------------------------------------------------------------------
    # Write verdict report
    # -----------------------------------------------------------------------
    ds_result = bootstrap_results.get("deepseek_lambda025", {})
    ds_gate = ds_result.get("dsconf_gate", "UNKNOWN")

    total_time = time.time() - t_start
    report_lines = [
        "# P23 DS lambda=0.25 Confirmation Results",
        "",
        "**Date:** %s" % datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "**Run ID:** %s" % RUN_ID,
        "**Pre-reg SHA-256:** %s" % PREREG_SHA256,
        "**Holdout SHA-256:** %s" % HOLDOUT_SHA256,
        "",
        "---",
        "",
        "## DSCONF Gate Verdict: %s" % ds_gate,
        "",
    ]

    if ds_gate == "DSCONF-A":
        report_lines.append("**Product-grade general confirmation.** DS lambda=0.25 becomes the first confirmed general route candidate.")
    elif ds_gate == "DSCONF-B":
        report_lines.append("**Real but not product-grade.** Delta positive and significant, but not within +/-0.03 of P20 anchor.")
    elif ds_gate == "DSCONF-C":
        report_lines.append("**Directional only.** Delta positive but CI crosses zero.")
    elif ds_gate == "DSCONF-D":
        report_lines.append("**General route thesis collapses.** Delta < +0.03 or negative.")

    report_lines.extend([
        "",
        "---",
        "",
        "## Primary Results (L9v3)",
        "",
        "| Candidate | Base | Cand | Delta | CI Lower | CI Upper | Gate |",
        "|-----------|------|------|-------|----------|----------|------|",
    ])

    for mid, res in bootstrap_results.items():
        report_lines.append(
            "| %s | %.3f | %.3f | %+.3f | %+.3f | %+.3f | %s |" % (
                mid, res["base_accuracy_l9v3"], res["candidate_accuracy_l9v3"],
                res["delta_l9v3"], res["ci_lower_l9v3"], res["ci_upper_l9v3"],
                res["dsconf_gate"],
            )
        )

    report_lines.extend([
        "",
        "## Secondary Results (Strict)",
        "",
        "| Candidate | Base | Cand | Delta | CI Lower | CI Upper |",
        "|-----------|------|------|-------|----------|----------|",
    ])

    for mid, res in bootstrap_results.items():
        report_lines.append(
            "| %s | %.3f | %.3f | %+.3f | %+.3f | %+.3f |" % (
                mid, res["base_accuracy_strict"], res["candidate_accuracy_strict"],
                res["delta_strict"], res["ci_lower_strict"], res["ci_upper_strict"],
            )
        )

    report_lines.extend([
        "",
        "## Comparison to P20 Anchor",
        "",
        "- P20 anchor delta (L9v3): %+.3f" % P20_ANCHOR_DELTA,
        "- P23 holdout delta (L9v3): %+.3f" % ds_result.get("delta_l9v3", 0),
        "- Distance from anchor: %+.3f" % ds_result.get("anchor_distance", 0),
        "- Anchor tolerance band: +/-%.3f" % DSCONF_ANCHOR_TOLERANCE,
        "- Within band: %s" % (
            "YES" if abs(ds_result.get("anchor_distance", 999)) <= DSCONF_ANCHOR_TOLERANCE else "NO"
        ),
        "",
        "## Base Accuracy In-Range Check",
        "",
        "- L9v3: %.3f (target: [0.35, 0.65])" % base_acc_l9v3,
        "- Strict: %.3f" % base_acc_strict,
        "",
        "## Run Metadata",
        "",
        "- Wall time: %.1f min" % (total_time / 60),
        "- Device: %s" % args.device,
        "- n_prompts: %d" % n_prompts,
        "- Temperature: %.1f" % TEMPERATURE,
        "- Max new tokens: %d" % MAX_NEW_TOKENS,
        "- Models evaluated: %s" % ", ".join(models_to_run),
        "",
    ])

    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print("\nResults report saved: %s" % results_path)
    print("\nTotal wall time: %.1f min" % (total_time / 60))
    print("\n*** DSCONF GATE: %s ***" % ds_gate)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="P23 DSCONF Lane 1")
    parser.add_argument("--device", default="cuda:0", help="torch device")
    parser.add_argument("--max-prompts", type=int, default=0,
                        help="limit prompts (0=all, 5=smoke test)")
    parser.add_argument("--include-reference", action="store_true", default=True,
                        help="include om2_lambda050 as reference (default: yes)")
    parser.add_argument("--no-reference", action="store_false", dest="include_reference",
                        help="skip om2_lambda050 reference")
    args = parser.parse_args()

    print("P23 DSCONF Lane 1 - DS lambda=0.25 General Route Confirmation")
    print("Timestamp: %s" % datetime.now(timezone.utc).isoformat())
    print("")

    if not run_preflight(args):
        print("\nABORTING due to preflight failure.")
        sys.exit(1)

    run_evaluation(args)


if __name__ == "__main__":
    main()
