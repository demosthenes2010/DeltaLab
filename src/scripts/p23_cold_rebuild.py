#!/usr/bin/env python3
"""P23 Lane 4: Cold Rebuild and Provenance Verification.

For all 4 surviving candidates, verify they can be reconstructed from
base + donor + recipe via stream_interpolate:

    om2_lambda025      (base + OpenMath2 at lambda=0.25)
    om2_lambda050      (base + OpenMath2 at lambda=0.50)
    deepseek_lambda025 (base + DeepSeek at lambda=0.25)
    deepseek_lambda050 (base + DeepSeek at lambda=0.50)

Steps per candidate:
  1. Download base and donor from HF.
  2. Stream-interpolate at the specified lambda.
  3. Compute SHA-256 of each output safetensor shard.
  4. Run 20-prompt smoke eval on Transfer-Hard V2 numeric with L9v3.
  5. Record raw scores, base reference, and expected deltas.
  6. Report REBUILD-A/B/C/D.

This rebuild ESTABLISHES the canonical SHA manifest (first ground truth).
There is no prior hash to compare against.

Usage (cloud):
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p23_cold_rebuild.py --device cuda:0
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p23_cold_rebuild.py --device cuda:0 --smoke-only 5
"""
from __future__ import annotations

# -- IPv4 monkey-patch: must precede ALL HuggingFace imports --
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only(*a, **k):
    r = _orig_getaddrinfo(*a, **k)
    return [x for x in r if x[0] == socket.AF_INET] or r
socket.getaddrinfo = _ipv4_only

# Force unbuffered stdout for remote monitoring
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), ".."))
try:
    from delta_lab.remote_utils import setup_unbuffered_output
    setup_unbuffered_output()
except ImportError:
    pass

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# -- HF token setup --
if not os.environ.get("HF_TOKEN"):
    _hf_token_path = Path.home() / ".cache" / "huggingface" / "token"
    if _hf_token_path.exists():
        os.environ["HF_TOKEN"] = _hf_token_path.read_text(encoding="utf-8").strip()
    else:
        print("WARNING: HF_TOKEN not set and no cached token found.")
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"

DONORS = {
    "openmath2": "nvidia/OpenMath2-Llama3.1-8B",
    "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
}

CANDIDATES = [
    {"id": "om2_lambda025",      "donor_key": "openmath2", "lam": 0.25},
    {"id": "om2_lambda050",      "donor_key": "openmath2", "lam": 0.50},
    {"id": "deepseek_lambda025", "donor_key": "deepseek",  "lam": 0.25},
    {"id": "deepseek_lambda050", "donor_key": "deepseek",  "lam": 0.50},
]

# P22 expected accuracy ranges (L9v3 on Transfer-Hard V2 numeric, n=200).
# We record raw scores and flag anomalies; the band is directional sign-match.
# Base L9v3 ~ 0.630; candidates should be above base.
P22_EXPECTED = {
    "base":              {"l9v3_acc": 0.630, "delta": 0.0},
    "om2_lambda025":     {"l9v3_acc": 0.705, "delta": 0.075},
    "om2_lambda050":     {"l9v3_acc": 0.770, "delta": 0.140},
    "deepseek_lambda025":{"l9v3_acc": 0.700, "delta": 0.070},
    "deepseek_lambda050":{"l9v3_acc": 0.690, "delta": 0.060},
}

# Transfer-Hard V2 numeric YAML (first 20 prompts for smoke)
THV2_YAML = PROJECT_ROOT / "configs" / "transfer_hard_v2" / "acq_transfer_hard_v2_numeric.yaml"

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0

OUTPUT_DIR = (
    PROJECT_ROOT / "runs" / "phase23_general_confirmation" / "lane_4_cold_rebuild"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dir_safetensors(model_dir: Path) -> Dict[str, str]:
    """Compute SHA-256 for every .safetensors file in a directory."""
    result = {}
    for p in sorted(model_dir.glob("*.safetensors")):
        result[p.name] = sha256_file(p)
    return result


def resolve_model_path_with_fallback(repo, fallback=None):
    try:
        return download_or_cache(repo)
    except Exception as exc:
        if fallback:
            print("  [warn] Primary repo %s failed (%s), trying %s" % (repo, exc, fallback))
            return download_or_cache(fallback)
        raise


def load_smoke_prompts(yaml_path: Path, n: int = 20) -> List[Dict[str, Any]]:
    """Load first n prompts from the Transfer-Hard V2 numeric YAML."""
    import yaml
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    prompts = data.get("prompts", [])
    return prompts[:n]


def score_l9v3(raw_output: str, expected: str) -> float:
    from delta_lab.scorers.format_robust import score_wrapper_tolerant_numeric_v3
    return float(score_wrapper_tolerant_numeric_v3(raw_output, expected))


def load_model_fn(model_path):
    from delta_lab.eval_runner import load_model_for_eval as _load
    return _load(str(model_path))


def unload_model(model, tokenizer):
    from delta_lab.eval_runner import unload_model as _unload
    _unload(model, tokenizer)


def generate_response(model, tokenizer, text, max_new_tokens, temperature):
    from delta_lab.eval_runner import generate_response_with_metadata
    return generate_response_with_metadata(
        model, tokenizer, text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


def run_smoke_eval(
    model_path: Path,
    prompts: List[Dict[str, Any]],
    device: str,
) -> Dict[str, Any]:
    """Run smoke eval on a model, return accuracy and per-prompt results."""
    print("  Loading model for smoke eval: %s" % model_path)
    model, tokenizer = load_model_fn(model_path)

    results = []
    n_correct = 0
    for i, p in enumerate(prompts):
        text = p["prompt"]
        expected = str(p["expected"])
        resp = generate_response(model, tokenizer, text, MAX_NEW_TOKENS, TEMPERATURE)
        raw_output = resp["text"] if isinstance(resp, dict) else str(resp)
        score = score_l9v3(raw_output, expected)
        correct = score > 0.5
        if correct:
            n_correct += 1
        results.append({
            "prompt_id": p.get("prompt_id", "p_%03d" % i),
            "expected": expected,
            "raw_output": raw_output[:200],
            "l9v3_score": score,
            "correct": correct,
        })
        if (i + 1) % 5 == 0:
            print("    [%d/%d] acc so far: %.3f" % (i + 1, len(prompts), n_correct / (i + 1)))

    accuracy = n_correct / len(prompts) if prompts else 0.0

    unload_model(model, tokenizer)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "accuracy": accuracy,
        "n_correct": n_correct,
        "n_total": len(prompts),
        "per_prompt": results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="P23 Lane 4: Cold Rebuild")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-only", type=int, default=20,
                        help="Number of prompts for smoke eval (default 20)")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip smoke eval, just rebuild and hash")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print("=" * 60)
    print("P23 LANE 4: COLD REBUILD AND PROVENANCE VERIFICATION")
    print("Timestamp: %s" % ts)
    print("Device: %s" % args.device)
    print("Smoke prompts: %d" % args.smoke_only)
    print("=" * 60)

    # 1. Download base model
    print("\n[1/4] Downloading base model: %s" % BASE_REPO)
    base_path = resolve_model_path_with_fallback(BASE_REPO, BASE_FALLBACK)
    print("  Base resolved: %s" % base_path)
    base_shas = sha256_dir_safetensors(base_path)
    print("  Base shards: %d files" % len(base_shas))

    # 2. Download donors
    donor_paths = {}
    print("\n[2/4] Downloading donor models:")
    for dk, repo in DONORS.items():
        print("  %s: %s" % (dk, repo))
        donor_paths[dk] = resolve_model_path_with_fallback(repo)
        print("    Resolved: %s" % donor_paths[dk])

    # 3. Load smoke prompts
    smoke_prompts = load_smoke_prompts(THV2_YAML, args.smoke_only)
    print("\n  Loaded %d smoke prompts" % len(smoke_prompts))

    # 4. Run base smoke eval first
    base_smoke = None
    if not args.skip_eval:
        print("\n[3/4] Base model smoke eval...")
        base_smoke = run_smoke_eval(base_path, smoke_prompts, args.device)
        print("  Base smoke accuracy (L9v3, n=%d): %.3f" % (
            base_smoke["n_total"], base_smoke["accuracy"]))

    # 5. Rebuild each candidate
    checksum_manifest = {}
    materialization_manifest = {}
    smoke_results = {}
    rebuild_verdicts = {}
    n_pass = 0

    for cand in CANDIDATES:
        cid = cand["id"]
        dk = cand["donor_key"]
        lam = cand["lam"]
        print("\n" + "=" * 60)
        print("REBUILD: %s (donor=%s, lambda=%.2f)" % (cid, dk, lam))
        print("=" * 60)

        # Materialization directory
        mat_dir = out_dir / "materialized" / cid
        if mat_dir.exists():
            shutil.rmtree(mat_dir)

        try:
            # Stream interpolate
            t0 = time.time()
            print("  Stream-interpolating...")
            stream_interpolate(
                base_dir=base_path,
                donor_dir=donor_paths[dk],
                lam=lam,
                output_dir=mat_dir,
                output_dtype=torch.bfloat16,
            )
            mat_time = time.time() - t0
            print("  Materialized in %.1fs" % mat_time)

            # Compute SHA-256 of shards
            shard_shas = sha256_dir_safetensors(mat_dir)
            print("  SHA-256 computed for %d shard files" % len(shard_shas))
            checksum_manifest[cid] = shard_shas

            materialization_manifest[cid] = {
                "candidate_id": cid,
                "base_repo": BASE_REPO,
                "donor_repo": DONORS[dk],
                "donor_key": dk,
                "lambda": lam,
                "method": "stream_interpolate",
                "output_dtype": "bfloat16",
                "n_shards": len(shard_shas),
                "materialization_time_s": round(mat_time, 1),
                "timestamp": ts,
            }

            # Smoke eval
            if not args.skip_eval:
                print("  Running smoke eval...")
                cand_smoke = run_smoke_eval(mat_dir, smoke_prompts, args.device)
                smoke_results[cid] = cand_smoke

                cand_acc = cand_smoke["accuracy"]
                base_acc = base_smoke["accuracy"]
                delta = cand_acc - base_acc
                expected_delta = P22_EXPECTED.get(cid, {}).get("delta", 0.0)

                print("  Smoke acc: %.3f (base: %.3f, delta: %+.3f, expected: %+.3f)" % (
                    cand_acc, base_acc, delta, expected_delta))

                # Verdict: sign-match check with recording
                # We flag anomalies but don't hard-gate on narrow bands
                sign_match = (delta >= 0) == (expected_delta >= 0) if expected_delta != 0 else True
                magnitude_reasonable = abs(delta - expected_delta) < 0.25  # generous band for n=20
                verdict = "PASS" if (sign_match and magnitude_reasonable) else "FLAG"

                smoke_results[cid]["delta"] = delta
                smoke_results[cid]["expected_delta"] = expected_delta
                smoke_results[cid]["sign_match"] = sign_match
                smoke_results[cid]["magnitude_reasonable"] = magnitude_reasonable
                smoke_results[cid]["verdict"] = verdict

                if verdict == "PASS":
                    n_pass += 1
                print("  Smoke verdict: %s" % verdict)
            else:
                n_pass += 1  # count as pass if eval skipped

            rebuild_verdicts[cid] = "PASS"

        except Exception as exc:
            print("  REBUILD FAILED: %s" % exc)
            import traceback
            traceback.print_exc()
            rebuild_verdicts[cid] = "FAIL: %s" % str(exc)[:200]

        finally:
            # Clean up materialized model to free disk
            if mat_dir.exists():
                print("  Cleaning up %s..." % mat_dir)
                shutil.rmtree(mat_dir, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---------------------------------------------------------------------------
    # Verdicts
    # ---------------------------------------------------------------------------

    n_candidates = len(CANDIDATES)
    n_rebuilt = sum(1 for v in rebuild_verdicts.values() if v == "PASS")

    if n_rebuilt == n_candidates:
        overall = "REBUILD-A"
        overall_desc = "All %d candidates rebuilt successfully" % n_candidates
    elif n_rebuilt > 0:
        overall = "REBUILD-B"
        overall_desc = "%d/%d rebuilt; failed: %s" % (
            n_rebuilt, n_candidates,
            ", ".join(k for k, v in rebuild_verdicts.items() if v != "PASS"))
    elif any("materialization" in str(v).lower() for v in rebuild_verdicts.values()):
        overall = "REBUILD-D"
        overall_desc = "Materialization pipeline invalid"
    else:
        overall = "REBUILD-C"
        overall_desc = "Rebuild failures on some candidates"

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("OVERALL VERDICT: %s" % overall)
    print("  %s" % overall_desc)
    print("  Rebuild: %d/%d pass" % (n_rebuilt, n_candidates))
    if not args.skip_eval:
        print("  Smoke:   %d/%d pass" % (n_pass, n_candidates))
    print("  Time:    %.1f minutes" % (total_time / 60))
    print("=" * 60)

    # ---------------------------------------------------------------------------
    # Write outputs
    # ---------------------------------------------------------------------------

    # Checksum manifest
    sha_path = out_dir / "P23_CHECKSUM_MANIFEST.json"
    with open(sha_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": ts,
            "base_repo": BASE_REPO,
            "base_shards_sha256": base_shas,
            "candidates": checksum_manifest,
        }, f, indent=2)
    print("  Wrote: %s" % sha_path)

    # Materialization manifest
    mat_path = out_dir / "P23_MATERIALIZATION_MANIFEST.json"
    with open(mat_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": ts,
            "candidates": materialization_manifest,
        }, f, indent=2)
    print("  Wrote: %s" % mat_path)

    # Smoke results
    if not args.skip_eval:
        smoke_path = out_dir / "P23_SMOKE_RESULTS.json"
        with open(smoke_path, "w", encoding="utf-8") as f:
            json.dump({
                "timestamp": ts,
                "smoke_n": args.smoke_only,
                "scorer": "l9v3",
                "base": base_smoke,
                "candidates": smoke_results,
            }, f, indent=2)
        print("  Wrote: %s" % smoke_path)

    # Report
    report_path = out_dir / "P23_COLD_REBUILD_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# P23 Lane 4: Cold Rebuild Report\n\n")
        f.write("**Timestamp:** %s\n" % ts)
        f.write("**Overall verdict:** %s\n" % overall)
        f.write("**Description:** %s\n\n" % overall_desc)
        f.write("## Candidate Rebuilds\n\n")
        f.write("| Candidate | Donor | Lambda | Rebuild | Shards | Smoke Acc | Delta | Expected | Sign Match |\n")
        f.write("|-----------|-------|--------|---------|--------|-----------|-------|----------|------------|\n")
        for cand in CANDIDATES:
            cid = cand["id"]
            v = rebuild_verdicts.get(cid, "N/A")
            n_shards = len(checksum_manifest.get(cid, {}))
            if cid in smoke_results:
                sr = smoke_results[cid]
                f.write("| %s | %s | %.2f | %s | %d | %.3f | %+.3f | %+.3f | %s |\n" % (
                    cid, cand["donor_key"], cand["lam"], v, n_shards,
                    sr["accuracy"], sr.get("delta", 0), sr.get("expected_delta", 0),
                    sr.get("sign_match", "N/A")))
            else:
                f.write("| %s | %s | %.2f | %s | %d | N/A | N/A | N/A | N/A |\n" % (
                    cid, cand["donor_key"], cand["lam"], v, n_shards))

        if base_smoke:
            f.write("\n**Base smoke accuracy:** %.3f (n=%d)\n" % (
                base_smoke["accuracy"], base_smoke["n_total"]))

        f.write("\n## Methodology Notes\n\n")
        f.write("- This is the FIRST cold rebuild. SHA-256 manifest establishes canonical hashes.\n")
        f.write("- Smoke eval uses first %d prompts from Transfer-Hard V2 numeric with L9v3 scorer.\n" % args.smoke_only)
        f.write("- Band check is directional sign-match against P22 expected deltas (generous for n=%d).\n" % args.smoke_only)
        f.write("- Materialization: stream_interpolate, output dtype bfloat16.\n")
        f.write("- Models are materialized and deleted per-candidate to conserve disk.\n")
        f.write("\n## Timing\n\n")
        f.write("Total wall time: %.1f minutes\n" % (total_time / 60))
    print("  Wrote: %s" % report_path)

    # Return exit code
    if overall == "REBUILD-A":
        print("\nREBUILD-A: All candidates clean.")
        sys.exit(0)
    elif overall == "REBUILD-B":
        print("\nREBUILD-B: Partial success.")
        sys.exit(1)
    else:
        print("\n%s: See report." % overall)
        sys.exit(2)


if __name__ == "__main__":
    main()
