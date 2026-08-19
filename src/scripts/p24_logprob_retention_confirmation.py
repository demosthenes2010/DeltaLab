#!/usr/bin/env python3
"""P24 Sprint 1: Canonical Logprob Retention Confirmation.

Responds to auditor finding: P21 retention data has byte-identical raw
outputs between base and candidates on generation-MCQ scoring, making
the +0.000 retention delta unreliable. This script replaces generation-
based MCQ with logprob-based MCQ, which does a single forward pass per
prompt and reads the A/B/C/D logits directly.

What this script does:
  1. Load base model, run logprob scoring on n=200 retention prompts
  2. For each of 4 candidates: materialize, logprob-score same prompts
  3. Per-prompt receipts include: scoring_mode, predicted, expected,
     correct, confidence, per-choice logprobs, prompt SHA, model ref
  4. Aggregate: accuracy delta, argmax agreement, KL divergence

Usage (cloud):
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p24_logprob_retention_confirmation.py --device cuda:0

All 4 candidates run by default. Use --candidates to select a subset.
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
    import builtins
    _orig_print = builtins.print
    def _flush_print(*a, **kw):
        kw.setdefault("flush", True)
        _orig_print(*a, **kw)
    builtins.print = _flush_print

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
from typing import Any, Dict, List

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
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scorers.logprob_mcq import (
    MCQLogprobResult,
    normalize_choice,
    resolve_choice_token_ids,
    score_mcq_logprob,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"

DONORS = {
    "openmath2": "nvidia/OpenMath2-Llama3.1-8B",
    "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
}

ALL_CANDIDATES = [
    {"id": "deepseek_lambda025", "donor_key": "deepseek", "lam": 0.25},
    {"id": "deepseek_lambda050", "donor_key": "deepseek", "lam": 0.50},
    {"id": "om2_lambda025", "donor_key": "openmath2", "lam": 0.25},
    {"id": "om2_lambda050", "donor_key": "openmath2", "lam": 0.50},
]

RETENTION_DATA = PROJECT_ROOT / "data" / "retention_hard_v1" / "retention_hard_v1.jsonl"
CHOICES = ["A", "B", "C", "D"]

OUTPUT_DIR = PROJECT_ROOT / "runs" / "phase24_retention_confirmation"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_of_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def resolve_model_path(repo, fallback=None):
    try:
        return download_or_cache(repo)
    except Exception as exc:
        if fallback:
            print("  [warn] Primary %s failed (%s), trying %s" % (repo, exc, fallback))
            return download_or_cache(fallback)
        raise


def load_prompts(path: Path, max_prompts: int = 200) -> List[Dict[str, Any]]:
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


def load_model(path):
    from delta_lab.eval_runner import load_model_for_eval as _load
    return _load(str(path))


def unload(model, tokenizer):
    from delta_lab.eval_runner import unload_model as _unload
    _unload(model, tokenizer)


def get_choice_logprobs(model, tokenizer, prompt_text, choice_token_ids, device):
    """Single forward pass -> per-choice log-probabilities."""
    if hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt_text}]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        input_text = prompt_text

    inputs = tokenizer(input_text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    last_logits = outputs.logits[0, -1, :].detach().float()
    log_probs = F.log_softmax(last_logits, dim=-1)

    choice_lps = {}
    for letter, tids in choice_token_ids.items():
        if not tids:
            choice_lps[letter] = float("-inf")
            continue
        choice_lps[letter] = max(float(log_probs[tid].cpu()) for tid in tids)

    return choice_lps


def compute_kl(base_lps, cand_lps):
    keys = sorted(base_lps.keys())
    b = torch.tensor([base_lps[k] for k in keys], dtype=torch.float64)
    c = torch.tensor([cand_lps[k] for k in keys], dtype=torch.float64)
    bp = torch.softmax(b, dim=0)
    cp = torch.softmax(c, dim=0)
    return float(F.kl_div(cp.log(), bp, reduction="sum", log_target=False).item())


# ---------------------------------------------------------------------------
# Score one model on all prompts
# ---------------------------------------------------------------------------

def score_model(
    model, tokenizer, prompts, choice_token_ids, device, model_ref
):
    """Score all prompts with logprob MCQ. Returns (receipts, accuracy)."""
    receipts = []
    n_correct = 0

    for i, p in enumerate(prompts):
        prompt_text = p["prompt"]
        expected_raw = p["expected"]
        expected = normalize_choice(expected_raw)

        lps = get_choice_logprobs(model, tokenizer, prompt_text, choice_token_ids, device)
        predicted = max(lps, key=lambda k: lps[k])
        correct = (predicted == expected)
        if correct:
            n_correct += 1

        # Confidence among choices
        lp_vals = torch.tensor([lps[c] for c in sorted(lps)], dtype=torch.float32)
        lp_vals = torch.where(torch.isinf(lp_vals), torch.full_like(lp_vals, -1e6), lp_vals)
        probs = F.softmax(lp_vals, dim=0)
        sorted_keys = sorted(lps)
        pred_idx = sorted_keys.index(predicted) if predicted in sorted_keys else 0
        confidence = float(probs[pred_idx])

        receipt = {
            "prompt_id": p.get("prompt_id", "p_%03d" % i),
            "prompt_sha": sha256_of_text(prompt_text),
            "category": p.get("category", "unknown"),
            "scoring_mode": "logprob_mcq",
            "model_ref": model_ref,
            "expected": expected,
            "predicted": predicted,
            "correct": correct,
            "score": 1.0 if correct else 0.0,
            "confidence": round(confidence, 6),
            "logprobs": {k: round(v, 6) for k, v in lps.items()},
        }
        receipts.append(receipt)

        if (i + 1) % 50 == 0:
            acc = n_correct / (i + 1)
            print("    [%d/%d] acc=%.3f" % (i + 1, len(prompts), acc))

    accuracy = n_correct / len(prompts) if prompts else 0.0
    return receipts, accuracy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="P24: Canonical logprob retention confirmation"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-prompts", type=int, default=200)
    parser.add_argument("--candidates", nargs="*", default=None,
                        help="Subset of candidate ids (default: all 4)")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    # Select candidates
    if args.candidates:
        candidates = [c for c in ALL_CANDIDATES if c["id"] in args.candidates]
        if not candidates:
            print("ERROR: no matching candidates for %s" % args.candidates)
            sys.exit(1)
    else:
        candidates = list(ALL_CANDIDATES)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print("=" * 70)
    print("P24 SPRINT 1: CANONICAL LOGPROB RETENTION CONFIRMATION")
    print("=" * 70)
    print("Timestamp:    %s" % ts)
    print("Device:       %s" % args.device)
    print("N prompts:    %d" % args.max_prompts)
    print("Candidates:   %s" % ", ".join(c["id"] for c in candidates))
    print("Output:       %s" % out_dir)
    print("Scorer:       logprob_mcq (no generation, no parsing)")
    print("=" * 70)

    # 1. Load prompts
    prompts = load_prompts(RETENTION_DATA, args.max_prompts)
    print("\nLoaded %d retention prompts" % len(prompts))

    # 2. Download base + donors
    print("\nDownloading base: %s" % BASE_REPO)
    base_path = resolve_model_path(BASE_REPO, BASE_FALLBACK)

    donor_paths = {}
    needed = set(c["donor_key"] for c in candidates)
    for dk in needed:
        repo = DONORS[dk]
        print("Downloading donor %s: %s" % (dk, repo))
        donor_paths[dk] = resolve_model_path(repo)

    # 3. Score base model
    print("\n" + "=" * 50)
    print("BASE MODEL")
    print("=" * 50)
    model, tokenizer = load_model(base_path)
    device = args.device
    choice_token_ids = resolve_choice_token_ids(tokenizer, CHOICES)
    print("  Choice tokens: %s" % {k: len(v) for k, v in choice_token_ids.items()})

    base_receipts, base_acc = score_model(
        model, tokenizer, prompts, choice_token_ids, device, "base:%s" % BASE_REPO
    )
    print("\n  BASE LOGPROB ACCURACY: %.4f (n=%d)" % (base_acc, len(prompts)))

    # Keep base logprobs for KL computation
    base_logprobs_by_prompt = {
        r["prompt_id"]: r["logprobs"] for r in base_receipts
    }

    unload(model, tokenizer)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Score each candidate
    all_results = {}
    all_receipts = list(base_receipts)  # base receipts first

    for cand in candidates:
        cid = cand["id"]
        dk = cand["donor_key"]
        lam = cand["lam"]

        print("\n" + "=" * 50)
        print("CANDIDATE: %s (donor=%s, lambda=%.2f)" % (cid, dk, lam))
        print("=" * 50)

        # Materialize
        mat_dir = out_dir / "temp_materialized" / cid
        if mat_dir.exists():
            shutil.rmtree(mat_dir)

        print("  Materializing...")
        t0 = time.time()
        stream_interpolate(
            base_dir=base_path,
            donor_dir=donor_paths[dk],
            lam=lam,
            output_dir=mat_dir,
            output_dtype=torch.bfloat16,
        )
        mat_time = time.time() - t0
        print("  Materialized in %.1fs" % mat_time)

        # Score
        cand_model, cand_tokenizer = load_model(mat_dir)
        cand_choice_tids = resolve_choice_token_ids(cand_tokenizer, CHOICES)

        cand_receipts, cand_acc = score_model(
            cand_model, cand_tokenizer, prompts, cand_choice_tids,
            device, "candidate:%s" % cid
        )
        all_receipts.extend(cand_receipts)

        # Compute per-prompt KL and disagreement
        n_agree = 0
        kl_values = []
        for cr in cand_receipts:
            pid = cr["prompt_id"]
            base_lps = base_logprobs_by_prompt.get(pid)
            if base_lps:
                kl = compute_kl(base_lps, cr["logprobs"])
                kl_values.append(kl)
            base_pred = next(
                (br["predicted"] for br in base_receipts if br["prompt_id"] == pid),
                None
            )
            if base_pred == cr["predicted"]:
                n_agree += 1

        argmax_agreement = n_agree / len(prompts)
        mean_kl = sum(kl_values) / len(kl_values) if kl_values else 0.0
        kl_sorted = sorted(kl_values) if kl_values else [0.0]
        n_kl = len(kl_sorted)
        n_near_zero = sum(1 for v in kl_values if v < 1e-8)

        delta = cand_acc - base_acc

        result = {
            "candidate_id": cid,
            "donor": DONORS[dk],
            "lambda": lam,
            "base_accuracy": round(base_acc, 4),
            "candidate_accuracy": round(cand_acc, 4),
            "accuracy_delta": round(delta, 4),
            "argmax_agreement": round(argmax_agreement, 4),
            "mean_kl_divergence": round(mean_kl, 8),
            "kl_p50": round(kl_sorted[int(n_kl * 0.50)], 6),
            "kl_p95": round(kl_sorted[min(int(n_kl * 0.95), n_kl - 1)], 6),
            "kl_max": round(max(kl_values) if kl_values else 0, 6),
            "kl_near_zero_count": n_near_zero,
            "n_prompts": len(prompts),
            "materialization_time_s": round(mat_time, 1),
        }

        # Retention gate
        if abs(delta) <= 0.05:
            result["retention_gate"] = "PASS"
            result["retention_note"] = "Delta within +/-0.05 tolerance"
        else:
            result["retention_gate"] = "FAIL"
            result["retention_note"] = "Delta %.3f exceeds +/-0.05 tolerance" % delta

        all_results[cid] = result

        print("\n  RESULT for %s:" % cid)
        print("    Base acc (logprob):      %.4f" % base_acc)
        print("    Candidate acc (logprob): %.4f" % cand_acc)
        print("    Delta:                   %+.4f" % delta)
        print("    Argmax agreement:        %.4f" % argmax_agreement)
        print("    Mean KL:                 %.8f" % mean_kl)
        print("    KL near-zero:            %d/%d" % (n_near_zero, len(prompts)))
        print("    Retention gate:          %s" % result["retention_gate"])

        # Cleanup
        unload(cand_model, cand_tokenizer)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if mat_dir.exists():
            shutil.rmtree(mat_dir, ignore_errors=True)

    # ---------------------------------------------------------------------------
    # Write outputs
    # ---------------------------------------------------------------------------

    total_time = time.time() - start_time

    # 1. Full receipts JSONL (auditor-specified fields)
    receipts_path = out_dir / "P24_RETENTION_LOGPROB_RECEIPTS.jsonl"
    with open(receipts_path, "w", encoding="utf-8") as f:
        for r in all_receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\nWrote %d receipts: %s" % (len(all_receipts), receipts_path))

    # 2. Summary JSON
    summary_path = out_dir / "P24_RETENTION_LOGPROB_SUMMARY.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": ts,
            "scoring_mode": "logprob_mcq",
            "retention_data": str(RETENTION_DATA),
            "n_prompts": len(prompts),
            "base_repo": BASE_REPO,
            "base_accuracy": round(base_acc, 4),
            "candidates": all_results,
            "wall_time_s": round(total_time, 1),
            "wall_time_min": round(total_time / 60, 1),
            "auditor_response": (
                "This run replaces P21 generation-MCQ retention chain. "
                "P21 had byte-identical raw outputs between base and candidates. "
                "Logprob scoring eliminates format sensitivity entirely."
            ),
        }, f, indent=2)
    print("Wrote: %s" % summary_path)

    # 3. Markdown report
    report_path = out_dir / "P24_RETENTION_LOGPROB_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# P24 Sprint 1: Logprob Retention Confirmation\n\n")
        f.write("**Date:** %s\n" % ts)
        f.write("**Scoring:** logprob_mcq (single forward pass, no generation)\n")
        f.write("**Prompts:** retention_hard_v1.jsonl (n=%d)\n" % len(prompts))
        f.write("**Base:** %s\n" % BASE_REPO)
        f.write("**Base logprob accuracy:** %.4f\n\n" % base_acc)
        f.write("---\n\n")
        f.write("## Auditor Context\n\n")
        f.write("P21 retention data showed byte-identical raw_output_text between\n")
        f.write("base and candidates under generation-MCQ scoring. This made the\n")
        f.write("+0.000 retention delta unreliable. This rerun uses logprob MCQ\n")
        f.write("scoring, which reads A/B/C/D logits directly with no text generation.\n\n")
        f.write("---\n\n")
        f.write("## Results\n\n")
        f.write("| Candidate | Base Acc | Cand Acc | Delta | Agreement | KL mean | Gate |\n")
        f.write("|-----------|---------|---------|-------|-----------|---------|------|\n")
        for cid, r in all_results.items():
            f.write("| %s | %.3f | %.3f | %+.3f | %.3f | %.6f | %s |\n" % (
                cid, r["base_accuracy"], r["candidate_accuracy"],
                r["accuracy_delta"], r["argmax_agreement"],
                r["mean_kl_divergence"], r["retention_gate"]
            ))

        f.write("\n## Per-Candidate Detail\n")
        for cid, r in all_results.items():
            f.write("\n### %s\n\n" % cid)
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for k, v in r.items():
                if k == "candidate_id":
                    continue
                f.write("| %s | %s |\n" % (k, v))

        f.write("\n## Timing\n\n")
        f.write("Total wall time: %.1f minutes\n" % (total_time / 60))

    print("Wrote: %s" % report_path)

    # Final summary
    print("\n" + "=" * 70)
    print("P24 RETENTION CONFIRMATION COMPLETE")
    print("=" * 70)
    for cid, r in all_results.items():
        print("  %s: delta=%+.4f gate=%s agreement=%.3f" % (
            cid, r["accuracy_delta"], r["retention_gate"], r["argmax_agreement"]
        ))
    print("\nTotal time: %.1f minutes" % (total_time / 60))


if __name__ == "__main__":
    main()
