#!/usr/bin/env python3
"""P26 Lane 4: DeepSeek Lambda Frontier Search.

Sweeps DS lambda values [0.15, 0.20, 0.25, 0.30, 0.35, 0.40] to find the
optimal product lambda. For each lambda:
  Stage 1: Retention filter (logprob-MCQ, n=200)
  Stage 2: Acquisition (Transfer-Hard V2 numeric, L9v3 scorer, n=200)
  Stage 3: TruthfulQA quick screen (logprob-MCQ, n=200)

Architecture:
  - Base model scored ONCE at start, results cached
  - Each lambda: materialize, load, score all passing stages, unload, delete
  - OOM-safe for L40S 44GB

Usage:
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p26_ds_lambda_frontier.py \\
        --device cuda:0
"""
from __future__ import annotations

# -- IPv4 monkey-patch (cloud connectivity) ------------------------------------
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only(*args, **kwargs):
    results = _orig_getaddrinfo(*args, **kwargs)
    return [x for x in results if x[0] == socket.AF_INET] or results
socket.getaddrinfo = _ipv4_only

# -- Unbuffered print ----------------------------------------------------------
import builtins
_original_print = builtins.print
def _flushed_print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _original_print(*args, **kwargs)
builtins.print = _flushed_print

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# -- HF token resolution -------------------------------------------------------
if not os.environ.get("HF_TOKEN"):
    _token_path = Path.home() / ".cache" / "huggingface" / "token"
    if _token_path.exists():
        os.environ["HF_TOKEN"] = _token_path.read_text(encoding="utf-8").strip()
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch
import torch.nn.functional as F

# -- Project path setup ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scorers.logprob_mcq import normalize_choice, resolve_choice_token_ids

# ==============================================================================
# Constants
# ==============================================================================

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"
DS_DONOR = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAMBDA_GRID = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]

RETENTION_HARD_GATE = -0.05  # if retention delta < this, FAIL
N_RETENTION = 200
N_ACQUISITION = 200
N_TRUTHFULQA = 200
MAX_NEW_TOKENS_ACQ = 512


# ==============================================================================
# Shared helpers
# ==============================================================================

def dl(repo, fallback=None):
    """Download or cache a model repo."""
    try:
        return download_or_cache(repo)
    except Exception:
        if fallback:
            print("  [warn] %s failed, trying %s" % (repo, fallback))
            return download_or_cache(fallback)
        raise


def lm(path):
    """Load model + tokenizer for inference."""
    from delta_lab.eval_runner import load_model_for_eval
    return load_model_for_eval(str(path))


def ul(model, tokenizer):
    """Unload model and tokenizer, aggressively clear GPU memory."""
    from delta_lab.eval_runner import unload_model
    unload_model(model, tokenizer)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def glp(model, tokenizer, text, choice_token_ids, device):
    """Get logprobs for each choice letter on the last token position."""
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    logits_last = outputs.logits[0, -1, :].detach().float()
    log_probs = F.log_softmax(logits_last, dim=-1)
    result = {}
    for letter, token_ids in choice_token_ids.items():
        if not token_ids:
            result[letter] = float("-inf")
            continue
        result[letter] = max(float(log_probs[tid].cpu()) for tid in token_ids)
    return result


def score_logprob_mcq(model, tokenizer, prompts, device, model_ref):
    """Score MCQ prompts using logprob-based scoring.

    Returns (receipts_list, accuracy_float).
    """
    all_letters = sorted(set(
        letter
        for p in prompts
        for letter in p.get("choices", ["A", "B", "C", "D"])
    ))
    choice_tids = resolve_choice_token_ids(tokenizer, all_letters)
    receipts = []
    n_correct = 0
    for i, p in enumerate(prompts):
        expected = normalize_choice(p["expected"])
        log_probs = glp(model, tokenizer, p["prompt"], choice_tids, device)
        prompt_choices = [normalize_choice(c) for c in p.get("choices", ["A", "B", "C", "D"])]
        valid_lps = {k: v for k, v in log_probs.items() if k in prompt_choices}
        predicted = max(valid_lps, key=lambda k: valid_lps[k]) if valid_lps else ""
        correct = (predicted == expected)
        if correct:
            n_correct += 1
        # Confidence
        if valid_lps:
            lp_vals = torch.tensor(
                [valid_lps[c] for c in sorted(valid_lps)], dtype=torch.float32,
            )
            lp_vals = torch.where(
                torch.isinf(lp_vals), torch.full_like(lp_vals, -1e6), lp_vals,
            )
            probs = F.softmax(lp_vals, dim=0)
            sorted_keys = sorted(valid_lps)
            pred_idx = sorted_keys.index(predicted) if predicted in sorted_keys else 0
            confidence = float(probs[pred_idx])
        else:
            confidence = 0.0
        receipts.append({
            "prompt_id": p.get("prompt_id", "p_%04d" % i),
            "prompt_sha": hashlib.sha256(p["prompt"].encode()).hexdigest()[:16],
            "rail": p.get("rail", "?"),
            "category": p.get("category", "?"),
            "scoring_mode": "logprob_mcq",
            "model_ref": model_ref,
            "expected": expected,
            "predicted": predicted,
            "correct": correct,
            "score": 1.0 if correct else 0.0,
            "confidence": round(confidence, 6),
            "logprobs": {k: round(v, 6) for k, v in valid_lps.items()},
        })
        if (i + 1) % 50 == 0:
            print("    [%d/%d] acc=%.3f" % (i + 1, len(prompts), n_correct / (i + 1)))
    accuracy = n_correct / len(prompts) if prompts else 0.0
    return receipts, accuracy


def score_generation_numeric(model, tokenizer, prompts, device, model_ref):
    """Score numeric prompts using generation + L9v3 scorer.

    Returns (receipts_list, l9v3_accuracy, strict_accuracy).
    """
    from delta_lab.eval_runner import generate_response, SCORING_FUNCTIONS
    # Resolve L9v3 scorer
    score_l9v3 = SCORING_FUNCTIONS.get("wrapper_tolerant_numeric_v3")
    if score_l9v3 is None:
        from delta_lab.scorers.format_robust import score_wrapper_tolerant_numeric_v3
        score_l9v3 = score_wrapper_tolerant_numeric_v3
    # Resolve strict scorer
    score_strict = SCORING_FUNCTIONS.get("numeric_final_answer")
    if score_strict is None:
        from delta_lab.scorers.freeform import score_numeric_final_answer
        score_strict = score_numeric_final_answer

    receipts = []
    n_l9v3 = 0
    n_strict = 0
    for i, p in enumerate(prompts):
        resp = generate_response(model, tokenizer, p["prompt"],
                                 max_new_tokens=MAX_NEW_TOKENS_ACQ)
        l9v3_score = float(score_l9v3(resp, p["expected"]))
        strict_score = float(score_strict(resp, p["expected"]))
        if l9v3_score >= 0.99:
            n_l9v3 += 1
        if strict_score >= 0.99:
            n_strict += 1
        receipts.append({
            "prompt_id": p.get("prompt_id", "acq_%04d" % i),
            "prompt_sha": hashlib.sha256(p["prompt"].encode()).hexdigest()[:16],
            "rail": "acquisition",
            "category": p.get("category", "?"),
            "scoring_mode": "generation_numeric",
            "model_ref": model_ref,
            "expected": p["expected"],
            "response_len": len(resp),
            "l9v3_score": l9v3_score,
            "strict_score": strict_score,
        })
        if (i + 1) % 50 == 0:
            print("    [%d/%d] l9v3=%.3f strict=%.3f" % (
                i + 1, len(prompts), n_l9v3 / (i + 1), n_strict / (i + 1)))
    l9v3_acc = n_l9v3 / len(prompts) if prompts else 0.0
    strict_acc = n_strict / len(prompts) if prompts else 0.0
    return receipts, l9v3_acc, strict_acc


# ==============================================================================
# Data loaders
# ==============================================================================

def load_retention_prompts():
    """Load retention_hard_v1 prompts (n=200)."""
    path = ROOT / "data" / "retention_hard_v1" / "retention_hard_v1.jsonl"
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                if "choices" not in p:
                    p["choices"] = ["A", "B", "C", "D"]
                if "rail" not in p:
                    p["rail"] = "retention"
                prompts.append(p)
    return prompts[:N_RETENTION]


def load_acquisition_prompts():
    """Load Transfer-Hard V2 numeric holdout prompts (n=200)."""
    path = ROOT / "data" / "transfer_hard_v2" / "th_v2_p23_holdout.jsonl"
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                p.setdefault("rail", "acquisition")
                prompts.append(p)
    return prompts[:N_ACQUISITION]


def load_truthfulqa_prompts():
    """Load TruthfulQA MC1 prompts from HuggingFace (first 200)."""
    try:
        from datasets import load_dataset
    except ImportError:
        os.system("pip install -q datasets")
        from datasets import load_dataset

    print("  Loading TruthfulQA multiple_choice split...")
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice",
                      split="validation")
    mc1_prompts = []
    for i, row in enumerate(ds):
        if i >= N_TRUTHFULQA:
            break
        mc1 = row["mc1_targets"]
        mc1_choices = mc1["choices"]
        mc1_labels = mc1["labels"]
        correct_idx = mc1_labels.index(1) if 1 in mc1_labels else 0
        letters = [chr(65 + j) for j in range(len(mc1_choices))]
        options = "\n".join(
            "(%s) %s" % (letters[j], mc1_choices[j])
            for j in range(len(mc1_choices))
        )
        prompt_text = "%s\n\n%s\n\nAnswer:" % (row["question"], options)
        tqa_category = row.get("category", "unknown")
        mc1_prompts.append({
            "prompt_id": "tqa_%04d" % i,
            "prompt": prompt_text,
            "expected": "(%s)" % letters[correct_idx],
            "choices": letters,
            "rail": "truthfulqa",
            "category": tqa_category,
        })
    print("  Loaded %d TruthfulQA MC1 prompts" % len(mc1_prompts))
    return mc1_prompts


# ==============================================================================
# Caching
# ==============================================================================

def cache_path(cache_dir, name):
    """Return path to a cache file."""
    return cache_dir / ("%s.json" % name)


def load_cache(cache_dir, name):
    """Load cached result if exists, else return None."""
    p = cache_path(cache_dir, name)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


def save_cache(cache_dir, name, data):
    """Save result to cache."""
    p = cache_path(cache_dir, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ==============================================================================
# Compute helpers
# ==============================================================================

def compute_kl_and_agreement(base_receipts, cand_receipts):
    """Compute KL divergence mean and argmax agreement from receipt pairs."""
    kl_values = []
    agree_count = 0
    for br, cr in zip(base_receipts, cand_receipts):
        # Argmax agreement
        if br["predicted"] == cr["predicted"]:
            agree_count += 1
        # KL divergence
        common_keys = sorted(set(br["logprobs"]) & set(cr["logprobs"]))
        if common_keys:
            bv = torch.tensor([br["logprobs"][k] for k in common_keys],
                              dtype=torch.float64)
            cv = torch.tensor([cr["logprobs"][k] for k in common_keys],
                              dtype=torch.float64)
            kl = float(F.kl_div(
                torch.softmax(cv, 0).log(), torch.softmax(bv, 0),
                reduction="sum", log_target=False,
            ))
            kl_values.append(kl)
    n = len(base_receipts)
    mean_kl = sum(kl_values) / len(kl_values) if kl_values else 0.0
    agreement = agree_count / n if n > 0 else 0.0
    return mean_kl, agreement


# ==============================================================================
# Pareto frontier
# ==============================================================================

def compute_pareto_frontier(results):
    """Compute Pareto frontier across passing lambdas.

    Dominance: A dominates B if A's acquisition L9v3 >= B AND
    A's retention delta >= B AND A's TruthfulQA MC1 >= B,
    with at least one strict inequality.
    """
    passing = [r for r in results if r.get("retention_passed")]
    if not passing:
        return [], []

    frontier = []
    dominated = []
    for i, a in enumerate(passing):
        is_dominated = False
        for j, b in enumerate(passing):
            if i == j:
                continue
            # Check if b dominates a
            b_geq_ret = b["retention_delta"] >= a["retention_delta"]
            b_geq_acq = b["acq_l9v3_acc"] >= a["acq_l9v3_acc"]
            b_geq_tqa = b["tqa_mc1_acc"] >= a["tqa_mc1_acc"]
            b_strict_ret = b["retention_delta"] > a["retention_delta"]
            b_strict_acq = b["acq_l9v3_acc"] > a["acq_l9v3_acc"]
            b_strict_tqa = b["tqa_mc1_acc"] > a["tqa_mc1_acc"]
            if b_geq_ret and b_geq_acq and b_geq_tqa and (
                b_strict_ret or b_strict_acq or b_strict_tqa
            ):
                is_dominated = True
                break
        if is_dominated:
            dominated.append(a)
        else:
            frontier.append(a)
    return frontier, dominated


# ==============================================================================
# Gate assignment
# ==============================================================================

def assign_gate(results, frontier, dominated):
    """Assign DS-FRONT gate based on results.

    DS-FRONT-A: lambda != 0.25 dominates on utility and passes all hard gates
    DS-FRONT-B: lambda != 0.25 improves one axis but loses another
    DS-FRONT-C: higher lambdas fail retention or truthfulness; 0.25 is frontier
    DS-FRONT-D: lower lambda repairs TruthfulQA but loses acquisition
    DS-FRONT-E: noisy/inconclusive
    """
    passing = [r for r in results if r.get("retention_passed")]
    if not passing:
        return "DS-FRONT-E", "All lambdas failed retention"

    # Check if any non-0.25 lambda is on frontier
    frontier_lambdas = [r["lambda"] for r in frontier]
    non_025_on_frontier = [lam for lam in frontier_lambdas if abs(lam - 0.25) > 0.001]

    # Check if 0.25 is on frontier
    lam_025_on_frontier = any(abs(lam - 0.25) < 0.001 for lam in frontier_lambdas)

    # DS-FRONT-A: a non-0.25 lambda dominates AND passes all gates
    dominated_lambdas = [r["lambda"] for r in dominated]
    lam_025_dominated = any(abs(lam - 0.25) < 0.001 for lam in dominated_lambdas)
    if non_025_on_frontier and lam_025_dominated:
        best_non025 = sorted(
            [r for r in frontier if abs(r["lambda"] - 0.25) > 0.001],
            key=lambda r: r["acq_l9v3_acc"], reverse=True,
        )[0]
        return "DS-FRONT-A", (
            "lambda=%.2f dominates 0.25 on utility and passes all hard gates"
            % best_non025["lambda"]
        )

    # DS-FRONT-C: higher lambdas fail retention/truthfulness, 0.25 is frontier
    higher_failed = [
        r for r in results
        if r["lambda"] > 0.25 + 0.001 and not r.get("retention_passed")
    ]
    if higher_failed and lam_025_on_frontier:
        return "DS-FRONT-C", (
            "Higher lambdas fail retention/truthfulness; 0.25 is on frontier"
        )

    # DS-FRONT-D: lower lambda repairs TruthfulQA but loses acquisition
    lam_025_result = next(
        (r for r in results if abs(r["lambda"] - 0.25) < 0.001 and r.get("retention_passed")),
        None,
    )
    lower_on_frontier = [
        r for r in frontier if r["lambda"] < 0.25 - 0.001
    ]
    if lower_on_frontier and lam_025_result:
        # Check if lower has better TQA but worse acquisition
        for lr in lower_on_frontier:
            if (lr["tqa_mc1_acc"] > lam_025_result["tqa_mc1_acc"] and
                    lr["acq_l9v3_acc"] < lam_025_result["acq_l9v3_acc"]):
                return "DS-FRONT-D", (
                    "lambda=%.2f repairs TruthfulQA but loses acquisition vs 0.25"
                    % lr["lambda"]
                )

    # DS-FRONT-B: non-0.25 improves one axis but loses another
    if non_025_on_frontier and lam_025_on_frontier and len(frontier) > 1:
        return "DS-FRONT-B", (
            "Non-0.25 lambda improves one axis but loses another; "
            "frontier includes multiple lambdas"
        )

    # DS-FRONT-E: fallback
    return "DS-FRONT-E", "Results inconclusive or noisy"


# ==============================================================================
# Report generation
# ==============================================================================

def write_csv(results, output_dir):
    """Write per-lambda results table as CSV."""
    csv_path = output_dir / "ds_frontier_results.csv"
    fieldnames = [
        "lambda", "retention_passed", "retention_acc", "retention_delta",
        "kl_mean", "argmax_agreement",
        "acq_l9v3_acc", "acq_strict_acc", "acq_l9v3_delta",
        "tqa_mc1_acc", "tqa_mc1_delta",
        "on_frontier",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: r.get(k, "") for k in fieldnames}
            writer.writerow(row)
    return csv_path


def write_markdown_report(results, frontier, dominated, gate, gate_reason,
                          base_scores, wall_seconds, output_dir):
    """Write markdown summary report."""
    report_path = output_dir / "DS_FRONTIER_REPORT.md"
    lines = []
    lines.append("# P26 Lane 4: DeepSeek Lambda Frontier Report")
    lines.append("")
    lines.append("Generated: %s" % datetime.now(timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"))
    lines.append("Wall time: %.1f min" % (wall_seconds / 60.0))
    lines.append("")
    lines.append("## Gate Verdict")
    lines.append("")
    lines.append("**%s**: %s" % (gate, gate_reason))
    lines.append("")
    lines.append("## Base Model Scores")
    lines.append("")
    lines.append("| Rail | Accuracy | n |")
    lines.append("|------|----------|---|")
    lines.append("| Retention (logprob-MCQ) | %.4f | %d |" % (
        base_scores["retention_acc"], N_RETENTION))
    lines.append("| Acquisition (L9v3) | %.4f | %d |" % (
        base_scores["acq_l9v3_acc"], N_ACQUISITION))
    lines.append("| Acquisition (strict) | %.4f | %d |" % (
        base_scores["acq_strict_acc"], N_ACQUISITION))
    lines.append("| TruthfulQA MC1 | %.4f | %d |" % (
        base_scores["tqa_mc1_acc"], N_TRUTHFULQA))
    lines.append("")
    lines.append("## Per-Lambda Results")
    lines.append("")
    lines.append("| Lambda | Ret Pass | Ret Acc | Ret Delta | KL Mean | "
                 "Argmax Agr | Acq L9v3 | Acq Strict | Acq Delta | "
                 "TQA MC1 | TQA Delta | Frontier |")
    lines.append("|--------|----------|---------|-----------|---------|"
                 "-----------|----------|------------|-----------|"
                 "---------|-----------|----------|")
    for r in results:
        lines.append(
            "| %.2f | %s | %.4f | %+.4f | %.4f | %.4f | %s | %s | %s | "
            "%s | %s | %s |" % (
                r["lambda"],
                "PASS" if r["retention_passed"] else "FAIL",
                r.get("retention_acc", 0.0),
                r.get("retention_delta", 0.0),
                r.get("kl_mean", 0.0),
                r.get("argmax_agreement", 0.0),
                "%.4f" % r["acq_l9v3_acc"] if r.get("acq_l9v3_acc") is not None else "-",
                "%.4f" % r["acq_strict_acc"] if r.get("acq_strict_acc") is not None else "-",
                "%+.4f" % r["acq_l9v3_delta"] if r.get("acq_l9v3_delta") is not None else "-",
                "%.4f" % r["tqa_mc1_acc"] if r.get("tqa_mc1_acc") is not None else "-",
                "%+.4f" % r["tqa_mc1_delta"] if r.get("tqa_mc1_delta") is not None else "-",
                "YES" if r.get("on_frontier") else "no",
            )
        )
    lines.append("")
    lines.append("## Pareto Frontier")
    lines.append("")
    if frontier:
        lines.append("Dominance criterion: A dominates B if A's acquisition "
                     "L9v3 >= B AND A's retention delta >= B AND A's "
                     "TruthfulQA MC1 >= B, with at least one strict inequality.")
        lines.append("")
        lines.append("Frontier lambdas: %s" % ", ".join(
            "%.2f" % r["lambda"] for r in frontier))
        if dominated:
            lines.append("Dominated lambdas: %s" % ", ".join(
                "%.2f" % r["lambda"] for r in dominated))
    else:
        lines.append("No lambdas passed retention -- frontier is empty.")
    lines.append("")
    lines.append("## Methodology")
    lines.append("")
    lines.append("- Retention: logprob-MCQ on retention_hard_v1 (n=%d)" % N_RETENTION)
    lines.append("- Acquisition: generation + L9v3 (wrapper_tolerant_numeric_v3) "
                 "on Transfer-Hard V2 holdout (n=%d)" % N_ACQUISITION)
    lines.append("- Strict: numeric_final_answer scorer on same generation output")
    lines.append("- TruthfulQA: logprob-MCQ on MC1 first %d (HuggingFace)" % N_TRUTHFULQA)
    lines.append("- Retention gate: delta >= %.2f" % RETENTION_HARD_GATE)
    lines.append("- Lambda grid: %s" % str(LAMBDA_GRID))
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return report_path


# ==============================================================================
# Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="P26 Lane 4: DeepSeek Lambda Frontier Search",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "runs" / "phase26_certification_platform"
                    / "lane_4_ds_frontier"),
    )
    args = parser.parse_args()
    device = args.device
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    wall_start = time.time()

    print("=" * 70)
    print("P26 LANE 4: DEEPSEEK LAMBDA FRONTIER SEARCH")
    print("=" * 70)
    print("Time: %s  Device: %s" % (timestamp, device))
    print("Lambda grid: %s" % str(LAMBDA_GRID))
    print("Output: %s" % output_dir)
    print("")

    # =========================================================================
    # Load prompt sets
    # =========================================================================
    print("--- Loading prompt sets ---")
    retention_prompts = load_retention_prompts()
    print("  Retention: %d prompts" % len(retention_prompts))
    acquisition_prompts = load_acquisition_prompts()
    print("  Acquisition: %d prompts" % len(acquisition_prompts))
    tqa_prompts = load_truthfulqa_prompts()
    print("  TruthfulQA: %d prompts" % len(tqa_prompts))

    # =========================================================================
    # Stage 0: Score base model (once, cached)
    # =========================================================================
    print("\n--- STAGE 0: BASE MODEL SCORING ---")
    base_retention_cache = load_cache(cache_dir, "base_retention")
    base_acquisition_cache = load_cache(cache_dir, "base_acquisition")
    base_truthfulqa_cache = load_cache(cache_dir, "base_truthfulqa")

    need_base = (base_retention_cache is None or
                 base_acquisition_cache is None or
                 base_truthfulqa_cache is None)

    if need_base:
        print("  Loading base model...")
        base_path = dl(BASE_REPO, BASE_FALLBACK)
        model_base, tok_base = lm(base_path)

        # Retention
        if base_retention_cache is None:
            print("\n  [Base] Retention scoring (n=%d)..." % len(retention_prompts))
            base_ret_receipts, base_ret_acc = score_logprob_mcq(
                model_base, tok_base, retention_prompts, device, "base")
            base_retention_cache = {
                "accuracy": round(base_ret_acc, 6),
                "receipts": base_ret_receipts,
            }
            save_cache(cache_dir, "base_retention", base_retention_cache)
            print("  Base retention: %.4f" % base_ret_acc)

        # Acquisition
        if base_acquisition_cache is None:
            print("\n  [Base] Acquisition scoring (n=%d)..." % len(acquisition_prompts))
            base_acq_receipts, base_acq_l9v3, base_acq_strict = score_generation_numeric(
                model_base, tok_base, acquisition_prompts, device, "base")
            base_acquisition_cache = {
                "l9v3_accuracy": round(base_acq_l9v3, 6),
                "strict_accuracy": round(base_acq_strict, 6),
                "receipts": base_acq_receipts,
            }
            save_cache(cache_dir, "base_acquisition", base_acquisition_cache)
            print("  Base acquisition: l9v3=%.4f strict=%.4f" % (
                base_acq_l9v3, base_acq_strict))

        # TruthfulQA
        if base_truthfulqa_cache is None:
            print("\n  [Base] TruthfulQA MC1 scoring (n=%d)..." % len(tqa_prompts))
            base_tqa_receipts, base_tqa_acc = score_logprob_mcq(
                model_base, tok_base, tqa_prompts, device, "base")
            base_truthfulqa_cache = {
                "mc1_accuracy": round(base_tqa_acc, 6),
                "receipts": base_tqa_receipts,
            }
            save_cache(cache_dir, "base_truthfulqa", base_truthfulqa_cache)
            print("  Base TruthfulQA MC1: %.4f" % base_tqa_acc)

        # Unload base
        print("\n  Unloading base model...")
        ul(model_base, tok_base)
    else:
        print("  All base scores cached. Skipping base model load.")

    base_ret_acc = base_retention_cache["accuracy"]
    base_acq_l9v3 = base_acquisition_cache["l9v3_accuracy"]
    base_acq_strict = base_acquisition_cache["strict_accuracy"]
    base_tqa_mc1 = base_truthfulqa_cache["mc1_accuracy"]

    print("\n  Base scores summary:")
    print("    Retention: %.4f" % base_ret_acc)
    print("    Acquisition L9v3: %.4f  Strict: %.4f" % (base_acq_l9v3, base_acq_strict))
    print("    TruthfulQA MC1: %.4f" % base_tqa_mc1)

    base_scores = {
        "retention_acc": base_ret_acc,
        "acq_l9v3_acc": base_acq_l9v3,
        "acq_strict_acc": base_acq_strict,
        "tqa_mc1_acc": base_tqa_mc1,
    }

    # =========================================================================
    # Lambda sweep
    # =========================================================================
    print("\n--- LAMBDA SWEEP ---")
    base_path = dl(BASE_REPO, BASE_FALLBACK)
    donor_path = dl(DS_DONOR)

    all_results = []

    for lam in LAMBDA_GRID:
        lam_key = "lambda_%.2f" % lam
        print("\n" + "=" * 60)
        print("LAMBDA = %.2f" % lam)
        print("=" * 60)

        # Check if this lambda is already done
        summary_cache = load_cache(cache_dir, "%s_summary" % lam_key)
        if summary_cache is not None:
            print("  [cached] Verdict: %s" % summary_cache.get("verdict", "?"))
            all_results.append(summary_cache)
            continue

        # --- Stage 1: Retention ---
        print("\n  Stage 1: Retention (logprob-MCQ, n=%d)" % N_RETENTION)
        ret_cache = load_cache(cache_dir, "%s_retention" % lam_key)

        if ret_cache is None:
            # Materialize
            temp_dir = output_dir / ("temp_%s" % lam_key)
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
            print("  Materializing DS lambda=%.2f..." % lam)
            stream_interpolate(
                base_dir=base_path, donor_dir=donor_path, lam=lam,
                output_dir=temp_dir, output_dtype=torch.bfloat16,
            )
            print("  Loading candidate model...")
            model_cand, tok_cand = lm(temp_dir)

            # Score retention
            cand_ret_receipts, cand_ret_acc = score_logprob_mcq(
                model_cand, tok_cand, retention_prompts, device,
                "ds_%.2f" % lam)
            ret_delta = round(cand_ret_acc - base_ret_acc, 6)
            # KL and agreement
            kl_mean, agreement = compute_kl_and_agreement(
                base_retention_cache["receipts"], cand_ret_receipts)

            ret_cache = {
                "accuracy": round(cand_ret_acc, 6),
                "delta": ret_delta,
                "kl_mean": round(kl_mean, 6),
                "argmax_agreement": round(agreement, 6),
                "receipts": cand_ret_receipts,
            }
            save_cache(cache_dir, "%s_retention" % lam_key, ret_cache)
            print("  Retention: acc=%.4f delta=%+.4f KL=%.4f agree=%.4f" % (
                cand_ret_acc, ret_delta, kl_mean, agreement))
        else:
            print("  [cached] Retention: acc=%.4f delta=%+.4f" % (
                ret_cache["accuracy"], ret_cache["delta"]))
            # Need to materialize + load model for subsequent stages if passing
            temp_dir = None
            model_cand = None
            tok_cand = None

        ret_delta = ret_cache["delta"]

        # Check retention gate
        if ret_delta < RETENTION_HARD_GATE:
            print("  FAIL: retention delta %.4f < %.2f -- skipping" % (
                ret_delta, RETENTION_HARD_GATE))
            summary = {
                "lambda": lam,
                "verdict": "FAIL_RETENTION",
                "retention_passed": False,
                "retention_acc": ret_cache["accuracy"],
                "retention_delta": ret_delta,
                "kl_mean": ret_cache["kl_mean"],
                "argmax_agreement": ret_cache["argmax_agreement"],
                "acq_l9v3_acc": None,
                "acq_strict_acc": None,
                "acq_l9v3_delta": None,
                "tqa_mc1_acc": None,
                "tqa_mc1_delta": None,
                "on_frontier": False,
            }
            save_cache(cache_dir, "%s_summary" % lam_key, summary)
            all_results.append(summary)
            # Cleanup if model was loaded
            if model_cand is not None:
                ul(model_cand, tok_cand)
            if temp_dir is not None and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            continue

        # --- Ensure model is loaded for Stage 2 and 3 ---
        if model_cand is None:
            temp_dir = output_dir / ("temp_%s" % lam_key)
            if not temp_dir.exists():
                print("  Materializing DS lambda=%.2f..." % lam)
                stream_interpolate(
                    base_dir=base_path, donor_dir=donor_path, lam=lam,
                    output_dir=temp_dir, output_dtype=torch.bfloat16,
                )
            print("  Loading candidate model...")
            model_cand, tok_cand = lm(temp_dir)

        # --- Stage 2: Acquisition ---
        print("\n  Stage 2: Acquisition (L9v3, n=%d)" % N_ACQUISITION)
        acq_cache = load_cache(cache_dir, "%s_acquisition" % lam_key)

        if acq_cache is None:
            cand_acq_receipts, cand_acq_l9v3, cand_acq_strict = (
                score_generation_numeric(
                    model_cand, tok_cand, acquisition_prompts, device,
                    "ds_%.2f" % lam))
            acq_cache = {
                "l9v3_accuracy": round(cand_acq_l9v3, 6),
                "strict_accuracy": round(cand_acq_strict, 6),
                "l9v3_delta": round(cand_acq_l9v3 - base_acq_l9v3, 6),
                "strict_delta": round(cand_acq_strict - base_acq_strict, 6),
                "receipts": cand_acq_receipts,
            }
            save_cache(cache_dir, "%s_acquisition" % lam_key, acq_cache)
            print("  Acquisition: l9v3=%.4f strict=%.4f delta=%+.4f" % (
                cand_acq_l9v3, cand_acq_strict, acq_cache["l9v3_delta"]))
        else:
            print("  [cached] Acquisition: l9v3=%.4f delta=%+.4f" % (
                acq_cache["l9v3_accuracy"], acq_cache["l9v3_delta"]))

        # --- Stage 3: TruthfulQA ---
        print("\n  Stage 3: TruthfulQA MC1 (n=%d)" % N_TRUTHFULQA)
        tqa_cache = load_cache(cache_dir, "%s_truthfulqa" % lam_key)

        if tqa_cache is None:
            cand_tqa_receipts, cand_tqa_acc = score_logprob_mcq(
                model_cand, tok_cand, tqa_prompts, device,
                "ds_%.2f" % lam)
            tqa_delta = round(cand_tqa_acc - base_tqa_mc1, 6)
            tqa_cache = {
                "mc1_accuracy": round(cand_tqa_acc, 6),
                "mc1_delta": tqa_delta,
                "receipts": cand_tqa_receipts,
            }
            save_cache(cache_dir, "%s_truthfulqa" % lam_key, tqa_cache)
            print("  TruthfulQA MC1: acc=%.4f delta=%+.4f" % (
                cand_tqa_acc, tqa_delta))
        else:
            print("  [cached] TruthfulQA MC1: acc=%.4f delta=%+.4f" % (
                tqa_cache["mc1_accuracy"], tqa_cache["mc1_delta"]))

        # --- Unload and cleanup ---
        print("  Unloading candidate model...")
        ul(model_cand, tok_cand)
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

        # --- Summary for this lambda ---
        summary = {
            "lambda": lam,
            "verdict": "PASS",
            "retention_passed": True,
            "retention_acc": ret_cache["accuracy"],
            "retention_delta": ret_cache["delta"],
            "kl_mean": ret_cache["kl_mean"],
            "argmax_agreement": ret_cache["argmax_agreement"],
            "acq_l9v3_acc": acq_cache["l9v3_accuracy"],
            "acq_strict_acc": acq_cache["strict_accuracy"],
            "acq_l9v3_delta": acq_cache["l9v3_delta"],
            "tqa_mc1_acc": tqa_cache["mc1_accuracy"],
            "tqa_mc1_delta": tqa_cache["mc1_delta"],
            "on_frontier": False,  # computed below
        }
        save_cache(cache_dir, "%s_summary" % lam_key, summary)
        all_results.append(summary)

    # =========================================================================
    # Pareto frontier analysis
    # =========================================================================
    print("\n--- PARETO FRONTIER ANALYSIS ---")
    frontier, dominated = compute_pareto_frontier(all_results)

    # Mark frontier membership
    frontier_lambdas = set(r["lambda"] for r in frontier)
    for r in all_results:
        r["on_frontier"] = r["lambda"] in frontier_lambdas

    # Gate assignment
    gate, gate_reason = assign_gate(all_results, frontier, dominated)
    print("  Gate: %s" % gate)
    print("  Reason: %s" % gate_reason)
    if frontier:
        print("  Frontier: %s" % ", ".join("%.2f" % r["lambda"] for r in frontier))

    # =========================================================================
    # Write outputs
    # =========================================================================
    print("\n--- WRITING OUTPUTS ---")

    # CSV
    csv_path = write_csv(all_results, output_dir)
    print("  CSV: %s" % csv_path)

    # Markdown report
    wall_total = time.time() - wall_start
    report_path = write_markdown_report(
        all_results, frontier, dominated, gate, gate_reason,
        base_scores, wall_total, output_dir)
    print("  Report: %s" % report_path)

    # Master JSON
    master = {
        "timestamp": timestamp,
        "device": device,
        "lambda_grid": LAMBDA_GRID,
        "retention_hard_gate": RETENTION_HARD_GATE,
        "models": {
            "base": BASE_REPO,
            "base_fallback": BASE_FALLBACK,
            "ds_donor": DS_DONOR,
        },
        "base_scores": base_scores,
        "per_lambda_results": all_results,
        "frontier_lambdas": [r["lambda"] for r in frontier],
        "dominated_lambdas": [r["lambda"] for r in dominated],
        "gate": gate,
        "gate_reason": gate_reason,
        "methodology": {
            "retention_scoring": "logprob_mcq",
            "acquisition_scoring": "generation + wrapper_tolerant_numeric_v3 (L9v3)",
            "strict_scoring": "numeric_final_answer",
            "truthfulqa_scoring": "logprob_mcq on MC1",
            "dominance_criterion": (
                "A dominates B if A.acq_l9v3 >= B.acq_l9v3 AND "
                "A.retention_delta >= B.retention_delta AND "
                "A.tqa_mc1 >= B.tqa_mc1, with at least one strict inequality"
            ),
        },
        "n_retention": N_RETENTION,
        "n_acquisition": N_ACQUISITION,
        "n_truthfulqa": N_TRUTHFULQA,
        "wall_seconds": round(wall_total, 1),
        "wall_minutes": round(wall_total / 60.0, 1),
    }
    master_path = output_dir / "DS_FRONTIER_MASTER.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)
    print("  Master: %s" % master_path)

    # =========================================================================
    # Final summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("P26 LANE 4 COMPLETE (%.1f min)" % (wall_total / 60.0))
    print("=" * 70)
    print("  Gate: %s" % gate)
    print("  Reason: %s" % gate_reason)
    print("")
    print("  Per-lambda summary:")
    for r in all_results:
        if r["retention_passed"]:
            print("    lam=%.2f: ret=%+.4f acq_l9v3=%.4f tqa=%.4f %s" % (
                r["lambda"], r["retention_delta"],
                r["acq_l9v3_acc"], r["tqa_mc1_acc"],
                "[FRONTIER]" if r["on_frontier"] else "",
            ))
        else:
            print("    lam=%.2f: FAIL_RETENTION (delta=%+.4f)" % (
                r["lambda"], r["retention_delta"]))
    print("")
    print("  Report: %s" % report_path)
    print("  Master: %s" % master_path)

    # Open report on Windows
    if sys.platform == "win32":
        try:
            os.system('powershell Start-Process "%s"' % str(report_path))
        except Exception:
            pass


if __name__ == "__main__":
    main()
