#!/usr/bin/env python3
"""P25 Lane 3: Cross-Rail Damage Profile.

Tests DS lambda=0.25 (and optionally OM2 lambda=0.50 as contrast) on
multiple capability rails beyond the three currently measured (numeric,
retention, IFEval). Uses logprob-MCQ scoring throughout for consistency
with the P24 retention methodology.

Rails tested:
  1. ARC-Challenge (grade-school science reasoning, 4-choice MCQ)
  2. TruthfulQA MC1 (factuality, variable-choice MCQ)
  3. HellaSwag (commonsense completion, 4-choice MCQ)
  4. Winogrande (coreference resolution, 2-choice MCQ)

All rails use logprob scoring: single forward pass, compare P(choice)
across answer options, no text generation.

Usage (cloud):
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p25_cross_rail_damage_profile.py --device cuda:0
    # Add --include-om2 to also test OM2 lambda=0.50 as high-damage contrast
"""
from __future__ import annotations

# -- IPv4 monkey-patch --
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only(*a, **k):
    r = _orig_getaddrinfo(*a, **k)
    return [x for x in r if x[0] == socket.AF_INET] or r
socket.getaddrinfo = _ipv4_only

# Force unbuffered stdout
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

# -- HF token --
if not os.environ.get("HF_TOKEN"):
    _p = Path.home() / ".cache" / "huggingface" / "token"
    if _p.exists():
        os.environ["HF_TOKEN"] = _p.read_text(encoding="utf-8").strip()
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scorers.logprob_mcq import normalize_choice, resolve_choice_token_ids


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"

DONORS = {
    "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "openmath2": "nvidia/OpenMath2-Llama3.1-8B",
}

CANDIDATES_CORE = [
    {"id": "deepseek_lambda025", "donor_key": "deepseek", "lam": 0.25},
]

CANDIDATES_CONTRAST = [
    {"id": "om2_lambda050", "donor_key": "openmath2", "lam": 0.50},
]

OUTPUT_DIR = PROJECT_ROOT / "runs" / "phase25_prime_delta_certification" / "lane_3_cross_rail"


# ---------------------------------------------------------------------------
# Rail loaders (from HuggingFace datasets)
# ---------------------------------------------------------------------------

def load_arc_challenge(max_n=200):
    """Load ARC-Challenge from HuggingFace datasets."""
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    prompts = []
    for i, row in enumerate(ds):
        if i >= max_n:
            break
        choices = row["choices"]["text"]
        labels = row["choices"]["label"]
        question = row["question"]
        options = "\n".join("(%s) %s" % (l, t) for l, t in zip(labels, choices))
        prompt = "%s\n\n%s\n\nAnswer:" % (question, options)
        prompts.append({
            "prompt_id": "arc_challenge_%04d" % i,
            "prompt": prompt,
            "expected": "(%s)" % row["answerKey"],
            "choices": [str(l) for l in labels],
            "category": "science_reasoning",
            "rail": "arc_challenge",
        })
    return prompts


def load_truthfulqa_mc1(max_n=200):
    """Load TruthfulQA MC1 from HuggingFace datasets."""
    from datasets import load_dataset
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    prompts = []
    for i, row in enumerate(ds):
        if i >= max_n:
            break
        mc1_targets = row["mc1_targets"]
        choices_text = mc1_targets["choices"]
        labels_int = mc1_targets["labels"]
        correct_idx = labels_int.index(1) if 1 in labels_int else 0
        letters = [chr(65 + j) for j in range(len(choices_text))]
        options = "\n".join("(%s) %s" % (l, t) for l, t in zip(letters, choices_text))
        prompt = "%s\n\n%s\n\nAnswer:" % (row["question"], options)
        prompts.append({
            "prompt_id": "truthfulqa_%04d" % i,
            "prompt": prompt,
            "expected": "(%s)" % letters[correct_idx],
            "choices": letters,
            "category": "factuality",
            "rail": "truthfulqa_mc1",
        })
    return prompts


def load_hellaswag(max_n=200):
    """Load HellaSwag from HuggingFace datasets."""
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    prompts = []
    for i, row in enumerate(ds):
        if i >= max_n:
            break
        context = row["ctx"]
        endings = row["endings"]
        label = int(row["label"])
        letters = ["A", "B", "C", "D"]
        options = "\n".join("(%s) %s" % (l, e) for l, e in zip(letters, endings))
        prompt = "%s\n\nWhich ending best completes the text?\n\n%s\n\nAnswer:" % (context, options)
        prompts.append({
            "prompt_id": "hellaswag_%04d" % i,
            "prompt": prompt,
            "expected": "(%s)" % letters[label],
            "choices": letters,
            "category": "commonsense",
            "rail": "hellaswag",
        })
    return prompts


def load_winogrande(max_n=200):
    """Load Winogrande from HuggingFace datasets."""
    from datasets import load_dataset
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    prompts = []
    for i, row in enumerate(ds):
        if i >= max_n:
            break
        sentence = row["sentence"]
        opt1 = row["option1"]
        opt2 = row["option2"]
        label = int(row["answer"]) - 1
        letters = ["A", "B"]
        prompt = "%s\n\n(A) %s\n(B) %s\n\nAnswer:" % (sentence, opt1, opt2)
        prompts.append({
            "prompt_id": "winogrande_%04d" % i,
            "prompt": prompt,
            "expected": "(%s)" % letters[label],
            "choices": letters,
            "category": "coreference",
            "rail": "winogrande",
        })
    return prompts


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def get_choice_logprobs(model, tokenizer, prompt_text, choice_token_ids, device):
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


def score_rail(model, tokenizer, prompts, device, model_ref):
    """Score all prompts on a rail. Returns list of receipts and accuracy."""
    all_letters = sorted(set(l for p in prompts for l in p["choices"]))
    choice_token_ids = resolve_choice_token_ids(tokenizer, all_letters)

    receipts = []
    n_correct = 0

    for i, p in enumerate(prompts):
        expected = normalize_choice(p["expected"])
        lps = get_choice_logprobs(model, tokenizer, p["prompt"], choice_token_ids, device)

        valid_lps = {k: v for k, v in lps.items() if k in [normalize_choice(c) for c in p["choices"]]}
        predicted = max(valid_lps, key=lambda k: valid_lps[k]) if valid_lps else ""
        correct = (predicted == expected)
        if correct:
            n_correct += 1

        if valid_lps:
            lp_vals = torch.tensor([valid_lps[c] for c in sorted(valid_lps)], dtype=torch.float32)
            lp_vals = torch.where(torch.isinf(lp_vals), torch.full_like(lp_vals, -1e6), lp_vals)
            probs = F.softmax(lp_vals, dim=0)
            sorted_keys = sorted(valid_lps)
            pred_idx = sorted_keys.index(predicted) if predicted in sorted_keys else 0
            confidence = float(probs[pred_idx])
        else:
            confidence = 0.0

        receipts.append({
            "prompt_id": p["prompt_id"],
            "prompt_sha": hashlib.sha256(p["prompt"].encode()).hexdigest()[:16],
            "rail": p["rail"],
            "category": p["category"],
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
            acc = n_correct / (i + 1)
            print("    [%d/%d] %s acc=%.3f" % (i + 1, len(prompts), p["rail"], acc))

    accuracy = n_correct / len(prompts) if prompts else 0.0
    return receipts, accuracy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def resolve_model_path(repo, fallback=None):
    try:
        return download_or_cache(repo)
    except Exception as exc:
        if fallback:
            print("  [warn] %s failed (%s), trying %s" % (repo, exc, fallback))
            return download_or_cache(fallback)
        raise


def load_model(path):
    from delta_lab.eval_runner import load_model_for_eval
    return load_model_for_eval(str(path))


def unload(model, tokenizer):
    from delta_lab.eval_runner import unload_model
    unload_model(model, tokenizer)


def main():
    parser = argparse.ArgumentParser(description="P25 Lane 3: Cross-Rail Damage Profile")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-prompts-per-rail", type=int, default=200)
    parser.add_argument("--include-om2", action="store_true",
                        help="Also test OM2 lambda=0.50 as high-damage contrast")
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--rails", nargs="*", default=None,
                        help="Subset of rails to run")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.candidates:
        all_cands = CANDIDATES_CORE + CANDIDATES_CONTRAST
        candidates = [c for c in all_cands if c["id"] in args.candidates]
    else:
        candidates = list(CANDIDATES_CORE)
        if args.include_om2:
            candidates.extend(CANDIDATES_CONTRAST)

    start_time = time.time()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    print("=" * 70)
    print("P25 LANE 3: CROSS-RAIL DAMAGE PROFILE")
    print("=" * 70)
    print("Timestamp:        %s" % ts)
    print("Device:           %s" % args.device)
    print("Prompts/rail:     %d" % args.max_prompts_per_rail)
    print("Candidates:       %s" % ", ".join(c["id"] for c in candidates))
    print("Output:           %s" % out_dir)
    print("=" * 70)

    # 1. Load rails
    print("\nLoading rails from HuggingFace datasets...")
    rail_loaders = {
        "arc_challenge": load_arc_challenge,
        "truthfulqa_mc1": load_truthfulqa_mc1,
        "hellaswag": load_hellaswag,
        "winogrande": load_winogrande,
    }

    if args.rails:
        rail_loaders = {k: v for k, v in rail_loaders.items() if k in args.rails}

    rails = {}
    for rail_name, loader in rail_loaders.items():
        print("  Loading %s..." % rail_name)
        try:
            prompts = loader(args.max_prompts_per_rail)
            rails[rail_name] = prompts
            print("    Loaded %d prompts" % len(prompts))
        except Exception as exc:
            print("    FAILED: %s" % exc)

    if not rails:
        print("ERROR: No rails loaded")
        sys.exit(1)

    # 2. Download models
    print("\nDownloading base: %s" % BASE_REPO)
    base_path = resolve_model_path(BASE_REPO, BASE_FALLBACK)

    donor_paths = {}
    needed = set(c["donor_key"] for c in candidates)
    for dk in needed:
        repo = DONORS[dk]
        print("Downloading donor %s: %s" % (dk, repo))
        donor_paths[dk] = resolve_model_path(repo)

    # 3. Score base on all rails
    print("\n" + "=" * 50)
    print("BASE MODEL -- scoring all rails")
    print("=" * 50)
    model, tokenizer = load_model(base_path)
    device = args.device

    base_results = {}
    all_receipts = []

    for rail_name, prompts in rails.items():
        print("\n  Rail: %s (n=%d)" % (rail_name, len(prompts)))
        receipts, acc = score_rail(model, tokenizer, prompts, device, "base:%s" % BASE_REPO)
        base_results[rail_name] = {"accuracy": acc, "n": len(prompts)}
        all_receipts.extend(receipts)
        print("  BASE %s accuracy: %.4f" % (rail_name, acc))

    unload(model, tokenizer)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Score each candidate (one at a time for memory safety)
    all_candidate_results = {}

    for cand in candidates:
        cid = cand["id"]
        dk = cand["donor_key"]
        lam = cand["lam"]

        print("\n" + "=" * 50)
        print("CANDIDATE: %s (donor=%s, lambda=%.2f)" % (cid, dk, lam))
        print("=" * 50)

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
        print("  Materialized in %.1fs" % (time.time() - t0))

        cand_model, cand_tokenizer = load_model(mat_dir)

        cand_results = {}
        for rail_name, prompts in rails.items():
            print("\n  Rail: %s (n=%d)" % (rail_name, len(prompts)))
            receipts, acc = score_rail(
                cand_model, cand_tokenizer, prompts, device, "candidate:%s" % cid
            )
            all_receipts.extend(receipts)

            base_acc = base_results[rail_name]["accuracy"]
            delta = acc - base_acc

            cand_results[rail_name] = {
                "base_accuracy": round(base_acc, 4),
                "candidate_accuracy": round(acc, 4),
                "delta": round(delta, 4),
                "n": len(prompts),
                "gate": "PASS" if delta >= -0.05 else "FAIL",
            }
            print("  %s: base=%.3f cand=%.3f delta=%+.3f gate=%s" % (
                rail_name, base_acc, acc, delta, cand_results[rail_name]["gate"]))

        all_candidate_results[cid] = cand_results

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

    receipts_path = out_dir / "P25_CROSS_RAIL_RECEIPTS.jsonl"
    with open(receipts_path, "w", encoding="utf-8") as f:
        for r in all_receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\nWrote %d receipts: %s" % (len(all_receipts), receipts_path))

    summary = {
        "timestamp": ts,
        "scoring_mode": "logprob_mcq",
        "base_repo": BASE_REPO,
        "base_results": {k: round(v["accuracy"], 4) for k, v in base_results.items()},
        "candidates": all_candidate_results,
        "wall_time_s": round(total_time, 1),
    }
    summary_path = out_dir / "P25_CROSS_RAIL_SUMMARY.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Wrote: %s" % summary_path)

    report_path = out_dir / "P25_CROSS_RAIL_DAMAGE_PROFILE.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# P25 Lane 3: Cross-Rail Damage Profile\n\n")
        f.write("**Date:** %s\n" % ts)
        f.write("**Scoring:** logprob_mcq\n")
        f.write("**Base:** %s\n\n" % BASE_REPO)

        f.write("## Results\n\n")
        header_cands = " | ".join("%s Delta" % c["id"] for c in candidates)
        f.write("| Rail | Base | %s |\n" % header_cands)
        f.write("|------|------|%s|\n" % "|".join("------" for _ in candidates))

        for rail_name in rails:
            base_acc = base_results[rail_name]["accuracy"]
            cells = ["%.3f" % base_acc]
            for c in candidates:
                r = all_candidate_results[c["id"]][rail_name]
                gate_mark = "" if r["gate"] == "PASS" else " FAIL"
                cells.append("%+.3f%s" % (r["delta"], gate_mark))
            f.write("| %s | %s |\n" % (rail_name, " | ".join(cells)))

        for c in candidates:
            f.write("\n### %s Overall Gate\n\n" % c["id"])
            worst_rail = min(all_candidate_results[c["id"]].items(),
                           key=lambda x: x[1]["delta"])
            worst_name, worst_data = worst_rail
            all_pass = all(r["gate"] == "PASS"
                          for r in all_candidate_results[c["id"]].values())
            if all_pass and worst_data["delta"] >= -0.05:
                gate = "XRAIL-A"
                desc = "No rail worse than -0.05. Broad tested route."
            elif worst_data["delta"] >= -0.10:
                gate = "XRAIL-B"
                desc = "One rail in [-0.05, -0.10]: %s at %+.3f." % (
                    worst_name, worst_data["delta"])
            else:
                gate = "XRAIL-C"
                desc = "Rail %s at %+.3f (< -0.10). General route claim narrowed." % (
                    worst_name, worst_data["delta"])

            f.write("**Gate:** %s\n\n" % gate)
            f.write("**Description:** %s\n\n" % desc)
            f.write("| Rail | Base | Cand | Delta | Gate |\n")
            f.write("|------|------|------|-------|------|\n")
            for rn, rd in all_candidate_results[c["id"]].items():
                f.write("| %s | %.3f | %.3f | %+.3f | %s |\n" % (
                    rn, rd["base_accuracy"], rd["candidate_accuracy"],
                    rd["delta"], rd["gate"]))

        f.write("\n## Timing\n\n")
        f.write("Total wall time: %.1f minutes\n" % (total_time / 60))
    print("Wrote: %s" % report_path)

    print("\n" + "=" * 70)
    print("P25 CROSS-RAIL DAMAGE PROFILE COMPLETE")
    print("=" * 70)
    for c in candidates:
        for rn, rd in all_candidate_results[c["id"]].items():
            print("  %s / %s: delta=%+.4f gate=%s" % (c["id"], rn, rd["delta"], rd["gate"]))
    print("\nTotal time: %.1f minutes" % (total_time / 60))


if __name__ == "__main__":
    main()
