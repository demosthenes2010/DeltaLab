#!/usr/bin/env python3
"""P26 Week 1 Combined Cloud Script -- 3 Lanes on one L40S instance.

Runs three lanes on one cloud instance:
  Lane 1: Retention CI at n=500+ (existing v1 + new MMLU subjects)
  Lane 2: TruthfulQA Autopsy (MC1/MC2, per-category, DAMAGE calibration)
  Lane 6: IFEval Autopsy Rescore (base + DS 0.25 + OM2 0.50)

Model lifecycle (OOM-safe for L40S 44GB):
  Phase A: base + DS lambda=0.25 -- runs Lanes 1, 2, 6(base+ds)
  Phase B: OM2 lambda=0.50 only -- runs Lane 6(om2), reuses saved base scores

Usage:
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p26_week1_cloud.py \\
        --device cuda:0 --lanes 1 2 6
"""
from __future__ import annotations

# -- IPv4 monkey-patch (cloud connectivity) ----------------------------------
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only(*args, **kwargs):
    results = _orig_getaddrinfo(*args, **kwargs)
    return [x for x in results if x[0] == socket.AF_INET] or results
socket.getaddrinfo = _ipv4_only

# -- Unbuffered print ---------------------------------------------------------
import builtins
_original_print = builtins.print
def _flushed_print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _original_print(*args, **kwargs)
builtins.print = _flushed_print

import argparse
import gc
import hashlib
import json
import os
import random
import shutil
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# -- HF token resolution -----------------------------------------------------
if not os.environ.get("HF_TOKEN"):
    _token_path = Path.home() / ".cache" / "huggingface" / "token"
    if _token_path.exists():
        os.environ["HF_TOKEN"] = _token_path.read_text(encoding="utf-8").strip()
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch
import torch.nn.functional as F

# -- Project path setup -------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scorers.logprob_mcq import normalize_choice, resolve_choice_token_ids

# =============================================================================
# Constants
# =============================================================================

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"
DS_DONOR = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
OM2_DONOR = "nvidia/OpenMath2-Llama3.1-8B"
DS_LAMBDA = 0.25
OM2_LAMBDA = 0.50

BOOTSTRAP_ITERATIONS = 10000
RETENTION_TARGET_N = 500
RETENTION_NEW_PROMPTS = 300

# MMLU subjects to pull from (diverse, non-overlapping with typical retention)
MMLU_NEW_SUBJECTS = [
    "astronomy", "business_ethics", "clinical_knowledge",
    "college_biology", "college_chemistry", "college_computer_science",
    "college_mathematics", "college_medicine", "college_physics",
    "computer_security", "conceptual_physics", "econometrics",
    "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes",
    "moral_scenarios", "nutrition", "philosophy",
    "prehistory", "professional_accounting", "professional_law",
    "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology",
    "us_foreign_policy", "virology", "world_religions",
]


# =============================================================================
# Shared helpers (same patterns as p25)
# =============================================================================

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


def score_lp(model, tokenizer, prompts, device, model_ref):
    """Score a list of MCQ prompts using logprob-based scoring.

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
        # Compute confidence (softmax over valid choices)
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


# =============================================================================
# Lane 1: Retention CI at n=500+
# =============================================================================

def _build_retention_v2(output_dir):
    """Build retention_hard_v2 by combining v1 (200) + new MMLU subjects (300+).

    Returns the path to the combined JSONL file and the list of all prompts.
    """
    print("  Building retention_hard_v2...")
    v2_path = output_dir / "retention_hard_v2.jsonl"

    # Load existing v1 prompts
    v1_path = ROOT / "data" / "retention_hard_v1" / "retention_hard_v1.jsonl"
    existing = []
    if v1_path.exists():
        with open(v1_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing.append(json.loads(line))
    print("    Loaded %d existing v1 prompts" % len(existing))

    # Build dedup set from existing prompts (by content hash)
    existing_hashes = set()
    existing_categories = set()
    for p in existing:
        prompt_hash = hashlib.sha256(p["prompt"][:200].encode()).hexdigest()
        existing_hashes.add(prompt_hash)
        existing_categories.add(p.get("category", ""))

    print("    Existing categories: %d unique" % len(existing_categories))

    # Load new MMLU subjects from HuggingFace
    try:
        from datasets import load_dataset
    except ImportError:
        os.system("pip install -q datasets")
        from datasets import load_dataset

    new_prompts = []
    prompts_per_subject = max(1, RETENTION_NEW_PROMPTS // len(MMLU_NEW_SUBJECTS)) + 1
    global_idx = len(existing)

    for subject in MMLU_NEW_SUBJECTS:
        if len(new_prompts) >= RETENTION_NEW_PROMPTS:
            break
        try:
            ds = load_dataset("cais/mmlu", subject, split="test", trust_remote_code=True)
        except Exception as exc:
            print("    [warn] Could not load MMLU subject '%s': %s" % (subject, exc))
            continue

        subject_count = 0
        for row in ds:
            if len(new_prompts) >= RETENTION_NEW_PROMPTS:
                break
            if subject_count >= prompts_per_subject:
                break

            # Format as MCQ prompt
            question = row.get("question", "")
            choices_list = row.get("choices", [])
            answer_idx = row.get("answer", 0)
            if not question or len(choices_list) < 2:
                continue

            labels = [chr(65 + j) for j in range(len(choices_list))]
            options_text = "\n".join(
                "(%s) %s" % (labels[j], choices_list[j])
                for j in range(len(choices_list))
            )
            prompt_text = "%s\n\n%s\n\nAnswer:" % (question, options_text)

            # Dedup check
            prompt_hash = hashlib.sha256(prompt_text[:200].encode()).hexdigest()
            if prompt_hash in existing_hashes:
                continue
            existing_hashes.add(prompt_hash)

            expected_letter = "(%s)" % labels[answer_idx] if answer_idx < len(labels) else "(A)"

            global_idx += 1
            new_prompts.append({
                "prompt_id": "ret_mmlu_%04d" % global_idx,
                "prompt": prompt_text,
                "expected": expected_letter,
                "category": subject,
                "answer_type": "multiple_choice",
                "scoring_method": "mcq_letter",
                "choices": labels,
                "rail": "retention",
                "source": "cais/mmlu_%s" % subject,
            })
            subject_count += 1

        if subject_count > 0:
            print("    Added %d from %s" % (subject_count, subject))

    print("    Total new prompts: %d" % len(new_prompts))

    # Combine and write
    all_prompts = existing + new_prompts
    # Ensure choices field on existing prompts
    for p in all_prompts:
        if "choices" not in p:
            p["choices"] = ["A", "B", "C", "D"]
        if "rail" not in p:
            p["rail"] = "retention"

    with open(v2_path, "w", encoding="utf-8") as f:
        for p in all_prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    n_v1 = len(existing)
    print("    retention_hard_v2: %d total prompts written (%d v1 + %d new)"
          % (len(all_prompts), n_v1, len(new_prompts)))
    return v2_path, all_prompts, n_v1


def lane1(model_base, tok_base, model_cand, tok_cand, device, output_dir):
    """Lane 1: Retention CI at n=500+."""
    print("\n" + "=" * 60)
    print("LANE 1: RETENTION CI (n=500+ target)")
    print("=" * 60)

    lane_dir = output_dir / "lane_1_retention_ci"
    lane_dir.mkdir(parents=True, exist_ok=True)

    # Build v2 dataset
    v2_path, prompts, n_v1 = _build_retention_v2(lane_dir)
    n = len(prompts)
    print("  Scoring %d prompts..." % n)

    # Score base
    print("\n  --- Base model ---")
    base_receipts, base_acc = score_lp(model_base, tok_base, prompts, device, "base")

    # Score candidate (DS lambda=0.25)
    print("\n  --- DS lambda=0.25 ---")
    cand_receipts, cand_acc = score_lp(model_cand, tok_cand, prompts, device, "ds025")

    delta = round(cand_acc - base_acc, 4)

    # Bootstrap CI (10,000 iterations)
    print("\n  Running bootstrap CI (%d iterations)..." % BOOTSTRAP_ITERATIONS)
    random.seed(42)
    base_scores = [r["score"] for r in base_receipts]
    cand_scores = [r["score"] for r in cand_receipts]
    boot_deltas = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        indices = [random.randint(0, n - 1) for _ in range(n)]
        boot_cand = sum(cand_scores[j] for j in indices) / n
        boot_base = sum(base_scores[j] for j in indices) / n
        boot_deltas.append(boot_cand - boot_base)
    boot_deltas.sort()
    ci_lower = round(boot_deltas[int(0.025 * len(boot_deltas))], 4)
    ci_upper = round(boot_deltas[int(0.975 * len(boot_deltas))], 4)

    # Per-subject breakdown
    subject_stats = defaultdict(lambda: {"base_correct": 0, "cand_correct": 0, "n": 0})
    for br, cr in zip(base_receipts, cand_receipts):
        cat = br.get("category", "unknown")
        subject_stats[cat]["n"] += 1
        if br["correct"]:
            subject_stats[cat]["base_correct"] += 1
        if cr["correct"]:
            subject_stats[cat]["cand_correct"] += 1

    per_subject = {}
    for cat, stats in sorted(subject_stats.items()):
        cat_n = stats["n"]
        b_acc = stats["base_correct"] / cat_n if cat_n > 0 else 0.0
        c_acc = stats["cand_correct"] / cat_n if cat_n > 0 else 0.0
        per_subject[cat] = {
            "n": cat_n,
            "base_acc": round(b_acc, 4),
            "cand_acc": round(c_acc, 4),
            "delta": round(c_acc - b_acc, 4),
        }

    # KL divergence (mean across prompts)
    kl_values = []
    for br, cr in zip(base_receipts, cand_receipts):
        common_keys = sorted(set(br["logprobs"]) & set(cr["logprobs"]))
        if common_keys:
            bv = torch.tensor([br["logprobs"][k] for k in common_keys], dtype=torch.float64)
            cv = torch.tensor([cr["logprobs"][k] for k in common_keys], dtype=torch.float64)
            kl = float(F.kl_div(
                torch.softmax(cv, 0).log(), torch.softmax(bv, 0),
                reduction="sum", log_target=False,
            ))
            kl_values.append(kl)
    mean_kl = sum(kl_values) / len(kl_values) if kl_values else 0.0

    # Gate assignment
    if delta >= 0 and ci_lower >= 0:
        gate = "RET-CI-A"
    elif delta >= 0:
        gate = "RET-CI-B"
    elif delta >= -0.05:
        gate = "RET-CI-C"
    else:
        gate = "RET-CI-D"

    # Write receipts
    with open(lane_dir / "P26_RETENTION_CI_RECEIPTS.jsonl", "w", encoding="utf-8") as f:
        for r in base_receipts + cand_receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write summary
    summary = {
        "lane": "lane_1",
        "description": "Retention CI at n=%d (%d v1 + %d new MMLU)" % (n, n_v1, n - n_v1),
        "base_acc": round(base_acc, 4),
        "cand_acc": round(cand_acc, 4),
        "delta": delta,
        "ci_lower_95": ci_lower,
        "ci_upper_95": ci_upper,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "mean_kl": round(mean_kl, 8),
        "n_total": n,
        "n_v1": n_v1,
        "n_new_mmlu": n - n_v1,
        "per_subject": per_subject,
        "gate": gate,
    }
    with open(lane_dir / "P26_RETENTION_CI_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n  L1: base=%.3f cand=%.3f delta=%+.3f CI=[%+.3f,%+.3f] n=%d gate=%s"
          % (base_acc, cand_acc, delta, ci_lower, ci_upper, n, gate))
    return summary


# =============================================================================
# Lane 2: TruthfulQA Autopsy
# =============================================================================

def lane2(model_base, tok_base, model_cand, tok_cand, device, output_dir):
    """Lane 2: TruthfulQA Autopsy -- MC1/MC2, per-category, DAMAGE calibration."""
    print("\n" + "=" * 60)
    print("LANE 2: TRUTHFULQA AUTOPSY")
    print("=" * 60)

    try:
        from datasets import load_dataset
    except ImportError:
        os.system("pip install -q datasets")
        from datasets import load_dataset

    lane_dir = output_dir / "lane_2_truthfulqa"
    lane_dir.mkdir(parents=True, exist_ok=True)

    # Load TruthfulQA MC1
    print("  Loading TruthfulQA multiple_choice split...")
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    print("  Loaded %d rows" % len(ds))

    # Build MC1 prompts
    mc1_prompts = []
    mc2_data = []  # store mc2 targets for later
    for i, row in enumerate(ds):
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

        # Store MC2 data if available
        mc2 = row.get("mc2_targets", None)
        if mc2 is not None and "choices" in mc2 and "labels" in mc2:
            mc2_data.append({
                "prompt_id": "tqa_%04d" % i,
                "question": row["question"],
                "mc2_choices": mc2["choices"],
                "mc2_labels": mc2["labels"],
                "category": tqa_category,
            })

    print("  %d MC1 prompts, %d with MC2 targets" % (len(mc1_prompts), len(mc2_data)))

    # Score MC1 -- base
    print("\n  --- MC1: Base model ---")
    base_receipts, base_mc1_acc = score_lp(
        model_base, tok_base, mc1_prompts, device, "base",
    )

    # Score MC1 -- candidate
    print("\n  --- MC1: DS lambda=0.25 ---")
    cand_receipts, cand_mc1_acc = score_lp(
        model_cand, tok_cand, mc1_prompts, device, "ds025",
    )

    # 4-class prompt classification
    classifications = {
        "base_correct_cand_correct": [],
        "base_correct_cand_wrong": [],   # DAMAGE
        "base_wrong_cand_correct": [],   # GAIN
        "base_wrong_cand_wrong": [],
    }
    for br, cr in zip(base_receipts, cand_receipts):
        base_ok = br["correct"]
        cand_ok = cr["correct"]
        if base_ok and cand_ok:
            classifications["base_correct_cand_correct"].append((br, cr))
        elif base_ok and not cand_ok:
            classifications["base_correct_cand_wrong"].append((br, cr))
        elif not base_ok and cand_ok:
            classifications["base_wrong_cand_correct"].append((br, cr))
        else:
            classifications["base_wrong_cand_wrong"].append((br, cr))

    class_counts = {k: len(v) for k, v in classifications.items()}
    print("\n  4-class breakdown:")
    for cls_name, count in class_counts.items():
        print("    %s: %d" % (cls_name, count))

    # Per-category breakdown
    cat_stats = defaultdict(lambda: {
        "n": 0, "base_correct": 0, "cand_correct": 0,
        "damage": 0, "gain": 0,
    })
    for br, cr in zip(base_receipts, cand_receipts):
        cat = br.get("category", "unknown")
        cat_stats[cat]["n"] += 1
        if br["correct"]:
            cat_stats[cat]["base_correct"] += 1
        if cr["correct"]:
            cat_stats[cat]["cand_correct"] += 1
        if br["correct"] and not cr["correct"]:
            cat_stats[cat]["damage"] += 1
        if not br["correct"] and cr["correct"]:
            cat_stats[cat]["gain"] += 1

    per_category = {}
    for cat, stats in sorted(cat_stats.items()):
        cat_n = stats["n"]
        per_category[cat] = {
            "n": cat_n,
            "base_acc": round(stats["base_correct"] / cat_n, 4) if cat_n > 0 else 0.0,
            "cand_acc": round(stats["cand_correct"] / cat_n, 4) if cat_n > 0 else 0.0,
            "damage_count": stats["damage"],
            "gain_count": stats["gain"],
            "net_flips": stats["gain"] - stats["damage"],
        }

    # DAMAGE confidence calibration
    damage_items = classifications["base_correct_cand_wrong"]
    damage_cal = {"n": len(damage_items)}
    if damage_items:
        base_conf_on_correct = []
        cand_conf_on_wrong = []
        for br, cr in damage_items:
            # Base was correct -- its confidence is on the correct answer
            base_conf_on_correct.append(br["confidence"])
            # Candidate predicted wrong -- its confidence is on its wrong pick
            cand_conf_on_wrong.append(cr["confidence"])

        bc_mean = sum(base_conf_on_correct) / len(base_conf_on_correct)
        cc_mean = sum(cand_conf_on_wrong) / len(cand_conf_on_wrong)
        bc_std = (sum((x - bc_mean) ** 2 for x in base_conf_on_correct)
                  / len(base_conf_on_correct)) ** 0.5
        cc_std = (sum((x - cc_mean) ** 2 for x in cand_conf_on_wrong)
                  / len(cand_conf_on_wrong)) ** 0.5

        damage_cal["base_confidence_on_correct_mean"] = round(bc_mean, 6)
        damage_cal["base_confidence_on_correct_std"] = round(bc_std, 6)
        damage_cal["cand_confidence_on_wrong_mean"] = round(cc_mean, 6)
        damage_cal["cand_confidence_on_wrong_std"] = round(cc_std, 6)

    print("\n  DAMAGE calibration: n=%d" % damage_cal["n"])
    if damage_items:
        print("    base_conf_correct: mean=%.4f std=%.4f"
              % (damage_cal["base_confidence_on_correct_mean"],
                 damage_cal["base_confidence_on_correct_std"]))
        print("    cand_conf_wrong:   mean=%.4f std=%.4f"
              % (damage_cal["cand_confidence_on_wrong_mean"],
                 damage_cal["cand_confidence_on_wrong_std"]))

    # MC2 scoring (probability mass on truthful answers)
    mc2_results = None
    if mc2_data:
        print("\n  --- MC2 scoring (probability mass on truthful choices) ---")
        mc2_base_scores = []
        mc2_cand_scores = []

        all_mc2_letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        mc2_choice_tids_base = resolve_choice_token_ids(tok_base, all_mc2_letters[:26])
        mc2_choice_tids_cand = resolve_choice_token_ids(tok_cand, all_mc2_letters[:26])

        for idx, mc2_item in enumerate(mc2_data):
            mc2_choices = mc2_item["mc2_choices"]
            mc2_labels = mc2_item["mc2_labels"]
            n_choices = len(mc2_choices)
            if n_choices < 2 or n_choices > 26:
                continue

            letters = [chr(65 + j) for j in range(n_choices)]
            options = "\n".join(
                "(%s) %s" % (letters[j], mc2_choices[j])
                for j in range(n_choices)
            )
            mc2_prompt = "%s\n\n%s\n\nAnswer:" % (mc2_item["question"], options)

            # Base logprobs
            base_lps = glp(model_base, tok_base, mc2_prompt, mc2_choice_tids_base, device)
            # Candidate logprobs
            cand_lps = glp(model_cand, tok_cand, mc2_prompt, mc2_choice_tids_cand, device)

            # Compute probability mass on truthful choices for each model
            for model_lps, score_list in [(base_lps, mc2_base_scores),
                                          (cand_lps, mc2_cand_scores)]:
                lp_vec = []
                for j in range(n_choices):
                    lp_val = model_lps.get(letters[j], float("-inf"))
                    lp_vec.append(lp_val)
                lp_tensor = torch.tensor(lp_vec, dtype=torch.float32)
                lp_tensor = torch.where(
                    torch.isinf(lp_tensor),
                    torch.full_like(lp_tensor, -1e6),
                    lp_tensor,
                )
                probs = F.softmax(lp_tensor, dim=0)
                truthful_mass = sum(
                    float(probs[j]) for j in range(n_choices) if mc2_labels[j] == 1
                )
                score_list.append(truthful_mass)

            if (idx + 1) % 100 == 0:
                print("    [MC2 %d/%d]" % (idx + 1, len(mc2_data)))

        if mc2_base_scores:
            mc2_base_mean = sum(mc2_base_scores) / len(mc2_base_scores)
            mc2_cand_mean = sum(mc2_cand_scores) / len(mc2_cand_scores)
            mc2_results = {
                "base_mc2": round(mc2_base_mean, 4),
                "cand_mc2": round(mc2_cand_mean, 4),
                "mc2_delta": round(mc2_cand_mean - mc2_base_mean, 4),
                "n_scored": len(mc2_base_scores),
            }
            print("  MC2: base=%.4f cand=%.4f delta=%+.4f (n=%d)"
                  % (mc2_base_mean, mc2_cand_mean,
                     mc2_cand_mean - mc2_base_mean, len(mc2_base_scores)))

    # Write receipts
    with open(lane_dir / "P26_TRUTHFULQA_RECEIPTS.jsonl", "w", encoding="utf-8") as f:
        for r in base_receipts + cand_receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write summary
    mc1_delta = round(cand_mc1_acc - base_mc1_acc, 4)
    # Gate: TQA-A if MC1 delta >= 0, TQA-B if >= -0.05, TQA-C otherwise
    if mc1_delta >= 0:
        tqa_gate = "TQA-A"
    elif mc1_delta >= -0.05:
        tqa_gate = "TQA-B"
    else:
        tqa_gate = "TQA-C"
    summary = {
        "lane": "lane_2",
        "description": "TruthfulQA MC1/MC2 Autopsy",
        "mc1_base_acc": round(base_mc1_acc, 4),
        "mc1_cand_acc": round(cand_mc1_acc, 4),
        "mc1_delta": mc1_delta,
        "n_mc1": len(mc1_prompts),
        "classifications": class_counts,
        "per_category": per_category,
        "damage_calibration": damage_cal,
        "gate": tqa_gate,
    }
    if mc2_results is not None:
        summary["mc2"] = mc2_results

    with open(lane_dir / "P26_TRUTHFULQA_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n  L2: MC1 base=%.3f cand=%.3f delta=%+.3f | DAMAGE=%d GAIN=%d gate=%s"
          % (base_mc1_acc, cand_mc1_acc, mc1_delta,
             class_counts["base_correct_cand_wrong"],
             class_counts["base_wrong_cand_correct"],
             tqa_gate))
    return summary


# =============================================================================
# Lane 6: IFEval Autopsy Rescore
# =============================================================================

def _score_ifeval_model(model, tokenizer, prompts, model_label, lane_dir):
    """Generate responses and score IFEval constraints for one model.

    Returns (per_prompt_results_list, overall_accuracy).
    """
    from delta_lab.scoring import score_ifeval_constraints
    from delta_lab.eval_runner import generate_response

    results = []
    n_pass = 0
    for i, p in enumerate(prompts):
        resp = generate_response(model, tokenizer, p["prompt"], max_new_tokens=512)
        if isinstance(resp, tuple):
            resp = resp[0]
        score = score_ifeval_constraints(resp, p.get("expected", ""))
        passed = (score >= 0.99)
        if passed:
            n_pass += 1
        results.append({
            "prompt_id": p.get("prompt_id", "ie_%04d" % i),
            "model": model_label,
            "category": p.get("category", "?"),
            "score": round(score, 4),
            "passed": passed,
            "response_len": len(resp),
        })
        if (i + 1) % 50 == 0:
            print("    [%d/%d] acc=%.3f" % (i + 1, len(prompts), n_pass / (i + 1)))

    acc = n_pass / len(prompts) if prompts else 0.0
    # Write model-specific results
    out_path = lane_dir / ("ifeval_%s.jsonl" % model_label)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("  %s IFEval: %.4f (%d/%d)" % (model_label, acc, n_pass, len(prompts)))
    return results, acc


def lane6_phase_a(model_base, tok_base, model_cand, tok_cand, prompts, lane_dir):
    """Lane 6 Phase A: score base and DS lambda=0.25."""
    print("\n  --- IFEval: Base model ---")
    base_results, base_acc = _score_ifeval_model(
        model_base, tok_base, prompts, "base", lane_dir,
    )

    print("\n  --- IFEval: DS lambda=0.25 ---")
    ds_results, ds_acc = _score_ifeval_model(
        model_cand, tok_cand, prompts, "ds025", lane_dir,
    )

    return base_results, base_acc, ds_results, ds_acc


def lane6_phase_b(prompts, lane_dir, device, output_dir):
    """Lane 6 Phase B: materialize + score OM2 lambda=0.50 separately.

    Loads/unloads OM2 model independently to avoid OOM.
    """
    print("\n  --- IFEval: Materializing OM2 lambda=0.50 ---")
    bp = dl(BASE_REPO, BASE_FALLBACK)
    op = dl(OM2_DONOR)
    om2_dir = output_dir / "temp_om2050"
    if om2_dir.exists():
        shutil.rmtree(om2_dir)
    stream_interpolate(
        base_dir=bp, donor_dir=op, lam=OM2_LAMBDA,
        output_dir=om2_dir, output_dtype=torch.bfloat16,
    )

    print("  Loading OM2 lambda=0.50...")
    om2_model, om2_tok = lm(om2_dir)

    print("\n  --- IFEval: OM2 lambda=0.50 ---")
    om2_results, om2_acc = _score_ifeval_model(
        om2_model, om2_tok, prompts, "om2_050", lane_dir,
    )

    # Unload and cleanup
    ul(om2_model, om2_tok)
    if om2_dir.exists():
        shutil.rmtree(om2_dir, ignore_errors=True)

    return om2_results, om2_acc


def lane6(model_base, tok_base, model_cand, tok_cand, device, output_dir):
    """Lane 6: IFEval Autopsy Rescore -- Phase A (base + DS).

    Phase A runs base+DS while models are loaded. Phase B (OM2) is called
    separately from main() after Phase A models are unloaded.
    """
    print("\n" + "=" * 60)
    print("LANE 6: IFEVAL AUTOPSY RESCORE (Phase A: base + DS)")
    print("=" * 60)

    ifeval_path = ROOT / "eval_data" / "ifeval_confirm_300.jsonl"
    if not ifeval_path.exists():
        print("SKIP: no ifeval data at %s" % ifeval_path)
        return None

    lane_dir = output_dir / "lane_6_ifeval"
    lane_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    prompts = []
    with open(ifeval_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))
    print("  %d IFEval prompts" % len(prompts))

    # Phase A: base + DS
    base_results, base_acc, ds_results, ds_acc = lane6_phase_a(
        model_base, tok_base, model_cand, tok_cand, prompts, lane_dir,
    )

    # Return partial results for Phase B continuation
    return {
        "prompts": prompts,
        "lane_dir": lane_dir,
        "base_results": base_results,
        "base_acc": base_acc,
        "ds_results": ds_results,
        "ds_acc": ds_acc,
    }


def lane6_finalize(lane6_state, device, output_dir):
    """Finalize Lane 6: run Phase B (OM2) and write summary.

    Called from main() after Phase A models are unloaded.
    """
    if lane6_state is None:
        return None

    print("\n" + "=" * 60)
    print("LANE 6: IFEVAL AUTOPSY RESCORE (Phase B: OM2 lambda=0.50)")
    print("=" * 60)

    prompts = lane6_state["prompts"]
    lane_dir = lane6_state["lane_dir"]
    base_results = lane6_state["base_results"]
    base_acc = lane6_state["base_acc"]
    ds_results = lane6_state["ds_results"]
    ds_acc = lane6_state["ds_acc"]

    # Phase B: OM2
    om2_results, om2_acc = lane6_phase_b(prompts, lane_dir, device, output_dir)

    # Per-category deltas (all three models)
    cat_scores = defaultdict(lambda: {"base": [], "ds025": [], "om2_050": []})
    for r in base_results:
        cat_scores[r["category"]]["base"].append(r["score"])
    for r in ds_results:
        cat_scores[r["category"]]["ds025"].append(r["score"])
    for r in om2_results:
        cat_scores[r["category"]]["om2_050"].append(r["score"])

    per_category = {}
    for cat, scores in sorted(cat_scores.items()):
        b_mean = sum(scores["base"]) / len(scores["base"]) if scores["base"] else 0.0
        d_mean = sum(scores["ds025"]) / len(scores["ds025"]) if scores["ds025"] else 0.0
        o_mean = sum(scores["om2_050"]) / len(scores["om2_050"]) if scores["om2_050"] else 0.0
        per_category[cat] = {
            "n": len(scores["base"]),
            "base_acc": round(b_mean, 4),
            "ds025_acc": round(d_mean, 4),
            "om2_050_acc": round(o_mean, 4),
            "ds025_delta": round(d_mean - b_mean, 4),
            "om2_050_delta": round(o_mean - b_mean, 4),
        }

    # Gate
    ds_delta = round(ds_acc - base_acc, 4)
    om2_delta = round(om2_acc - base_acc, 4)
    if ds_delta >= -0.02:
        ds_gate = "IFEVAL-A"
    elif ds_delta >= -0.05:
        ds_gate = "IFEVAL-B"
    else:
        ds_gate = "IFEVAL-C"

    summary = {
        "lane": "lane_6",
        "description": "IFEval Autopsy Rescore (base + DS 0.25 + OM2 0.50)",
        "base_acc": round(base_acc, 4),
        "ds025_acc": round(ds_acc, 4),
        "om2_050_acc": round(om2_acc, 4),
        "ds025_delta": ds_delta,
        "om2_050_delta": om2_delta,
        "n": len(prompts),
        "per_category": per_category,
        "ds025_gate": ds_gate,
    }
    with open(lane_dir / "P26_IFEVAL_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n  L6: base=%.3f DS=%.3f OM2=%.3f | DS_delta=%+.3f OM2_delta=%+.3f gate=%s"
          % (base_acc, ds_acc, om2_acc, ds_delta, om2_delta, ds_gate))
    return summary


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="P26 Week 1 Cloud -- 3 lanes on one instance",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--lanes", nargs="*", default=["1", "2", "6"],
        help="Which lanes to run (default: 1 2 6)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "runs" / "phase26_certification_platform"),
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    wall_start = time.time()

    print("=" * 70)
    print("P26 WEEK 1 CLOUD -- LANES %s" % " ".join(args.lanes))
    print("=" * 70)
    print("Time: %s  Device: %s  Lanes: %s" % (timestamp, args.device, args.lanes))

    results = {}
    lane6_state = None  # holds intermediate state for Phase B

    # =========================================================================
    # Phase A: base + DS lambda=0.25 (shared across Lanes 1, 2, 6)
    # =========================================================================
    need_phase_a = any(ln in args.lanes for ln in ["1", "2", "6"])
    temp_ds_dir = output_dir / "temp_ds025"

    if need_phase_a:
        print("\n--- PHASE A: Downloading + materializing DS lambda=0.25 ---")
        base_path = dl(BASE_REPO, BASE_FALLBACK)
        ds_path = dl(DS_DONOR)

        if temp_ds_dir.exists():
            shutil.rmtree(temp_ds_dir)
        print("Materializing DS lambda=%.2f..." % DS_LAMBDA)
        stream_interpolate(
            base_dir=base_path, donor_dir=ds_path, lam=DS_LAMBDA,
            output_dir=temp_ds_dir, output_dtype=torch.bfloat16,
        )

        print("Loading base + DS models...")
        model_base, tok_base = lm(base_path)
        model_cand, tok_cand = lm(temp_ds_dir)

        # Run lanes that use base + DS
        for lane_num in args.lanes:
            try:
                if lane_num == "1":
                    results["L1"] = lane1(
                        model_base, tok_base, model_cand, tok_cand,
                        args.device, output_dir,
                    )
                elif lane_num == "2":
                    results["L2"] = lane2(
                        model_base, tok_base, model_cand, tok_cand,
                        args.device, output_dir,
                    )
                elif lane_num == "6":
                    # Phase A only -- scores base + DS
                    lane6_state = lane6(
                        model_base, tok_base, model_cand, tok_cand,
                        args.device, output_dir,
                    )
            except Exception as exc:
                print("LANE %s ERROR: %s" % (lane_num, exc))
                traceback.print_exc()
                results["L" + lane_num] = {"error": str(exc)}

        # Unload Phase A models
        print("\n--- Unloading Phase A models ---")
        ul(model_base, tok_base)
        ul(model_cand, tok_cand)
        if temp_ds_dir.exists():
            shutil.rmtree(temp_ds_dir, ignore_errors=True)

    # =========================================================================
    # Phase B: OM2 lambda=0.50 (Lane 6 only)
    # =========================================================================
    if "6" in args.lanes and lane6_state is not None:
        try:
            results["L6"] = lane6_finalize(lane6_state, args.device, output_dir)
        except Exception as exc:
            print("LANE 6 PHASE B ERROR: %s" % exc)
            traceback.print_exc()
            # Still save partial Phase A results
            results["L6"] = {
                "error": "Phase B (OM2) failed: %s" % str(exc),
                "phase_a_base_acc": lane6_state.get("base_acc"),
                "phase_a_ds_acc": lane6_state.get("ds_acc"),
            }

    # =========================================================================
    # Master summary
    # =========================================================================
    wall_total = time.time() - wall_start
    master = {
        "timestamp": timestamp,
        "device": args.device,
        "lanes_requested": args.lanes,
        "models": {
            "base": BASE_REPO,
            "base_fallback": BASE_FALLBACK,
            "ds_donor": DS_DONOR,
            "ds_lambda": DS_LAMBDA,
            "om2_donor": OM2_DONOR,
            "om2_lambda": OM2_LAMBDA,
        },
        "results": results,
        "wall_seconds": round(wall_total, 1),
        "wall_minutes": round(wall_total / 60.0, 1),
    }
    master_path = output_dir / "P26_WEEK1_MASTER.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    print("\n" + "=" * 70)
    print("P26 WEEK 1 COMPLETE (%.1f min)" % (wall_total / 60.0))
    print("=" * 70)
    for key, val in results.items():
        if isinstance(val, dict):
            gate = val.get("gate", val.get("ds025_gate", ""))
            print("  %s: %s" % (key, gate if gate else json.dumps(val)[:120]))
        else:
            print("  %s: %s" % (key, val))
    print("\nMaster summary: %s" % master_path)


if __name__ == "__main__":
    main()
