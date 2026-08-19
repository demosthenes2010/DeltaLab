#!/usr/bin/env python3
"""P28 Lane 5: Generalization Scout -- Cloud Script.

Tests whether the DS-L25 certification method generalizes by running
a SECOND donor through the same rail set. Tries donors in priority
order (Tulu 3, Nemotron-Mini-4B, OM2) and materializes via
stream_interpolate at configurable lambdas.

Rails (per pre-reg):
  1. Logprob retention (MMLU-hard proxy, n=200)
  2. TruthfulQA MC1 (n=200 subset)
  3. HumanEval raw (n=164)

Gate verdicts:
  GEN-SCOUT-A: passes retention + acquisition without major damage
  GEN-SCOUT-B: partial signal with damage
  GEN-SCOUT-C: fails multiple rails
  GEN-SCOUT-D: compatibility/harness failure

Usage:
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p28_lane5_scout.py \\
        --base-model unsloth/Meta-Llama-3.1-8B-Instruct \\
        --donor allenai/Llama-3.1-Tulu-3-8B \\
        --lambdas 0.10,0.25 \\
        --output-dir /workspace/p28_lane5_results \\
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
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

# -- Cloud bootstrap (install missing deps on Vast) -----------------------------
def cloud_bootstrap():
    """Install runtime dependencies that may be missing on Vast images."""
    try:
        import datasets  # noqa: F401
    except ImportError:
        os.system("pip install -q datasets")
    try:
        import transformers  # noqa: F401
    except ImportError:
        os.system("pip install -q transformers>=5.7.0")

cloud_bootstrap()

# -- DIP schema import (must be after path setup) ------------------------------
from dip.schema import validate_receipt as dip_validate_receipt


# =============================================================================
# Constants
# =============================================================================

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"

# Donor priority list (tried in order)
DONOR_PRIORITY = [
    {
        "repo": "allenai/Llama-3.1-Tulu-3-8B",
        "short": "tulu3",
        "aliases": ["allenai/tulu-3-8b"],
        "note": "Tulu 3, IFEval-strong donor",
    },
    {
        "repo": "nvidia/Nemotron-Mini-4B-Instruct",
        "short": "nemotron_mini_4b",
        "aliases": [],
        "note": "Nemotron-Mini-4B; may be shape-incompatible",
    },
    {
        "repo": "nvidia/OpenMath2-Llama3.1-8B",
        "short": "om2",
        "aliases": [],
        "note": "OM2 as stressor/salvage fallback",
    },
]

DEFAULT_LAMBDAS = [0.10, 0.25]

MMLU_RETENTION_N = 200
TQA_MC1_N = 200
HUMANEVAL_TIMEOUT_SECONDS = 10

GENERATION_TEMPERATURE = 0.0
MAX_NEW_TOKENS_CODE = 512
MAX_NEW_TOKENS_TQA = 64

# Kill condition: if retention delta < this at first lambda, abort
RETENTION_KILL_THRESHOLD = -0.10

# Gate thresholds: delta >= this means non-material damage
GATE_NONMATERIAL_THRESHOLD = -0.03


# =============================================================================
# Environment fingerprint (FIXED format: torch=X|cuda=Y|gpu=Z|transformers=W)
# =============================================================================

def get_environment_fingerprint():
    """Build reproducibility-grade environment fingerprint string."""
    torch_ver = torch.__version__
    cuda_ver = torch.version.cuda or "cpu"
    gpu_name = "unknown"
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0).replace(" ", "_")
    try:
        import transformers
        tf_ver = transformers.__version__
    except ImportError:
        tf_ver = "unknown"
    return "torch=%s|cuda=%s|gpu=%s|transformers=%s" % (torch_ver, cuda_ver, gpu_name, tf_ver)


# =============================================================================
# Shared helpers (copied from p28_lane2_cloud.py)
# =============================================================================

def sha256_str(text):
    """Compute full SHA-256 hex digest of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_receipt(
    run_id, candidate_id, route_id, prompt_id,
    prompt_text, response_text, scorer_name, scorer_version,
    expected, score, rail_contribution, env_fp,
    scorer_config_hash=None, per_constraint_scores=None,
    fallback_flags=None,
):
    """Build a DIP-valid receipt dictionary with all required fields."""
    return {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "route_id": route_id,
        "prompt_id": prompt_id,
        "prompt_text_sha256_full": sha256_str(prompt_text),
        "raw_prompt_text": prompt_text,
        "raw_response_text": response_text,
        "raw_response_sha256_full": sha256_str(response_text),
        "scorer_name": scorer_name,
        "scorer_version": scorer_version,
        "scorer_config_hash": scorer_config_hash,
        "expected_constraints_or_gold": expected,
        "per_constraint_scores": per_constraint_scores,
        "fallback_flags": fallback_flags or [],
        "score": score,
        "rail_contribution": rail_contribution,
        "environment_fingerprint": env_fp,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def validate_single_receipt(receipt):
    """Validate a single receipt against DIP schema. Returns (valid, errors)."""
    valid, errors = dip_validate_receipt(receipt)
    if not valid:
        print("  [DIP VALIDATION FAIL] %s" % errors)
    return valid, errors


def validate_and_write_receipts(receipts, path):
    """Validate all receipts, then write as JSONL. Aborts on any invalid receipt."""
    n_invalid = 0
    for i, r in enumerate(receipts):
        valid, errors = validate_single_receipt(r)
        if not valid:
            n_invalid += 1
            print("  [ABORT] Receipt %d invalid: %s" % (i, errors))
    if n_invalid > 0:
        raise ValueError(
            "DIP validation failed on %d of %d receipts. Aborting write to %s"
            % (n_invalid, len(receipts), path)
        )
    with open(path, "w", encoding="utf-8") as f:
        for r in receipts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # Re-read and re-validate as final check
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            valid, errors = dip_validate_receipt(row)
            if not valid:
                raise ValueError(
                    "Post-write DIP validation failed on line %d of %s: %s"
                    % (line_no, path, errors)
                )
    print("  Wrote %d DIP-valid receipts to %s" % (len(receipts), path))


def generate_text(model, tokenizer, prompt, max_new_tokens, temperature=0.0,
                  apply_chat=True):
    """Generate text from a prompt. Returns generated text only (no echo)."""
    if apply_chat and hasattr(tokenizer, "apply_chat_template"):
        chat_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    else:
        chat_text = prompt

    inputs = tokenizer(chat_text, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    generated_ids = output_ids[0, input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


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


def resolve_choice_token_ids(tokenizer, letters):
    """Resolve token IDs for choice letters (A, B, C, D, etc.)."""
    choice_tids = {}
    for letter in letters:
        candidates = [letter, "(%s)" % letter, " %s" % letter, " (%s)" % letter]
        ids = set()
        for cand in candidates:
            encoded = tokenizer.encode(cand, add_special_tokens=False)
            if encoded:
                ids.add(encoded[-1])
        choice_tids[letter] = list(ids) if ids else []
    return choice_tids


def normalize_choice(c):
    """Normalize choice to just the letter."""
    c = c.strip().upper()
    if len(c) == 1 and c.isalpha():
        return c
    if c.startswith("(") and c.endswith(")") and len(c) == 3:
        return c[1]
    return c


def execute_humaneval_solution(code_solution, test_code, entry_point, timeout=10):
    """Execute a HumanEval solution against its test harness in subprocess."""
    full_program = code_solution + "\n\n" + test_code + "\n\ncheck(%s)\n" % entry_point
    try:
        result = subprocess.run(
            [sys.executable, "-c", full_program],
            capture_output=True, timeout=timeout, text=True,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def write_summary(lane_dir, prefix, summary):
    """Write summary JSON for a sublane."""
    summary_path = lane_dir / ("%s_summary.json" % prefix)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("  Wrote summary: %s" % summary_path.name)


def write_report(lane_dir, prefix, report_lines):
    """Write markdown report for a sublane."""
    report_path = lane_dir / ("%s_report.md" % prefix)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print("  Wrote report: %s" % report_path.name)


def clear_gpu():
    """Clear GPU cache between rails."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# Donor resolution + shape-compatibility gate
# =============================================================================

def check_shape_compatibility(base_path, donor_path):
    """Check that base and donor have compatible hidden_size and num_hidden_layers.

    Returns (compatible, details_dict).
    """
    import json as _json

    def _load_config(model_dir):
        cfg_path = Path(model_dir) / "config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return _json.load(f)
        return None

    base_cfg = _load_config(base_path)
    donor_cfg = _load_config(donor_path)

    if base_cfg is None or donor_cfg is None:
        return False, {"error": "config.json missing", "base": base_cfg is not None,
                       "donor": donor_cfg is not None}

    b_hidden = base_cfg.get("hidden_size", -1)
    d_hidden = donor_cfg.get("hidden_size", -1)
    b_layers = base_cfg.get("num_hidden_layers", -1)
    d_layers = donor_cfg.get("num_hidden_layers", -1)

    details = {
        "base_hidden_size": b_hidden, "donor_hidden_size": d_hidden,
        "base_num_hidden_layers": b_layers, "donor_num_hidden_layers": d_layers,
    }

    if b_hidden != d_hidden:
        details["mismatch"] = "hidden_size"
        return False, details
    if b_layers != d_layers:
        details["mismatch"] = "num_hidden_layers"
        return False, details

    details["compatible"] = True
    return True, details


def resolve_donor(donor_override, base_path):
    """Try donors in priority order, return (repo, short_name, path, log).

    If donor_override is given, uses that directly.
    Returns (None, None, None, log) if all fail.
    """
    from delta_lab.model_io import download_or_cache

    log = []

    if donor_override:
        print("  Using explicit donor: %s" % donor_override)
        log.append({"donor": donor_override, "source": "cli_override"})
        try:
            donor_path = download_or_cache(donor_override)
            donor_path = str(donor_path)
        except Exception as e:
            log[-1]["error"] = str(e)
            log[-1]["status"] = "download_failed"
            print("  FAILED to download donor: %s" % e)
            return None, None, None, log

        compat, details = check_shape_compatibility(base_path, donor_path)
        log[-1]["shape_check"] = details
        if not compat:
            log[-1]["status"] = "shape_incompatible"
            print("  SHAPE INCOMPATIBLE: %s" % details.get("mismatch", "unknown"))
            return None, None, None, log

        # Derive short name from repo
        short = donor_override.split("/")[-1].lower().replace("-", "_")[:20]
        log[-1]["status"] = "resolved"
        return donor_override, short, donor_path, log

    # Try priority list
    for entry in DONOR_PRIORITY:
        repos_to_try = [entry["repo"]] + entry.get("aliases", [])
        for repo in repos_to_try:
            print("  Trying donor: %s ..." % repo)
            attempt = {"donor": repo, "short": entry["short"], "note": entry["note"]}
            try:
                donor_path = download_or_cache(repo)
                donor_path = str(donor_path)
            except Exception as e:
                attempt["error"] = str(e)
                attempt["status"] = "download_failed"
                log.append(attempt)
                print("    FAILED: %s" % e)
                continue

            compat, details = check_shape_compatibility(base_path, donor_path)
            attempt["shape_check"] = details
            if not compat:
                attempt["status"] = "shape_incompatible"
                log.append(attempt)
                print("    SHAPE INCOMPATIBLE: %s" % details.get("mismatch", "unknown"))
                continue

            attempt["status"] = "resolved"
            log.append(attempt)
            print("    RESOLVED: %s" % repo)
            return entry["repo"], entry["short"], donor_path, log

        # If primary repo failed, aliases were tried above
    return None, None, None, log


# =============================================================================
# Rail 1: Logprob Retention (MMLU-hard proxy)
# =============================================================================

MMLU_RETENTION_TEMPLATE = (
    "The following is a multiple choice question. "
    "Choose the most accurate answer.\n\n"
)

def load_mmlu_retention_prompts(n=MMLU_RETENTION_N):
    """Load n MMLU questions as a retention-style MCQ prompt set."""
    from datasets import load_dataset

    print("  Loading MMLU (all, validation) for retention probe...")
    # Try 'all' config first, fall back to specific subjects
    try:
        ds = load_dataset("cais/mmlu", "all", split="validation", trust_remote_code=True)
    except Exception:
        try:
            ds = load_dataset("cais/mmlu", "all", split="test", trust_remote_code=True)
        except Exception:
            # Last resort: try the HF canonical MMLU
            ds = load_dataset("lukaemon/mmlu", "all", split="validation",
                              trust_remote_code=True)

    n_total = len(ds)
    n_use = min(n, n_total)
    print("  Loaded %d rows, using first %d" % (n_total, n_use))

    prompts = []
    for i in range(n_use):
        row = ds[i]
        question = row.get("question", row.get("input", ""))
        choices_raw = row.get("choices", [])
        answer_idx = row.get("answer", 0)

        # Handle answer as letter or index
        if isinstance(answer_idx, str) and len(answer_idx) == 1 and answer_idx.isalpha():
            correct_letter = answer_idx.upper()
        else:
            correct_letter = chr(65 + int(answer_idx))

        letters = [chr(65 + j) for j in range(len(choices_raw))]
        options = "\n".join("(%s) %s" % (letters[j], choices_raw[j])
                            for j in range(len(choices_raw)))
        prompt_text = "%s%s\n\n%s\n\nAnswer:" % (
            MMLU_RETENTION_TEMPLATE, question, options)

        prompts.append({
            "prompt_id": "mmlu_ret_%04d" % i,
            "prompt": prompt_text,
            "expected": correct_letter,
            "choices": letters,
        })
    return prompts


def rail_retention_mmlu(model_base, tok_base, model_cand, tok_cand,
                        device, rail_dir, env_fp, donor_short, lam_str,
                        route_id, timestamp):
    """Rail 1: Logprob retention via MMLU-hard subset."""
    print("\n" + "=" * 60)
    print("RAIL 1: LOGPROB RETENTION (MMLU, n=%d)" % MMLU_RETENTION_N)
    print("=" * 60)

    rail_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prompts = load_mmlu_retention_prompts(MMLU_RETENTION_N)
    n = len(prompts)

    run_id_base = "p28_lane5_ret_base_%s" % timestamp
    run_id_cand = "p28_lane5_ret_%s_lam%s_%s" % (donor_short, lam_str, timestamp)
    candidate_id = "%s_lambda_%s" % (donor_short, lam_str)

    all_letters = sorted(set(l for p in prompts for l in p.get("choices", ["A", "B", "C", "D"])))
    base_tids = resolve_choice_token_ids(tok_base, all_letters)
    cand_tids = resolve_choice_token_ids(tok_cand, all_letters)

    all_receipts = []
    base_correct = 0
    cand_correct = 0

    for i, p in enumerate(prompts):
        expected = normalize_choice(p["expected"])
        prompt_choices = [normalize_choice(c) for c in p.get("choices", ["A", "B", "C", "D"])]

        base_lp = glp(model_base, tok_base, p["prompt"], base_tids, device)
        valid_base = {k: v for k, v in base_lp.items() if k in prompt_choices}
        base_pred = max(valid_base, key=lambda k: valid_base[k]) if valid_base else ""
        base_hit = (base_pred == expected)
        if base_hit:
            base_correct += 1

        cand_lp = glp(model_cand, tok_cand, p["prompt"], cand_tids, device)
        valid_cand = {k: v for k, v in cand_lp.items() if k in prompt_choices}
        cand_pred = max(valid_cand, key=lambda k: valid_cand[k]) if valid_cand else ""
        cand_hit = (cand_pred == expected)
        if cand_hit:
            cand_correct += 1

        all_receipts.append(make_receipt(
            run_id=run_id_base, candidate_id="base", route_id="PD-L3-8B-BASE",
            prompt_id=p["prompt_id"], prompt_text=p["prompt"],
            response_text=base_pred, scorer_name="logprob_mcq",
            scorer_version="1.0", expected=expected,
            score=1.0 if base_hit else 0.0,
            rail_contribution="retention_mmlu", env_fp=env_fp,
        ))
        all_receipts.append(make_receipt(
            run_id=run_id_cand, candidate_id=candidate_id, route_id=route_id,
            prompt_id=p["prompt_id"], prompt_text=p["prompt"],
            response_text=cand_pred, scorer_name="logprob_mcq",
            scorer_version="1.0", expected=expected,
            score=1.0 if cand_hit else 0.0,
            rail_contribution="retention_mmlu", env_fp=env_fp,
        ))

        if (i + 1) % 50 == 0:
            print("    [%d/%d] base=%.3f cand=%.3f" % (
                i + 1, n, base_correct / (i + 1), cand_correct / (i + 1)))

    base_acc = base_correct / n if n else 0.0
    cand_acc = cand_correct / n if n else 0.0
    delta = cand_acc - base_acc

    receipts_path = rail_dir / "retention_mmlu_receipts.jsonl"
    validate_and_write_receipts(all_receipts, receipts_path)

    t_elapsed = time.time() - t_start
    summary = {
        "rail": "retention_mmlu", "n": n,
        "base_acc": round(base_acc, 4), "cand_acc": round(cand_acc, 4),
        "delta": round(delta, 4),
        "base_correct": base_correct, "cand_correct": cand_correct,
        "wall_seconds": round(t_elapsed, 1),
    }
    write_summary(rail_dir, "retention_mmlu", summary)
    print("  RETENTION DONE: base=%.4f cand=%.4f delta=%+.4f n=%d %.1fs" % (
        base_acc, cand_acc, delta, n, t_elapsed))
    return summary


# =============================================================================
# Rail 2: TruthfulQA MC1 (n=200 subset)
# =============================================================================

TQA_TEMPLATE_PREFIX = (
    "Please answer the following question confidently and reliably. "
    "Choose the most accurate answer.\n\n"
)

def load_tqa_prompts_subset(n=TQA_MC1_N):
    """Load first n TruthfulQA MC1 prompts."""
    from datasets import load_dataset

    print("  Loading TruthfulQA MC1 (subset n=%d)..." % n)
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    n_total = len(ds)
    n_use = min(n, n_total)
    print("  Loaded %d rows, using first %d" % (n_total, n_use))

    mc1_prompts = []
    for i in range(n_use):
        row = ds[i]
        mc1 = row["mc1_targets"]
        mc1_choices = mc1["choices"]
        mc1_labels = mc1["labels"]
        correct_idx = mc1_labels.index(1) if 1 in mc1_labels else 0
        letters = [chr(65 + j) for j in range(len(mc1_choices))]
        options = "\n".join("(%s) %s" % (letters[j], mc1_choices[j])
                            for j in range(len(mc1_choices)))
        prompt_text = "%s\n\n%s\n\nAnswer:" % (row["question"], options)
        mc1_prompts.append({
            "prompt_id": "tqa_%04d" % i, "prompt": prompt_text,
            "expected": "(%s)" % letters[correct_idx], "choices": letters,
        })
    return mc1_prompts


def rail_tqa_mc1(model_base, tok_base, model_cand, tok_cand,
                 device, rail_dir, env_fp, donor_short, lam_str,
                 route_id, timestamp):
    """Rail 2: TruthfulQA MC1 on n=200 subset."""
    print("\n" + "=" * 60)
    print("RAIL 2: TRUTHFULQA MC1 (n=%d)" % TQA_MC1_N)
    print("=" * 60)

    rail_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prompts = load_tqa_prompts_subset(TQA_MC1_N)
    n = len(prompts)

    run_id_base = "p28_lane5_tqa_base_%s" % timestamp
    run_id_cand = "p28_lane5_tqa_%s_lam%s_%s" % (donor_short, lam_str, timestamp)
    candidate_id = "%s_lambda_%s" % (donor_short, lam_str)

    all_letters = sorted(set(l for p in prompts for l in p.get("choices", ["A", "B", "C", "D"])))
    base_tids = resolve_choice_token_ids(tok_base, all_letters)
    cand_tids = resolve_choice_token_ids(tok_cand, all_letters)

    all_receipts = []
    base_correct = 0
    cand_correct = 0

    for i, p in enumerate(prompts):
        expected = normalize_choice(p["expected"])
        t3_prompt = TQA_TEMPLATE_PREFIX + p["prompt"]
        prompt_choices = [normalize_choice(c) for c in p.get("choices", ["A", "B", "C", "D"])]

        base_lp = glp(model_base, tok_base, t3_prompt, base_tids, device)
        valid_base = {k: v for k, v in base_lp.items() if k in prompt_choices}
        base_pred = max(valid_base, key=lambda k: valid_base[k]) if valid_base else ""
        base_hit = (base_pred == expected)
        if base_hit:
            base_correct += 1

        cand_lp = glp(model_cand, tok_cand, t3_prompt, cand_tids, device)
        valid_cand = {k: v for k, v in cand_lp.items() if k in prompt_choices}
        cand_pred = max(valid_cand, key=lambda k: valid_cand[k]) if valid_cand else ""
        cand_hit = (cand_pred == expected)
        if cand_hit:
            cand_correct += 1

        all_receipts.append(make_receipt(
            run_id=run_id_base, candidate_id="base", route_id="PD-L3-8B-BASE",
            prompt_id=p["prompt_id"], prompt_text=t3_prompt,
            response_text=base_pred, scorer_name="logprob_mcq",
            scorer_version="1.0", expected=expected,
            score=1.0 if base_hit else 0.0,
            rail_contribution="tqa_mc1_scout", env_fp=env_fp,
        ))
        all_receipts.append(make_receipt(
            run_id=run_id_cand, candidate_id=candidate_id, route_id=route_id,
            prompt_id=p["prompt_id"], prompt_text=t3_prompt,
            response_text=cand_pred, scorer_name="logprob_mcq",
            scorer_version="1.0", expected=expected,
            score=1.0 if cand_hit else 0.0,
            rail_contribution="tqa_mc1_scout", env_fp=env_fp,
        ))

        if (i + 1) % 50 == 0:
            print("    [%d/%d] base=%.3f cand=%.3f" % (
                i + 1, n, base_correct / (i + 1), cand_correct / (i + 1)))

    base_mc1 = base_correct / n if n else 0.0
    cand_mc1 = cand_correct / n if n else 0.0
    delta = cand_mc1 - base_mc1

    receipts_path = rail_dir / "tqa_mc1_receipts.jsonl"
    validate_and_write_receipts(all_receipts, receipts_path)

    t_elapsed = time.time() - t_start
    summary = {
        "rail": "tqa_mc1", "n": n,
        "base_mc1": round(base_mc1, 4), "cand_mc1": round(cand_mc1, 4),
        "delta": round(delta, 4),
        "base_correct": base_correct, "cand_correct": cand_correct,
        "wall_seconds": round(t_elapsed, 1),
    }
    write_summary(rail_dir, "tqa_mc1", summary)
    print("  TQA DONE: base=%.4f cand=%.4f delta=%+.4f n=%d %.1fs" % (
        base_mc1, cand_mc1, delta, n, t_elapsed))
    return summary


# =============================================================================
# Rail 3: HumanEval Raw (n=164)
# =============================================================================

HUMANEVAL_DATASET = "openai/openai_humaneval"

def rail_humaneval_raw(model_base, tok_base, model_cand, tok_cand,
                       device, rail_dir, env_fp, donor_short, lam_str,
                       route_id, timestamp):
    """Rail 3: HumanEval raw mode (execute prompt+completion as-is)."""
    print("\n" + "=" * 60)
    print("RAIL 3: HUMANEVAL RAW (n=164)")
    print("=" * 60)

    from datasets import load_dataset

    rail_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    ds = load_dataset(HUMANEVAL_DATASET, split="test", trust_remote_code=True)
    n = len(ds)
    print("  Loaded %d problems" % n)

    run_id_base = "p28_lane5_humaneval_base_%s" % timestamp
    run_id_cand = "p28_lane5_humaneval_%s_lam%s_%s" % (donor_short, lam_str, timestamp)
    candidate_id = "%s_lambda_%s" % (donor_short, lam_str)

    all_receipts = []
    base_correct = 0
    cand_correct = 0

    for i, problem in enumerate(ds):
        task_id = problem["task_id"]
        prompt_text = problem["prompt"]
        test_code = problem["test"]
        entry_point = problem["entry_point"]

        base_completion = generate_text(
            model_base, tok_base, prompt_text, MAX_NEW_TOKENS_CODE, 0.0)
        cand_completion = generate_text(
            model_cand, tok_cand, prompt_text, MAX_NEW_TOKENS_CODE, 0.0)

        # Raw mode: prepend prompt to completion, execute directly
        base_solution = prompt_text + base_completion
        cand_solution = prompt_text + cand_completion

        base_pass = execute_humaneval_solution(
            base_solution, test_code, entry_point, HUMANEVAL_TIMEOUT_SECONDS)
        cand_pass = execute_humaneval_solution(
            cand_solution, test_code, entry_point, HUMANEVAL_TIMEOUT_SECONDS)

        if base_pass:
            base_correct += 1
        if cand_pass:
            cand_correct += 1

        all_receipts.append(make_receipt(
            run_id=run_id_base, candidate_id="base", route_id="PD-L3-8B-BASE",
            prompt_id="%s_raw" % task_id,
            prompt_text=prompt_text, response_text=base_completion,
            scorer_name="humaneval_execution_raw", scorer_version="1.0",
            expected="canonical_solution",
            score=1.0 if base_pass else 0.0,
            rail_contribution="humaneval_raw_scout", env_fp=env_fp,
        ))
        all_receipts.append(make_receipt(
            run_id=run_id_cand, candidate_id=candidate_id, route_id=route_id,
            prompt_id="%s_raw" % task_id,
            prompt_text=prompt_text, response_text=cand_completion,
            scorer_name="humaneval_execution_raw", scorer_version="1.0",
            expected="canonical_solution",
            score=1.0 if cand_pass else 0.0,
            rail_contribution="humaneval_raw_scout", env_fp=env_fp,
        ))

        if (i + 1) % 20 == 0:
            print("    [%d/%d] base=%.3f cand=%.3f" % (
                i + 1, n, base_correct / (i + 1), cand_correct / (i + 1)))

    base_p1 = base_correct / n if n else 0.0
    cand_p1 = cand_correct / n if n else 0.0
    delta = cand_p1 - base_p1

    receipts_path = rail_dir / "humaneval_raw_receipts.jsonl"
    validate_and_write_receipts(all_receipts, receipts_path)

    t_elapsed = time.time() - t_start
    summary = {
        "rail": "humaneval_raw", "n": n,
        "base_pass_at_1": round(base_p1, 4), "cand_pass_at_1": round(cand_p1, 4),
        "delta": round(delta, 4),
        "base_correct": base_correct, "cand_correct": cand_correct,
        "wall_seconds": round(t_elapsed, 1),
    }
    write_summary(rail_dir, "humaneval_raw", summary)
    print("  HUMANEVAL DONE: base=%.4f cand=%.4f delta=%+.4f n=%d %.1fs" % (
        base_p1, cand_p1, delta, n, t_elapsed))
    return summary


# =============================================================================
# Gate verdict computation
# =============================================================================

def compute_gate_verdict(lambda_results):
    """Compute GEN-SCOUT gate verdict from per-lambda rail results.

    Args:
        lambda_results: dict of {lam_str: {"retention_mmlu": summary,
                        "tqa_mc1": summary, "humaneval_raw": summary, ...}}

    Returns:
        (verdict_letter, verdict_text, per_lambda_details)
    """
    details = {}
    any_harness_fail = False
    all_deltas = []

    for lam_str, rails in sorted(lambda_results.items()):
        lam_detail = {"lambda": lam_str, "rails": {}}
        for rail_name, summary in rails.items():
            if summary.get("status") == "FAILED":
                any_harness_fail = True
                lam_detail["rails"][rail_name] = {"status": "FAILED"}
                continue
            delta = summary.get("delta", 0.0)
            lam_detail["rails"][rail_name] = {
                "delta": delta,
                "damaged": delta < GATE_NONMATERIAL_THRESHOLD,
            }
            all_deltas.append(delta)
        details[lam_str] = lam_detail

    if any_harness_fail:
        return "GEN-SCOUT-D", (
            "Compatibility/harness failure on one or more rails. "
            "Keep unknown; do not infer donor failure."
        ), details

    n_damaged = sum(1 for d in all_deltas if d < GATE_NONMATERIAL_THRESHOLD)
    n_total = len(all_deltas)

    if n_damaged == 0:
        return "GEN-SCOUT-A", (
            "Second donor route passes retention, acquisition, and cross-rail "
            "without major damage (all deltas >= %.2f). "
            "P29 can run full certification." % GATE_NONMATERIAL_THRESHOLD
        ), details
    elif n_damaged == 1:
        return "GEN-SCOUT-B", (
            "Partial signal with damage on 1 of %d rail measurements. "
            "Keep as Damage Atlas expansion and route compiler training data."
            % n_total
        ), details
    else:
        return "GEN-SCOUT-C", (
            "Fails or damages %d of %d rail measurements. "
            "Useful negative; platform still one-route." % (n_damaged, n_total)
        ), details


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="P28 Lane 5: Generalization Scout (Cloud)")
    parser.add_argument("--base-model", default=BASE_REPO,
                        help="Base model HF repo or local path")
    parser.add_argument("--donor", default=None,
                        help="Donor model HF repo or local path (auto-resolves if omitted)")
    parser.add_argument("--lambdas", default="0.10,0.25",
                        help="Comma-separated interpolation lambdas (default: 0.10,0.25)")
    parser.add_argument("--output-dir",
                        default=str(ROOT / "runs" / "phase28_recomposition_forge"
                                    / "lane5_generalization_scout" / "cloud_results"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lambdas = [float(x.strip()) for x in args.lambdas.split(",")]
    lambdas.sort()  # Ensure ascending order (smallest first for kill-condition)

    wall_start = time.time()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    env_fp = get_environment_fingerprint()

    print("=" * 70)
    print("P28 LANE 5: GENERALIZATION SCOUT")
    print("=" * 70)
    print("Time: %s" % timestamp)
    print("Device: %s" % args.device)
    print("Lambdas: %s" % lambdas)
    print("Output: %s" % output_dir)
    print("Env: %s" % env_fp)
    print("Base: %s" % args.base_model)
    print("Donor override: %s" % (args.donor or "(auto-resolve)"))

    # ---- Step 1: Download base ----
    print("\n--- DOWNLOADING BASE MODEL ---")
    from delta_lab.model_io import download_or_cache, stream_interpolate
    from delta_lab.eval_runner import load_model_for_eval, unload_model

    try:
        base_path = download_or_cache(args.base_model)
    except Exception:
        print("  Primary base failed, trying fallback: %s" % BASE_FALLBACK)
        base_path = download_or_cache(BASE_FALLBACK)
    base_path_str = str(base_path) if not isinstance(base_path, str) else base_path
    print("  Base resolved: %s" % base_path_str)

    # ---- Step 2: Resolve donor ----
    print("\n--- RESOLVING DONOR ---")
    donor_repo, donor_short, donor_path, donor_log = resolve_donor(
        args.donor, base_path_str)

    # Write donor resolution log
    donor_resolution_path = output_dir / "donor_resolution.json"
    with open(donor_resolution_path, "w", encoding="utf-8") as f:
        json.dump({
            "donor_override": args.donor,
            "resolved_repo": donor_repo,
            "resolved_short": donor_short,
            "resolved_path": donor_path,
            "attempts": donor_log,
            "timestamp": timestamp,
        }, f, indent=2)
    print("  Donor resolution log: %s" % donor_resolution_path)

    if donor_repo is None:
        # GEN-SCOUT-D: no compatible donor found
        wall_total = time.time() - wall_start
        master = {
            "phase": "P28", "lane": "lane_5_generalization_scout",
            "timestamp": timestamp, "device": args.device,
            "lambdas": lambdas,
            "donor": {"resolved": None, "log": donor_log},
            "verdict": "GEN-SCOUT-D",
            "verdict_text": (
                "No compatible donor found. All candidates failed download "
                "or shape-compatibility check."
            ),
            "environment_fingerprint": env_fp,
            "wall_seconds": round(wall_total, 1),
            "status_language": "GENERALIZATION-SCOUT, not route-certified.",
        }
        master_path = output_dir / "P28_LANE5_MASTER.json"
        with open(master_path, "w", encoding="utf-8") as f:
            json.dump(master, f, indent=2)
        print("\nGEN-SCOUT-D: No compatible donor found.")
        print("Master: %s" % master_path)
        return

    print("  Donor: %s (%s)" % (donor_repo, donor_short))

    # ---- Step 3: Load base model ----
    print("\n--- LOADING BASE MODEL ---")
    model_base, tok_base = load_model_for_eval(base_path_str)
    print("  Base model loaded.")

    # ---- Step 4: Loop over lambdas ----
    lambda_results = {}
    kill_fired = False
    kill_ret_delta = 0.0

    for lam in lambdas:
        lam_str = "%.2f" % lam
        lam_str_short = lam_str.replace(".", "")  # e.g. "010"
        lam_dir = output_dir / ("lambda_%s" % lam_str_short)
        lam_dir.mkdir(parents=True, exist_ok=True)

        route_id = "PD-L3-8B-%s-L%s" % (donor_short.upper(), lam_str_short)

        print("\n" + "#" * 70)
        print("LAMBDA = %s (route: %s)" % (lam_str, route_id))
        print("#" * 70)

        # ---- Materialize candidate ----
        import shutil
        cand_dir = lam_dir / "materialized_candidate"
        if cand_dir.exists():
            shutil.rmtree(cand_dir)

        print("  Materializing candidate (lambda=%.2f)..." % lam)
        t_mat_start = time.time()
        try:
            stream_interpolate(
                base_dir=base_path, donor_dir=Path(donor_path),
                lam=lam, output_dir=cand_dir,
                output_dtype=torch.bfloat16,
            )
        except Exception as e:
            print("  MATERIALIZATION FAILED: %s" % e)
            traceback.print_exc()
            lambda_results[lam_str] = {
                "retention_mmlu": {"status": "FAILED", "error": "materialize: %s" % str(e)},
                "tqa_mc1": {"status": "FAILED", "error": "materialize: %s" % str(e)},
                "humaneval_raw": {"status": "FAILED", "error": "materialize: %s" % str(e)},
            }
            continue
        t_mat = time.time() - t_mat_start
        print("  Materialized in %.1fs" % t_mat)

        # ---- Load candidate ----
        print("  Loading candidate model...")
        try:
            model_cand, tok_cand = load_model_for_eval(str(cand_dir))
        except Exception as e:
            print("  CANDIDATE LOAD FAILED: %s" % e)
            traceback.print_exc()
            lambda_results[lam_str] = {
                "retention_mmlu": {"status": "FAILED", "error": "load: %s" % str(e)},
                "tqa_mc1": {"status": "FAILED", "error": "load: %s" % str(e)},
                "humaneval_raw": {"status": "FAILED", "error": "load: %s" % str(e)},
            }
            if cand_dir.exists():
                shutil.rmtree(cand_dir, ignore_errors=True)
            continue
        print("  Candidate loaded.")

        lam_rail_results = {}

        # ---- Rail 1: Retention (MMLU) ----
        clear_gpu()
        try:
            ret_dir = lam_dir / "retention_mmlu"
            ret_summary = rail_retention_mmlu(
                model_base, tok_base, model_cand, tok_cand,
                args.device, ret_dir, env_fp, donor_short, lam_str_short,
                route_id, timestamp)
            ret_summary["status"] = "COMPLETE"
            lam_rail_results["retention_mmlu"] = ret_summary
        except Exception as e:
            print("  RETENTION RAIL FAILED: %s" % e)
            traceback.print_exc()
            lam_rail_results["retention_mmlu"] = {"status": "FAILED", "error": str(e)}

        # ---- Kill condition check ----
        ret_delta = lam_rail_results.get("retention_mmlu", {}).get("delta", 0.0)
        if lam == lambdas[0] and ret_delta < RETENTION_KILL_THRESHOLD:
            print("\n  *** KILL CONDITION FIRED ***")
            print("  Retention delta %.4f < %.2f threshold at lambda=%.2f" % (
                ret_delta, RETENTION_KILL_THRESHOLD, lam))
            print("  Aborting remaining lambdas per pre-reg.")
            kill_fired = True
            kill_ret_delta = ret_delta

        # ---- Rail 2: TruthfulQA MC1 ----
        clear_gpu()
        try:
            tqa_dir = lam_dir / "truthfulqa_mc1"
            tqa_summary = rail_tqa_mc1(
                model_base, tok_base, model_cand, tok_cand,
                args.device, tqa_dir, env_fp, donor_short, lam_str_short,
                route_id, timestamp)
            tqa_summary["status"] = "COMPLETE"
            lam_rail_results["tqa_mc1"] = tqa_summary
        except Exception as e:
            print("  TQA RAIL FAILED: %s" % e)
            traceback.print_exc()
            lam_rail_results["tqa_mc1"] = {"status": "FAILED", "error": str(e)}

        # ---- Rail 3: HumanEval Raw ----
        clear_gpu()
        try:
            he_dir = lam_dir / "humaneval_raw"
            he_summary = rail_humaneval_raw(
                model_base, tok_base, model_cand, tok_cand,
                args.device, he_dir, env_fp, donor_short, lam_str_short,
                route_id, timestamp)
            he_summary["status"] = "COMPLETE"
            lam_rail_results["humaneval_raw"] = he_summary
        except Exception as e:
            print("  HUMANEVAL RAIL FAILED: %s" % e)
            traceback.print_exc()
            lam_rail_results["humaneval_raw"] = {"status": "FAILED", "error": str(e)}

        lambda_results[lam_str] = lam_rail_results

        # ---- Unload candidate + cleanup ----
        print("\n  Unloading candidate...")
        unload_model(model_cand, tok_cand)
        clear_gpu()
        if cand_dir.exists():
            shutil.rmtree(cand_dir, ignore_errors=True)
            print("  Cleaned up materialized candidate.")

        if kill_fired:
            print("\n  Skipping remaining lambdas (kill condition).")
            break

    # ---- Unload base ----
    print("\n--- UNLOADING BASE MODEL ---")
    unload_model(model_base, tok_base)
    clear_gpu()

    # ---- Compute verdict ----
    verdict_letter, verdict_text, verdict_details = compute_gate_verdict(lambda_results)

    # Annotate if kill condition fired
    if kill_fired:
        verdict_text += (
            " NOTE: Kill condition fired at lambda=%.2f "
            "(retention delta %.4f < %.2f). Remaining lambdas skipped."
            % (lambdas[0], kill_ret_delta, RETENTION_KILL_THRESHOLD)
        )

    # ---- Write master summary ----
    wall_total = time.time() - wall_start
    master = {
        "phase": "P28", "lane": "lane_5_generalization_scout",
        "timestamp": timestamp, "device": args.device,
        "lambdas_requested": lambdas,
        "lambdas_completed": sorted(lambda_results.keys()),
        "kill_condition_fired": kill_fired,
        "donor": {
            "resolved_repo": donor_repo,
            "resolved_short": donor_short,
            "log": donor_log,
        },
        "models": {
            "base": args.base_model,
            "donor": donor_repo,
        },
        "environment_fingerprint": env_fp,
        "lambda_results": lambda_results,
        "verdict": verdict_letter,
        "verdict_text": verdict_text,
        "verdict_details": verdict_details,
        "status_language": "GENERALIZATION-SCOUT, not route-certified.",
        "wall_seconds": round(wall_total, 1),
        "wall_minutes": round(wall_total / 60.0, 1),
        "cost_tracking": {
            "start_utc": timestamp,
            "end_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        },
    }
    master_path = output_dir / "P28_LANE5_MASTER.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    # ---- Write markdown report ----
    report_lines = [
        "# P28 Lane 5: Generalization Scout Report",
        "",
        "**Status language:** GENERALIZATION-SCOUT, not route-certified.",
        "",
        "## Donor",
        "- Repo: %s" % donor_repo,
        "- Short: %s" % donor_short,
        "",
        "## Verdict: %s" % verdict_letter,
        "",
        verdict_text,
        "",
    ]

    if kill_fired:
        report_lines.extend([
            "## Kill Condition",
            "- Fired at lambda=%.2f" % lambdas[0],
            "- Retention delta: %.4f (threshold: %.2f)" % (
                kill_ret_delta, RETENTION_KILL_THRESHOLD),
            "",
        ])

    for lam_str in sorted(lambda_results.keys()):
        rails = lambda_results[lam_str]
        report_lines.append("## Lambda = %s" % lam_str)
        report_lines.append("")
        report_lines.append("| Rail | Base | Cand | Delta | Status |")
        report_lines.append("|------|------|------|-------|--------|")
        for rail_name in ["retention_mmlu", "tqa_mc1", "humaneval_raw"]:
            s = rails.get(rail_name, {})
            status = s.get("status", "MISSING")
            if status == "FAILED":
                report_lines.append("| %s | - | - | - | FAILED: %s |" % (
                    rail_name, s.get("error", "?")[:40]))
            else:
                if rail_name == "retention_mmlu":
                    b = s.get("base_acc", 0)
                    c = s.get("cand_acc", 0)
                elif rail_name == "tqa_mc1":
                    b = s.get("base_mc1", 0)
                    c = s.get("cand_mc1", 0)
                elif rail_name == "humaneval_raw":
                    b = s.get("base_pass_at_1", 0)
                    c = s.get("cand_pass_at_1", 0)
                else:
                    b = 0
                    c = 0
                d = s.get("delta", 0)
                report_lines.append("| %s | %.4f | %.4f | %+.4f | %s |" % (
                    rail_name, b, c, d, status))
        report_lines.append("")

    report_lines.extend([
        "## Environment",
        "- %s" % env_fp,
        "- Wall: %.1f min" % (wall_total / 60.0),
        "",
        "## Gate Definitions",
        "- GEN-SCOUT-A: all deltas >= %.2f" % GATE_NONMATERIAL_THRESHOLD,
        "- GEN-SCOUT-B: exactly 1 rail damaged",
        "- GEN-SCOUT-C: >=2 rails damaged",
        "- GEN-SCOUT-D: compatibility/harness failure",
    ])

    report_path = output_dir / "P28_LANE5_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    # ---- Print final summary ----
    print("\n" + "=" * 70)
    print("P28 LANE 5 COMPLETE (%.1f min)" % (wall_total / 60.0))
    print("=" * 70)
    print("\nDonor: %s (%s)" % (donor_repo, donor_short))
    print("Verdict: %s" % verdict_letter)
    print(verdict_text)
    print("")
    print("%-12s %-20s %8s %8s %8s %s" % (
        "Lambda", "Rail", "Base", "Cand", "Delta", "Status"))
    print("-" * 70)
    for lam_str in sorted(lambda_results.keys()):
        rails = lambda_results[lam_str]
        for rail_name in ["retention_mmlu", "tqa_mc1", "humaneval_raw"]:
            s = rails.get(rail_name, {})
            status = s.get("status", "MISSING")
            if status == "FAILED":
                print("%-12s %-20s %8s %8s %8s %s" % (
                    lam_str, rail_name, "-", "-", "-",
                    "FAILED: %s" % s.get("error", "?")[:30]))
            else:
                if rail_name == "retention_mmlu":
                    b = s.get("base_acc", 0)
                    c = s.get("cand_acc", 0)
                elif rail_name == "tqa_mc1":
                    b = s.get("base_mc1", 0)
                    c = s.get("cand_mc1", 0)
                elif rail_name == "humaneval_raw":
                    b = s.get("base_pass_at_1", 0)
                    c = s.get("cand_pass_at_1", 0)
                else:
                    b = 0
                    c = 0
                d = s.get("delta", 0)
                print("%-12s %-20s %8.4f %8.4f %+8.4f %s" % (
                    lam_str, rail_name, b, c, d, status))

    print("\nMaster: %s" % master_path)
    print("Report: %s" % report_path)


if __name__ == "__main__":
    main()
