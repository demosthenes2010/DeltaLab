#!/usr/bin/env python3
"""P28 Lane 5: Generalization Scout Completion -- Missing Rails.

Runs the two pre-registered rails that were NOT covered by the original
Lane 5 scout (p28_lane5_scout.py):

  4. Transfer-Hard numeric (MMLU math/science subjects, logprob-MCQ, n>=100)
  5. IFEval structural constraints (n>=100, constraint satisfaction scoring)

These complete the minimum rail set from P28_GENERALIZATION_SCOUT_PRE_REG.md
so a definitive GEN-SCOUT verdict can be assigned.

Usage:
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p28_lane5_completion.py \\
        --base-model unsloth/Meta-Llama-3.1-8B-Instruct \\
        --donor allenai/Llama-3.1-Tulu-3-8B \\
        --lambdas 0.10,0.25 \\
        --output-dir /workspace/p28_lane5_results_completion \\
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

DEFAULT_LAMBDAS = [0.10, 0.25]

# Map donor repos to their canonical short names (must match
# p28_lane5_scout.py's DONOR_PRIORITY entries for receipt consistency).
DONOR_SHORT_MAP = {
    "allenai/Llama-3.1-Tulu-3-8B": "tulu3",
    "allenai/tulu-3-8b": "tulu3",
    "nvidia/Nemotron-Mini-4B-Instruct": "nemotron_mini_4b",
    "nvidia/OpenMath2-Llama3.1-8B": "om2",
}


def resolve_donor_short(donor_repo):
    """Resolve canonical short name for a donor, matching the original scout."""
    if donor_repo in DONOR_SHORT_MAP:
        return DONOR_SHORT_MAP[donor_repo]
    return donor_repo.split("/")[-1].lower().replace("-", "_")[:20]

# Transfer-Hard: MMLU math/science subjects
TRANSFER_HARD_SUBJECTS = [
    "abstract_algebra",
    "college_mathematics",
    "elementary_mathematics",
    "high_school_mathematics",
    "high_school_statistics",
    "college_physics",
    "conceptual_physics",
    "high_school_physics",
    "astronomy",
    "college_chemistry",
    "high_school_chemistry",
]

TRANSFER_HARD_N = 120  # Target n>=100, use 120 for margin
IFEVAL_N = 150          # Pre-reg requires n>=100; use 150 of ~541

GENERATION_TEMPERATURE = 0.0
MAX_NEW_TOKENS_IFEVAL = 512

# Gate thresholds (same as original scout)
GATE_NONMATERIAL_THRESHOLD = -0.03


# =============================================================================
# Environment fingerprint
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
# Shared helpers (same as p28_lane5_scout.py)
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
    """Validate all receipts, then write as JSONL. Aborts on any invalid."""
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


def write_summary(lane_dir, prefix, summary):
    """Write summary JSON for a sublane."""
    summary_path = lane_dir / ("%s_summary.json" % prefix)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("  Wrote summary: %s" % summary_path.name)


def clear_gpu():
    """Clear GPU cache between rails."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# IFEval constraint mapping: HF instruction_id -> structural_constraints spec
# =============================================================================

def _map_ifeval_constraint(instruction_id, kwargs):
    """Map a single IFEval instruction_id + kwargs to structural_constraints spec.

    Returns (constraint_type, spec_dict) or None if the constraint family
    is not supported by our scorer.
    """
    parts = instruction_id.split(":")
    family = parts[0] if parts else ""
    sub = parts[1] if len(parts) > 1 else ""

    if family == "length_constraints":
        if sub in ("number_words", "number_words_at_least"):
            lo = kwargs.get("min_num_words", kwargs.get("num_words", 0))
            hi = kwargs.get("max_num_words", kwargs.get("num_words", 999999))
            if "num_words" in kwargs and "relation" in kwargs:
                rel = kwargs["relation"]
                nw = kwargs["num_words"]
                if rel == "at least":
                    lo = nw
                    hi = 999999
                elif rel == "at most":
                    lo = 0
                    hi = nw
                elif rel == "less than":
                    lo = 0
                    hi = nw - 1
                else:
                    lo = nw
                    hi = nw
            return "word_count_range", {"min_words": lo, "max_words": hi}
        if sub == "number_sentences":
            n = kwargs.get("num_sentences", 1)
            rel = kwargs.get("relation", "")
            if rel == "at least":
                # Use word_count_range-style bounds via sentence_count_range
                return "sentence_count_range", {
                    "min_sentences": n, "max_sentences": 999999}
            elif rel == "at most":
                return "sentence_count_range", {
                    "min_sentences": 0, "max_sentences": n}
            else:
                return "sentence_count", {"exact_count": n}
        if sub == "number_paragraphs":
            n = kwargs.get("num_paragraphs", 1)
            return "paragraph_count", {"exact_count": n}
        return None

    if family == "detectable_format":
        if sub == "number_bullet_points":
            n = kwargs.get("num_bullets", 1)
            return "bullet_count", {"exact_count": n}
        if sub == "json_format":
            return "json_keys", {"required_keys": []}
        if sub == "number_highlighted_sections":
            n = kwargs.get("num_highlights", 1)
            return "highlighted_sections", {"exact_count": n}
        if sub == "title":
            return "has_title", {}
        return None

    if family == "keywords":
        if sub == "forbidden_words":
            words = kwargs.get("forbidden_words", [])
            return "forbidden_word", {"forbidden_words": words}
        if sub == "existence":
            words = kwargs.get("keywords", [])
            return "keyword_existence", {"required_keywords": words}
        if sub == "frequency":
            kw = kwargs.get("keyword", "")
            freq = kwargs.get("frequency", 1)
            rel = kwargs.get("relation", "at least")
            return "keyword_frequency", {
                "keyword": kw, "frequency": freq, "relation": rel}
        if sub == "letter_frequency":
            letter = kwargs.get("letter", "")
            freq = kwargs.get("let_frequency", 1)
            rel = kwargs.get("let_relation", "at least")
            return "letter_frequency", {
                "letter": letter, "frequency": freq, "relation": rel}
        return None

    if family == "startend":
        if sub == "end_checker":
            ew = kwargs.get("end_phrase", "")
            return "start_end", {"end_word": ew}
        return None

    if family == "change_case":
        if sub == "english_lowercase":
            return "case", {"target": "lowercase"}
        if sub == "english_uppercase":
            return "case", {"target": "uppercase"}
        if sub == "english_capital":
            return "case", {"target": "title"}
        return None

    if family == "punctuation":
        if sub == "no_comma":
            return "no_comma", {}
        return None

    if family == "detectable_content":
        if sub == "number_placeholders":
            n = kwargs.get("num_placeholders", 1)
            return "placeholder_count", {"exact_count": n}
        if sub == "postscript":
            ps = kwargs.get("postscript_marker", "P.S.")
            return "has_postscript", {"marker": ps}
        return None

    # combination constraints are multi-part; handled at prompt level
    return None


def build_ifeval_constraint_spec(instruction_id, kwargs):
    """Build a JSON-encoded constraint spec for score_structural_constraints.

    Returns (spec_json_string, is_supported) where is_supported is False
    if the constraint family could not be mapped.
    """
    result = _map_ifeval_constraint(instruction_id, kwargs)
    if result is None:
        return json.dumps({"constraint_type": "unsupported",
                           "original_id": instruction_id}), False
    constraint_type, spec_dict = result
    spec_dict["constraint_type"] = constraint_type
    spec_dict["original_id"] = instruction_id
    return json.dumps(spec_dict), True


# =============================================================================
# Rail 4: Transfer-Hard Numeric (MMLU math/science subjects)
# =============================================================================

TRANSFER_HARD_TEMPLATE = (
    "The following is a multiple choice question about a math or science topic. "
    "Choose the most accurate answer.\n\n"
)


def load_transfer_hard_prompts(n=TRANSFER_HARD_N):
    """Load n MMLU math/science questions for Transfer-Hard numeric rail.

    Uses per-subject loading from cais/mmlu to avoid overlap with
    the retention_mmlu rail (which used 'all' config, first 200 rows).
    """
    from datasets import load_dataset

    print("  Loading MMLU math/science subjects for Transfer-Hard...")
    all_rows = []

    for subject in TRANSFER_HARD_SUBJECTS:
        try:
            try:
                ds = load_dataset("cais/mmlu", subject, split="validation",
                                  trust_remote_code=True)
            except Exception:
                ds = load_dataset("cais/mmlu", subject, split="test",
                                  trust_remote_code=True)

            for row in ds:
                all_rows.append((subject, row))
            print("    %s: %d rows" % (subject, len(ds)))
        except Exception as e:
            print("    %s: FAILED (%s)" % (subject, e))

    print("  Total math/science rows: %d" % len(all_rows))
    n_use = min(n, len(all_rows))

    prompts = []
    for i in range(n_use):
        subject, row = all_rows[i]
        question = row.get("question", row.get("input", ""))
        choices_raw = row.get("choices", [])
        answer_idx = row.get("answer", 0)

        if isinstance(answer_idx, str) and len(answer_idx) == 1 and answer_idx.isalpha():
            correct_letter = answer_idx.upper()
        else:
            correct_letter = chr(65 + int(answer_idx))

        letters = [chr(65 + j) for j in range(len(choices_raw))]
        options = "\n".join("(%s) %s" % (letters[j], choices_raw[j])
                            for j in range(len(choices_raw)))
        prompt_text = "%s%s\n\n%s\n\nAnswer:" % (
            TRANSFER_HARD_TEMPLATE, question, options)

        prompts.append({
            "prompt_id": "th_%s_%04d" % (subject[:8], i),
            "prompt": prompt_text,
            "expected": correct_letter,
            "choices": letters,
            "subject": subject,
        })

    print("  Using %d Transfer-Hard prompts across %d subjects" % (
        len(prompts), len(set(p["subject"] for p in prompts))))
    return prompts


def rail_transfer_hard_numeric(model_base, tok_base, model_cand, tok_cand,
                                device, rail_dir, env_fp, donor_short, lam_str,
                                route_id, timestamp):
    """Rail 4: Transfer-Hard numeric via MMLU math/science logprob-MCQ."""
    print("\n" + "=" * 60)
    print("RAIL 4: TRANSFER-HARD NUMERIC (MMLU math/sci, n>=%d)" % TRANSFER_HARD_N)
    print("=" * 60)

    rail_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prompts = load_transfer_hard_prompts(TRANSFER_HARD_N)
    n = len(prompts)
    if n < 100:
        print("  WARNING: Only %d prompts loaded (pre-reg requires >=100)" % n)

    run_id_base = "p28_lane5_th_base_%s" % timestamp
    run_id_cand = "p28_lane5_th_%s_lam%s_%s" % (donor_short, lam_str, timestamp)
    candidate_id = "%s_lambda_%s" % (donor_short, lam_str)

    all_letters = sorted(set(
        l for p in prompts for l in p.get("choices", ["A", "B", "C", "D"])))
    base_tids = resolve_choice_token_ids(tok_base, all_letters)
    cand_tids = resolve_choice_token_ids(tok_cand, all_letters)

    all_receipts = []
    base_correct = 0
    cand_correct = 0

    for i, p in enumerate(prompts):
        expected = normalize_choice(p["expected"])
        prompt_choices = [normalize_choice(c)
                          for c in p.get("choices", ["A", "B", "C", "D"])]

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
            rail_contribution="transfer_hard_numeric", env_fp=env_fp,
        ))
        all_receipts.append(make_receipt(
            run_id=run_id_cand, candidate_id=candidate_id, route_id=route_id,
            prompt_id=p["prompt_id"], prompt_text=p["prompt"],
            response_text=cand_pred, scorer_name="logprob_mcq",
            scorer_version="1.0", expected=expected,
            score=1.0 if cand_hit else 0.0,
            rail_contribution="transfer_hard_numeric", env_fp=env_fp,
        ))

        if (i + 1) % 50 == 0:
            print("    [%d/%d] base=%.3f cand=%.3f" % (
                i + 1, n, base_correct / (i + 1), cand_correct / (i + 1)))

    base_acc = base_correct / n if n else 0.0
    cand_acc = cand_correct / n if n else 0.0
    delta = cand_acc - base_acc

    receipts_path = rail_dir / "transfer_hard_numeric_receipts.jsonl"
    validate_and_write_receipts(all_receipts, receipts_path)

    t_elapsed = time.time() - t_start

    subject_stats = {}
    for p in prompts:
        s = p["subject"]
        if s not in subject_stats:
            subject_stats[s] = {"n": 0}
        subject_stats[s]["n"] += 1

    summary = {
        "rail": "transfer_hard_numeric", "n": n,
        "base_acc": round(base_acc, 4), "cand_acc": round(cand_acc, 4),
        "delta": round(delta, 4),
        "base_correct": base_correct, "cand_correct": cand_correct,
        "subjects_used": sorted(subject_stats.keys()),
        "subject_counts": subject_stats,
        "wall_seconds": round(t_elapsed, 1),
    }
    write_summary(rail_dir, "transfer_hard_numeric", summary)
    print("  TRANSFER-HARD DONE: base=%.4f cand=%.4f delta=%+.4f n=%d %.1fs" % (
        base_acc, cand_acc, delta, n, t_elapsed))
    return summary


# =============================================================================
# Rail 5: IFEval (structural constraint scoring)
# =============================================================================

def load_ifeval_prompts(n=IFEVAL_N):
    """Load IFEval prompts from HuggingFace google/IFEval.

    Each prompt has instruction_id_list (list of constraint IDs) and
    kwargs (list of dicts with constraint parameters).
    """
    from datasets import load_dataset

    print("  Loading IFEval dataset (google/IFEval)...")
    try:
        ds = load_dataset("google/IFEval", split="train",
                          trust_remote_code=True)
    except Exception:
        try:
            ds = load_dataset("google/IFEval", "default", split="train",
                              trust_remote_code=True)
        except Exception:
            ds = load_dataset("wis-k/IFEval", split="train",
                              trust_remote_code=True)

    n_total = len(ds)
    n_use = min(n, n_total)
    print("  Loaded %d prompts, using first %d" % (n_total, n_use))

    prompts = []
    for i in range(n_use):
        row = ds[i]
        prompt_text = row.get("prompt", "")
        instruction_ids = row.get("instruction_id_list", [])
        kwargs_list = row.get("kwargs", [])

        # Parse kwargs if they are JSON strings
        parsed_kwargs = []
        for kw in kwargs_list:
            if isinstance(kw, str):
                try:
                    parsed_kwargs.append(json.loads(kw))
                except (json.JSONDecodeError, TypeError):
                    parsed_kwargs.append({})
            elif isinstance(kw, dict):
                parsed_kwargs.append(kw)
            else:
                parsed_kwargs.append({})

        # Build per-constraint specs
        constraints = []
        n_supported = 0
        for j, (iid, kw) in enumerate(zip(instruction_ids, parsed_kwargs)):
            spec_json, supported = build_ifeval_constraint_spec(iid, kw)
            constraints.append({
                "instruction_id": iid,
                "kwargs": kw,
                "spec_json": spec_json,
                "supported": supported,
            })
            if supported:
                n_supported += 1

        prompts.append({
            "prompt_id": "ifeval_%04d" % i,
            "prompt": prompt_text,
            "constraints": constraints,
            "n_constraints": len(constraints),
            "n_supported": n_supported,
            "instruction_ids": instruction_ids,
        })

    total_constraints = sum(p["n_constraints"] for p in prompts)
    total_supported = sum(p["n_supported"] for p in prompts)
    print("  IFEval coverage: %d/%d constraints supported (%.1f%%)" % (
        total_supported, total_constraints,
        100.0 * total_supported / total_constraints if total_constraints else 0))

    return prompts


def _check_inline(constraint_type, spec, response):
    """Inline checker for constraint types not in structural_constraints.py.

    Returns True if constraint is satisfied, False otherwise.
    Returns None if the constraint_type is not handled here.
    """
    if constraint_type == "keyword_existence":
        words = spec.get("required_keywords", [])
        lower = response.lower()
        return all(w.lower() in lower for w in words)

    if constraint_type == "keyword_frequency":
        kw = spec.get("keyword", "")
        freq = spec.get("frequency", 1)
        rel = spec.get("relation", "at least")
        count = response.lower().count(kw.lower()) if kw else 0
        if rel == "at least":
            return count >= freq
        elif rel == "at most":
            return count <= freq
        elif rel == "exactly":
            return count == freq
        return count >= freq

    if constraint_type == "letter_frequency":
        letter = spec.get("letter", "").lower()
        freq = spec.get("frequency", 1)
        rel = spec.get("relation", "at least")
        count = response.lower().count(letter) if letter else 0
        if rel == "at least":
            return count >= freq
        elif rel == "at most":
            return count <= freq
        return count >= freq

    if constraint_type == "no_comma":
        return "," not in response

    if constraint_type == "placeholder_count":
        n = spec.get("exact_count", 1)
        placeholders = re.findall(r'\[.*?\]', response)
        return len(placeholders) >= n

    if constraint_type == "has_postscript":
        marker = spec.get("marker", "P.S.")
        return marker.lower() in response.lower()

    if constraint_type == "highlighted_sections":
        n = spec.get("exact_count", 1)
        highlights = re.findall(r'\*[^*]+\*', response)
        return len(highlights) >= n

    if constraint_type == "has_title":
        # Check for a title-like line at the start (starts with #
        # or is a short capitalized line followed by newline)
        lines = response.strip().split("\n")
        if lines:
            first = lines[0].strip()
            return first.startswith("#") or (
                len(first) < 100 and first[0:1].isupper())
        return False

    if constraint_type == "sentence_count_range":
        lo = spec.get("min_sentences", 0)
        hi = spec.get("max_sentences", 999999)
        sentences = [s.strip() for s in re.split(r'[.!?]+', response)
                     if s.strip()]
        return lo <= len(sentences) <= hi

    if constraint_type == "paragraph_count":
        n = spec.get("exact_count", 1)
        paragraphs = [p.strip() for p in response.split("\n\n")
                      if p.strip()]
        return len(paragraphs) == n

    return None  # Not handled inline either


def score_ifeval_response(response, constraints):
    """Score a response against all IFEval constraints for a prompt.

    Returns (overall_score, per_constraint_scores, fallback_flags).
    overall_score = fraction of supported constraints satisfied.
    Unsupported constraints are excluded from denominator and flagged.
    """
    from delta_lab.scorers.structural_constraints import (
        score_structural_constraints)

    per_scores = []
    fallback_flags = []
    n_supported = 0
    n_passed = 0

    for c in constraints:
        iid = c["instruction_id"]
        spec_json = c["spec_json"]
        supported = c["supported"]

        if not supported:
            per_scores.append({
                "instruction_id": iid,
                "supported": False,
                "score": None,
            })
            fallback_flags.append("unsupported_constraint:%s" % iid)
            continue

        # Try the canonical structural_constraints scorer first
        spec = json.loads(spec_json)
        ct = spec.get("constraint_type", "")

        # Check if this is a type handled by structural_constraints.py
        canonical_types = {
            "sentence_count", "word_count_range", "bullet_count",
            "numbered_list", "start_end", "case",
            "forbidden_word", "json_keys",
        }

        if ct in canonical_types:
            score = score_structural_constraints(response, spec_json)
        else:
            # Try inline checker for extended types
            result = _check_inline(ct, spec, response)
            if result is not None:
                score = 1.0 if result else 0.0
            else:
                # Should not happen if _map and _check_inline are in sync
                score = 0.0
                fallback_flags.append(
                    "unhandled_mapped_type:%s" % ct)

        per_scores.append({
            "instruction_id": iid,
            "supported": True,
            "score": score,
        })
        n_supported += 1
        if score >= 1.0:
            n_passed += 1

    overall = n_passed / n_supported if n_supported > 0 else 0.0
    return overall, per_scores, fallback_flags


def rail_ifeval(model_base, tok_base, model_cand, tok_cand,
                device, rail_dir, env_fp, donor_short, lam_str,
                route_id, timestamp):
    """Rail 5: IFEval structural constraint scoring."""
    print("\n" + "=" * 60)
    print("RAIL 5: IFEVAL STRUCTURAL CONSTRAINTS (n>=%d)" % IFEVAL_N)
    print("=" * 60)

    rail_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prompts = load_ifeval_prompts(IFEVAL_N)
    n = len(prompts)
    if n < 100:
        print("  WARNING: Only %d prompts loaded (pre-reg requires >=100)" % n)

    run_id_base = "p28_lane5_ifeval_base_%s" % timestamp
    run_id_cand = "p28_lane5_ifeval_%s_lam%s_%s" % (donor_short, lam_str, timestamp)
    candidate_id = "%s_lambda_%s" % (donor_short, lam_str)

    # Build scorer config hash from the constraint mapping
    constraint_map_repr = json.dumps({
        "mapper": "_map_ifeval_constraint_v2",
        "supported_families": [
            "change_case:english_capital",
            "change_case:english_lowercase",
            "change_case:english_uppercase",
            "detectable_content:number_placeholders",
            "detectable_content:postscript",
            "detectable_format:json_format",
            "detectable_format:number_bullet_points",
            "detectable_format:number_highlighted_sections",
            "detectable_format:title",
            "keywords:existence",
            "keywords:forbidden_words",
            "keywords:frequency",
            "keywords:letter_frequency",
            "length_constraints:number_paragraphs",
            "length_constraints:number_sentences",
            "length_constraints:number_words",
            "punctuation:no_comma",
            "startend:end_checker",
        ],
    }, sort_keys=True)
    scorer_config_hash = sha256_str(constraint_map_repr)  # full 64-char SHA-256, not truncated

    all_receipts = []
    base_sum_score = 0.0
    cand_sum_score = 0.0

    for i, p in enumerate(prompts):
        prompt_text = p["prompt"]
        constraints = p["constraints"]

        # Generate responses
        base_response = generate_text(
            model_base, tok_base, prompt_text, MAX_NEW_TOKENS_IFEVAL, 0.0)
        cand_response = generate_text(
            model_cand, tok_cand, prompt_text, MAX_NEW_TOKENS_IFEVAL, 0.0)

        # Score against constraints
        base_score, base_per, base_flags = score_ifeval_response(
            base_response, constraints)
        cand_score, cand_per, cand_flags = score_ifeval_response(
            cand_response, constraints)

        base_sum_score += base_score
        cand_sum_score += cand_score

        # Build expected string: encode the constraint IDs
        expected_str = json.dumps(p["instruction_ids"])

        all_receipts.append(make_receipt(
            run_id=run_id_base, candidate_id="base", route_id="PD-L3-8B-BASE",
            prompt_id=p["prompt_id"], prompt_text=prompt_text,
            response_text=base_response,
            scorer_name="ifeval_structural_constraints",
            scorer_version="1.0", expected=expected_str,
            score=base_score,
            rail_contribution="ifeval_scout", env_fp=env_fp,
            scorer_config_hash=scorer_config_hash,
            per_constraint_scores=base_per,
            fallback_flags=base_flags,
        ))
        all_receipts.append(make_receipt(
            run_id=run_id_cand, candidate_id=candidate_id, route_id=route_id,
            prompt_id=p["prompt_id"], prompt_text=prompt_text,
            response_text=cand_response,
            scorer_name="ifeval_structural_constraints",
            scorer_version="1.0", expected=expected_str,
            score=cand_score,
            rail_contribution="ifeval_scout", env_fp=env_fp,
            scorer_config_hash=scorer_config_hash,
            per_constraint_scores=cand_per,
            fallback_flags=cand_flags,
        ))

        if (i + 1) % 25 == 0:
            print("    [%d/%d] base=%.3f cand=%.3f" % (
                i + 1, n, base_sum_score / (i + 1), cand_sum_score / (i + 1)))

    base_mean = base_sum_score / n if n else 0.0
    cand_mean = cand_sum_score / n if n else 0.0
    delta = cand_mean - base_mean

    receipts_path = rail_dir / "ifeval_receipts.jsonl"
    validate_and_write_receipts(all_receipts, receipts_path)

    t_elapsed = time.time() - t_start

    total_constraints = sum(p["n_constraints"] for p in prompts)
    total_supported = sum(p["n_supported"] for p in prompts)

    summary = {
        "rail": "ifeval", "n": n,
        "base_mean_score": round(base_mean, 4),
        "cand_mean_score": round(cand_mean, 4),
        "delta": round(delta, 4),
        "constraint_coverage": {
            "total_constraints": total_constraints,
            "supported_constraints": total_supported,
            "coverage_pct": round(
                100.0 * total_supported / total_constraints, 1)
            if total_constraints else 0.0,
        },
        "scorer_config_hash": scorer_config_hash,
        "wall_seconds": round(t_elapsed, 1),
    }
    write_summary(rail_dir, "ifeval", summary)
    print("  IFEVAL DONE: base=%.4f cand=%.4f delta=%+.4f n=%d %.1fs" % (
        base_mean, cand_mean, delta, n, t_elapsed))
    return summary


# =============================================================================
# Combined verdict (merge with original 3-rail results)
# =============================================================================

def compute_combined_verdict(original_master_path, completion_results):
    """Merge completion rails with original 3-rail results for final verdict.

    Args:
        original_master_path: Path to the original P28_LANE5_MASTER.json
        completion_results: dict of
            {lam_str: {"transfer_hard_numeric": ..., "ifeval": ...}}

    Returns:
        (verdict_letter, verdict_text, all_lambda_results)
    """
    with open(original_master_path, "r", encoding="utf-8") as f:
        original = json.load(f)

    original_results = original.get("lambda_results", {})

    # Merge: for each lambda, combine original 3 rails + new 2 rails
    combined = {}
    all_keys = sorted(set(
        list(original_results.keys()) + list(completion_results.keys())))
    for lam_str in all_keys:
        merged_rails = {}
        if lam_str in original_results:
            merged_rails.update(original_results[lam_str])
        if lam_str in completion_results:
            merged_rails.update(completion_results[lam_str])
        combined[lam_str] = merged_rails

    # Compute verdict over all 5 rails
    any_harness_fail = False
    all_deltas = []

    for lam_str, rails in sorted(combined.items()):
        for rail_name, summary in rails.items():
            if summary.get("status") == "FAILED":
                any_harness_fail = True
                continue
            delta = summary.get("delta", 0.0)
            all_deltas.append(delta)

    if any_harness_fail:
        return "GEN-SCOUT-D", (
            "Compatibility/harness failure on one or more rails. "
            "Keep unknown; do not infer donor failure."
        ), combined

    n_damaged = sum(1 for d in all_deltas if d < GATE_NONMATERIAL_THRESHOLD)
    n_total = len(all_deltas)

    if n_damaged == 0:
        return "GEN-SCOUT-A", (
            "Second donor route passes all 5 pre-registered rails "
            "without major damage (all deltas >= %.2f). "
            "P29 can run full certification." % GATE_NONMATERIAL_THRESHOLD
        ), combined
    elif n_damaged == 1:
        return "GEN-SCOUT-B", (
            "Partial signal with damage on 1 of %d rail measurements. "
            "Keep as Damage Atlas expansion and route compiler "
            "training data." % n_total
        ), combined
    else:
        return "GEN-SCOUT-C", (
            "Fails or damages %d of %d rail measurements. "
            "Useful negative; platform still one-route."
            % (n_damaged, n_total)
        ), combined


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="P28 Lane 5: Generalization Scout Completion "
                    "(Missing Rails)")
    parser.add_argument("--base-model", default=BASE_REPO,
                        help="Base model HF repo or local path")
    parser.add_argument("--donor",
                        default="allenai/Llama-3.1-Tulu-3-8B",
                        help="Donor model HF repo or local path")
    parser.add_argument("--lambdas", default="0.10,0.25",
                        help="Comma-separated interpolation lambdas "
                             "(default: 0.10,0.25)")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "runs" / "phase28_recomposition_forge"
                    / "lane5_generalization_scout"
                    / "cloud_results_completion"))
    parser.add_argument(
        "--original-master",
        default=str(ROOT / "runs" / "phase28_recomposition_forge"
                    / "lane5_generalization_scout" / "cloud_results"
                    / "P28_LANE5_MASTER.json"),
        help="Path to original Lane 5 master JSON (for verdict merge)")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lambdas = [float(x.strip()) for x in args.lambdas.split(",")]
    lambdas.sort()

    wall_start = time.time()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    env_fp = get_environment_fingerprint()

    print("=" * 70)
    print("P28 LANE 5: GENERALIZATION SCOUT COMPLETION (MISSING RAILS)")
    print("=" * 70)
    print("Time: %s" % timestamp)
    print("Device: %s" % args.device)
    print("Lambdas: %s" % lambdas)
    print("Output: %s" % output_dir)
    print("Env: %s" % env_fp)
    print("Base: %s" % args.base_model)
    print("Donor: %s" % args.donor)
    print("Original master: %s" % args.original_master)
    print("")
    print("Rails to run: transfer_hard_numeric, ifeval")
    print("(Retention MMLU, TQA MC1, HumanEval already completed)")

    # ---- Step 1: Download base + donor ----
    print("\n--- DOWNLOADING MODELS ---")
    from delta_lab.model_io import download_or_cache, stream_interpolate
    from delta_lab.eval_runner import load_model_for_eval, unload_model

    try:
        base_path = download_or_cache(args.base_model)
    except Exception:
        print("  Primary base failed, trying fallback: %s" % BASE_FALLBACK)
        base_path = download_or_cache(BASE_FALLBACK)
    base_path_str = str(base_path) if not isinstance(base_path, str) else base_path
    print("  Base resolved: %s" % base_path_str)

    donor_path = download_or_cache(args.donor)
    donor_path_str = str(donor_path) if not isinstance(donor_path, str) else donor_path
    print("  Donor resolved: %s" % donor_path_str)

    # Derive short name (must match original scout's naming)
    donor_short = resolve_donor_short(args.donor)

    # ---- Step 2: Load base model ----
    print("\n--- LOADING BASE MODEL ---")
    model_base, tok_base = load_model_for_eval(base_path_str)
    print("  Base model loaded.")

    # ---- Step 3: Loop over lambdas ----
    lambda_results = {}

    for lam in lambdas:
        lam_str = "%.2f" % lam
        lam_str_short = lam_str.replace(".", "")
        lam_dir = output_dir / ("lambda_%s" % lam_str_short)
        lam_dir.mkdir(parents=True, exist_ok=True)

        route_id = "PD-L3-8B-%s-L%s" % (
            donor_short.upper(), lam_str_short)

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
                base_dir=base_path, donor_dir=Path(donor_path_str),
                lam=lam, output_dir=cand_dir,
                output_dtype=torch.bfloat16,
            )
        except Exception as e:
            print("  MATERIALIZATION FAILED: %s" % e)
            traceback.print_exc()
            lambda_results[lam_str] = {
                "transfer_hard_numeric": {
                    "status": "FAILED",
                    "error": "materialize: %s" % str(e),
                },
                "ifeval": {
                    "status": "FAILED",
                    "error": "materialize: %s" % str(e),
                },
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
                "transfer_hard_numeric": {
                    "status": "FAILED",
                    "error": "load: %s" % str(e),
                },
                "ifeval": {
                    "status": "FAILED",
                    "error": "load: %s" % str(e),
                },
            }
            if cand_dir.exists():
                shutil.rmtree(cand_dir, ignore_errors=True)
            continue
        print("  Candidate loaded.")

        lam_rail_results = {}

        # ---- Rail 4: Transfer-Hard Numeric ----
        clear_gpu()
        try:
            th_dir = lam_dir / "transfer_hard_numeric"
            th_summary = rail_transfer_hard_numeric(
                model_base, tok_base, model_cand, tok_cand,
                args.device, th_dir, env_fp, donor_short,
                lam_str_short, route_id, timestamp)
            th_summary["status"] = "COMPLETE"
            lam_rail_results["transfer_hard_numeric"] = th_summary
        except Exception as e:
            print("  TRANSFER-HARD RAIL FAILED: %s" % e)
            traceback.print_exc()
            lam_rail_results["transfer_hard_numeric"] = {
                "status": "FAILED", "error": str(e)}

        # ---- Rail 5: IFEval ----
        clear_gpu()
        try:
            ifeval_dir = lam_dir / "ifeval"
            ifeval_summary = rail_ifeval(
                model_base, tok_base, model_cand, tok_cand,
                args.device, ifeval_dir, env_fp, donor_short,
                lam_str_short, route_id, timestamp)
            ifeval_summary["status"] = "COMPLETE"
            lam_rail_results["ifeval"] = ifeval_summary
        except Exception as e:
            print("  IFEVAL RAIL FAILED: %s" % e)
            traceback.print_exc()
            lam_rail_results["ifeval"] = {
                "status": "FAILED", "error": str(e)}

        lambda_results[lam_str] = lam_rail_results

        # ---- Unload candidate + cleanup ----
        print("\n  Unloading candidate...")
        unload_model(model_cand, tok_cand)
        clear_gpu()
        if cand_dir.exists():
            shutil.rmtree(cand_dir, ignore_errors=True)
            print("  Cleaned up materialized candidate.")

    # ---- Unload base ----
    print("\n--- UNLOADING BASE MODEL ---")
    unload_model(model_base, tok_base)
    clear_gpu()

    # ---- Compute combined verdict (merge with original) ----
    original_master_path = Path(args.original_master)
    combined_verdict = None
    combined_text = None
    combined_results = None

    if original_master_path.exists():
        print("\n--- COMPUTING COMBINED VERDICT ---")
        try:
            combined_verdict, combined_text, combined_results = (
                compute_combined_verdict(
                    original_master_path, lambda_results))
            print("  Combined verdict: %s" % combined_verdict)
            print("  %s" % combined_text)
        except Exception as e:
            print("  WARNING: Failed to compute combined verdict: %s" % e)
            traceback.print_exc()
    else:
        print("\n  WARNING: Original master not found at %s"
              % original_master_path)
        print("  Skipping combined verdict computation.")

    # ---- Write completion summary JSON ----
    wall_total = time.time() - wall_start
    completion_summary = {
        "phase": "P28",
        "lane": "lane_5_generalization_scout_completion",
        "timestamp": timestamp, "device": args.device,
        "lambdas": lambdas,
        "donor": {
            "repo": args.donor,
            "short": donor_short,
        },
        "models": {
            "base": args.base_model,
            "donor": args.donor,
        },
        "environment_fingerprint": env_fp,
        "rails_run": ["transfer_hard_numeric", "ifeval"],
        "rails_already_completed": [
            "retention_mmlu", "tqa_mc1", "humaneval_raw"],
        "lambda_results": lambda_results,
        "combined_verdict": combined_verdict,
        "combined_verdict_text": combined_text,
        "combined_all_rails": combined_results,
        "status_language": (
            "GENERALIZATION-SCOUT, not route-certified."),
        "wall_seconds": round(wall_total, 1),
        "wall_minutes": round(wall_total / 60.0, 1),
        "cost_tracking": {
            "start_utc": timestamp,
            "end_utc": datetime.now(timezone.utc).strftime(
                "%Y%m%dT%H%M%SZ"),
        },
    }
    summary_path = output_dir / "P28_LANE5_COMPLETION_SUMMARY.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(completion_summary, f, indent=2)

    # ---- Write completion report ----
    report_lines = [
        "# P28 Lane 5: Generalization Scout Completion Report",
        "",
        "**Status language:** GENERALIZATION-SCOUT, not "
        "route-certified.",
        "",
        "## Purpose",
        "",
        "Completes the pre-registered minimum rail set by running "
        "the two",
        "rails omitted from the original Lane 5 scout:",
        "- **Transfer-Hard numeric** (MMLU math/science, "
        "logprob-MCQ, n>=%d)" % TRANSFER_HARD_N,
        "- **IFEval** (structural constraints, generation-based, "
        "n>=%d)" % IFEVAL_N,
        "",
        "## Donor",
        "- Repo: %s" % args.donor,
        "- Short: %s" % donor_short,
        "",
    ]

    if combined_verdict:
        report_lines.extend([
            "## Combined Verdict (all 5 rails): %s" % combined_verdict,
            "",
            combined_text,
            "",
        ])

    for lam_str in sorted(lambda_results.keys()):
        rails = lambda_results[lam_str]
        report_lines.append(
            "## Lambda = %s (Completion Rails)" % lam_str)
        report_lines.append("")
        report_lines.append("| Rail | Base | Cand | Delta | Status |")
        report_lines.append("|------|------|------|-------|--------|")
        for rail_name in ["transfer_hard_numeric", "ifeval"]:
            s = rails.get(rail_name, {})
            status = s.get("status", "MISSING")
            if status == "FAILED":
                report_lines.append(
                    "| %s | - | - | - | FAILED: %s |" % (
                        rail_name, s.get("error", "?")[:40]))
            else:
                if rail_name == "transfer_hard_numeric":
                    b = s.get("base_acc", 0)
                    c = s.get("cand_acc", 0)
                elif rail_name == "ifeval":
                    b = s.get("base_mean_score", 0)
                    c = s.get("cand_mean_score", 0)
                else:
                    b = 0
                    c = 0
                d = s.get("delta", 0)
                report_lines.append(
                    "| %s | %.4f | %.4f | %+.4f | %s |" % (
                        rail_name, b, c, d, status))
        report_lines.append("")

    if combined_results:
        report_lines.extend([
            "## Combined Results (All 5 Rails)",
            "",
        ])
        for lam_str in sorted(combined_results.keys()):
            rails = combined_results[lam_str]
            report_lines.append("### Lambda = %s" % lam_str)
            report_lines.append("")
            report_lines.append(
                "| Rail | Delta | Damaged | Status |")
            report_lines.append(
                "|------|-------|---------|--------|")
            all_rail_names = [
                "retention_mmlu", "tqa_mc1", "humaneval_raw",
                "transfer_hard_numeric", "ifeval",
            ]
            for rail_name in all_rail_names:
                s = rails.get(rail_name, {})
                status = s.get("status", "MISSING")
                if status == "FAILED":
                    report_lines.append(
                        "| %s | - | - | FAILED |" % rail_name)
                elif status == "MISSING":
                    report_lines.append(
                        "| %s | - | - | MISSING |" % rail_name)
                else:
                    d = s.get("delta", 0)
                    damaged = ("YES"
                               if d < GATE_NONMATERIAL_THRESHOLD
                               else "no")
                    report_lines.append(
                        "| %s | %+.4f | %s | %s |" % (
                            rail_name, d, damaged, status))
            report_lines.append("")

    report_lines.extend([
        "## Environment",
        "- %s" % env_fp,
        "- Wall: %.1f min" % (wall_total / 60.0),
        "",
        "## Gate Definitions",
        "- GEN-SCOUT-A: all deltas >= %.2f across all 5 rails"
        % GATE_NONMATERIAL_THRESHOLD,
        "- GEN-SCOUT-B: exactly 1 rail damaged",
        "- GEN-SCOUT-C: >=2 rails damaged",
        "- GEN-SCOUT-D: compatibility/harness failure",
    ])

    report_path = output_dir / "P28_LANE5_COMPLETION_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    # ---- Print final summary ----
    print("\n" + "=" * 70)
    print("P28 LANE 5 COMPLETION DONE (%.1f min)"
          % (wall_total / 60.0))
    print("=" * 70)

    print("\nCompletion Rails:")
    print("%-12s %-25s %8s %8s %8s %s" % (
        "Lambda", "Rail", "Base", "Cand", "Delta", "Status"))
    print("-" * 75)
    for lam_str in sorted(lambda_results.keys()):
        rails = lambda_results[lam_str]
        for rail_name in ["transfer_hard_numeric", "ifeval"]:
            s = rails.get(rail_name, {})
            status = s.get("status", "MISSING")
            if status == "FAILED":
                print("%-12s %-25s %8s %8s %8s %s" % (
                    lam_str, rail_name, "-", "-", "-",
                    "FAILED: %s" % s.get("error", "?")[:30]))
            else:
                if rail_name == "transfer_hard_numeric":
                    b = s.get("base_acc", 0)
                    c = s.get("cand_acc", 0)
                elif rail_name == "ifeval":
                    b = s.get("base_mean_score", 0)
                    c = s.get("cand_mean_score", 0)
                else:
                    b = 0
                    c = 0
                d = s.get("delta", 0)
                print("%-12s %-25s %8.4f %8.4f %+8.4f %s" % (
                    lam_str, rail_name, b, c, d, status))

    if combined_verdict:
        print("\nCombined Verdict (5 rails): %s" % combined_verdict)
        print(combined_text)

    print("\nSummary: %s" % summary_path)
    print("Report: %s" % report_path)


if __name__ == "__main__":
    main()
