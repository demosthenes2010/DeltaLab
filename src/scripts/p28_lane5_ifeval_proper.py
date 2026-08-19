#!/usr/bin/env python3
"""P28 Lane 5: IFEval Proper Rerun -- Locked Prompt Set + Completed Scorer.

Corrects two pre-registration violations from the original p28_lane5_completion.py:

  1. Uses the LOCKED prompt set: eval_data/ifeval_confirm_300.jsonl (300 prompts
     with full expected JSON including instruction_id_list + kwargs), NOT the
     first-150 from HuggingFace.

  2. Uses ONLY the completed scorer: score_ifeval_constraints from
     delta_lab/scoring.py. NO inline fallback scorer and NO mapping through the
     older 8-type structural scorer.

SCORING POLICY: completed IFEval scorer. Per-prompt score is the mean returned
by delta_lab.scoring.score_ifeval_constraints over the full expected JSON.
Per-constraint receipt details are generated with the same module's
_ifeval_score_one helper so receipts can be independently replayed.

SCORER CONTRACT:
  - scorer_name: "score_ifeval_constraints"
  - scorer_version: "P25_25_family_v1"
  - scorer_config_hash: SHA-256 of the scorer contract id list
  - expected_constraints_or_gold: verbatim expected JSON string from JSONL
  - per_constraint_scores: dict keyed by "{index:02d}_{instruction_id}"

NOTE: eval_data/ifeval_confirm_300.jsonl must be uploaded to the cloud instance
alongside this script and the delta_lab package.

Usage:
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p28_lane5_ifeval_proper.py \\
        --base-model unsloth/Meta-Llama-3.1-8B-Instruct \\
        --donor allenai/Llama-3.1-Tulu-3-8B \\
        --lambdas 0.10,0.25 \\
        --output-dir runs/phase28_recomposition_forge/lane5_generalization_scout/cloud_results_ifeval_proper \\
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
import shutil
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
        os.system("pip install -q 'transformers>=4.44.0'")

cloud_bootstrap()

# -- DIP schema import (must be after path setup) ------------------------------
from dip.schema import validate_receipt as dip_validate_receipt

# -- Completed scorer import ---------------------------------------------------
from delta_lab.scoring import score_ifeval_constraints, _ifeval_score_one


# =============================================================================
# Constants
# =============================================================================

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"

DEFAULT_LAMBDAS = [0.10, 0.25]

SCORER_NAME = "score_ifeval_constraints"
SCORER_VERSION = "P25_25_family_v1"

# The locked P28 Lane 5 IFEval rail must use the same 25-family completed scorer
# contract as the P25/P26 DS route package.
IFEVAL_CONTRACT_IDS = [
    "change_case:capital_word_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "combination:repeat_prompt",
    "combination:two_responses",
    "detectable_content:number_placeholders",
    "detectable_content:postscript",
    "detectable_format:constrained_response",
    "detectable_format:json_format",
    "detectable_format:multiple_sections",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "language:response_language",
    "length_constraints:nth_paragraph_first_word",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "length_constraints:number_words",
    "punctuation:no_comma",
    "startend:end_checker",
    "startend:quotation",
]

# Scorer config hash: SHA-256 of the completed scorer contract.
_SCORER_CONFIG_REPR = json.dumps({
    "scorer": SCORER_NAME,
    "version": SCORER_VERSION,
    "contract_ids": IFEVAL_CONTRACT_IDS,
}, sort_keys=True)
SCORER_CONFIG_HASH = hashlib.sha256(
    _SCORER_CONFIG_REPR.encode("utf-8")).hexdigest()

GENERATION_TEMPERATURE = 0.0
MAX_NEW_TOKENS_IFEVAL = 512

GATE_NONMATERIAL_THRESHOLD = -0.03

DEFAULT_PROMPT_SET = str(ROOT / "eval_data" / "ifeval_confirm_300.jsonl")
DEFAULT_OUTPUT_DIR = str(
    ROOT / "runs" / "phase28_recomposition_forge"
    / "lane5_generalization_scout" / "cloud_results_ifeval_proper"
)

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
    return "torch=%s|cuda=%s|gpu=%s|transformers=%s" % (
        torch_ver, cuda_ver, gpu_name, tf_ver)


# =============================================================================
# Shared helpers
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


def validate_and_write_receipts(receipts, path):
    """Validate all receipts, then write as JSONL. Aborts on any invalid."""
    n_invalid = 0
    for i, r in enumerate(receipts):
        valid, errors = dip_validate_receipt(r)
        if not valid:
            n_invalid += 1
            print("  [DIP VALIDATION FAIL] Receipt %d: %s" % (i, errors))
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


def generate_text(model, tokenizer, prompt, max_new_tokens,
                  temperature=0.0, apply_chat=True):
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


def clear_gpu():
    """Clear GPU cache between runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# IFEval prompt/constraint helpers
# =============================================================================

def _strip_nulls(d):
    """Remove keys with None values from a dict."""
    return {k: v for k, v in d.items() if v is not None}


def _normalise_kwargs(value):
    """Return a dict suitable for score_ifeval_constraints."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            value = {}
    if not isinstance(value, dict):
        return {}
    return value


def _completed_scorer_supports(instruction_id, kwargs):
    """Check whether the completed scorer handles this constraint id.

    _ifeval_score_one returns 0.5 only for unrecognised families. The locked
    P28 confirm set should have 100% support under the P25 completed scorer.
    """
    return _ifeval_score_one(instruction_id, kwargs or {}, "__coverage_probe__") != 0.5


# =============================================================================
# Prompt loading from locked JSONL
# =============================================================================

def load_locked_prompts(prompt_set_path):
    """Load prompts from the locked ifeval_confirm_300.jsonl.

    Each row has: prompt_id, prompt, expected (JSON string with
    instruction_id_list + kwargs), ifeval_instruction_id_list, ifeval_kwargs.

    Returns list of dicts with parsed constraints ready for scoring.
    """
    path = Path(prompt_set_path)
    if not path.exists():
        raise FileNotFoundError(
            "Locked prompt set not found: %s" % prompt_set_path)

    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            prompt_id = row["prompt_id"]
            prompt_text = row["prompt"]
            expected_str = row["expected"]  # Verbatim JSON string
            expected_meta = json.loads(expected_str)
            instruction_ids = expected_meta.get("instruction_id_list") or []
            kwargs_list = expected_meta.get("kwargs") or []
            if len(kwargs_list) < len(instruction_ids):
                kwargs_list = list(kwargs_list) + [{}] * (
                    len(instruction_ids) - len(kwargs_list))
            parsed_kwargs = [_normalise_kwargs(kw) for kw in kwargs_list]

            # Preserve each scorer input for replay/debugging. The overall
            # prompt score is computed directly from expected_str, not from
            # any intermediate mapped representation.
            constraints = []
            n_supported = 0
            for j, (iid, kw) in enumerate(zip(instruction_ids, parsed_kwargs)):
                supported = _completed_scorer_supports(iid, kw)
                constraints.append({
                    "index": j,
                    "instruction_id": iid,
                    "kwargs": kw,
                    "supported": supported,
                })
                if supported:
                    n_supported += 1

            prompts.append({
                "prompt_id": prompt_id,
                "prompt": prompt_text,
                "expected_str": expected_str,  # Verbatim for receipts
                "constraints": constraints,
                "n_constraints": len(constraints),
                "n_supported": n_supported,
                "instruction_ids": instruction_ids,
            })

    print("  Loaded %d prompts from %s" % (len(prompts), path.name))

    total_constraints = sum(p["n_constraints"] for p in prompts)
    total_supported = sum(p["n_supported"] for p in prompts)
    n_with_supported = sum(1 for p in prompts if p["n_supported"] > 0)
    print("  Completed-scorer coverage: %d/%d constraints (%.1f%%)" % (
        total_supported, total_constraints,
        100.0 * total_supported / total_constraints if total_constraints else 0))
    print("  Prompts with >=1 supported constraint: %d/%d" % (
        n_with_supported, len(prompts)))
    if total_supported != total_constraints:
        print("  WARNING: completed scorer did not cover every constraint.")
    if n_with_supported < 100:
        print("  WARNING: Only %d discriminating prompts (pre-reg n>=100)" %
              n_with_supported)
    print("  Scorer: %s v%s" % (SCORER_NAME, SCORER_VERSION))
    print("  Config hash: %s" % SCORER_CONFIG_HASH)

    return prompts


# =============================================================================
# Scoring: uses ONLY score_ifeval_constraints
# =============================================================================

def score_response(response, expected_str, constraints):
    """Score a response against all constraints from a prompt.

    Returns (overall_score, per_constraint_dict, fallback_flags).

    POLICY: overall_score is exactly score_ifeval_constraints(response,
    expected_str). Per-constraint details are generated from the same scorer
    module's _ifeval_score_one helper for receipt replayability.
    """
    per_scores = {}
    fallback_flags = []
    overall = score_ifeval_constraints(response, expected_str)

    for c in constraints:
        idx = c["index"]
        iid = c["instruction_id"]
        kwargs = c["kwargs"]
        supported = c["supported"]
        key = "%02d_%s" % (idx, iid)

        score = _ifeval_score_one(iid, kwargs, response or "")
        per_scores[key] = {
            "instruction_id": iid,
            "supported": supported,
            "score": score,
        }
        if score == 0.5:
            fallback_flags.append("unsupported_constraint:%s" % iid)

    return overall, per_scores, fallback_flags


# =============================================================================
# Main IFEval rail
# =============================================================================

def run_ifeval_rail(model_base, tok_base, model_cand, tok_cand,
                    device, rail_dir, env_fp, donor_short, lam_str,
                    route_id, timestamp, prompts):
    """Run IFEval structural constraint scoring on all prompts."""
    print("\n" + "=" * 60)
    print("IFEVAL PROPER: LOCKED PROMPTS + COMPLETED SCORER")
    print("  n=%d, scorer=%s v%s" % (len(prompts), SCORER_NAME, SCORER_VERSION))
    print("=" * 60)

    rail_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    n = len(prompts)

    run_id_base = "p28_lane5_ifeval_proper_base_%s" % timestamp
    run_id_cand = "p28_lane5_ifeval_proper_%s_lam%s_%s" % (
        donor_short, lam_str, timestamp)
    candidate_id = "%s_lambda_%s" % (donor_short, lam_str.replace(".", ""))

    all_receipts = []
    base_sum_score = 0.0
    cand_sum_score = 0.0

    for i, p in enumerate(prompts):
        prompt_text = p["prompt"]
        constraints = p["constraints"]
        expected_str = p["expected_str"]  # Verbatim from locked JSONL

        # Generate responses
        base_response = generate_text(
            model_base, tok_base, prompt_text, MAX_NEW_TOKENS_IFEVAL, 0.0)
        cand_response = generate_text(
            model_cand, tok_cand, prompt_text, MAX_NEW_TOKENS_IFEVAL, 0.0)

        # Score against constraints (completed scorer ONLY)
        base_score, base_per, base_flags = score_response(
            base_response, expected_str, constraints)
        cand_score, cand_per, cand_flags = score_response(
            cand_response, expected_str, constraints)

        base_sum_score += base_score
        cand_sum_score += cand_score

        # Build receipts with FULL expected JSON + per-constraint detail
        all_receipts.append(make_receipt(
            run_id=run_id_base, candidate_id="base",
            route_id="PD-L3-8B-BASE",
            prompt_id=p["prompt_id"], prompt_text=prompt_text,
            response_text=base_response,
            scorer_name=SCORER_NAME,
            scorer_version=SCORER_VERSION,
            expected=expected_str,
            score=base_score,
            rail_contribution="ifeval_proper", env_fp=env_fp,
            scorer_config_hash=SCORER_CONFIG_HASH,
            per_constraint_scores=base_per,
            fallback_flags=base_flags,
        ))
        all_receipts.append(make_receipt(
            run_id=run_id_cand, candidate_id=candidate_id,
            route_id=route_id,
            prompt_id=p["prompt_id"], prompt_text=prompt_text,
            response_text=cand_response,
            scorer_name=SCORER_NAME,
            scorer_version=SCORER_VERSION,
            expected=expected_str,
            score=cand_score,
            rail_contribution="ifeval_proper", env_fp=env_fp,
            scorer_config_hash=SCORER_CONFIG_HASH,
            per_constraint_scores=cand_per,
            fallback_flags=cand_flags,
        ))

        if (i + 1) % 25 == 0:
            print("    [%d/%d] base=%.3f cand=%.3f" % (
                i + 1, n, base_sum_score / (i + 1), cand_sum_score / (i + 1)))

    base_mean = base_sum_score / n if n else 0.0
    cand_mean = cand_sum_score / n if n else 0.0
    delta = cand_mean - base_mean

    receipts_path = rail_dir / "ifeval_proper_receipts.jsonl"
    validate_and_write_receipts(all_receipts, receipts_path)

    t_elapsed = time.time() - t_start

    total_constraints = sum(p["n_constraints"] for p in prompts)
    total_supported = sum(p["n_supported"] for p in prompts)

    summary = {
        "rail": "ifeval_proper",
        "n": n,
        "base_mean_score": round(base_mean, 4),
        "cand_mean_score": round(cand_mean, 4),
        "delta": round(delta, 4),
        "scorer_name": SCORER_NAME,
        "scorer_version": SCORER_VERSION,
        "scorer_config_hash": SCORER_CONFIG_HASH,
        "contract_ids": IFEVAL_CONTRACT_IDS,
        "prompt_set": "ifeval_confirm_300.jsonl",
        "scoring_policy": "score_ifeval_constraints_mean",
        "constraint_coverage": {
            "total_constraints": total_constraints,
            "supported_constraints": total_supported,
            "coverage_pct": round(
                100.0 * total_supported / total_constraints, 1)
            if total_constraints else 0.0,
        },
        "wall_seconds": round(t_elapsed, 1),
    }

    summary_path = rail_dir / "ifeval_proper_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("  Wrote summary: %s" % summary_path.name)

    print("  IFEVAL PROPER DONE: base=%.4f cand=%.4f delta=%+.4f n=%d %.1fs" % (
        base_mean, cand_mean, delta, n, t_elapsed))
    return summary


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="P28 Lane 5: IFEval Proper Rerun -- "
                    "Locked Prompt Set + Completed Scorer")
    parser.add_argument("--base-model", default=BASE_REPO,
                        help="Base model HF repo or local path")
    parser.add_argument("--donor",
                        default="allenai/Llama-3.1-Tulu-3-8B",
                        help="Donor model HF repo or local path")
    parser.add_argument("--lambdas", default="0.10,0.25",
                        help="Comma-separated interpolation lambdas "
                             "(default: 0.10,0.25)")
    parser.add_argument("--prompt-set", default=DEFAULT_PROMPT_SET,
                        help="Path to locked IFEval JSONL "
                             "(default: eval_data/ifeval_confirm_300.jsonl)")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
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
    print("P28 LANE 5: IFEVAL PROPER RERUN")
    print("=" * 70)
    print("Time: %s" % timestamp)
    print("Device: %s" % args.device)
    print("Lambdas: %s" % lambdas)
    print("Output: %s" % output_dir)
    print("Env: %s" % env_fp)
    print("Base: %s" % args.base_model)
    print("Donor: %s" % args.donor)
    print("Prompt set: %s" % args.prompt_set)
    print("Scorer: %s v%s" % (SCORER_NAME, SCORER_VERSION))
    print("Config hash: %s" % SCORER_CONFIG_HASH)
    print("")

    # ---- Load locked prompt set ----
    print("--- LOADING LOCKED PROMPT SET ---")
    prompts = load_locked_prompts(args.prompt_set)
    n_prompts = len(prompts)
    if n_prompts < 100:
        print("  WARNING: Only %d prompts (pre-reg requires >=100)" % n_prompts)

    # ---- Download base + donor ----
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

    donor_short = resolve_donor_short(args.donor)

    # ---- Load base model ----
    print("\n--- LOADING BASE MODEL ---")
    model_base, tok_base = load_model_for_eval(base_path_str, dtype="bfloat16")
    print("  Base model loaded.")

    # ---- Loop over lambdas ----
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
                "status": "FAILED",
                "error": "materialize: %s" % str(e),
            }
            continue
        t_mat = time.time() - t_mat_start
        print("  Materialized in %.1fs" % t_mat)

        # ---- Load candidate ----
        print("  Loading candidate model...")
        try:
            model_cand, tok_cand = load_model_for_eval(str(cand_dir), dtype="bfloat16")
        except Exception as e:
            print("  CANDIDATE LOAD FAILED: %s" % e)
            traceback.print_exc()
            lambda_results[lam_str] = {
                "status": "FAILED",
                "error": "load: %s" % str(e),
            }
            if cand_dir.exists():
                shutil.rmtree(cand_dir, ignore_errors=True)
            continue
        print("  Candidate loaded.")

        # ---- Run IFEval rail ----
        clear_gpu()
        try:
            rail_dir = lam_dir / "ifeval_proper"
            summary = run_ifeval_rail(
                model_base, tok_base, model_cand, tok_cand,
                args.device, rail_dir, env_fp, donor_short,
                lam_str_short, route_id, timestamp, prompts)
            summary["status"] = "COMPLETE"
            lambda_results[lam_str] = summary
        except Exception as e:
            print("  IFEVAL RAIL FAILED: %s" % e)
            traceback.print_exc()
            lambda_results[lam_str] = {
                "status": "FAILED", "error": str(e)}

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

    # ---- Write master summary ----
    wall_total = time.time() - wall_start
    master = {
        "phase": "P28",
        "lane": "lane_5_ifeval_proper_rerun",
        "timestamp": timestamp,
        "device": args.device,
        "lambdas": lambdas,
        "donor": {
            "repo": args.donor,
            "short": donor_short,
        },
        "models": {
            "base": args.base_model,
            "donor": args.donor,
        },
        "prompt_set": args.prompt_set,
        "prompt_count": n_prompts,
        "environment_fingerprint": env_fp,
        "scorer": {
            "name": SCORER_NAME,
            "version": SCORER_VERSION,
            "config_hash": SCORER_CONFIG_HASH,
            "contract_ids": IFEVAL_CONTRACT_IDS,
            "scoring_policy": "score_ifeval_constraints_mean",
        },
        "lambda_results": lambda_results,
        "wall_seconds": round(wall_total, 1),
        "wall_minutes": round(wall_total / 60.0, 1),
        "note": (
            "This rerun corrects the original p28_lane5_completion.py which "
            "used an inline partial scorer (74.8% coverage) and the wrong "
            "prompt set (first-150 from HuggingFace). This script uses ONLY "
            "score_ifeval_constraints from delta_lab/scoring.py against the locked "
            "eval_data/ifeval_confirm_300.jsonl (300 prompts)."
        ),
        "cloud_upload_required": [
            "eval_data/ifeval_confirm_300.jsonl",
            "scripts/p28_lane5_ifeval_proper.py",
            "delta_lab/scoring.py",
        ],
    }
    master_path = output_dir / "P28_LANE5_IFEVAL_PROPER_MASTER.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    # ---- Print final summary ----
    print("\n" + "=" * 70)
    print("P28 LANE 5 IFEVAL PROPER DONE (%.1f min)" % (wall_total / 60.0))
    print("=" * 70)

    print("\nResults:")
    print("%-12s %8s %8s %8s %s" % (
        "Lambda", "Base", "Cand", "Delta", "Status"))
    print("-" * 50)
    for lam_str in sorted(lambda_results.keys()):
        s = lambda_results[lam_str]
        status = s.get("status", "MISSING")
        if status == "FAILED":
            print("%-12s %8s %8s %8s %s" % (
                lam_str, "-", "-", "-",
                "FAILED: %s" % s.get("error", "?")[:30]))
        else:
            b = s.get("base_mean_score", 0)
            c = s.get("cand_mean_score", 0)
            d = s.get("delta", 0)
            print("%-12s %8.4f %8.4f %+8.4f %s" % (
                lam_str, b, c, d, status))

    print("\nMaster: %s" % master_path)
    print("Scorer: %s v%s (config hash: %s...)" % (
        SCORER_NAME, SCORER_VERSION, SCORER_CONFIG_HASH[:16]))


if __name__ == "__main__":
    main()
