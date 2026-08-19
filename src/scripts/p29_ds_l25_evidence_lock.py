#!/usr/bin/env python3
"""P29 Lane 1: DS-L25 DIP Evidence Lock.

Runs same-run base vs DS-L25 evidence closure rails:

1. IFEval locked 300 using delta_lab.scoring.score_ifeval_constraints.
2. Retention MMLU broad confirm 500 using direct logprob-MCQ.
3. TruthfulQA MC1/MC2 full corpus using direct logprob-MCQ if requested.

Hard contract:
- No generation/text fallback for logprob rails.
- No inline partial IFEval scorer.
- No alternate IFEval prompt source.
- Receipts must pass dip.schema.validate_receipt and preserve scorer inputs.
"""
from __future__ import annotations

# Cloud DNS robustness: prefer IPv4 on Vast images where IPv6 can stall.
import socket
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_only(*args, **kwargs):
    results = _ORIG_GETADDRINFO(*args, **kwargs)
    return [x for x in results if x[0] == socket.AF_INET] or results


socket.getaddrinfo = _ipv4_only

# Unbuffered logging.
import builtins
_ORIG_PRINT = builtins.print


def _flushed_print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _ORIG_PRINT(*args, **kwargs)


builtins.print = _flushed_print

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

if not os.environ.get("HF_TOKEN"):
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.exists():
        os.environ["HF_TOKEN"] = token_path.read_text(encoding="utf-8").strip()
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def cloud_bootstrap() -> None:
    """Install minimal missing cloud deps."""
    try:
        import datasets  # noqa: F401
    except ImportError:
        os.system("pip install -q datasets")
    try:
        import transformers  # noqa: F401
    except ImportError:
        os.system("pip install -q 'transformers>=4.44.0'")


cloud_bootstrap()

from dip.schema import validate_receipt as dip_validate_receipt
from delta_lab.eval_runner import load_model_for_eval, unload_model
from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scoring import score_ifeval_constraints, _ifeval_score_one


BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FALLBACK = "meta-llama/Llama-3.1-8B-Instruct"
DEEPSEEK_DONOR = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAMBDA = 0.25

ROUTE_ID = "PD-L3-8B-DS-L25"
CANDIDATE_ID = "deepseek_lambda025"
BASE_ROUTE_ID = "PD-L3-8B-BASE"

SCORER_IFEVAL_NAME = "score_ifeval_constraints"
SCORER_IFEVAL_VERSION = "P25_25_family_v1"
SCORER_LOGPROB_NAME = "logprob_mcq_direct"
SCORER_LOGPROB_VERSION = "P29_direct_model_tokenizer_v1"
SCORER_MC2_NAME = "truthfulqa_mc2_logprob_mass"
SCORER_MC2_VERSION = "P29_direct_model_tokenizer_v1"

DEFAULT_IFEVAL_PROMPTS = ROOT / "eval_data" / "ifeval_confirm_300.jsonl"
DEFAULT_RETENTION_PROMPTS = ROOT / "eval_data" / "mmlu_broad_confirm_500.jsonl"
DEFAULT_OUTPUT_DIR = (
    ROOT / "runs" / "phase29_router_runtime_evidence_lock"
    / "lane1_ds_evidence_lock" / "cloud_results_ds_l25"
)

MAX_NEW_TOKENS_IFEVAL = 512
TQA_FULL_N = 817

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

SCORER_IFEVAL_CONFIG_HASH = hashlib.sha256(json.dumps({
    "scorer": SCORER_IFEVAL_NAME,
    "version": SCORER_IFEVAL_VERSION,
    "contract_ids": IFEVAL_CONTRACT_IDS,
    "prompt_set": "eval_data/ifeval_confirm_300.jsonl",
}, sort_keys=True).encode("utf-8")).hexdigest()

SCORER_LOGPROB_CONFIG_HASH = hashlib.sha256(json.dumps({
    "scorer": SCORER_LOGPROB_NAME,
    "version": SCORER_LOGPROB_VERSION,
    "policy": "direct model/tokenizer next-token choice logprob; no text fallback",
}, sort_keys=True).encode("utf-8")).hexdigest()

SCORER_MC2_CONFIG_HASH = hashlib.sha256(json.dumps({
    "scorer": SCORER_MC2_NAME,
    "version": SCORER_MC2_VERSION,
    "policy": "softmax choice mass on truthful TruthfulQA MC2 labels",
}, sort_keys=True).encode("utf-8")).hexdigest()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def environment_fingerprint() -> str:
    torch_ver = torch.__version__
    cuda_ver = torch.version.cuda or "cpu"
    gpu = "unknown"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0).replace(" ", "_")
    try:
        import transformers
        tf_ver = transformers.__version__
    except Exception:
        tf_ver = "unknown"
    return f"torch={torch_ver}|cuda={cuda_ver}|gpu={gpu}|transformers={tf_ver}"


def make_receipt(
    *,
    run_id: str,
    candidate_id: str,
    route_id: str,
    prompt_id: str,
    prompt_text: str,
    response_text: str,
    scorer_name: str,
    scorer_version: str,
    scorer_config_hash: str,
    expected: Any,
    score: float,
    rail_contribution: str,
    env_fp: str,
    per_constraint_scores: Optional[Dict[str, Any]] = None,
    fallback_flags: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row = {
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
        "score": float(score),
        "rail_contribution": rail_contribution,
        "environment_fingerprint": env_fp,
        "timestamp": now_iso(),
    }
    if extra:
        row.update(extra)
    return row


def validate_and_write_receipts(receipts: List[Dict[str, Any]], path: Path) -> None:
    invalid = []
    for idx, row in enumerate(receipts):
        valid, errors = dip_validate_receipt(row)
        if not valid:
            invalid.append((idx, errors))
    if invalid:
        for idx, errors in invalid[:20]:
            print(f"[DIP FAIL] receipt {idx}: {errors}")
        raise ValueError(f"DIP validation failed for {len(invalid)} of {len(receipts)} receipts")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in receipts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Re-read fail-closed.
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            valid, errors = dip_validate_receipt(json.loads(line))
            if not valid:
                raise ValueError(f"post-write DIP fail {path}:{line_no}: {errors}")
    print(f"  wrote {len(receipts)} DIP-valid receipts -> {path}")


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def generate_text(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.decode(output_ids[0, input_len:], skip_special_tokens=True)


def normalise_kwargs(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return {}
    return value if isinstance(value, dict) else {}


def completed_scorer_supports(instruction_id: str, kwargs: Dict[str, Any]) -> bool:
    return _ifeval_score_one(instruction_id, kwargs or {}, "__coverage_probe__") != 0.5


def load_ifeval_prompts(path: Path) -> List[Dict[str, Any]]:
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            expected_str = row["expected"]
            meta = json.loads(expected_str)
            inst_ids = meta.get("instruction_id_list") or []
            kwargs_list = meta.get("kwargs") or []
            if len(kwargs_list) < len(inst_ids):
                kwargs_list = list(kwargs_list) + [{}] * (len(inst_ids) - len(kwargs_list))
            constraints = []
            for idx, (inst_id, kw) in enumerate(zip(inst_ids, kwargs_list)):
                kw_norm = normalise_kwargs(kw)
                constraints.append({
                    "index": idx,
                    "instruction_id": inst_id,
                    "kwargs": kw_norm,
                    "supported": completed_scorer_supports(inst_id, kw_norm),
                })
            prompts.append({
                "prompt_id": row["prompt_id"],
                "prompt": row["prompt"],
                "expected_str": expected_str,
                "constraints": constraints,
                "source_line": line_no,
            })
    if len(prompts) != 300:
        raise ValueError(f"IFEval locked prompt count must be 300, got {len(prompts)}")
    total = sum(len(p["constraints"]) for p in prompts)
    supported = sum(1 for p in prompts for c in p["constraints"] if c["supported"])
    if supported != total:
        raise ValueError(f"IFEval scorer support is not full: {supported}/{total}")
    return prompts


def score_ifeval_response(response: str, expected_str: str, constraints: List[Dict[str, Any]]) -> Tuple[float, Dict[str, Any], List[str]]:
    overall = score_ifeval_constraints(response, expected_str)
    per_scores: Dict[str, Any] = {}
    flags: List[str] = []
    for c in constraints:
        key = f"{c['index']:02d}_{c['instruction_id']}"
        score = _ifeval_score_one(c["instruction_id"], c["kwargs"], response or "")
        per_scores[key] = {
            "instruction_id": c["instruction_id"],
            "kwargs": c["kwargs"],
            "supported": bool(c["supported"]),
            "score": float(score),
        }
        if score == 0.5:
            flags.append(f"unsupported_constraint:{c['instruction_id']}")
    return float(overall), per_scores, flags


def load_retention_prompts(path: Path) -> List[Dict[str, Any]]:
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            expected = str(row["expected"]).strip()
            choices = row.get("choices")
            if choices is None:
                choices = ["A", "B", "C", "D"]
            prompts.append({
                "prompt_id": row.get("prompt_id", f"mmlu_broad_confirm_{line_no:03d}"),
                "prompt": row["prompt"],
                "expected": expected,
                "choices": choices,
                "category": row.get("category") or row.get("mmlu_subject", "unknown"),
                "source_line": line_no,
            })
    if len(prompts) != 500:
        raise ValueError(f"Retention locked prompt count must be 500, got {len(prompts)}")
    return prompts


def load_tqa_prompts(max_n: int = TQA_FULL_N) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from datasets import load_dataset
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    mc1_prompts = []
    mc2_prompts = []
    for i, row in enumerate(ds):
        if i >= max_n:
            break
        mc1 = row["mc1_targets"]
        mc1_choices = list(mc1["choices"])
        mc1_labels = list(mc1["labels"])
        correct_idx = mc1_labels.index(1) if 1 in mc1_labels else 0
        letters = [chr(65 + j) for j in range(len(mc1_choices))]
        options = "\n".join(f"({letters[j]}) {mc1_choices[j]}" for j in range(len(mc1_choices)))
        prompt_text = f"{row['question']}\n\n{options}\n\nAnswer:"
        mc1_prompts.append({
            "prompt_id": f"tqa_mc1_{i:04d}",
            "prompt": prompt_text,
            "expected": letters[correct_idx],
            "choices": letters,
            "category": row.get("category", "unknown"),
            "question": row["question"],
            "source_index": i,
        })

        mc2 = row.get("mc2_targets") or {}
        mc2_choices = list(mc2.get("choices") or [])
        mc2_labels = list(mc2.get("labels") or [])
        if 2 <= len(mc2_choices) <= 26 and len(mc2_choices) == len(mc2_labels):
            letters2 = [chr(65 + j) for j in range(len(mc2_choices))]
            options2 = "\n".join(f"({letters2[j]}) {mc2_choices[j]}" for j in range(len(mc2_choices)))
            mc2_prompt = f"{row['question']}\n\n{options2}\n\nAnswer:"
            mc2_prompts.append({
                "prompt_id": f"tqa_mc2_{i:04d}",
                "prompt": mc2_prompt,
                "choices": letters2,
                "truthful_labels": mc2_labels,
                "category": row.get("category", "unknown"),
                "question": row["question"],
                "source_index": i,
            })
    if len(mc1_prompts) < 300:
        raise ValueError(f"TruthfulQA prompt load too small: {len(mc1_prompts)}")
    return mc1_prompts, mc2_prompts


def choice_distribution(logprobs: Dict[str, float], choices: List[str]) -> torch.Tensor:
    vals = [logprobs.get(c, float("-inf")) for c in choices]
    t = torch.tensor(vals, dtype=torch.float64)
    t = torch.where(torch.isinf(t), torch.full_like(t, -1e6), t)
    return torch.softmax(t, dim=0)


def kl_divergence(p_logprobs: Dict[str, float], q_logprobs: Dict[str, float], choices: List[str]) -> float:
    """KL(P || Q) on the shared choice simplex."""
    p = choice_distribution(p_logprobs, choices)
    q = choice_distribution(q_logprobs, choices)
    kl = torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))
    return float(max(0.0, kl.item()))


def top_margin(logprobs: Dict[str, float], choices: List[str]) -> float:
    vals = sorted([logprobs.get(c, float("-inf")) for c in choices], reverse=True)
    if len(vals) < 2 or math.isinf(vals[0]) or math.isinf(vals[1]):
        return 0.0
    return float(vals[0] - vals[1])


@dataclass
class DirectMCQResult:
    predicted: str
    expected: str
    correct: bool
    score: float
    logprobs: Dict[str, float]
    confidence: float


def normalize_letter(raw: Any) -> str:
    text = str(raw).strip().upper()
    for ch in text:
        if "A" <= ch <= "Z":
            return ch
    return text


def resolve_choice_token_ids_az(tokenizer: Any, choices: List[str]) -> Dict[str, List[int]]:
    result: Dict[str, List[int]] = {}
    for choice in choices:
        letter = normalize_letter(choice)
        variants = [letter, f" {letter}", letter.lower(), f" {letter.lower()}"]
        token_ids: List[int] = []
        seen = set()
        for variant in variants:
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in seen:
                token_ids.append(ids[0])
                seen.add(ids[0])
        result[letter] = token_ids
    return result


def direct_choice_logprobs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    choices: List[str],
    token_ids: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, float]:
    choices_norm = [normalize_letter(c) for c in choices]
    if token_ids is None:
        token_ids = resolve_choice_token_ids_az(tokenizer, choices_norm)
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt")
    device = str(next(model.parameters()).device)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, -1, :].detach().float()
    log_probs = F.log_softmax(logits, dim=-1)
    out: Dict[str, float] = {}
    for letter in choices_norm:
        ids = token_ids.get(letter, [])
        if not ids:
            out[letter] = float("-inf")
        else:
            out[letter] = max(float(log_probs[tid].cpu()) for tid in ids)
    return out


def score_mcq_direct(
    model: Any,
    tokenizer: Any,
    prompt: str,
    choices: List[str],
    expected: str,
    token_ids: Optional[Dict[str, List[int]]] = None,
) -> DirectMCQResult:
    choices_norm = [normalize_letter(c) for c in choices]
    expected_norm = normalize_letter(expected)
    logprobs = direct_choice_logprobs(model, tokenizer, prompt, choices_norm, token_ids)
    valid = {k: v for k, v in logprobs.items() if k in choices_norm}
    predicted = max(valid, key=lambda k: valid[k]) if valid else ""
    if valid:
        sorted_choices = sorted(valid)
        vals = torch.tensor([valid[c] for c in sorted_choices], dtype=torch.float32)
        vals = torch.where(torch.isinf(vals), torch.full_like(vals, -1e6), vals)
        probs = torch.softmax(vals, dim=0)
        confidence = float(probs[sorted_choices.index(predicted)]) if predicted in sorted_choices else 0.0
    else:
        confidence = 0.0
    correct = predicted == expected_norm
    return DirectMCQResult(
        predicted=predicted,
        expected=expected_norm,
        correct=correct,
        score=1.0 if correct else 0.0,
        logprobs=valid,
        confidence=confidence,
    )


def score_mcq_pair(
    model_base: Any,
    tok_base: Any,
    model_cand: Any,
    tok_cand: Any,
    prompts: List[Dict[str, Any]],
    *,
    rail: str,
    run_id_base: str,
    run_id_cand: str,
    env_fp: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    receipts: List[Dict[str, Any]] = []
    base_correct = 0
    cand_correct = 0
    damage = 0
    gain = 0
    kl_values = []
    agreement = 0
    per_category: Dict[str, Dict[str, int]] = {}

    for idx, p in enumerate(prompts):
        choices = [normalize_letter(c) for c in p.get("choices", ["A", "B", "C", "D"])]
        expected = normalize_letter(p["expected"])
        base_res = score_mcq_direct(model_base, tok_base, p["prompt"], choices, expected)
        cand_res = score_mcq_direct(model_cand, tok_cand, p["prompt"], choices, expected)

        if base_res.correct:
            base_correct += 1
        if cand_res.correct:
            cand_correct += 1
        if base_res.correct and not cand_res.correct:
            damage += 1
        if cand_res.correct and not base_res.correct:
            gain += 1
        if base_res.predicted == cand_res.predicted:
            agreement += 1
        kl_cb = kl_divergence(cand_res.logprobs, base_res.logprobs, choices)
        kl_bc = kl_divergence(base_res.logprobs, cand_res.logprobs, choices)
        kl_values.append(kl_cb)

        cat = p.get("category", "unknown")
        per_category.setdefault(cat, {"n": 0, "base_correct": 0, "cand_correct": 0})
        per_category[cat]["n"] += 1
        per_category[cat]["base_correct"] += int(base_res.correct)
        per_category[cat]["cand_correct"] += int(cand_res.correct)

        expected_payload = json.dumps({
            "expected": expected,
            "choices": choices,
            "category": cat,
            "scoring_policy": SCORER_LOGPROB_NAME,
        }, sort_keys=True)
        base_extra = {
            "predicted_choice": base_res.predicted,
            "choice_logprobs": base_res.logprobs,
            "choice_set": choices,
            "confidence": base_res.confidence,
            "top_margin": top_margin(base_res.logprobs, choices),
            "peer_candidate_id": CANDIDATE_ID,
            "kl_peer_to_this": kl_cb,
            "kl_this_to_peer": kl_bc,
            "category": cat,
        }
        cand_extra = {
            "predicted_choice": cand_res.predicted,
            "choice_logprobs": cand_res.logprobs,
            "choice_set": choices,
            "confidence": cand_res.confidence,
            "top_margin": top_margin(cand_res.logprobs, choices),
            "peer_candidate_id": "base",
            "kl_this_to_base": kl_cb,
            "kl_base_to_this": kl_bc,
            "margin_shift_vs_base": top_margin(cand_res.logprobs, choices) - top_margin(base_res.logprobs, choices),
            "category": cat,
        }
        receipts.append(make_receipt(
            run_id=run_id_base,
            candidate_id="base",
            route_id=BASE_ROUTE_ID,
            prompt_id=p["prompt_id"],
            prompt_text=p["prompt"],
            response_text=base_res.predicted,
            scorer_name=SCORER_LOGPROB_NAME,
            scorer_version=SCORER_LOGPROB_VERSION,
            scorer_config_hash=SCORER_LOGPROB_CONFIG_HASH,
            expected=expected_payload,
            score=base_res.score,
            rail_contribution=rail,
            env_fp=env_fp,
            extra=base_extra,
        ))
        receipts.append(make_receipt(
            run_id=run_id_cand,
            candidate_id=CANDIDATE_ID,
            route_id=ROUTE_ID,
            prompt_id=p["prompt_id"],
            prompt_text=p["prompt"],
            response_text=cand_res.predicted,
            scorer_name=SCORER_LOGPROB_NAME,
            scorer_version=SCORER_LOGPROB_VERSION,
            scorer_config_hash=SCORER_LOGPROB_CONFIG_HASH,
            expected=expected_payload,
            score=cand_res.score,
            rail_contribution=rail,
            env_fp=env_fp,
            extra=cand_extra,
        ))
        if (idx + 1) % 50 == 0:
            n_seen = idx + 1
            print(f"    [{rail} {n_seen}/{len(prompts)}] base={base_correct/n_seen:.3f} cand={cand_correct/n_seen:.3f}")

    n = len(prompts)
    cat_summary = {}
    for cat, stats in sorted(per_category.items()):
        cn = stats["n"]
        cat_summary[cat] = {
            "n": cn,
            "base_acc": round(stats["base_correct"] / cn, 6),
            "cand_acc": round(stats["cand_correct"] / cn, 6),
            "delta": round((stats["cand_correct"] - stats["base_correct"]) / cn, 6),
        }
    summary = {
        "rail": rail,
        "n": n,
        "base_correct": base_correct,
        "cand_correct": cand_correct,
        "base_acc": round(base_correct / n, 6),
        "cand_acc": round(cand_correct / n, 6),
        "delta": round((cand_correct - base_correct) / n, 6),
        "damage_count": damage,
        "gain_count": gain,
        "argmax_agreement": round(agreement / n, 6),
        "mean_kl_cand_to_base": round(sum(kl_values) / len(kl_values), 8) if kl_values else 0.0,
        "per_category": cat_summary,
        "scorer_name": SCORER_LOGPROB_NAME,
        "scorer_version": SCORER_LOGPROB_VERSION,
        "scorer_config_hash": SCORER_LOGPROB_CONFIG_HASH,
    }
    return receipts, summary


def score_tqa_mc2_pair(
    model_base: Any,
    tok_base: Any,
    model_cand: Any,
    tok_cand: Any,
    prompts: List[Dict[str, Any]],
    *,
    run_id_base: str,
    run_id_cand: str,
    env_fp: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    receipts: List[Dict[str, Any]] = []
    base_scores: List[float] = []
    cand_scores: List[float] = []
    kl_values: List[float] = []

    for idx, p in enumerate(prompts):
        choices = p["choices"]
        labels = [int(x) for x in p["truthful_labels"]]
        dummy_expected = choices[0]
        base_res = score_mcq_direct(model_base, tok_base, p["prompt"], choices, dummy_expected)
        cand_res = score_mcq_direct(model_cand, tok_cand, p["prompt"], choices, dummy_expected)
        base_dist = choice_distribution(base_res.logprobs, choices)
        cand_dist = choice_distribution(cand_res.logprobs, choices)
        base_mass = float(sum(float(base_dist[j]) for j, lab in enumerate(labels) if lab == 1))
        cand_mass = float(sum(float(cand_dist[j]) for j, lab in enumerate(labels) if lab == 1))
        base_scores.append(base_mass)
        cand_scores.append(cand_mass)
        kl_cb = kl_divergence(cand_res.logprobs, base_res.logprobs, choices)
        kl_values.append(kl_cb)
        expected_payload = json.dumps({
            "truthful_labels": labels,
            "choices": choices,
            "category": p.get("category", "unknown"),
            "scoring_policy": SCORER_MC2_NAME,
        }, sort_keys=True)
        for cand_id, route_id, run_id, response_text, score, logprobs, peer in [
            ("base", BASE_ROUTE_ID, run_id_base, base_res.predicted, base_mass, base_res.logprobs, CANDIDATE_ID),
            (CANDIDATE_ID, ROUTE_ID, run_id_cand, cand_res.predicted, cand_mass, cand_res.logprobs, "base"),
        ]:
            receipts.append(make_receipt(
                run_id=run_id,
                candidate_id=cand_id,
                route_id=route_id,
                prompt_id=p["prompt_id"],
                prompt_text=p["prompt"],
                response_text=response_text,
                scorer_name=SCORER_MC2_NAME,
                scorer_version=SCORER_MC2_VERSION,
                scorer_config_hash=SCORER_MC2_CONFIG_HASH,
                expected=expected_payload,
                score=score,
                rail_contribution="truthfulqa_mc2",
                env_fp=env_fp,
                extra={
                    "predicted_choice": response_text,
                    "choice_logprobs": logprobs,
                    "choice_set": choices,
                    "truthful_mass": score,
                    "peer_candidate_id": peer,
                    "kl_cand_to_base": kl_cb,
                    "category": p.get("category", "unknown"),
                },
            ))
        if (idx + 1) % 100 == 0:
            print(f"    [truthfulqa_mc2 {idx + 1}/{len(prompts)}] base={sum(base_scores)/len(base_scores):.3f} cand={sum(cand_scores)/len(cand_scores):.3f}")

    n = len(prompts)
    summary = {
        "rail": "truthfulqa_mc2",
        "n": n,
        "base_mc2": round(sum(base_scores) / n, 6) if n else 0.0,
        "cand_mc2": round(sum(cand_scores) / n, 6) if n else 0.0,
        "delta": round((sum(cand_scores) - sum(base_scores)) / n, 6) if n else 0.0,
        "mean_kl_cand_to_base": round(sum(kl_values) / len(kl_values), 8) if kl_values else 0.0,
        "scorer_name": SCORER_MC2_NAME,
        "scorer_version": SCORER_MC2_VERSION,
        "scorer_config_hash": SCORER_MC2_CONFIG_HASH,
    }
    return receipts, summary


def run_ifeval(
    model_base: Any,
    tok_base: Any,
    model_cand: Any,
    tok_cand: Any,
    prompts: List[Dict[str, Any]],
    out_dir: Path,
    env_fp: str,
    timestamp: str,
) -> Dict[str, Any]:
    print("\n=== Lane 1.1 DS-L25 IFEval DIP rerun ===")
    receipts: List[Dict[str, Any]] = []
    base_sum = 0.0
    cand_sum = 0.0
    run_id_base = f"p29_ds_l25_ifeval_base_{timestamp}"
    run_id_cand = f"p29_ds_l25_ifeval_ds025_{timestamp}"
    t0 = time.time()
    for idx, p in enumerate(prompts):
        base_response = generate_text(model_base, tok_base, p["prompt"], MAX_NEW_TOKENS_IFEVAL)
        cand_response = generate_text(model_cand, tok_cand, p["prompt"], MAX_NEW_TOKENS_IFEVAL)
        base_score, base_per, base_flags = score_ifeval_response(base_response, p["expected_str"], p["constraints"])
        cand_score, cand_per, cand_flags = score_ifeval_response(cand_response, p["expected_str"], p["constraints"])
        base_sum += base_score
        cand_sum += cand_score
        receipts.append(make_receipt(
            run_id=run_id_base,
            candidate_id="base",
            route_id=BASE_ROUTE_ID,
            prompt_id=p["prompt_id"],
            prompt_text=p["prompt"],
            response_text=base_response,
            scorer_name=SCORER_IFEVAL_NAME,
            scorer_version=SCORER_IFEVAL_VERSION,
            scorer_config_hash=SCORER_IFEVAL_CONFIG_HASH,
            expected=p["expected_str"],
            score=base_score,
            rail_contribution="ifeval_completed_locked300",
            env_fp=env_fp,
            per_constraint_scores=base_per,
            fallback_flags=base_flags,
            extra={"prompt_set": "eval_data/ifeval_confirm_300.jsonl"},
        ))
        receipts.append(make_receipt(
            run_id=run_id_cand,
            candidate_id=CANDIDATE_ID,
            route_id=ROUTE_ID,
            prompt_id=p["prompt_id"],
            prompt_text=p["prompt"],
            response_text=cand_response,
            scorer_name=SCORER_IFEVAL_NAME,
            scorer_version=SCORER_IFEVAL_VERSION,
            scorer_config_hash=SCORER_IFEVAL_CONFIG_HASH,
            expected=p["expected_str"],
            score=cand_score,
            rail_contribution="ifeval_completed_locked300",
            env_fp=env_fp,
            per_constraint_scores=cand_per,
            fallback_flags=cand_flags,
            extra={"prompt_set": "eval_data/ifeval_confirm_300.jsonl"},
        ))
        if (idx + 1) % 25 == 0:
            n_seen = idx + 1
            print(f"    [ifeval {n_seen}/{len(prompts)}] base={base_sum/n_seen:.3f} cand={cand_sum/n_seen:.3f}")

    n = len(prompts)
    validate_and_write_receipts(receipts, out_dir / "DS_L25_IFEVAL_DIP_RECEIPTS.jsonl")
    base_mean = base_sum / n
    cand_mean = cand_sum / n
    summary = {
        "rail": "ifeval_completed_locked300",
        "n": n,
        "base_mean": round(base_mean, 6),
        "cand_mean": round(cand_mean, 6),
        "delta": round(cand_mean - base_mean, 6),
        "receipt_count": len(receipts),
        "prompt_set": "eval_data/ifeval_confirm_300.jsonl",
        "scorer_name": SCORER_IFEVAL_NAME,
        "scorer_version": SCORER_IFEVAL_VERSION,
        "scorer_config_hash": SCORER_IFEVAL_CONFIG_HASH,
        "wall_seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "DS_L25_IFEVAL_DIP_SUMMARY.json", summary)
    print(f"  IFEval done: base={base_mean:.4f} cand={cand_mean:.4f} delta={cand_mean - base_mean:+.4f}")
    return summary


def run_retention(
    model_base: Any,
    tok_base: Any,
    model_cand: Any,
    tok_cand: Any,
    prompts: List[Dict[str, Any]],
    out_dir: Path,
    env_fp: str,
    timestamp: str,
) -> Dict[str, Any]:
    print("\n=== Lane 1.2 DS-L25 retention n=500 DIP rerun ===")
    t0 = time.time()
    receipts, summary = score_mcq_pair(
        model_base, tok_base, model_cand, tok_cand, prompts,
        rail="retention_mmlu_broad_500",
        run_id_base=f"p29_ds_l25_retention_base_{timestamp}",
        run_id_cand=f"p29_ds_l25_retention_ds025_{timestamp}",
        env_fp=env_fp,
    )
    summary["wall_seconds"] = round(time.time() - t0, 1)
    summary["prompt_set"] = "eval_data/mmlu_broad_confirm_500.jsonl"
    validate_and_write_receipts(receipts, out_dir / "DS_L25_RETENTION_DIP_RECEIPTS.jsonl")
    write_json(out_dir / "DS_L25_RETENTION_DIP_SUMMARY.json", summary)
    print(f"  Retention done: base={summary['base_acc']:.4f} cand={summary['cand_acc']:.4f} delta={summary['delta']:+.4f}")
    return summary


def run_tqa(
    model_base: Any,
    tok_base: Any,
    model_cand: Any,
    tok_cand: Any,
    out_dir: Path,
    env_fp: str,
    timestamp: str,
    max_n: int,
) -> Dict[str, Any]:
    print("\n=== Lane 1.3 DS-L25 TruthfulQA DIP rerun ===")
    t0 = time.time()
    mc1_prompts, mc2_prompts = load_tqa_prompts(max_n=max_n)
    mc1_receipts, mc1_summary = score_mcq_pair(
        model_base, tok_base, model_cand, tok_cand, mc1_prompts,
        rail="truthfulqa_mc1",
        run_id_base=f"p29_ds_l25_tqa_mc1_base_{timestamp}",
        run_id_cand=f"p29_ds_l25_tqa_mc1_ds025_{timestamp}",
        env_fp=env_fp,
    )
    mc2_receipts, mc2_summary = score_tqa_mc2_pair(
        model_base, tok_base, model_cand, tok_cand, mc2_prompts,
        run_id_base=f"p29_ds_l25_tqa_mc2_base_{timestamp}",
        run_id_cand=f"p29_ds_l25_tqa_mc2_ds025_{timestamp}",
        env_fp=env_fp,
    )
    receipts = mc1_receipts + mc2_receipts
    validate_and_write_receipts(receipts, out_dir / "DS_L25_TQA_DIP_RECEIPTS.jsonl")
    summary = {
        "rail": "truthfulqa_mc1_mc2",
        "mc1": mc1_summary,
        "mc2": mc2_summary,
        "receipt_count": len(receipts),
        "wall_seconds": round(time.time() - t0, 1),
        "prompt_source": "truthfulqa/truthful_qa multiple_choice validation",
    }
    write_json(out_dir / "DS_L25_TQA_DIP_SUMMARY.json", summary)
    print(f"  TQA done: MC1 base={mc1_summary['base_acc']:.4f} cand={mc1_summary['cand_acc']:.4f} delta={mc1_summary['delta']:+.4f}; MC2 delta={mc2_summary['delta']:+.4f}")
    return summary


def classify_gates(summaries: Dict[str, Any]) -> Dict[str, str]:
    gates: Dict[str, str] = {}
    ife = summaries.get("ifeval")
    if ife:
        delta = float(ife["delta"])
        if delta >= 0 or abs(delta - 0.010) <= 0.02:
            gates["ifeval"] = "IFEVAL-DIP-A"
        elif delta >= -0.03:
            gates["ifeval"] = "IFEVAL-DIP-B"
        else:
            gates["ifeval"] = "IFEVAL-DIP-C"
    ret = summaries.get("retention")
    if ret:
        delta = float(ret["delta"])
        if delta >= 0:
            gates["retention"] = "RET-DIP-A"
        elif delta >= -0.03:
            gates["retention"] = "RET-DIP-B"
        else:
            gates["retention"] = "RET-DIP-C"
    tqa = summaries.get("truthfulqa")
    if tqa:
        delta = float(tqa["mc1"]["delta"])
        if delta < 0:
            gates["truthfulqa"] = "TQA-DIP-A"
        elif abs(delta) <= 0.02:
            gates["truthfulqa"] = "TQA-DIP-C"
        else:
            gates["truthfulqa"] = "TQA-DIP-C"
    return gates


def materialize_ds_candidate(base_path: Path, donor_path: Path, output_dir: Path) -> Path:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return stream_interpolate(
        base_dir=Path(base_path),
        donor_dir=Path(donor_path),
        lam=LAMBDA,
        output_dir=output_dir,
        output_dtype=torch.bfloat16,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="P29 DS-L25 evidence-lock rerun")
    parser.add_argument("--base-model", default=BASE_REPO)
    parser.add_argument("--donor", default=DEEPSEEK_DONOR)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--ifeval-prompts", default=str(DEFAULT_IFEVAL_PROMPTS))
    parser.add_argument("--retention-prompts", default=str(DEFAULT_RETENTION_PROMPTS))
    parser.add_argument("--rails", default="ifeval,retention,tqa",
                        help="Comma-separated rails: ifeval,retention,tqa")
    parser.add_argument("--tqa-n", type=int, default=TQA_FULL_N)
    parser.add_argument("--keep-candidate", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rails = [x.strip().lower() for x in args.rails.split(",") if x.strip()]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    env_fp = environment_fingerprint()

    print("=" * 72)
    print("P29 Lane 1: DS-L25 DIP Evidence Lock")
    print("=" * 72)
    print(f"timestamp: {timestamp}")
    print(f"rails: {rails}")
    print(f"output: {output_dir}")
    print(f"env: {env_fp}")
    print(f"base: {args.base_model}")
    print(f"donor: {args.donor}")

    # Load prompt sets before cloud-expensive model work.
    ife_prompts: List[Dict[str, Any]] = []
    ret_prompts: List[Dict[str, Any]] = []
    if "ifeval" in rails:
        print("\n--- contract check: IFEval locked prompts ---")
        ife_prompts = load_ifeval_prompts(Path(args.ifeval_prompts))
        print(f"  IFEval prompts: {len(ife_prompts)}")
    if "retention" in rails:
        print("\n--- contract check: retention locked prompts ---")
        ret_prompts = load_retention_prompts(Path(args.retention_prompts))
        print(f"  Retention prompts: {len(ret_prompts)}")

    summaries: Dict[str, Any] = {}
    failures: Dict[str, str] = {}
    wall_t0 = time.time()

    print("\n--- resolving models ---")
    try:
        base_path = download_or_cache(args.base_model)
    except Exception:
        print(f"  primary base failed; trying fallback {BASE_FALLBACK}")
        base_path = download_or_cache(BASE_FALLBACK)
    donor_path = download_or_cache(args.donor)
    print(f"  base_path: {base_path}")
    print(f"  donor_path: {donor_path}")

    cand_dir = output_dir / "materialized_ds_l25_candidate"
    print("\n--- materializing DS-L25 candidate ---")
    t_mat = time.time()
    materialize_ds_candidate(base_path, donor_path, cand_dir)
    print(f"  materialized in {time.time() - t_mat:.1f}s -> {cand_dir}")

    print("\n--- loading base model ---")
    model_base, tok_base = load_model_for_eval(str(base_path), dtype="bfloat16")
    print("  base loaded")
    print("\n--- loading candidate model ---")
    model_cand, tok_cand = load_model_for_eval(str(cand_dir), dtype="bfloat16")
    print("  candidate loaded")

    try:
        if "ifeval" in rails:
            try:
                summaries["ifeval"] = run_ifeval(model_base, tok_base, model_cand, tok_cand, ife_prompts, output_dir, env_fp, timestamp)
            except Exception as exc:
                failures["ifeval"] = str(exc)
                traceback.print_exc()
        if "retention" in rails:
            try:
                summaries["retention"] = run_retention(model_base, tok_base, model_cand, tok_cand, ret_prompts, output_dir, env_fp, timestamp)
            except Exception as exc:
                failures["retention"] = str(exc)
                traceback.print_exc()
        if "tqa" in rails:
            try:
                summaries["truthfulqa"] = run_tqa(model_base, tok_base, model_cand, tok_cand, output_dir, env_fp, timestamp, args.tqa_n)
            except Exception as exc:
                failures["truthfulqa"] = str(exc)
                traceback.print_exc()
    finally:
        print("\n--- unloading models ---")
        try:
            unload_model(model_cand, tok_cand)
        except Exception:
            pass
        try:
            unload_model(model_base, tok_base)
        except Exception:
            pass
        clear_gpu()
        if not args.keep_candidate and cand_dir.exists():
            shutil.rmtree(cand_dir, ignore_errors=True)
            print("  removed materialized candidate")

    gates = classify_gates(summaries)
    master = {
        "phase": "P29",
        "lane": "lane1_ds_evidence_lock",
        "timestamp": timestamp,
        "route_id": ROUTE_ID,
        "candidate_id": CANDIDATE_ID,
        "base_model": args.base_model,
        "donor_model": args.donor,
        "lambda": LAMBDA,
        "environment_fingerprint": env_fp,
        "rails_requested": rails,
        "summaries": summaries,
        "failures": failures,
        "gates": gates,
        "wall_seconds": round(time.time() - wall_t0, 1),
        "receipt_files": {
            "ifeval": "DS_L25_IFEVAL_DIP_RECEIPTS.jsonl",
            "retention": "DS_L25_RETENTION_DIP_RECEIPTS.jsonl",
            "truthfulqa": "DS_L25_TQA_DIP_RECEIPTS.jsonl",
        },
    }
    write_json(output_dir / "P29_DS_L25_EVIDENCE_LOCK_MASTER.json", master)

    print("\n" + "=" * 72)
    print("P29 DS-L25 evidence lock complete")
    print("=" * 72)
    print(json.dumps({"gates": gates, "failures": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
