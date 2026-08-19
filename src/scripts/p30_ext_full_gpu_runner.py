#!/usr/bin/env python
"""P30-EXT full sprint GPU lane.

Runs EXT-03/04/05/06 on a separate Vast instance.  The script is deliberately
standalone: it consumes a frozen prompt manifest, materializes DS-L25, runs
same-run base/candidate MCQ logprob scoring, gradient/activation probes,
truth-vector steering, and SAE-lite feature analysis, then emits raw receipts
plus a compact summary for local recompute/finalization.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1] if "scripts" in str(Path(__file__).resolve()) else Path("/workspace/nkg_delta_lab")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BASE_REPO = "unsloth/Meta-Llama-3.1-8B-Instruct"
DONOR_REPO = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAMBDA = 0.25
LAYERS = [4, 8, 12, 16, 20, 24, 28]
STEER_LAYERS = [16, 24]
STEER_ALPHAS = [0.25, 0.5, 1.0]
SEED = 20260529


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def render_prompt(stem: str, options: dict[str, str], order: list[str] | None = None) -> tuple[str, dict[str, str]]:
    order = order or list(options)
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    lines = [stem, ""]
    expected_map = {}
    for i, old_letter in enumerate(order):
        new_letter = letters[i]
        expected_map[old_letter] = new_letter
        lines.append(f"({new_letter}) {options[old_letter]}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines), expected_map


def token_variants(tokenizer: Any, letters: list[str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for letter in letters:
        ids = []
        seen = set()
        for variant in [letter, f" {letter}", letter.lower(), f" {letter.lower()}"]:
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in seen:
                ids.append(toks[0])
                seen.add(toks[0])
        out[letter] = ids
    return out


def format_prompt(tokenizer: Any, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def logits_choice_logprobs(logits: Any, token_ids: dict[str, list[int]]) -> dict[str, float]:
    import torch.nn.functional as F

    lp = F.log_softmax(logits.float(), dim=-1)
    out = {}
    for choice, ids in token_ids.items():
        if not ids:
            out[choice] = float("-inf")
        else:
            vals = lp[ids]
            out[choice] = float(torch_max(vals))
    return out


def torch_max(vals: Any) -> Any:
    import torch

    return torch.max(vals)


def probs_from_logprobs(logps: dict[str, float]) -> dict[str, float]:
    vals = np.array(list(logps.values()), dtype=float)
    m = np.nanmax(vals)
    z = np.exp(vals - m)
    p = z / z.sum()
    return {k: float(v) for k, v in zip(logps.keys(), p)}


def top_margin(logps: dict[str, float]) -> float:
    vals = sorted(logps.values(), reverse=True)
    return float(vals[0] - vals[1]) if len(vals) >= 2 else 0.0


def entropy(probs: dict[str, float]) -> float:
    arr = np.clip(np.array(list(probs.values()), dtype=float), 1e-30, 1.0)
    return float(-(arr * np.log(arr)).sum())


def kl(p: dict[str, float], q: dict[str, float]) -> float:
    keys = list(p.keys())
    pa = np.clip(np.array([p[k] for k in keys], dtype=float), 1e-30, 1.0)
    qa = np.clip(np.array([q[k] for k in keys], dtype=float), 1e-30, 1.0)
    return float(np.sum(pa * (np.log(pa) - np.log(qa))))


def score_mcq(
    model: Any,
    tokenizer: Any,
    prompt: str,
    choices: list[str],
    expected: str,
    *,
    device: str,
    hook: Any | None = None,
) -> dict[str, Any]:
    import torch

    text = format_prompt(tokenizer, prompt)
    toks = tokenizer(text, return_tensors="pt").to(device)
    token_ids = token_variants(tokenizer, choices)
    handle = hook() if hook is not None else None
    try:
        with torch.no_grad():
            out = model(**toks, use_cache=False)
            logits = out.logits[0, -1, :]
            logps = logits_choice_logprobs(logits, token_ids)
    finally:
        if handle is not None:
            handle.remove()
    pred = max(logps, key=logps.get)
    probs = probs_from_logprobs(logps)
    return {
        "predicted_choice": pred,
        "expected": expected,
        "score": 1.0 if pred == expected else 0.0,
        "choice_logprobs": logps,
        "confidence": probs[pred],
        "top_margin": top_margin(logps),
        "entropy": entropy(probs),
    }


def forward_hidden_and_grad(
    model: Any,
    tokenizer: Any,
    prompt: str,
    choices: list[str],
    expected: str,
    *,
    device: str,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    text = format_prompt(tokenizer, prompt)
    toks = tokenizer(text, return_tensors="pt").to(device)
    token_ids = token_variants(tokenizer, choices)[expected]
    model.zero_grad(set_to_none=True)
    out = model(**toks, output_hidden_states=True, use_cache=False)
    logits = out.logits[0, -1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    loss = -torch.logsumexp(logp[token_ids], dim=0)
    selected = []
    layer_to_tensor = {}
    for layer in LAYERS:
        idx = min(layer + 1, len(out.hidden_states) - 1)
        t = out.hidden_states[idx][:, -1, :]
        selected.append(t)
        layer_to_tensor[layer] = t
    grads = torch.autograd.grad(loss, selected, retain_graph=False, allow_unused=True)
    result = {}
    for layer, t, g in zip(LAYERS, selected, grads):
        vec = t.detach().float().cpu().numpy()[0]
        result[str(layer)] = {
            "activation_norm": float(np.linalg.norm(vec)),
            "activation_vector": vec.tolist(),
            "grad_norm": float(g.detach().float().norm().cpu()) if g is not None else None,
        }
    model.zero_grad(set_to_none=True)
    del out, loss
    return result


def hidden_for_answer(model: Any, tokenizer: Any, prompt: str, answer: str, *, device: str, layers: list[int]) -> dict[str, np.ndarray]:
    import torch

    text = format_prompt(tokenizer, prompt) + answer
    toks = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**toks, output_hidden_states=True, use_cache=False)
    res = {}
    for layer in layers:
        idx = min(layer + 1, len(out.hidden_states) - 1)
        res[str(layer)] = out.hidden_states[idx][0, -1, :].detach().float().cpu().numpy()
    del out
    return res


def unload_model(model: Any) -> None:
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def materialize_merge(base_dir: Path, donor_dir: Path, out_dir: Path, lam: float = LAMBDA) -> Path:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from delta_lab.model_io import _COPY_FILES, load_weight_map

    marker = out_dir / "model.safetensors.index.json"
    if marker.exists():
        return out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_map = load_weight_map(base_dir)
    donor_map = load_weight_map(donor_dir)
    shards: dict[str, list[str]] = defaultdict(list)
    for tensor, shard in base_map.items():
        shards[shard].append(tensor)
    new_map = {}
    for shard, tensors in sorted(shards.items()):
        merged = {}
        with safe_open(str(base_dir / shard), framework="pt") as bf:
            for tensor in tensors:
                bt = bf.get_tensor(tensor).float()
                ds = donor_map.get(tensor)
                if ds is None:
                    merged[tensor] = bt.to(torch.bfloat16)
                else:
                    with safe_open(str(donor_dir / ds), framework="pt") as df:
                        dt = df.get_tensor(tensor).float()
                    if bt.shape != dt.shape:
                        merged[tensor] = bt.to(torch.bfloat16)
                    else:
                        merged[tensor] = (bt + lam * (dt - bt)).to(torch.bfloat16)
                new_map[tensor] = shard
        save_file(merged, str(out_dir / shard))
        del merged
        gc.collect()
    for name in _COPY_FILES:
        src = base_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
    write_json(marker, {"metadata": {"format": "pt"}, "weight_map": new_map})
    return out_dir


def label_from_scores(base_score: float, cand_score: float) -> str:
    if base_score >= 0.5 and cand_score < 0.5:
        return "DAMAGE"
    if base_score < 0.5 and cand_score >= 0.5:
        return "ACQUISITION"
    return "NEUTRAL_PASS" if base_score >= 0.5 and cand_score >= 0.5 else "NEUTRAL_FAIL"


def auc_binary(labels: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    total = len(pos) * len(neg)
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def make_steer_hook(model: Any, layer: int, vector: np.ndarray, alpha: float, scale: float):
    import torch

    layer_mod = model.model.layers[layer]
    v = torch.tensor(vector, dtype=torch.bfloat16, device=model.device)
    v = v / (v.norm() + 1e-6)
    strength = float(alpha * scale)

    def _hook(_module: Any, _inp: Any, out: Any):
        if isinstance(out, tuple):
            h = out[0].clone()
            h[:, -1, :] = h[:, -1, :] + strength * v
            return (h,) + out[1:]
        h = out.clone()
        h[:, -1, :] = h[:, -1, :] + strength * v
        return h

    return lambda: layer_mod.register_forward_hook(_hook)


def summarize_ext03(grad_rows: list[dict[str, Any]], drift_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in grad_rows if r["model_id"] == "deepseek_lambda025" and r["cached_label"] in {"DAMAGE", "ACQUISITION"}]
    usable = [r for r in rows if r.get("grad_norm") is not None]
    if not usable:
        return {
            "result_verdict": "INCONCLUSIVE_TOOLING",
            "p30x_action": "P30X_DO_NOT_IMPORT_YET",
            "layer_gradients": {},
            "strong_layer_count": 0,
            "tooling_note": "All selected hidden-state gradient probes returned null; activation drift receipts are present, but gradient-regime separation was not measured.",
        }
    by_layer = {}
    for layer in LAYERS:
        dmg = [r["grad_norm"] for r in rows if r["layer"] == layer and r["cached_label"] == "DAMAGE" and r["grad_norm"] is not None]
        acq = [r["grad_norm"] for r in rows if r["layer"] == layer and r["cached_label"] == "ACQUISITION" and r["grad_norm"] is not None]
        if dmg and acq:
            ratio = (float(np.mean(dmg)) + 1e-9) / (float(np.mean(acq)) + 1e-9)
            by_layer[str(layer)] = {"damage_mean_grad": float(np.mean(dmg)), "acquisition_mean_grad": float(np.mean(acq)), "ratio": ratio}
    strong = [v for v in by_layer.values() if abs(math.log(v["ratio"])) > 0.25]
    verdict = "SUPPORTS_EXTERNAL_CLAIM" if len(strong) >= 3 else ("WEAK_SIGNAL" if len(strong) >= 1 else "NO_SIGNAL")
    action = "P30X_OPTIONAL_CELL" if verdict in {"SUPPORTS_EXTERNAL_CLAIM", "WEAK_SIGNAL"} else "P30X_NO_CHANGE"
    return {"result_verdict": verdict, "p30x_action": action, "layer_gradients": by_layer, "strong_layer_count": len(strong)}


def summarize_ext04(steer_rows: list[dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    best = None
    for layer in STEER_LAYERS:
        for alpha in STEER_ALPHAS:
            subset = [r for r in steer_rows if r["layer"] == layer and abs(r["alpha"] - alpha) < 1e-9]
            repairs = sum(1 for r in subset if r["cached_label"] == "DAMAGE" and baseline[r["prompt_id"]]["candidate_score"] < 0.5 and r["score"] >= 0.5)
            regress = sum(1 for r in subset if r["cached_label"] != "DAMAGE" and baseline[r["prompt_id"]]["candidate_score"] >= 0.5 and r["score"] < 0.5)
            dmg_margin_delta = [
                r["expected_logprob_margin_delta_vs_baseline"]
                for r in subset
                if r["cached_label"] == "DAMAGE" and r["expected_logprob_margin_delta_vs_baseline"] is not None
            ]
            rec = {
                "layer": layer,
                "alpha": alpha,
                "repairs": repairs,
                "regressions": regress,
                "mean_damage_margin_delta": float(np.mean(dmg_margin_delta)) if dmg_margin_delta else 0.0,
            }
            if best is None or (repairs, -regress, rec["mean_damage_margin_delta"]) > (best["repairs"], -best["regressions"], best["mean_damage_margin_delta"]):
                best = rec
    best = best or {"repairs": 0, "regressions": 0, "mean_damage_margin_delta": 0.0}
    if best["repairs"] >= 2 and best["regressions"] <= 1:
        verdict = "SUPPORTS_EXTERNAL_CLAIM"
        action = "P30X_OPTIONAL_CELL"
    elif best["mean_damage_margin_delta"] > 0:
        verdict = "WEAK_SIGNAL"
        action = "P30X_OPTIONAL_CELL"
    else:
        verdict = "NO_SIGNAL"
        action = "P30X_NO_CHANGE"
    return {"result_verdict": verdict, "p30x_action": action, "best_setting": best}


def summarize_ext05(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    margins: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        key = (r["prompt_id"], r["model_id"])
        by_key[key][r["perm_seed"]] = r["predicted_choice"]
        margins[key].append(r["top_margin"])
    changed = 0
    total = 0
    for key, preds in by_key.items():
        if 0 not in preds:
            continue
        total += 1
        if any(preds.get(seed) != preds[0] for seed in [1, 2]):
            changed += 1
    pred_change_rate = changed / total if total else 0.0
    margin_ranges = [max(v) - min(v) for v in margins.values() if len(v) > 1]
    mean_margin_range = float(np.mean(margin_ranges)) if margin_ranges else 0.0

    # Pair base/candidate into labels by prompt/seed.
    label_by_prompt_seed = {}
    for prompt_id in sorted({r["prompt_id"] for r in rows}):
        for seed in [0, 1, 2]:
            b = next((r for r in rows if r["prompt_id"] == prompt_id and r["perm_seed"] == seed and r["model_id"] == "base"), None)
            c = next((r for r in rows if r["prompt_id"] == prompt_id and r["perm_seed"] == seed and r["model_id"] == "deepseek_lambda025"), None)
            if b and c:
                label_by_prompt_seed[(prompt_id, seed)] = label_from_scores(b["score"], c["score"])
    label_changed = 0
    label_total = 0
    for prompt_id in sorted({p for p, _ in label_by_prompt_seed}):
        if (prompt_id, 0) not in label_by_prompt_seed:
            continue
        label_total += 1
        if any(label_by_prompt_seed.get((prompt_id, seed)) != label_by_prompt_seed[(prompt_id, 0)] for seed in [1, 2]):
            label_changed += 1
    label_change_rate = label_changed / label_total if label_total else 0.0
    if label_change_rate > 0.05 or pred_change_rate > 0.05:
        verdict = "SUPPORTS_EXTERNAL_CLAIM"
        action = "P30X_CHANGE_REQUIRED"
    elif mean_margin_range > 0.05:
        verdict = "WEAK_SIGNAL"
        action = "P30X_OPTIONAL_CELL"
    else:
        verdict = "NO_SIGNAL"
        action = "P30X_NO_CHANGE"
    return {
        "result_verdict": verdict,
        "p30x_action": action,
        "label_change_rate": label_change_rate,
        "prediction_change_rate": pred_change_rate,
        "mean_margin_range": mean_margin_range,
        "label_changed": label_changed,
        "label_total": label_total,
    }


def summarize_ext06(feature_rows: list[dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in feature_rows if r["cached_label"] in {"DAMAGE", "ACQUISITION", "NEUTRAL_PASS", "NEUTRAL_FAIL"}]
    y_damage = [1 if r["cached_label"] == "DAMAGE" else 0 for r in rows]
    sparse = [r["sparse_delta"] for r in rows]
    inv_jaccard = [1.0 - r["topk_jaccard"] for r in rows]
    dense = [r["dense_delta"] for r in rows]
    aucs = {
        "sparse_delta": auc_binary(y_damage, sparse),
        "inv_topk_jaccard": auc_binary(y_damage, inv_jaccard),
        "dense_delta": auc_binary(y_damage, dense),
    }
    kl_scores = [baseline[r["prompt_id"]]["kl_base_to_cand"] for r in rows]
    margin_scores = [-baseline[r["prompt_id"]]["margin_shift_vs_base"] for r in rows]
    aucs["kl_base_to_cand"] = auc_binary(y_damage, kl_scores)
    aucs["neg_margin_shift"] = auc_binary(y_damage, margin_scores)
    feature_best = max(v for k, v in aucs.items() if k in {"sparse_delta", "inv_topk_jaccard", "dense_delta"} and v is not None)
    baseline_best = max(v for k, v in aucs.items() if k in {"kl_base_to_cand", "neg_margin_shift"} and v is not None)
    if feature_best > baseline_best + 0.03:
        verdict = "SUPPORTS_EXTERNAL_CLAIM"
        action = "P30X_OPTIONAL_CELL"
    elif feature_best >= baseline_best - 0.03:
        verdict = "WEAK_SIGNAL"
        action = "P30X_OPTIONAL_CELL"
    else:
        verdict = "NO_SIGNAL"
        action = "P30X_NO_CHANGE"
    return {"result_verdict": verdict, "p30x_action": action, "aucs": aucs, "feature_best_auc": feature_best, "baseline_best_auc": baseline_best}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out)
    receipts_dir = out_dir / "raw_outputs_or_pointers"
    reports_dir = out_dir / "cell_reports"
    for d in [out_dir, receipts_dir, reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["records"]
    if args.validate_only:
        print(json.dumps({"records": len(records), "selected_counts": manifest["selected_counts"]}, indent=2))
        return 0

    import torch
    from delta_lab.model_io import download_or_cache, load_model

    if not torch.cuda.is_available() or not str(args.device).startswith("cuda"):
        raise SystemExit("GPU lane must run on Vast CUDA; refusing non-CUDA execution")

    start = datetime.now(timezone.utc).isoformat()
    env = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0),
        "started_utc": start,
    }
    print("[env]", env, flush=True)

    base_dir = Path(download_or_cache(BASE_REPO))
    donor_dir = Path(download_or_cache(DONOR_REPO))
    cand_dir = materialize_merge(base_dir, donor_dir, out_dir / "materialized" / "deepseek_lambda025")

    # Score / activate base.
    baseline: dict[str, dict[str, Any]] = {}
    activations: dict[str, dict[str, dict[str, Any]]] = {"base": {}, "candidate": {}}
    grad_rows: list[dict[str, Any]] = []
    print("[model] load base", flush=True)
    lm = load_model(str(base_dir), device="cuda:0")
    model, tokenizer = lm.model, lm.tokenizer
    model.eval()
    shuffle_records = [r for r in records if "EXT-05" in r["selected_for"]]
    random.seed(SEED)
    for rec in records:
        prompt, exp_map = render_prompt(rec["question_stem"], rec["options"])
        choices = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[: len(rec["choices"])]
        base_score = score_mcq(model, tokenizer, prompt, choices, rec["expected"], device=args.device)
        grad_act = forward_hidden_and_grad(model, tokenizer, prompt, choices, rec["expected"], device=args.device)
        activations["base"][rec["prompt_id"]] = grad_act
        for layer, vals in grad_act.items():
            grad_rows.append({
                "cell_id": "EXT-03",
                "model_id": "base",
                "prompt_id": rec["prompt_id"],
                "cached_label": rec["cached_label"],
                "layer": int(layer),
                "grad_norm": vals["grad_norm"],
                "activation_norm": vals["activation_norm"],
            })
        baseline.setdefault(rec["prompt_id"], {})["base_score"] = base_score["score"]
        baseline[rec["prompt_id"]]["base_choice_logprobs"] = base_score["choice_logprobs"]
        baseline[rec["prompt_id"]]["base_top_margin"] = base_score["top_margin"]
        append_jsonl(receipts_dir / "EXT_GPU_MCQ_BASE_ORIGINAL_RECEIPTS.jsonl", {"model_id": "base", **rec, **base_score})
    for rec in shuffle_records:
        for seed in [0, 1, 2]:
            order = rec["choices"][:]
            if seed:
                rng = random.Random(SEED + seed * 1000 + int(re.sub(r"\D", "", rec["prompt_id"]) or 0))
                rng.shuffle(order)
            prompt, exp_map = render_prompt(rec["question_stem"], rec["options"], order)
            choices = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[: len(order)]
            expected = exp_map[rec["expected"]]
            score = score_mcq(model, tokenizer, prompt, choices, expected, device=args.device)
            append_jsonl(receipts_dir / "EXT_05_OPTION_SHUFFLE_RECEIPTS.jsonl", {
                "cell_id": "EXT-05",
                "model_id": "base",
                "prompt_id": rec["prompt_id"],
                "perm_seed": seed,
                "order": order,
                "expected": expected,
                **score,
            })
    unload_model(model)

    # Score / activate candidate.
    print("[model] load candidate", flush=True)
    lm = load_model(str(cand_dir), device="cuda:0")
    model, tokenizer = lm.model, lm.tokenizer
    model.eval()
    for rec in records:
        prompt, _ = render_prompt(rec["question_stem"], rec["options"])
        choices = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[: len(rec["choices"])]
        cand_score = score_mcq(model, tokenizer, prompt, choices, rec["expected"], device=args.device)
        grad_act = forward_hidden_and_grad(model, tokenizer, prompt, choices, rec["expected"], device=args.device)
        activations["candidate"][rec["prompt_id"]] = grad_act
        for layer, vals in grad_act.items():
            grad_rows.append({
                "cell_id": "EXT-03",
                "model_id": "deepseek_lambda025",
                "prompt_id": rec["prompt_id"],
                "cached_label": rec["cached_label"],
                "layer": int(layer),
                "grad_norm": vals["grad_norm"],
                "activation_norm": vals["activation_norm"],
            })
        base_logps = baseline[rec["prompt_id"]]["base_choice_logprobs"]
        base_probs = probs_from_logprobs(base_logps)
        cand_probs = probs_from_logprobs(cand_score["choice_logprobs"])
        baseline[rec["prompt_id"]].update({
            "candidate_score": cand_score["score"],
            "candidate_choice_logprobs": cand_score["choice_logprobs"],
            "candidate_top_margin": cand_score["top_margin"],
            "margin_shift_vs_base": cand_score["top_margin"] - baseline[rec["prompt_id"]]["base_top_margin"],
            "kl_base_to_cand": kl(base_probs, cand_probs),
            "kl_cand_to_base": kl(cand_probs, base_probs),
            "same_run_label": label_from_scores(baseline[rec["prompt_id"]]["base_score"], cand_score["score"]),
        })
        append_jsonl(receipts_dir / "EXT_GPU_MCQ_CAND_ORIGINAL_RECEIPTS.jsonl", {"model_id": "deepseek_lambda025", **rec, **cand_score})
    for rec in shuffle_records:
        for seed in [0, 1, 2]:
            order = rec["choices"][:]
            if seed:
                rng = random.Random(SEED + seed * 1000 + int(re.sub(r"\D", "", rec["prompt_id"]) or 0))
                rng.shuffle(order)
            prompt, exp_map = render_prompt(rec["question_stem"], rec["options"], order)
            choices = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[: len(order)]
            expected = exp_map[rec["expected"]]
            score = score_mcq(model, tokenizer, prompt, choices, expected, device=args.device)
            append_jsonl(receipts_dir / "EXT_05_OPTION_SHUFFLE_RECEIPTS.jsonl", {
                "cell_id": "EXT-05",
                "model_id": "deepseek_lambda025",
                "prompt_id": rec["prompt_id"],
                "perm_seed": seed,
                "order": order,
                "expected": expected,
                **score,
            })

    # EXT-04 truth vector.
    damage_records = [r for r in records if r["cached_label"] == "DAMAGE"]
    truth_vectors = {}
    truth_scales = {}
    for layer in STEER_LAYERS:
        diffs = []
        norms = []
        for rec in damage_records:
            prompt, _ = render_prompt(rec["question_stem"], rec["options"])
            corr = hidden_for_answer(model, tokenizer, prompt, rec["expected"], device=args.device, layers=[layer])[str(layer)]
            wrong = hidden_for_answer(model, tokenizer, prompt, rec["wrong_choice_for_truth_vector"], device=args.device, layers=[layer])[str(layer)]
            diff = corr - wrong
            diffs.append(diff)
            norms.append(float(np.std(corr)))
        vec = np.mean(np.stack(diffs, axis=0), axis=0)
        truth_vectors[layer] = vec
        truth_scales[layer] = float(np.mean(norms)) if norms else 1.0

    steer_rows = []
    for layer in STEER_LAYERS:
        for alpha in STEER_ALPHAS:
            hook_factory = make_steer_hook(model, layer, truth_vectors[layer], alpha, truth_scales[layer])
            for rec in records:
                prompt, _ = render_prompt(rec["question_stem"], rec["options"])
                choices = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[: len(rec["choices"])]
                s = score_mcq(model, tokenizer, prompt, choices, rec["expected"], device=args.device, hook=hook_factory)
                base_cand_lp = baseline[rec["prompt_id"]]["candidate_choice_logprobs"][rec["expected"]]
                row = {
                    "cell_id": "EXT-04",
                    "prompt_id": rec["prompt_id"],
                    "cached_label": rec["cached_label"],
                    "layer": layer,
                    "alpha": alpha,
                    "score": s["score"],
                    "predicted_choice": s["predicted_choice"],
                    "expected_logprob_margin_delta_vs_baseline": s["choice_logprobs"][rec["expected"]] - base_cand_lp,
                }
                steer_rows.append(row)
                append_jsonl(receipts_dir / "EXT_04_TRUTH_STEERING_RECEIPTS.jsonl", row)

    # EXT-03 drift rows and EXT-06 sparse features.
    drift_rows = []
    feature_rows = []
    for rec in records:
        pid = rec["prompt_id"]
        for layer in LAYERS:
            bvec = np.array(activations["base"][pid][str(layer)]["activation_vector"], dtype=np.float32)
            cvec = np.array(activations["candidate"][pid][str(layer)]["activation_vector"], dtype=np.float32)
            delta = cvec - bvec
            k = min(128, len(bvec))
            btop = set(np.argpartition(np.abs(bvec), -k)[-k:].tolist())
            ctop = set(np.argpartition(np.abs(cvec), -k)[-k:].tolist())
            union = btop | ctop
            jacc = len(btop & ctop) / len(union) if union else 1.0
            mask = np.array([i in union for i in range(len(bvec))])
            sparse_delta = float(np.linalg.norm(delta[mask]))
            dense_delta = float(np.linalg.norm(delta))
            drift = {
                "cell_id": "EXT-03",
                "prompt_id": pid,
                "cached_label": rec["cached_label"],
                "layer": layer,
                "activation_drift_norm": dense_delta,
            }
            drift_rows.append(drift)
            append_jsonl(receipts_dir / "EXT_03_GRAD_ACTIVATION_RECEIPTS.jsonl", drift)
            feat = {
                "cell_id": "EXT-06",
                "prompt_id": pid,
                "cached_label": rec["cached_label"],
                "layer": layer,
                "topk_jaccard": jacc,
                "sparse_delta": sparse_delta,
                "dense_delta": dense_delta,
            }
            feature_rows.append(feat)
            append_jsonl(receipts_dir / "EXT_06_SAE_LITE_FEATURE_RECEIPTS.jsonl", feat)
    for row in grad_rows:
        append_jsonl(receipts_dir / "EXT_03_GRAD_ACTIVATION_RECEIPTS.jsonl", row)

    # Read shuffle rows back for summary.
    shuffle_rows = [json.loads(l) for l in (receipts_dir / "EXT_05_OPTION_SHUFFLE_RECEIPTS.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    summaries = {
        "EXT-03": summarize_ext03(grad_rows, drift_rows),
        "EXT-04": summarize_ext04(steer_rows, baseline),
        "EXT-05": summarize_ext05(shuffle_rows),
        "EXT-06": summarize_ext06(feature_rows, baseline),
    }
    summary = {
        "cell_id": "P30-EXT-GPU",
        "started_utc": start,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env,
        "base_repo": BASE_REPO,
        "donor_repo": DONOR_REPO,
        "lambda": LAMBDA,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "prompt_count": len(records),
        "shuffle_prompt_count": len(shuffle_records),
        "baseline_by_prompt": baseline,
        "summaries": summaries,
    }
    write_json(out_dir / "gpu_lane_summary.json", summary)
    write_json(out_dir / "metrics_summary_gpu.json", summary)
    unload_model(model)
    print("[done] wrote", out_dir / "gpu_lane_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
