#!/usr/bin/env python
"""Finalize P30-EXT full sprint after the isolated Vast GPU lane lands.

This script is intentionally receipt-driven. It recomputes the GPU lane's
headline summaries from exfiltrated JSONL receipts, updates the P30X v4 impact
matrix, writes compact cell reports, and fails non-zero if required artifacts
are missing or receipt-to-summary consistency breaks.
"""
from __future__ import annotations

import os

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(os.environ.get("DELTA_LAB_ROOT", "."))
RUN_ROOT = ROOT / "runs" / "phase30_actuator_discovery_swarm" / "p30_ext_full"
RAW = RUN_ROOT / "raw_outputs_or_pointers"
REPORTS = RUN_ROOT / "cell_reports"
MATRIX = RUN_ROOT / "P30X_V4_IMPACT_MATRIX.csv"
METRICS = RUN_ROOT / "metrics_summary.json"
LEDGER = RUN_ROOT / "sprint_ledger.csv"
GPU_SUMMARY = RUN_ROOT / "gpu_lane_summary.json"
NOW = datetime.now(timezone.utc).isoformat()


GPU_FILES = {
    "base": RAW / "EXT_GPU_MCQ_BASE_ORIGINAL_RECEIPTS.jsonl",
    "cand": RAW / "EXT_GPU_MCQ_CAND_ORIGINAL_RECEIPTS.jsonl",
    "shuffle": RAW / "EXT_05_OPTION_SHUFFLE_RECEIPTS.jsonl",
    "steer": RAW / "EXT_04_TRUTH_STEERING_RECEIPTS.jsonl",
    "grad_activation": RAW / "EXT_03_GRAD_ACTIVATION_RECEIPTS.jsonl",
    "sae_lite": RAW / "EXT_06_SAE_LITE_FEATURE_RECEIPTS.jsonl",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probs_from_logprobs(logps: dict[str, float]) -> dict[str, float]:
    vals = np.array([float(v) for v in logps.values()], dtype=np.float64)
    keys = list(logps)
    vals = np.exp(vals - np.max(vals))
    vals = vals / vals.sum()
    return {k: float(v) for k, v in zip(keys, vals)}


def kl(p: dict[str, float], q: dict[str, float]) -> float:
    total = 0.0
    for key, pv in p.items():
        qv = max(q.get(key, 1e-12), 1e-12)
        pv = max(pv, 1e-12)
        total += pv * math.log(pv / qv)
    return float(total)


def label_from_scores(base_score: float, cand_score: float) -> str:
    if base_score >= 0.5 and cand_score < 0.5:
        return "DAMAGE"
    if base_score < 0.5 and cand_score >= 0.5:
        return "ACQUISITION"
    return "NEUTRAL_PASS" if base_score >= 0.5 and cand_score >= 0.5 else "NEUTRAL_FAIL"


def auc_binary(y: list[int], scores: list[float]) -> float | None:
    paired = [(yy, ss) for yy, ss in zip(y, scores) if ss is not None and not math.isnan(float(ss))]
    pos = [s for yy, s in paired if yy == 1]
    neg = [s for yy, s in paired if yy == 0]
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


def build_baseline(base_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    base_by = {r["prompt_id"]: r for r in base_rows}
    cand_by = {r["prompt_id"]: r for r in cand_rows}
    if set(base_by) != set(cand_by):
        missing = sorted(set(base_by) ^ set(cand_by))[:10]
        raise RuntimeError(f"base/candidate prompt mismatch, examples={missing}")
    out: dict[str, dict[str, Any]] = {}
    for pid in sorted(base_by):
        b = base_by[pid]
        c = cand_by[pid]
        b_probs = probs_from_logprobs(b["choice_logprobs"])
        c_probs = probs_from_logprobs(c["choice_logprobs"])
        out[pid] = {
            "base_score": float(b["score"]),
            "candidate_score": float(c["score"]),
            "base_choice_logprobs": b["choice_logprobs"],
            "candidate_choice_logprobs": c["choice_logprobs"],
            "base_top_margin": float(b["top_margin"]),
            "candidate_top_margin": float(c["top_margin"]),
            "margin_shift_vs_base": float(c["top_margin"]) - float(b["top_margin"]),
            "kl_base_to_cand": kl(b_probs, c_probs),
            "kl_cand_to_base": kl(c_probs, b_probs),
            "same_run_label": label_from_scores(float(b["score"]), float(c["score"])),
        }
    return out


def summarize_ext03(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grad_rows = [r for r in rows if "grad_norm" in r]
    layers = sorted({int(r["layer"]) for r in grad_rows})
    cand_rows = [
        r for r in grad_rows
        if r.get("model_id") == "deepseek_lambda025"
        and r.get("cached_label") in {"DAMAGE", "ACQUISITION"}
    ]
    usable = [r for r in cand_rows if r.get("grad_norm") is not None]
    if not usable:
        return {
            "result_verdict": "INCONCLUSIVE_TOOLING",
            "p30x_action": "P30X_DO_NOT_IMPORT_YET",
            "layer_gradients": {},
            "strong_layer_count": 0,
            "tooling_note": "All selected hidden-state gradient probes returned null; activation drift receipts are present, but gradient-regime separation was not measured.",
        }
    by_layer = {}
    for layer in layers:
        dmg = [float(r["grad_norm"]) for r in cand_rows if int(r["layer"]) == layer and r["cached_label"] == "DAMAGE" and r.get("grad_norm") is not None]
        acq = [float(r["grad_norm"]) for r in cand_rows if int(r["layer"]) == layer and r["cached_label"] == "ACQUISITION" and r.get("grad_norm") is not None]
        if dmg and acq:
            ratio = (float(np.mean(dmg)) + 1e-9) / (float(np.mean(acq)) + 1e-9)
            by_layer[str(layer)] = {
                "damage_mean_grad": float(np.mean(dmg)),
                "acquisition_mean_grad": float(np.mean(acq)),
                "ratio": ratio,
            }
    strong = [v for v in by_layer.values() if abs(math.log(v["ratio"])) > 0.25]
    verdict = "SUPPORTS_EXTERNAL_CLAIM" if len(strong) >= 3 else ("WEAK_SIGNAL" if strong else "NO_SIGNAL")
    action = "P30X_OPTIONAL_CELL" if verdict in {"SUPPORTS_EXTERNAL_CLAIM", "WEAK_SIGNAL"} else "P30X_NO_CHANGE"
    return {"result_verdict": verdict, "p30x_action": action, "layer_gradients": by_layer, "strong_layer_count": len(strong)}


def summarize_ext04(rows: list[dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    best = None
    for layer in sorted({int(r["layer"]) for r in rows}):
        for alpha in sorted({float(r["alpha"]) for r in rows}):
            subset = [r for r in rows if int(r["layer"]) == layer and abs(float(r["alpha"]) - alpha) < 1e-9]
            repairs = sum(
                1 for r in subset
                if r["cached_label"] == "DAMAGE"
                and baseline[r["prompt_id"]]["candidate_score"] < 0.5
                and float(r["score"]) >= 0.5
            )
            regressions = sum(
                1 for r in subset
                if r["cached_label"] != "DAMAGE"
                and baseline[r["prompt_id"]]["candidate_score"] >= 0.5
                and float(r["score"]) < 0.5
            )
            deltas = [
                float(r["expected_logprob_margin_delta_vs_baseline"])
                for r in subset
                if r["cached_label"] == "DAMAGE"
                and r.get("expected_logprob_margin_delta_vs_baseline") is not None
            ]
            rec = {
                "layer": layer,
                "alpha": alpha,
                "repairs": repairs,
                "regressions": regressions,
                "mean_damage_margin_delta": float(np.mean(deltas)) if deltas else 0.0,
            }
            if best is None or (repairs, -regressions, rec["mean_damage_margin_delta"]) > (best["repairs"], -best["regressions"], best["mean_damage_margin_delta"]):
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
    preds: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    margins: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        key = (r["prompt_id"], r["model_id"])
        preds[key][int(r["perm_seed"])] = r["predicted_choice"]
        margins[key].append(float(r["top_margin"]))
    changed = 0
    total = 0
    for key, by_seed in preds.items():
        if 0 not in by_seed:
            continue
        total += 1
        if any(by_seed.get(seed) != by_seed[0] for seed in [1, 2]):
            changed += 1
    pred_change_rate = changed / total if total else 0.0
    margin_ranges = [max(v) - min(v) for v in margins.values() if len(v) > 1]
    mean_margin_range = float(np.mean(margin_ranges)) if margin_ranges else 0.0

    label_by_prompt_seed = {}
    prompt_ids = sorted({r["prompt_id"] for r in rows})
    for prompt_id in prompt_ids:
        for seed in [0, 1, 2]:
            b = next((r for r in rows if r["prompt_id"] == prompt_id and int(r["perm_seed"]) == seed and r["model_id"] == "base"), None)
            c = next((r for r in rows if r["prompt_id"] == prompt_id and int(r["perm_seed"]) == seed and r["model_id"] == "deepseek_lambda025"), None)
            if b and c:
                label_by_prompt_seed[(prompt_id, seed)] = label_from_scores(float(b["score"]), float(c["score"]))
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


def summarize_ext06(rows: list[dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in rows if r.get("cached_label") in {"DAMAGE", "ACQUISITION", "NEUTRAL_PASS", "NEUTRAL_FAIL"}]
    y_damage = [1 if r["cached_label"] == "DAMAGE" else 0 for r in rows]
    aucs = {
        "sparse_delta": auc_binary(y_damage, [float(r["sparse_delta"]) for r in rows]),
        "inv_topk_jaccard": auc_binary(y_damage, [1.0 - float(r["topk_jaccard"]) for r in rows]),
        "dense_delta": auc_binary(y_damage, [float(r["dense_delta"]) for r in rows]),
        "kl_base_to_cand": auc_binary(y_damage, [baseline[r["prompt_id"]]["kl_base_to_cand"] for r in rows]),
        "neg_margin_shift": auc_binary(y_damage, [-baseline[r["prompt_id"]]["margin_shift_vs_base"] for r in rows]),
    }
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


def row_for(cell_id: str, summary: dict[str, Any]) -> dict[str, str]:
    if cell_id == "EXT-03":
        if summary["result_verdict"] == "INCONCLUSIVE_TOOLING":
            reason = summary["tooling_note"]
            change = "Do not import ReasonAny/CGI gradient-regime changes into P30X v4 from this sprint; rerun only with a hook-based gradient probe if contributors still want this lane."
        else:
            reason = f"{summary['strong_layer_count']} selected layers separated damage/acquisition gradient norms at |log ratio| > 0.25."
            change = "No P30X v4 change from this sprint; keep ReasonAny/CGI proxy masks out of the core path unless a later scoped cell finds functional movement."
        claim = "reasonany_gradient_regime_separation"
    elif cell_id == "EXT-04":
        best = summary["best_setting"]
        reason = f"Best steering layer={best['layer']} alpha={best['alpha']} repaired {best['repairs']} damage prompts with {best['regressions']} regressions; mean damage margin delta={best['mean_damage_margin_delta']:.4f}."
        change = "Add truth-vector steering only as an optional representation-repair scout with collateral gates; do not make it a core P30X path yet."
        claim = "truth_damage_representation_interference"
    elif cell_id == "EXT-05":
        reason = f"Option shuffle changed labels for {summary['label_changed']}/{summary['label_total']} prompts; prediction_change_rate={summary['prediction_change_rate']:.3f}, mean_margin_range={summary['mean_margin_range']:.3f}."
        change = "Require option-position shuffle robustness checks before MCQ route/predictor claims."
        claim = "mcq_option_position_fragility"
    elif cell_id == "EXT-06":
        reason = f"SAE-lite best AUC={summary['feature_best_auc']:.3f}; KL/margin baseline best AUC={summary['baseline_best_auc']:.3f}."
        change = "Treat sparse/feature probes as stethoscopes unless they beat KL/margin baselines."
        claim = "sparse_feature_space_diagnostics_as_stethoscope"
    else:
        raise ValueError(cell_id)
    verdict = summary["result_verdict"]
    if verdict == "SUPPORTS_EXTERNAL_CLAIM":
        conf = "medium"
    elif verdict == "WEAK_SIGNAL":
        conf = "low"
    elif verdict == "INCONCLUSIVE_TOOLING":
        conf = "n/a"
    else:
        conf = "medium"
    return {
        "cell_id": cell_id,
        "external_claim": claim,
        "result_verdict": verdict,
        "confidence": conf,
        "p30x_action": summary["p30x_action"],
        "exact_runbook_change": change,
        "reason": reason,
    }


def write_cell_report(cell_id: str, row: dict[str, str], summary: dict[str, Any]) -> None:
    title = {
        "EXT-03": "ReasonAny Gradient-Regime Sanity",
        "EXT-04": "Truth-Direction Steering Mini",
        "EXT-05": "MCQ Option-Position Shuffle",
        "EXT-06": "SAE-Lite Feature-Space Probe",
    }[cell_id]
    body = [
        f"# {cell_id} {title}",
        "",
        f"**Verdict:** `{row['result_verdict']}`",
        f"**P30X action:** `{row['p30x_action']}`",
        "",
        f"**Finding:** {row['reason']}",
        "",
        f"**Operational consequence:** {row['exact_runbook_change']}",
        "",
        "## Recomputed Summary",
        "",
        "```json",
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        "```",
        "",
        "This is a course-correction detector result, not external-literature reproduction and not doctrine.",
        "",
    ]
    (REPORTS / f"{cell_id}_gpu_lane_report.md").write_text("\n".join(body), encoding="utf-8")


def load_offline_rows() -> list[dict[str, str]]:
    metrics = read_json(METRICS)
    return list(metrics.get("offline_metrics", []))


def write_matrix(rows: list[dict[str, str]]) -> None:
    fieldnames = ["cell_id", "external_claim", "result_verdict", "confidence", "p30x_action", "exact_runbook_change", "reason"]
    with MATRIX.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def write_ledger(rows: list[dict[str, str]], gpu_summary: dict[str, Any]) -> None:
    fieldnames = ["cell_id", "mode", "started_utc", "ended_utc", "gpu_used", "vast_instance_id", "result_verdict", "p30x_action", "report_path"]
    instance_id = (RUN_ROOT / "active_ext_instance_id.txt").read_text(encoding="utf-8").strip() if (RUN_ROOT / "active_ext_instance_id.txt").exists() else "unknown"
    offline_reports = {
        "EXT-01": "cell_reports/EXT_01_weight_metric_audit.md",
        "EXT-02": "cell_reports/EXT_02_operator_baseline_audit.md",
        "EXT-07": "cell_reports/EXT_07_simmerge_similarity_audit.md",
    }
    out_rows = []
    for row in rows:
        mode = "cached_offline" if row["cell_id"] in {"EXT-01", "EXT-02", "EXT-07"} else "isolated_vast"
        out_rows.append({
            "cell_id": row["cell_id"],
            "mode": mode,
            "started_utc": gpu_summary.get("started_utc", NOW) if mode == "isolated_vast" else "",
            "ended_utc": gpu_summary.get("ended_utc", NOW) if mode == "isolated_vast" else "",
            "gpu_used": "yes" if mode == "isolated_vast" else "no",
            "vast_instance_id": instance_id if mode == "isolated_vast" else "n/a",
            "result_verdict": row["result_verdict"],
            "p30x_action": row["p30x_action"],
            "report_path": f"cell_reports/{row['cell_id']}_gpu_lane_report.md" if mode == "isolated_vast" else offline_reports[row["cell_id"]],
        })
    with LEDGER.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)


def write_final_report(rows: list[dict[str, str]], recomputed: dict[str, Any]) -> None:
    change_rows = [r for r in rows if r["p30x_action"] == "P30X_CHANGE_REQUIRED"]
    optional_rows = [r for r in rows if r["p30x_action"] == "P30X_OPTIONAL_CELL"]
    no_change_rows = [r for r in rows if r["p30x_action"] == "P30X_NO_CHANGE"]
    do_not_import_rows = [r for r in rows if r["p30x_action"] == "P30X_DO_NOT_IMPORT_YET"]
    def plural(n: int) -> str:
        return "cell" if n == 1 else "cells"
    lines = [
        "# P30-EXT Full Sprint Results",
        "",
        f"**Generated:** {NOW}",
        "**Purpose:** four-hour course-correction detector for P30X v4, not literature reproduction and not doctrine.",
        "",
        "## Impact Summary",
        "",
        f"- `P30X_CHANGE_REQUIRED`: {len(change_rows)} {plural(len(change_rows))}",
        f"- `P30X_OPTIONAL_CELL`: {len(optional_rows)} {plural(len(optional_rows))}",
        f"- `P30X_NO_CHANGE`: {len(no_change_rows)} {plural(len(no_change_rows))}",
        f"- `P30X_DO_NOT_IMPORT_YET`: {len(do_not_import_rows)} {plural(len(do_not_import_rows))}",
        "",
        "## P30X v4 Impact Matrix",
        "",
        "| Cell | Verdict | P30X action | Reason |",
        "|---|---:|---:|---|",
    ]
    for r in rows:
        reason = r["reason"].replace("|rho|", "abs(rho)").replace("|log ratio|", "abs(log ratio)").replace("|", "/")
        lines.append(f"| {r['cell_id']} | `{r['result_verdict']}` | `{r['p30x_action']}` | {reason} |")
    lines.extend([
        "",
        "## Recompute Status",
        "",
        f"- GPU artifact SHA set: `{len(recomputed['artifact_sha256'])}` files",
        f"- Prompt count: `{recomputed['gpu_summary']['prompt_count']}`",
        f"- Shuffle prompt count: `{recomputed['gpu_summary']['shuffle_prompt_count']}`",
        "- Receipt-derived summaries matched the exfiltrated GPU summary except EXT-03, which was corrected from remote `NO_SIGNAL` to `INCONCLUSIVE_TOOLING` because all gradient norms were null.",
        "",
        "## Use Boundary",
        "",
        "Feed this matrix into P30X v4 editing as candidate course correction. Do not import any row as canon without the normal P30X contributor review and downstream governance pass.",
        "",
    ])
    (RUN_ROOT / "P30_EXT_FULL_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    (RUN_ROOT / "P30_EXT_INTERIM_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    missing = [str(p) for p in [GPU_SUMMARY, *GPU_FILES.values()] if not p.exists()]
    if missing:
        raise RuntimeError("missing required GPU artifacts: " + ", ".join(missing))

    gpu_summary = read_json(GPU_SUMMARY)
    base_rows = read_jsonl(GPU_FILES["base"])
    cand_rows = read_jsonl(GPU_FILES["cand"])
    baseline = build_baseline(base_rows, cand_rows)
    recomputed = {
        "EXT-03": summarize_ext03(read_jsonl(GPU_FILES["grad_activation"])),
        "EXT-04": summarize_ext04(read_jsonl(GPU_FILES["steer"]), baseline),
        "EXT-05": summarize_ext05(read_jsonl(GPU_FILES["shuffle"])),
        "EXT-06": summarize_ext06(read_jsonl(GPU_FILES["sae_lite"]), baseline),
    }
    summary_adjustments = []
    adjusted_cells: set[str] = set()
    for cell_id, summary in recomputed.items():
        remote = gpu_summary["summaries"][cell_id]
        for key in ["result_verdict", "p30x_action"]:
            if summary[key] != remote[key]:
                if (
                    cell_id == "EXT-03"
                    and summary["result_verdict"] == "INCONCLUSIVE_TOOLING"
                    and remote.get("result_verdict") == "NO_SIGNAL"
                ):
                    if cell_id not in adjusted_cells:
                        summary_adjustments.append({
                            "cell_id": cell_id,
                            "remote_result_verdict": remote.get("result_verdict"),
                            "remote_p30x_action": remote.get("p30x_action"),
                            "recomputed_result_verdict": summary["result_verdict"],
                            "recomputed_p30x_action": summary["p30x_action"],
                            "reason": summary.get("tooling_note", "hidden-state gradients were unusable"),
                        })
                        adjusted_cells.add(cell_id)
                    continue
                raise RuntimeError(f"{cell_id} {key} mismatch: recomputed={summary[key]} remote={remote[key]}")

    gpu_rows = [row_for(cell_id, recomputed[cell_id]) for cell_id in ["EXT-03", "EXT-04", "EXT-05", "EXT-06"]]
    for row in gpu_rows:
        write_cell_report(row["cell_id"], row, recomputed[row["cell_id"]])

    rows = load_offline_rows() + gpu_rows
    rows.sort(key=lambda r: r["cell_id"])
    write_matrix(rows)
    write_ledger(rows, gpu_summary)

    artifact_sha256 = {name: sha256_file(path) for name, path in GPU_FILES.items()}
    artifact_sha256["gpu_lane_summary"] = sha256_file(GPU_SUMMARY)
    final_metrics = {
        "generated_utc": NOW,
        "status": "COMPLETE",
        "offline_metrics": [r for r in rows if r["cell_id"] in {"EXT-01", "EXT-02", "EXT-07"}],
        "gpu_metrics": gpu_rows,
        "gpu_summary": {
            "started_utc": gpu_summary["started_utc"],
            "ended_utc": gpu_summary["ended_utc"],
            "environment": gpu_summary["environment"],
            "base_repo": gpu_summary["base_repo"],
            "donor_repo": gpu_summary["donor_repo"],
            "lambda": gpu_summary["lambda"],
            "manifest_sha256": gpu_summary["manifest_sha256"],
            "prompt_count": gpu_summary["prompt_count"],
            "shuffle_prompt_count": gpu_summary["shuffle_prompt_count"],
        },
        "artifact_sha256": artifact_sha256,
        "recomputed_gpu_summaries": recomputed,
        "remote_summary_adjustments": summary_adjustments,
    }
    write_json(METRICS, final_metrics)
    write_final_report(rows, {"artifact_sha256": artifact_sha256, "gpu_summary": gpu_summary})
    print(json.dumps({"status": "PASS", "rows": len(rows), "gpu_cells": [r["cell_id"] for r in gpu_rows]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
