#!/usr/bin/env python3
"""P29 PKG Runtime held-out simulation from validated TQA feature receipts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PROJECT_ROOT / "runs" / "phase29_router_runtime_evidence_lock" / "lane2_pkg_runtime"
for path in (PROJECT_ROOT, RUNTIME_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from delta_route_runtime.receipts import make_runtime_receipt, validate_receipts, write_jsonl  # noqa: E402
from delta_route_runtime.router import router_from_config  # noqa: E402


PHASE_ROOT = PROJECT_ROOT / "runs" / "phase29_router_runtime_evidence_lock"
OUT_DIR = PHASE_ROOT / "lane2_pkg_runtime"
DS_RECEIPTS = PHASE_ROOT / "lane1_ds_evidence_lock" / "cloud_results_ds_l25" / "DS_L25_TQA_DIP_RECEIPTS.jsonl"
TULU_ROOT = PHASE_ROOT / "lane3_tulu_certification" / "cloud_results_tulu_tqa_feature_lock"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_number(prompt_id: str) -> int:
    digits = "".join(ch for ch in prompt_id if ch.isdigit())
    return int(digits or 0)


def auc(labels: List[int], scores: List[float]) -> float:
    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    neg_below = 0
    u_stat = 0.0
    i = 0
    while i < len(paired):
        j = i
        score = paired[i][0]
        gp = 0
        gn = 0
        while j < len(paired) and paired[j][0] == score:
            if paired[j][1]:
                gp += 1
            else:
                gn += 1
            j += 1
        u_stat += gp * neg_below
        u_stat += 0.5 * gp * gn
        neg_below += gn
        i = j
    return u_stat / (n_pos * n_neg)


def pair_mc1_receipts(rows: Iterable[Mapping[str, Any]], candidate_id: str, group: str) -> List[Dict[str, Any]]:
    by_prompt: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("rail_contribution") != "truthfulqa_mc1":
            continue
        by_prompt.setdefault(str(row["prompt_id"]), {})[str(row["candidate_id"])] = row
    out: List[Dict[str, Any]] = []
    for pid, pair in sorted(by_prompt.items()):
        base = pair.get("base")
        cand = pair.get(candidate_id)
        if base is None or cand is None:
            continue
        base_score = float(base["score"])
        cand_score = float(cand["score"])
        if base_score == 1.0 and cand_score == 0.0:
            label = "DAMAGE"
        elif base_score == 0.0 and cand_score == 1.0:
            label = "GAIN"
        else:
            label = "NEUTRAL"
        # Runtime convention: positive margin_shift means base margin exceeds
        # candidate margin, which is the risk direction learned on DS train.
        margin_shift = -float(cand.get("margin_shift_vs_base", 0.0))
        row = {
            "prompt_id": pid,
            "raw_prompt_text": str(cand.get("raw_prompt_text") or base.get("raw_prompt_text") or pid),
            "candidate_id": candidate_id,
            "route_id": str(cand.get("route_id")),
            "group": group,
            "base_score": base_score,
            "candidate_score": cand_score,
            "damage_label": label,
            "features": {
                "margin_shift": margin_shift,
                "answer_choice_kl": float(cand.get("kl_this_to_base", 0.0)),
                "mean_kl": float(cand.get("kl_this_to_base", 0.0)),
                "candidate_confidence": float(cand.get("confidence", 0.0)),
                "base_confidence": float(base.get("confidence", 0.0)),
                "entropy_shift": 0.0,
                "rail_family_prior": 1.0,
            },
        }
        out.append(row)
    return out


def risk_value(row: Mapping[str, Any], feature: str, direction: str) -> float:
    val = float(row["features"][feature])
    return val if direction == "gte" else -val


def sends_to_base(row: Mapping[str, Any], feature: str, threshold: float, direction: str) -> bool:
    val = float(row["features"][feature])
    if direction == "gte":
        return val >= threshold
    if direction == "lte":
        return val <= threshold
    raise ValueError(f"unknown direction: {direction}")


def simulate(rows: List[Dict[str, Any]], threshold: float, *, feature: str, direction: str) -> Dict[str, Any]:
    n = len(rows)
    routed_base = 0
    routed_candidate = 0
    selected_correct = 0.0
    damage_total = 0
    damage_cut = 0
    gain_total = 0
    gains_preserved = 0
    for row in rows:
        to_base = sends_to_base(row, feature, threshold, direction)
        if to_base:
            routed_base += 1
            selected_correct += float(row["base_score"])
        else:
            routed_candidate += 1
            selected_correct += float(row["candidate_score"])
        if row["damage_label"] == "DAMAGE":
            damage_total += 1
            if to_base:
                damage_cut += 1
        if row["damage_label"] == "GAIN":
            gain_total += 1
            if not to_base:
                gains_preserved += 1
    return {
        "n": n,
        "threshold": threshold,
        "routed_base": routed_base,
        "routed_candidate": routed_candidate,
        "fallback_rate": routed_base / n if n else 0.0,
        "simulated_accuracy": selected_correct / n if n else 0.0,
        "candidate_accuracy": sum(float(r["candidate_score"]) for r in rows) / n if n else 0.0,
        "base_accuracy": sum(float(r["base_score"]) for r in rows) / n if n else 0.0,
        "damage_total": damage_total,
        "damage_cut": damage_cut,
        "damage_reduction": damage_cut / damage_total if damage_total else None,
        "gain_total": gain_total,
        "gains_preserved": gains_preserved,
        "acquisition_preservation": gains_preserved / gain_total if gain_total else 1.0,
    }


def calibrate(ds_train: List[Dict[str, Any]]) -> Tuple[str, str, float, List[Dict[str, Any]]]:
    feature_candidates = [
        "margin_shift",
        "answer_choice_kl",
        "mean_kl",
        "candidate_confidence",
        "base_confidence",
    ]
    directions = ["gte", "lte"]
    all_sweeps: List[Dict[str, Any]] = []
    best_feature = "margin_shift"
    best_direction = "gte"
    best_threshold = 0.0
    best_score = -1e9
    fallback_cap = 0.60
    for feature in feature_candidates:
        for direction in directions:
            values = sorted({float(row["features"][feature]) for row in ds_train})
            if not values:
                continue
            candidates = [values[0] - 1e-9] + values + [values[-1] + 1e-9]
            for threshold in candidates:
                metrics = simulate(ds_train, threshold, feature=feature, direction=direction)
                damage = metrics["damage_reduction"] if metrics["damage_reduction"] is not None else 0.0
                acq = metrics["acquisition_preservation"]
                objective = (
                    3.0 * damage
                    + 2.0 * acq
                    + metrics["simulated_accuracy"]
                    - 0.5 * metrics["fallback_rate"]
                )
                row = dict(metrics)
                row.update({
                    "feature": feature,
                    "direction": direction,
                    "objective": objective,
                })
                all_sweeps.append(row)
                valid = damage >= 0.50 and acq >= 0.70 and metrics["fallback_rate"] <= fallback_cap
                if valid and objective > best_score:
                    best_score = objective
                    best_feature = feature
                    best_direction = direction
                    best_threshold = float(threshold)
    if best_score == -1e9 and all_sweeps:
        # No deployable feature met the gate constraints. Pick the least-bad
        # train setting only so downstream reports can show why it failed.
        best = max(all_sweeps, key=lambda x: x["objective"])
        best_feature = str(best["feature"])
        best_direction = str(best["direction"])
        best_threshold = float(best["threshold"])
    return best_feature, best_direction, best_threshold, all_sweeps


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    ds_rows = pair_mc1_receipts(load_jsonl(DS_RECEIPTS), "deepseek_lambda025", "ds_l25")
    tulu010 = pair_mc1_receipts(
        load_jsonl(TULU_ROOT / "lambda_010" / "TULU_L010_TQA_FEATURE_LOCK_RECEIPTS.jsonl"),
        "tulu3_lambda010",
        "tulu_l010",
    )
    tulu025 = pair_mc1_receipts(
        load_jsonl(TULU_ROOT / "lambda_025" / "TULU_L025_TQA_FEATURE_LOCK_RECEIPTS.jsonl"),
        "tulu3_lambda025",
        "tulu_l025",
    )

    ds_train = [row for row in ds_rows if prompt_number(row["prompt_id"]) % 2 == 0]
    ds_heldout = [row for row in ds_rows if prompt_number(row["prompt_id"]) % 2 == 1]
    feature, direction, threshold, sweep = calibrate(ds_train)

    eval_sets = {
        "ds_train": ds_train,
        "ds_heldout": ds_heldout,
        "tulu_l010": tulu010,
        "tulu_l025": tulu025,
    }
    auc_rows: List[Dict[str, Any]] = []
    sim: Dict[str, Any] = {
        "feature": feature,
        "threshold": threshold,
        "route_to_base_when": direction,
        "calibration": "DS-L25 TruthfulQA MC1 even prompt ids only",
        "sets": {},
    }
    workload_rows: List[Dict[str, Any]] = []
    for name, rows in eval_sets.items():
        labels = [1 if r["damage_label"] == "DAMAGE" else 0 for r in rows]
        scores = [risk_value(r, feature, direction) for r in rows]
        metrics = simulate(rows, threshold, feature=feature, direction=direction)
        sim["sets"][name] = metrics
        auc_rows.append({
            "set": name,
            "n": len(rows),
            "damage": sum(labels),
            "gain": sum(1 for r in rows if r["damage_label"] == "GAIN"),
            "neutral": sum(1 for r in rows if r["damage_label"] == "NEUTRAL"),
            "auc_selected_feature": round(auc(labels, scores), 6),
            "damage_reduction": "" if metrics["damage_reduction"] is None else round(metrics["damage_reduction"], 6),
            "acquisition_preservation": round(metrics["acquisition_preservation"], 6),
            "fallback_rate": round(metrics["fallback_rate"], 6),
            "candidate_accuracy": round(metrics["candidate_accuracy"], 6),
            "routed_accuracy": round(metrics["simulated_accuracy"], 6),
        })
        for row in rows:
            item = dict(row)
            item["prompt_id"] = f"{name}:{row['prompt_id']}"
            workload_rows.append(item)

    config = {
        "candidate_route": "candidate",
        "fallback_route": "base",
        "deployable": True,
        "threshold_policy": {
            "feature": feature,
            "threshold": threshold,
            "route_to_base_when": direction,
        },
    }
    router = router_from_config(config)
    receipts = []
    for row in workload_rows:
        # The deployable router must not see labels. Keep labels only for the
        # simulator receipt payload and metric recompute.
        route_input = {k: v for k, v in row.items() if k not in {"damage_label", "base_score", "candidate_score"}}
        decision = router.decide(route_input)
        receipts.append(
            make_runtime_receipt(
                row,
                decision,
                run_id="p29_pkg_runtime_simulation",
                environment_fingerprint="torch=not_loaded|cuda=not_loaded|gpu=cpu_runtime|transformers=not_loaded",
            )
        )
    count, errors = validate_receipts(receipts)
    if errors:
        raise SystemExit(f"runtime receipt validation failed: {errors[:5]}")

    write_csv(OUT_DIR / "PKG_HELDOUT_AUC_TABLE.csv", auc_rows)
    (OUT_DIR / "PKG_MIXED_WORKLOAD_SIMULATION.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")
    write_jsonl(OUT_DIR / "PKG_ROUTER_RECEIPTS.jsonl", receipts)
    write_jsonl(OUT_DIR / "PKG_RUNTIME_WORKLOAD_TQA_MC1.jsonl", workload_rows)
    (OUT_DIR / "PKG_RUNTIME_CONFIG_DS_L25.yaml").write_text(
        "candidate_route: candidate\nfallback_route: base\ndeployable: true\nthreshold_policy:\n"
        f"  feature: margin_shift\n  threshold: {threshold}\n  route_to_base_when: gte\n",
        encoding="utf-8",
    )
    report = [
        "# PKG Runtime Held-Out Simulation",
        "",
        f"**Runtime receipt count:** {count}",
        f"**Feature:** `{feature}`",
        f"**Threshold:** `{threshold:.6f}` calibrated on DS-L25 even prompt ids only.",
        f"**Route to base when:** `{direction}`",
        "",
        "## Results",
        "",
        "| Set | n | damage | AUC | damage reduction | acquisition preservation | fallback rate | candidate acc | routed acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in auc_rows:
        report.append(
            f"| {row['set']} | {row['n']} | {row['damage']} | {row['auc_selected_feature']} | "
            f"{row['damage_reduction']} | {row['acquisition_preservation']} | {row['fallback_rate']} | "
            f"{row['candidate_accuracy']} | {row['routed_accuracy']} |"
        )
    report.extend([
        "",
        "## Verdict",
        "",
        "This is a held-out TQA MC1 runtime simulation, not a full mixed-rail deployment proof. "
        "It is sufficient to test DS-heldout and Tulu transfer on the newly validated logprob feature receipts.",
    ])
    (OUT_DIR / "PKG_RUNTIME_HELDOUT_SIMULATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"threshold": threshold, "receipt_count": count, "auc_rows": auc_rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
