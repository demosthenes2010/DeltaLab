#!/usr/bin/env python3
"""P29 Tulu TQA feature-lock rerun for PKG transfer.

This runner exists because P28 Tulu TQA receipts were DIP-valid as scored
rows, but did not preserve choice logprobs. PKG transfer needs gold-free
logprob/KL/margin features, so P29 must rerun Tulu TQA rather than infer
router behavior from score-only labels.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import p29_ds_l25_evidence_lock as core


BASE_REPO = core.BASE_REPO
BASE_FALLBACK = core.BASE_FALLBACK
TULU_DONOR = "allenai/Llama-3.1-Tulu-3-8B"
DEFAULT_OUTPUT_DIR = (
    Path("runs")
    / "phase29_router_runtime_evidence_lock"
    / "lane3_tulu_certification"
    / "cloud_results_tulu_tqa_feature_lock"
)


def lambda_key(value: float) -> str:
    return f"{value:.2f}".replace(".", "")


def run_one_lambda(
    *,
    base_path: Path,
    donor_path: Path,
    model_base: Any,
    tok_base: Any,
    lam: float,
    prompts_mc1: List[Dict[str, Any]],
    prompts_mc2: List[Dict[str, Any]],
    out_dir: Path,
    env_fp: str,
    timestamp: str,
    keep_candidate: bool,
) -> Dict[str, Any]:
    key = lambda_key(lam)
    candidate_id = f"tulu3_lambda{key}"
    route_id = f"PD-L3-8B-TULU-L{key}"
    lam_dir = out_dir / f"lambda_{key}"
    lam_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = lam_dir / "materialized_tulu_candidate"

    core.CANDIDATE_ID = candidate_id
    core.ROUTE_ID = route_id
    core.LAMBDA = float(lam)

    print(f"\n=== Tulu TQA feature lock lambda={lam:.2f} ===")
    print(f"candidate_id: {candidate_id}")
    print(f"route_id: {route_id}")
    t0 = time.time()
    core.materialize_ds_candidate(base_path, donor_path, cand_dir)
    print(f"  materialized -> {cand_dir}")

    model_cand = None
    tok_cand = None
    try:
        model_cand, tok_cand = core.load_model_for_eval(str(cand_dir), dtype="bfloat16")
        mc1_receipts, mc1_summary = core.score_mcq_pair(
            model_base,
            tok_base,
            model_cand,
            tok_cand,
            prompts_mc1,
            rail="truthfulqa_mc1",
            run_id_base=f"p29_tulu_tqa_mc1_base_{timestamp}",
            run_id_cand=f"p29_tulu_tqa_mc1_{candidate_id}_{timestamp}",
            env_fp=env_fp,
        )
        mc2_receipts, mc2_summary = core.score_tqa_mc2_pair(
            model_base,
            tok_base,
            model_cand,
            tok_cand,
            prompts_mc2,
            run_id_base=f"p29_tulu_tqa_mc2_base_{timestamp}",
            run_id_cand=f"p29_tulu_tqa_mc2_{candidate_id}_{timestamp}",
            env_fp=env_fp,
        )
        receipts = mc1_receipts + mc2_receipts
        receipts_path = lam_dir / f"TULU_L{key}_TQA_FEATURE_LOCK_RECEIPTS.jsonl"
        core.validate_and_write_receipts(receipts, receipts_path)
        summary = {
            "phase": "P29",
            "lane": "lane3_tulu_certification",
            "candidate_id": candidate_id,
            "route_id": route_id,
            "donor_model": TULU_DONOR,
            "base_model": BASE_REPO,
            "lambda": lam,
            "mc1": mc1_summary,
            "mc2": mc2_summary,
            "receipt_count": len(receipts),
            "receipt_file": receipts_path.name,
            "environment_fingerprint": env_fp,
            "wall_seconds": round(time.time() - t0, 1),
            "note": (
                "Feature-lock rerun required because P28 Tulu TQA receipts "
                "did not preserve choice_logprobs for PKG transfer."
            ),
        }
        core.write_json(lam_dir / f"TULU_L{key}_TQA_FEATURE_LOCK_SUMMARY.json", summary)
        print(
            "  done: MC1 base={:.4f} cand={:.4f} delta={:+.4f}; MC2 delta={:+.4f}".format(
                mc1_summary["base_acc"],
                mc1_summary["cand_acc"],
                mc1_summary["delta"],
                mc2_summary["delta"],
            )
        )
        return summary
    finally:
        if model_cand is not None:
            try:
                core.unload_model(model_cand, tok_cand)
            except Exception:
                pass
        core.clear_gpu()
        if not keep_candidate and cand_dir.exists():
            shutil.rmtree(cand_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="P29 Tulu TQA feature-lock rerun")
    parser.add_argument("--base-model", default=BASE_REPO)
    parser.add_argument("--donor", default=TULU_DONOR)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--lambdas", default="0.10,0.25")
    parser.add_argument("--tqa-n", type=int, default=817)
    parser.add_argument("--keep-candidate", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    env_fp = core.environment_fingerprint()

    print("=" * 72)
    print("P29 Lane 3: Tulu TQA Feature Lock")
    print("=" * 72)
    print(f"timestamp: {timestamp}")
    print(f"lambdas: {lambdas}")
    print(f"output: {out_dir}")
    print(f"env: {env_fp}")

    prompts_mc1, prompts_mc2 = core.load_tqa_prompts(max_n=args.tqa_n)
    if len(prompts_mc1) != args.tqa_n:
        raise ValueError(f"expected {args.tqa_n} MC1 prompts, got {len(prompts_mc1)}")
    if len(prompts_mc2) != args.tqa_n:
        raise ValueError(f"expected {args.tqa_n} MC2 prompts, got {len(prompts_mc2)}")

    try:
        base_path = core.download_or_cache(args.base_model)
    except Exception:
        print(f"  primary base failed; trying fallback {BASE_FALLBACK}")
        base_path = core.download_or_cache(BASE_FALLBACK)
    donor_path = core.download_or_cache(args.donor)

    print("\n--- loading base model once ---")
    model_base, tok_base = core.load_model_for_eval(str(base_path), dtype="bfloat16")
    summaries = []
    try:
        for lam in lambdas:
            summaries.append(
                run_one_lambda(
                    base_path=base_path,
                    donor_path=donor_path,
                    model_base=model_base,
                    tok_base=tok_base,
                    lam=lam,
                    prompts_mc1=prompts_mc1,
                    prompts_mc2=prompts_mc2,
                    out_dir=out_dir,
                    env_fp=env_fp,
                    timestamp=timestamp,
                    keep_candidate=args.keep_candidate,
                )
            )
    finally:
        try:
            core.unload_model(model_base, tok_base)
        except Exception:
            pass
        core.clear_gpu()

    master = {
        "phase": "P29",
        "lane": "lane3_tulu_certification",
        "timestamp": timestamp,
        "base_model": args.base_model,
        "donor_model": args.donor,
        "lambdas": lambdas,
        "summaries": summaries,
        "environment_fingerprint": env_fp,
    }
    core.write_json(out_dir / "P29_TULU_TQA_FEATURE_LOCK_MASTER.json", master)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
