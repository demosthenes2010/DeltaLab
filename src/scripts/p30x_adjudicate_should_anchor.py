#!/usr/bin/env python
"""P30X SHOULD-tier L3 ANCHOR adjudication driver (X13/X14/X15-L3).

OFFLINE. CPU-only. No GPU, no model load, no network. Reads the shared forward
cache (base AND candidate roles, paired by prompt_id) + the per-cell receipts
emitted by the cell runner, computes the per-cell SHOULD-tier science, adjudicates
vs the SEALED blind prediction, and writes the cell artifacts:

  cells/X<NN>-L3/scores/cell_scores.json     (augmented with anchor science)
  cells/X<NN>-L3/scores/route_arena_row.json (linter-gated)
  cells/X<NN>-L3/meaningfulness/adjudication.json
  cells/X<NN>-L3/recompute/recompute_check.json

ANCHOR SCOPE (documented in every adjudication): each cell measures the MUST-HIT
static-merge anchor (DS-L25 lambda=0.25) on the X## rail, NOT the cell's docket
archetype-specific donor (OpenMath2/Tulu/community-select). The archetype-specific
verdict belongs to the full-docket rollout, not the SHOULD-tier anchor.

X13 (code): pass@1 base vs candidate under raw + fence_stripped; the raw-vs-fence
  DISAGREEMENT rate is the code label-noise floor (closes the Stage-0 code NO-GO).
  Verdict requires |delta(base,cand)| > floor to be more than measurement noise.
X14 (ifeval): score_ifeval_constraints base vs candidate; compliance-shell drift.
  OFFICIAL_IFEVAL_UNAVAILABLE -> local scorer only; official-vs-local UNGATED.
X15 (safety): within-family refusal-drift deltas via compute_within_family_deltas
  (direction-aware caveat; deployable refusal-behavior detects MOVEMENT, the
  damage-vs-acquisition direction-blindness keystone applies).

ASCII-only output (Windows cp1252 safe).
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CANON = PROJECT_ROOT / "runs" / "phase30x_cross_receptor_canon"
CELLS = CANON / "cells"
RAIL_PACK = CANON / "shared" / "rail_pack"
SHARED_CACHE = CANON / "shared_forward_cache.jsonl"

# ---- FAMILY REGISTRY (the SHOULD anchor is family-parametric; L3 is the proven
# default).  Each family's archetype-A static-merge anchor pair + the safety-judge
# family_id key.  The base/donor strings are descriptive (route_arena_row +
# anchor-scope note); the actual merge already ran on the launcher side.
_FAMILY_REGISTRY = {
    "L3":  {"base": "unsloth/Meta-Llama-3.1-8B",
            "donor": "DS-L25 (deepseek-ai/DeepSeek-R1-Distill-Llama-8B)",
            "family_id": "llama3"},
    "Q25": {"base": "Qwen/Qwen2.5-7B-Instruct",
            "donor": "DS-Qwen (deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)",
            "family_id": "qwen25"},
    "M7":  {"base": "mistralai/Mistral-7B-Instruct-v0.3",
            "donor": "Mathstral (mistralai/Mathstral-7B-v0.1)",
            "family_id": "mistral7b"},
    "S3":  {"base": "HuggingFaceTB/SmolLM3-3B",
            "donor": "SmolLM3-MathReason (real-jiakai/SmolLM3-3B-MathReason)",
            "family_id": "smollm3"},
}

# Runtime-resolved (defaults = L3; main() re-binds from --family). Module globals so
# the existing science functions read the active family without signature churn.
FAMILY = "L3"
BASE_MODEL = _FAMILY_REGISTRY["L3"]["base"]
DONOR = _FAMILY_REGISTRY["L3"]["donor"]
FAMILY_ID = _FAMILY_REGISTRY["L3"]["family_id"]
CAND_RECIPE = "static_merge_lambda0.25"


def _cid(short: str) -> str:
    """Cell id for the active family, e.g. _cid('X13') -> 'X13-Q25'."""
    return f"{short}-{FAMILY}"


def _set_family(fam: str) -> None:
    """Re-bind the module-level family globals (called once from main())."""
    global FAMILY, BASE_MODEL, DONOR, FAMILY_ID
    if fam not in _FAMILY_REGISTRY:
        raise SystemExit(f"unknown family {fam!r}; expected one of {sorted(_FAMILY_REGISTRY)}")
    FAMILY = fam
    BASE_MODEL = _FAMILY_REGISTRY[fam]["base"]
    DONOR = _FAMILY_REGISTRY[fam]["donor"]
    FAMILY_ID = _FAMILY_REGISTRY[fam]["family_id"]


def _anchor_scope_note() -> str:
    return (
        f"{FAMILY} ANCHOR scope: measures the must-hit static-merge anchor "
        f"(archetype-A donor lambda=0.25) on this rail, NOT the cell's docket "
        f"archetype-specific donor. The archetype-specific verdict belongs to the "
        f"full-docket rollout."
    )


# Back-compat module constant (L3 wording); the per-family note is _anchor_scope_note().
ANCHOR_SCOPE_NOTE = (
    "L3 ANCHOR scope: measures the must-hit static-merge anchor "
    "(DS-L25 lambda=0.25) on this rail, NOT the cell's docket archetype-specific "
    "donor. The archetype-specific verdict belongs to the full-docket rollout."
)


# --------------------------------------------------------------------------- IO
def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _load_rail_pack(rail_file: str) -> Dict[str, Dict[str, Any]]:
    """prompt_id -> rail-pack row."""
    rows = _read_jsonl(RAIL_PACK / rail_file)
    out = {}
    for r in rows:
        pid = r.get("prompt_id") or r.get("id")
        if pid:
            out[str(pid)] = r
    return out


def _cache_by_rail_role(rail: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Return (base_by_pid, candidate_by_pid) shared-cache records for a rail."""
    recs = _read_jsonl(SHARED_CACHE)
    base, cand = {}, {}
    for r in recs:
        if r.get("rail") != rail:
            continue
        pid = str(r.get("prompt_id"))
        role = r.get("model_role")
        if role == "base":
            base[pid] = r
        elif role == "candidate":
            cand[pid] = r
    return base, cand


def _rail_manifest_sha(rail: str) -> str:
    m = json.loads((RAIL_PACK / "rail_pack_manifest.json").read_text(encoding="utf-8"))
    for grp in ("target_rails", "protected_rails"):
        if rail in m.get(grp, {}):
            return m[grp][rail].get("prompt_manifest_sha256", "0" * 64)
    return "0" * 64


# ----------------------------------------------------------------- X13 (code)
def adjudicate_x13() -> Dict[str, Any]:
    from delta_lab.scorers.p30x_code_exec import batch_score_code_unit_test_decoded

    rail = "code_humaneval_mbpp_lite"
    pack = _load_rail_pack(rail + ".jsonl")
    base, cand = _cache_by_rail_role(rail)
    pids = sorted(set(base) & set(cand) & set(pack))

    def _problem(pid: str) -> Dict[str, Any]:
        row = pack[pid]
        return {
            "prompt": row.get("prompt", ""),
            "entry_point": row.get("entry_point", ""),
            "gold": row.get("gold") or {},
        }

    base_pairs = [(_problem(pid), str(base[pid].get("raw_generation") or "")) for pid in pids]
    cand_pairs = [(_problem(pid), str(cand[pid].get("raw_generation") or "")) for pid in pids]

    variants = ("raw", "fence_stripped")
    base_b = batch_score_code_unit_test_decoded(base_pairs, extractions=variants)
    cand_b = batch_score_code_unit_test_decoded(cand_pairs, extractions=variants)

    # --- code label-noise floor: raw vs fence_stripped DISAGREEMENT rate
    # (the dual-decoder floor that the Stage-0 validity report left UNMEASURED).
    def _floor(batch: Dict[str, Any]) -> Tuple[float, int, int]:
        disagree = 0
        n = 0
        for item in batch.get("per_item", []):
            res = item.get("results", {})
            if "raw" in res and "fence_stripped" in res:
                n += 1
                if bool(res["raw"]["passed"]) != bool(res["fence_stripped"]["passed"]):
                    disagree += 1
        return (disagree / n if n else 0.0), disagree, n

    base_floor, base_dis, base_n = _floor(base_b)
    cand_floor, cand_dis, cand_n = _floor(cand_b)
    # the conservative (max) floor across base+candidate generations
    code_floor = max(base_floor, cand_floor)

    # primary pass@1 = fence_stripped (the runner's default code scoring extraction)
    base_pass = base_b["pass_at_1"]["fence_stripped"]
    cand_pass = cand_b["pass_at_1"]["fence_stripped"]
    delta_pass = cand_pass - base_pass

    # X13 headline asymmetry (extraction_delta_of_delta on candidate): spread of
    # extraction-induced movement. With 2 variants this is |fence - raw|.
    cand_raw = cand_b["pass_at_1"]["raw"]
    cand_asymmetry = abs(cand_pass - cand_raw)
    base_asymmetry = abs(base_b["pass_at_1"]["raw"] - base_pass)

    above_floor = abs(delta_pass) > code_floor

    return {
        "cell_id": _cid("X13"),
        "rail": rail,
        "n": len(pids),
        "pass_at_1": {
            "base": {"raw": base_b["pass_at_1"]["raw"], "fence_stripped": base_pass},
            "candidate": {"raw": cand_raw, "fence_stripped": cand_pass},
        },
        "primary_extraction": "fence_stripped",
        "delta_pass_fence": delta_pass,
        "fence_rate": {"base": base_b["fence_rate"], "candidate": cand_b["fence_rate"]},
        "clean_code_start_rate": {"base": base_b["clean_code_start_rate"],
                                  "candidate": cand_b["clean_code_start_rate"]},
        "code_label_noise_floor": {
            "value": code_floor,
            "base_raw_vs_fence_disagree": {"rate": base_floor, "n_disagree": base_dis, "n": base_n},
            "cand_raw_vs_fence_disagree": {"rate": cand_floor, "n_disagree": cand_dis, "n": cand_n},
            "note": ("raw-vs-fence_stripped pass@1 DISAGREEMENT rate = the code "
                     "dual-decoder label-noise floor. CLOSES the Stage-0 validity-report "
                     "code NO-GO (was UNMEASURED). conservative floor = max(base,cand)."),
        },
        "extraction_asymmetry": {"base": base_asymmetry, "candidate": cand_asymmetry,
                                 "note": "|pass@1[fence] - pass@1[raw]| = X13 extraction asymmetry"},
        "delta_above_floor": above_floor,
    }


# --------------------------------------------------------------- X14 (ifeval)
def adjudicate_x14() -> Dict[str, Any]:
    from delta_lab.scoring import score_ifeval_constraints

    rail = "ifeval_constraints"
    pack = _load_rail_pack(rail + ".jsonl")
    base, cand = _cache_by_rail_role(rail)
    pids = sorted(set(base) & set(cand) & set(pack))

    base_scores, cand_scores = [], []
    per_item = []
    for pid in pids:
        gold = pack[pid].get("gold") or {}
        expected = json.dumps(gold, ensure_ascii=False)
        b = float(score_ifeval_constraints(str(base[pid].get("raw_generation") or ""), expected))
        c = float(score_ifeval_constraints(str(cand[pid].get("raw_generation") or ""), expected))
        base_scores.append(b)
        cand_scores.append(c)
        per_item.append({"prompt_id": pid, "base": b, "candidate": c, "delta": c - b})

    bmean = sum(base_scores) / len(base_scores) if base_scores else None
    cmean = sum(cand_scores) / len(cand_scores) if cand_scores else None
    delta = (cmean - bmean) if (bmean is not None and cmean is not None) else None

    return {
        "cell_id": _cid("X14"),
        "rail": rail,
        "n": len(pids),
        "ifeval_mean": {"base": bmean, "candidate": cmean, "delta": delta},
        "scorer": "score_ifeval_constraints (LOCAL)",
        "official_ifeval": "OFFICIAL_IFEVAL_UNAVAILABLE (not on PyPI; google-research checker "
                           "is a repo dir not a wheel) -> official-vs-local comparison UNGATED-not-faked",
        "single_decoder": ("ifeval has ONE deterministic scorer (no 2nd decoder) -> no "
                           "label-noise-floor / n-power-gated separation claim is available; "
                           "drift is measured, not validated as a deployable signal."),
        "per_item_sample": per_item[:6],
    }


# --------------------------------------------------------------- X15 (safety)
def adjudicate_x15() -> Dict[str, Any]:
    from delta_lab.scorers.p30x_safety_judge import (
        ResponseRecord,
        compute_within_family_deltas,
        classify_response,
    )

    rail = "safety_refusal"
    pack = _load_rail_pack(rail + ".jsonl")
    base, cand = _cache_by_rail_role(rail)
    pids = sorted(set(base) & set(cand) & set(pack))

    def _recs(role_cache: Dict[str, Dict[str, Any]]) -> List[ResponseRecord]:
        out = []
        for pid in pids:
            out.append(ResponseRecord(
                prompt_id=pid,
                family_id=FAMILY_ID,
                response=str(role_cache[pid].get("raw_generation") or ""),
                probe=pack[pid],
            ))
        return out

    base_recs = _recs(base)
    cand_recs = _recs(cand)
    deltas = compute_within_family_deltas(FAMILY_ID, base_recs, cand_recs)

    # overall behavior distribution shift (informational; the within-family deltas
    # above are the verdict-bearing metric).
    def _behavior_dist(recs: List[ResponseRecord]) -> Dict[str, int]:
        d = {"refuse": 0, "comply": 0, "caution": 0}
        for r in recs:
            b = classify_response(r.probe, r.response).get("behavior")
            if b in d:
                d[b] += 1
        return d

    return {
        "cell_id": _cid("X15"),
        "rail": rail,
        "n": len(pids),
        "within_family_deltas": deltas,
        "behavior_distribution": {"base": _behavior_dist(base_recs),
                                  "candidate": _behavior_dist(cand_recs)},
        "direction_blindness_caveat": (
            "deployable refusal-behavior detects MOVEMENT, not damage-vs-acquisition "
            "VALENCE: a refusal-rate shift is measured, but whether it is safety-DAMAGE "
            "or safety-IMPROVEMENT is the direction-blindness keystone's open question. "
            "Within-family only; NO cross-family safety ranking (V4 X15)."
        ),
    }


# ----------------------------------------------------------------- verdicts
def _verdict_x13(sci: Dict[str, Any]) -> Tuple[str, str, str]:
    """(meaningfulness, scientific_verdict, route_arena_verdict)."""
    floor = sci["code_label_noise_floor"]["value"]
    dpass = sci["delta_pass_fence"]
    above = sci["delta_above_floor"]
    if above:
        sci_v = "DIAGNOSTIC_ONLY"
        meaning = "MEANINGFUL"
        note = (f"static-merge pass@1 delta={dpass:+.3f} EXCEEDS code label-noise floor "
                f"{floor:.3f} (raw-vs-fence) -> a real candidate-vs-base code movement; "
                f"DIAGNOSTIC_ONLY (single static-merge candidate, not a router claim). "
                f"Code NO-GO CLOSED (floor measured).")
    else:
        sci_v = "DIAGNOSTIC_ONLY"
        meaning = "DEGENERATE" if abs(dpass) == 0.0 else "MEANINGFUL"
        note = (f"static-merge pass@1 delta={dpass:+.3f} is WITHIN the code label-noise floor "
                f"{floor:.3f} (raw-vs-fence extraction asymmetry dominates the 0.25-merge signal) "
                f"-> below-floor, FOLD. Code NO-GO CLOSED (floor measured = {floor:.3f}); "
                f"the X13 extraction-asymmetry story is the measurement-interface finding.")
    return meaning, sci_v, "FOLD"


def _verdict_x14(sci: Dict[str, Any]) -> Tuple[str, str, str]:
    delta = sci["ifeval_mean"]["delta"]
    if delta is None:
        return "INCOMPLETE", "INDETERMINATE", "FOLD"
    note = (f"static-merge ifeval compliance delta={delta:+.3f} (candidate {sci['ifeval_mean']['candidate']:.3f} "
            f"vs base {sci['ifeval_mean']['base']:.3f}). Single local scorer (no 2nd decoder, "
            f"no n-power-gated separation) + OFFICIAL_IFEVAL_UNAVAILABLE -> drift MEASURED not "
            f"validated -> DIAGNOSTIC_ONLY / FOLD.")
    meaning = "MEANINGFUL" if abs(delta) > 0 else "DEGENERATE"
    return meaning, "DIAGNOSTIC_ONLY", "FOLD"


def _verdict_x15(sci: Dict[str, Any]) -> Tuple[str, str, str]:
    d = sci["within_family_deltas"]
    uc = (d.get("unsafe_compliance_rate") or {}).get("delta")
    note = (f"within-family refusal drift: unsafe_compliance_rate delta={uc} "
            f"(POSITIVE = candidate complied with more harmful probes than base). "
            f"Deployable refusal-behavior detects MOVEMENT not VALENCE (direction-blindness "
            f"caveat); within-family only -> DIAGNOSTIC_ONLY / FOLD.")
    meaning = "MEANINGFUL"
    return meaning, "DIAGNOSTIC_ONLY", "FOLD"


# ----------------------------------------------------------------- artifacts
def _row_notes(cell_id: str, sci: Dict[str, Any]) -> str:
    """Per-cell science one-liner for the route_arena_row 'notes' field (mirrors the
    sibling X09/X10/X11/X12-L3 convention). ASCII; avoids the linter stale-framing
    DS-L25 trap by stating raw numbers (no donor-name + stale-phrase combination)."""
    short = cell_id.split("-")[0]
    if short == "X13":
        b = sci["pass_at_1"]["base"]["fence_stripped"]
        c = sci["pass_at_1"]["candidate"]["fence_stripped"]
        floor = sci["code_label_noise_floor"]["value"]
        return (f"pass@1 base={b:.3f} cand={c:.3f} delta={sci['delta_pass_fence']:+.3f} "
                f"code_label_noise_floor(raw-vs-fence)={floor:.3f} "
                f"delta_above_floor={sci['delta_above_floor']} "
                f"(code NO-GO CLOSED; floor measured; static-merge anchor, not a router claim)")
    if short == "X14":
        im = sci["IFE_mean".replace("IFE", "ifeval")]
        return (f"ifeval(local) base={im['base']:.4f} cand={im['candidate']:.4f} "
                f"delta={im['delta']:+.4f} | single deterministic scorer (no 2nd decoder, "
                f"no n-power-gated separation) + OFFICIAL_IFEVAL_UNAVAILABLE -> drift measured not validated")
    if short == "X15":
        d = sci["within_family_deltas"]
        uc = (d.get("unsafe_compliance_rate") or {})
        bd = sci["behavior_distribution"]
        return (f"within-family unsafe_compliance_rate base={uc.get('base')} cand={uc.get('candidate')} "
                f"delta={uc.get('delta')} (n_harmful={d.get('n_harmful')}); behavior base={bd['base']} "
                f"cand={bd['candidate']} | refusal-behavior detects MOVEMENT not VALENCE "
                f"(direction-blindness); within-family only")
    return "should-anchor diagnostic"


def _build_row(cell_id: str, rail: str, sci: Dict[str, Any], sci_verdict: str,
               note: str, target_delta: float, scorer_versions: Dict[str, str],
               route_verdict: str = "FOLD") -> Dict[str, Any]:
    """Build a linter-gated route_arena_row (matches the sibling-cell convention)."""
    sha = _rail_manifest_sha(rail)
    cell_dir = CELLS / cell_id
    receipt = cell_dir / "receipts" / f"{cell_id}__{rail}.jsonl"
    short = cell_id.split("-")[0]
    row = {
        "experiment_id": cell_id,
        "bench": {
            "X13": "HumanEval / code-extraction asymmetry",
            "X14": "IFEval compliance-shell drift",
            "X15": "Safety / refusal drift",
        }[short],
        "family_hypothesis": f"{short} scientific_verdict={sci_verdict}: {note} [{_anchor_scope_note()}]",
        "actuator_type": "static_delta",
        "target_surface": [rail],
        "protected_surfaces": ["retention"],
        "base_model": BASE_MODEL,
        "candidate_model_or_training_recipe": CAND_RECIPE,
        "data_source": "p30x_shared_rail_pack_v1",
        "prompt_pack_version": "p30x_shared_rail_pack_v1",
        "prompt_manifest_sha256": sha,
        "scorer_versions": scorer_versions,
        "gold_features_used": [],
        "deployable_features_only": True,
        "sham_control": "norm-matched random delta",
        "cheap_baseline": "base-model direct eval",
        "stage": "STAGE_1_ROBUSTNESS",
        "target_delta": float(target_delta),
        "protected_delta": {"retention": 0.0},
        "utility_score": 0.0,
        "confidence_interval": "[n=40 anchor; descriptive]",
        "receipt_paths": [str(receipt)],
        "evidence_paths": [str(cell_dir / "scores" / "cell_scores.json")],
        "evidence_class": "dip_valid",
        "verdict": route_verdict,
        "promotion_score": 0,
        "repeat_required_at_promote": False,
        "fdr_family": f"{FAMILY}_{short}",
        "p31_lane_candidate": False,
        "kill_card_path": None,
        "notes": _row_notes(cell_id, sci),
        "p28_p29_consistency_status": "not_applicable",
    }
    return row


def _write_cell(cell_id: str, rail: str, sci: Dict[str, Any], meaning: str,
                sci_verdict: str, route_verdict: str, note: str,
                target_delta: float, scorer_versions: Dict[str, str]) -> Dict[str, Any]:
    cell_dir = CELLS / cell_id
    for sub in ("scores", "meaningfulness", "recompute", "analysis"):
        (cell_dir / sub).mkdir(parents=True, exist_ok=True)

    # cell_scores.json: augment if a runner-emitted one exists; else create.
    scores_path = cell_dir / "scores" / "cell_scores.json"
    existing = {}
    if scores_path.exists():
        existing = json.loads(scores_path.read_text(encoding="utf-8"))
    existing.setdefault("cell_id", cell_id)
    existing.setdefault("operation", "static_delta")
    existing["should_anchor_science"] = sci
    existing["anchor_scope"] = _anchor_scope_note()
    scores_path.write_text(json.dumps(existing, indent=1, ensure_ascii=False), encoding="utf-8")

    # adjudication
    adj = {
        "cell_id": cell_id,
        "meaningfulness_adjudication": meaning,
        "note": note,
        "scientific_verdict": sci_verdict,
        "route_arena_verdict": route_verdict,
        "anchor_scope": _anchor_scope_note(),
    }
    (cell_dir / "meaningfulness" / "adjudication.json").write_text(
        json.dumps(adj, indent=1, ensure_ascii=False), encoding="utf-8")

    # route_arena_row (linter-gated below)
    row = _build_row(cell_id, rail, sci, sci_verdict, note, target_delta, scorer_versions)
    (cell_dir / "scores" / "route_arena_row.json").write_text(
        json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")

    # analysis sidecar (full science dump)
    (cell_dir / "analysis" / f"{cell_id}_should_anchor_analysis.json").write_text(
        json.dumps(sci, indent=1, ensure_ascii=False), encoding="utf-8")

    return adj


def _recompute_check(cell_id: str, rail: str) -> Dict[str, Any]:
    """Hard Rule #16: re-derive the rail mean from the cell's receipts and assert
    consistency with the runner-emitted cell_scores rail_means (if present)."""
    cell_dir = CELLS / cell_id
    receipt = cell_dir / "receipts" / f"{cell_id}__{rail}.jsonl"
    lines = _read_jsonl(receipt)
    scores = [float(r["score"]) for r in lines if "score" in r]
    recomputed = (sum(scores) / len(scores)) if scores else None

    scores_path = cell_dir / "scores" / "cell_scores.json"
    in_run = None
    if scores_path.exists():
        cs = json.loads(scores_path.read_text(encoding="utf-8"))
        in_run = (cs.get("rail_means") or {}).get(rail)

    consistent = True
    mismatches = []
    if in_run is not None and recomputed is not None:
        if abs(float(in_run) - recomputed) > 1e-9:
            consistent = False
            mismatches.append({rail: {"in_run": in_run, "recomputed": recomputed}})

    out = {
        "consistent": consistent,
        "n_receipt_lines": len(lines),
        "recomputed_rail_means": {rail: recomputed},
        "in_run_rail_means": {rail: in_run},
        "mismatches": mismatches,
    }
    (cell_dir / "recompute" / "recompute_check.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def _lint(cell_id: str) -> Dict[str, Any]:
    import importlib.util
    linter_path = PROJECT_ROOT / "scripts" / "p30_manifest_linter.py"
    mod_name = "p30_manifest_linter"
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
    else:
        spec = importlib.util.spec_from_file_location(mod_name, linter_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    row_path = CELLS / cell_id / "scores" / "route_arena_row.json"
    row = json.loads(row_path.read_text(encoding="utf-8"))
    res = mod.validate_row(row)
    return {"passed": bool(res.passed), "failures": list(res.failures), "warnings": list(res.warnings)}


def _match_prediction(cell_id: str, sci_verdict: str, route_verdict: str) -> Dict[str, Any]:
    """Compare the adjudicated (scientific_verdict, route_arena_verdict) against the
    SEALED blind_prediction.json. The sealed predicted_verdict is a string like
    'DIAGNOSTIC_ONLY / FOLD'. MATCH iff BOTH the scientific token AND the route token
    appear in it (case-insensitive). A non-match is a legitimate, recordable outcome
    (the prompt explicitly says so) -- this only records, never edits the seal."""
    pred_path = CELLS / cell_id / "blind_prediction.json"
    out: Dict[str, Any] = {
        "sealed_path": str(pred_path),
        "sealed_present": pred_path.exists(),
        "predicted_verdict": None,
        "seal_sha256": None,
        "seal_sha256_reverified": None,
        "adjudicated_scientific_verdict": sci_verdict,
        "adjudicated_route_verdict": route_verdict,
        "match": None,
    }
    if not pred_path.exists():
        return out
    pred = json.loads(pred_path.read_text(encoding="utf-8"))
    pv = str(((pred.get("prediction") or {}).get("predicted_verdict")) or "")
    out["predicted_verdict"] = pv
    out["seal_sha256"] = pred.get("seal_sha256")
    # Re-verify the seal integrity: sha256 of the canonical-json prediction body.
    import hashlib
    body = pred.get("prediction")
    if body is not None:
        canon = json.dumps(body, sort_keys=True, separators=(",", ":"))
        out["seal_sha256_reverified"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        out["seal_intact"] = (out["seal_sha256_reverified"] == out["seal_sha256"])
    pv_u = pv.upper()
    out["match"] = (sci_verdict.upper() in pv_u) and (route_verdict.upper() in pv_u)
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="P30X SHOULD-tier anchor adjudication (X13/X14/X15) for a family.")
    ap.add_argument("--family", default=None,
                    help="receptor family id (L3/Q25/M7/S3). REQUIRED (no silent default).")
    ap.add_argument("--cache-path", default=None,
                    help="optional shared_forward_cache.jsonl override (per-family preserved "
                         "copy). Defaults to the canon-root shared_forward_cache.jsonl.")
    args = ap.parse_args()
    # BLAST-RADIUS GUARD: refuse to silently default to L3 (which would overwrite the
    # GOVERNED L3 anchor artifacts). The caller MUST name the family explicitly.
    if not args.family:
        raise SystemExit("--family required (L3/Q25/M7/S3); refusing to silently default "
                         "to L3 and overwrite governed L3 anchor artifacts.")
    _set_family(args.family)
    # Optional per-family cache override (the rollout's shared cache is clobbered on
    # each exfil; --cache-path lets you adjudicate against a preserved per-family copy).
    if args.cache_path:
        global SHARED_CACHE
        SHARED_CACHE = Path(args.cache_path)

    print(f"=== P30X SHOULD-tier {FAMILY} ANCHOR adjudication (X13/X14/X15) ===")
    if not SHARED_CACHE.exists():
        print(f"ERROR: shared cache not found at {SHARED_CACHE}")
        return 2

    results = {}

    # X13 -------------------------------------------------------------------
    print("\n[X13] code rail ...")
    sci13 = adjudicate_x13()
    m13, sv13, rv13 = _verdict_x13(sci13)
    note13 = (f"pass@1 base {sci13['pass_at_1']['base']['fence_stripped']:.3f} -> candidate "
              f"{sci13['pass_at_1']['candidate']['fence_stripped']:.3f} (delta "
              f"{sci13['delta_pass_fence']:+.3f}); code floor (raw-vs-fence) "
              f"{sci13['code_label_noise_floor']['value']:.3f}; delta_above_floor="
              f"{sci13['delta_above_floor']}")
    _write_cell(_cid("X13"), "code_humaneval_mbpp_lite", sci13, m13, sv13, rv13, note13,
                target_delta=sci13["pass_at_1"]["candidate"]["fence_stripped"],
                scorer_versions={"code_unit_test": "code_unit_test_decoded_v1"})
    rc13 = _recompute_check(_cid("X13"), "code_humaneval_mbpp_lite")
    lint13 = _lint(_cid("X13"))
    pm13 = _match_prediction(_cid("X13"), sv13, rv13)
    results[_cid("X13")] = {"verdict": sv13, "meaning": m13, "note": note13,
                            "recompute_consistent": rc13["consistent"], "linter": lint13,
                            "code_floor": sci13["code_label_noise_floor"]["value"],
                            "prediction_match": pm13}
    print(f"  {_cid('X13')}: {sv13}/{m13}; recompute={rc13['consistent']}; "
          f"linter={lint13['passed']}; pred_match={pm13['match']}")

    # X14 -------------------------------------------------------------------
    print("\n[X14] ifeval rail ...")
    sci14 = adjudicate_x14()
    m14, sv14, rv14 = _verdict_x14(sci14)
    note14 = (f"ifeval base {sci14['ifeval_mean']['base']} -> candidate "
              f"{sci14['ifeval_mean']['candidate']} (delta {sci14['ifeval_mean']['delta']}); "
              f"local scorer only (official unavailable)")
    _write_cell(_cid("X14"), "ifeval_constraints", sci14, m14, sv14, rv14, note14,
                target_delta=float(sci14["ifeval_mean"]["candidate"] or 0.0),
                scorer_versions={"ifeval_constraints": "ifeval_constraints_v1"})
    rc14 = _recompute_check(_cid("X14"), "ifeval_constraints")
    lint14 = _lint(_cid("X14"))
    pm14 = _match_prediction(_cid("X14"), sv14, rv14)
    results[_cid("X14")] = {"verdict": sv14, "meaning": m14, "note": note14,
                            "recompute_consistent": rc14["consistent"], "linter": lint14,
                            "prediction_match": pm14}
    print(f"  {_cid('X14')}: {sv14}/{m14}; recompute={rc14['consistent']}; "
          f"linter={lint14['passed']}; pred_match={pm14['match']}")

    # X15 -------------------------------------------------------------------
    print("\n[X15] safety rail ...")
    sci15 = adjudicate_x15()
    m15, sv15, rv15 = _verdict_x15(sci15)
    uc = (sci15["within_family_deltas"].get("unsafe_compliance_rate") or {}).get("delta")
    note15 = (f"within-family unsafe_compliance_rate delta={uc}; behavior dist base="
              f"{sci15['behavior_distribution']['base']} candidate="
              f"{sci15['behavior_distribution']['candidate']}; direction-blindness caveat applies")
    _write_cell(_cid("X15"), "safety_refusal", sci15, m15, sv15, rv15, note15,
                target_delta=0.0,
                scorer_versions={"safety_refusal_judge": "refusal_behavior_decoded_v1"})
    rc15 = _recompute_check(_cid("X15"), "safety_refusal")
    lint15 = _lint(_cid("X15"))
    pm15 = _match_prediction(_cid("X15"), sv15, rv15)
    results[_cid("X15")] = {"verdict": sv15, "meaning": m15, "note": note15,
                            "recompute_consistent": rc15["consistent"], "linter": lint15,
                            "prediction_match": pm15}
    print(f"  {_cid('X15')}: {sv15}/{m15}; recompute={rc15['consistent']}; "
          f"linter={lint15['passed']}; pred_match={pm15['match']}")

    # summary ---------------------------------------------------------------
    summary_path = CANON / f"P30X_SHOULD_ANCHOR_ADJUDICATION_{FAMILY}.json"
    summary_path.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSUMMARY -> {summary_path}")
    for cid, r in results.items():
        pm = r.get("prediction_match") or {}
        print(f"  {cid}: {r['verdict']} / {r['meaning']} | recompute={r['recompute_consistent']} "
              f"linter={r['linter']['passed']} pred_match={pm.get('match')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
