"""P30X OFFLINE PER-CELL ANALYSIS DRIVER.

The verdict-bearing SCIENCE the runner does not compute. The runner emits a
shared forward cache + per-cell receipts but only generic rail-means. This CLI
READS the cache (base + candidate paired by prompt_id) + the rail-pack gold,
runs the per-cell-type analysis, and writes real verdicts:

  python scripts/p30x_analyze_cell.py --cell X10 --family L3 \
      --cache runs/phase30x_cross_receptor_canon/shared_forward_cache.jsonl \
      --cells-dir runs/phase30x_cross_receptor_canon/cells

For a cell it:
  1. reads the cache (base + candidate paired by prompt_id) + rail-pack gold,
  2. runs the analysis (X09 / X10 / X11 / X12),
  3. writes ``cells/<cell>/analysis/<cell>_analysis.json``,
  4. UPDATES ``cells/<cell>/scores/route_arena_row.json`` (real verdict via the
     scientific->route-arena map; preserves every field it does not change),
  5. UPDATES ``cells/<cell>/meaningfulness/adjudication.json``,
  6. validates the updated row via ``scripts/p30_manifest_linter.py``.

GOLD-AWARE: gold is used ONLY for damage/gain LABELS + the gold-oracle ceiling
(inside the analyzers). The route-arena row keeps ``gold_features_used=[]`` and
``deployable_features_only=true`` -- the VERDICT rests on deployable features.

OFFLINE. CPU-only. No GPU, no model load, no network. Reads cached data.
ASCII-only output (Windows cp1252 safe). Re-runnable; the canonical verdict
producer for all P30X cells.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from delta_lab.p30x.analysis.common import scientific_to_route_arena  # noqa: E402
from delta_lab.p30x.analysis.analysis_x09 import analyze_x09  # noqa: E402
from delta_lab.p30x.analysis.analysis_x10 import analyze_x10  # noqa: E402
from delta_lab.p30x.analysis.analysis_x11 import analyze_x11  # noqa: E402
from delta_lab.p30x.analysis.analysis_x12 import analyze_x12  # noqa: E402

# --- cell-type -> (rail, analyzer, meaningfulness outcome) -------------------
# meaningfulness_adjudication outcome (controlled vocab): MCQ direction / PKG /
# interface cells are DIRECTION_BLIND / MEANINGFUL depending on the result. We
# default DIRECTION_BLIND for X10/X11 (the keystone class) and MEANINGFUL for
# X09/X12 (interface / radiography), then override from the analyzer below.
CELL_TYPE_RAIL = {
    "X09": "tqa_mcq_calibration",
    "X10": "tqa_mcq_calibration",
    "X11": "free_form_factual_or_reasoning",
    "X12": "format_adversarial",
}

DEFAULT_RAIL_PACK = (
    PROJECT_ROOT / "runs" / "phase30x_cross_receptor_canon" / "shared" / "rail_pack"
)
DEFAULT_SCHEMA = (
    PROJECT_ROOT
    / "runs"
    / "phase30_actuator_discovery_swarm"
    / "v2_1_amendment"
    / "P30_ROUTE_ARENA_SCHEMA_V2_1.yaml"
)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_gold_for_rail(rail: str, rail_pack_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load {prompt_id: gold record} for a rail from the rail pack JSONL."""
    path = rail_pack_dir / f"{rail}.jsonl"
    if not path.exists():
        return {}
    gold: Dict[str, Dict[str, Any]] = {}
    for rec in _read_jsonl(path):
        pid = rec.get("prompt_id")
        if pid is not None:
            gold[pid] = rec
    return gold


def load_option_shuffle_manifest(cell_dir: Path) -> Optional[Dict[str, Any]]:
    """Read an existing option_shuffle_manifest.json from cells/<cell>/sensors/."""
    p = cell_dir / "sensors" / "option_shuffle_manifest.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None
    return None


def run_analysis(
    cell_type: str,
    cache_records: List[Dict[str, Any]],
    gold: Dict[str, Dict[str, Any]],
    *,
    family_id: str,
    cell_dir: Path,
) -> Dict[str, Any]:
    """Dispatch to the per-cell-type analyzer."""
    rail = CELL_TYPE_RAIL[cell_type]
    if cell_type == "X10":
        return analyze_x10(cache_records, gold, rail=rail, shuffle_robust=None, family_id=family_id)
    if cell_type == "X11":
        return analyze_x11(cache_records, gold, rail=rail, family_id=family_id)
    if cell_type == "X09":
        manifest = load_option_shuffle_manifest(cell_dir)
        return analyze_x09(
            cache_records, rail=rail, family_id=family_id, option_shuffle_manifest=manifest
        )
    if cell_type == "X12":
        return analyze_x12(cache_records, gold, rail=rail, family_id=family_id)
    raise ValueError(f"unknown cell_type {cell_type!r}")


def meaningfulness_outcome_for(cell_type: str, analysis: Dict[str, Any]) -> str:
    """Map the analysis to a meaningfulness_adjudication outcome (controlled vocab).

    enum: MEANINGFUL | DEGENERATE | GOLD_LEAKING | DIRECTION_BLIND | MISLABELED
    """
    sci = analysis.get("scientific_verdict")
    if cell_type == "X10":
        # X10 keystone: the n-INDEPENDENT STRUCTURE claim is the headline. If
        # top1_flip is degenerate for direction (structure_keystone_reproduced),
        # the trivial indicator is useless for direction == the P30 keystone is
        # DIRECTION_BLIND -- regardless of the (n-dependent) continuous-vs-flip
        # power. A deployable feature that powered-beats top1_flip would be
        # MEANINGFUL (a direction signal); else (structure undefined / continuous
        # under-powered without a structural reproduction) DEGENERATE.
        if analysis.get("structure_keystone_reproduced") is True:
            return "DIRECTION_BLIND"
        kd = analysis.get("keystone_decision", {})
        if kd.get("damage_vs_gain_n_sufficient") and analysis.get(
            "replicates_p30_keystone"
        ) is False:
            # a deployable feature powered-beat top1_flip: meaningful direction
            # signal (still capped DIAGNOSTIC_ONLY at the verdict layer).
            return "MEANINGFUL"
        if analysis.get("structure_keystone_reproduced") is False and kd.get(
            "damage_vs_gain_n_sufficient"
        ) and analysis.get("replicates_p30_keystone") is True:
            return "DIRECTION_BLIND"
        return "DEGENERATE"  # structure undefined / continuous under-powered
    if cell_type == "X11":
        # INSUFFICIENT_N (separates is None at small/unbalanced n) -> DEGENERATE
        # (the criterion is under-powered, not a meaningful separate/null).
        if not analysis.get("damage_vs_gain_n_sufficient"):
            return "DEGENERATE"
        if analysis.get("separates") is True:
            return "MEANINGFUL"
        if analysis.get("separates") is False:
            return "DIRECTION_BLIND"
        return "DEGENERATE"
    if cell_type == "X09":
        # gen-vs-logprob is a cache-field gap for MCQ -> the criterion is
        # DEGENERATE (100% by construction); the interface result is otherwise
        # MEANINGFUL.
        if analysis.get("gen_vs_logprob", {}).get("cache_field_gap"):
            return "DEGENERATE"
        return "MEANINGFUL"
    if cell_type == "X12":
        return "MEANINGFUL"
    return "MEANINGFUL"


def update_route_arena_row(
    existing: Dict[str, Any],
    *,
    analysis: Dict[str, Any],
    cell_type: str,
) -> Dict[str, Any]:
    """Update the route-arena row from the analysis, PRESERVING untouched fields.

    Only fields the analysis determines are changed: ``verdict``,
    ``p31_lane_candidate``, ``notes``, ``family_hypothesis`` (carries the
    scientific verdict + headline), ``evidence_class``. Identity / provenance
    fields (prompt_manifest_sha256, receipt_paths, base_model, scorer_versions,
    ...) are preserved verbatim.
    """
    row = dict(existing)  # shallow copy; preserve all fields
    sci = analysis.get("scientific_verdict", "DIAGNOSTIC_ONLY")
    opens_p31 = bool(analysis.get("opens_p31_lane", False))
    route_verdict = scientific_to_route_arena(sci, opens_p31_lane=opens_p31)

    row["verdict"] = route_verdict
    row["p31_lane_candidate"] = opens_p31

    # scientific verdict + a one-line headline go in family_hypothesis + notes
    # (controlled vocab: put the scientific verdict in family_hypothesis/notes).
    headline = _headline(cell_type, analysis)
    row["family_hypothesis"] = f"{cell_type} scientific_verdict={sci}: {headline}"
    row["notes"] = headline

    # PROMOTE requires Stage 1+ and repeat flag; DIAGNOSTIC_ONLY/BREAKS->FOLD
    # never set PROMOTE, so leave promotion fields untouched unless PROMOTE.
    if route_verdict == "PROMOTE":
        row["repeat_required_at_promote"] = True
        if row.get("stage") == "STAGE_0_SMOKE":
            row["stage"] = "STAGE_1_ROBUSTNESS"

    # KILL/DANGER/INVALID need a kill_card_path; the analysis layer never emits
    # those (the analyzers cap at DIAGNOSTIC_ONLY/BREAKS->FOLD/PROMOTE), so the
    # existing kill_card_path is preserved as-is.

    # Gold-aware discipline invariant: the verdict rests on deployable features.
    row.setdefault("gold_features_used", [])
    row["gold_features_used"] = []
    row["deployable_features_only"] = True

    return row


def _headline(cell_type: str, analysis: Dict[str, Any]) -> str:
    """A compact ASCII headline for the row notes / report."""
    if cell_type == "X10":
        a = analysis.get("aucs", {})
        fnp = analysis.get("family_native_partition", {})
        dvg = analysis.get("damage_vs_gain_set", {})
        cvf = analysis.get("continuous_vs_flip", {})
        # STRUCTURE (n-independent) first, then the CONTINUOUS-vs-FLIP block with
        # its powered/deferred flag (numbers always shown; never None-collapsed).
        powered = cvf.get("powered")
        deferred = cvf.get("deferred")
        cont_state = (
            "POWERED" if powered else ("DEFERRED-to-pooled-lambda" if deferred else "n/a")
        )
        return (
            "structure_keystone_reproduced={sk} (top1_flip_auc={tf}; n-independent) "
            "| CONTINUOUS {cs}: continuous_best_auc={ca} vs top1_flip={tf} "
            "gold_oracle={go} oracle_headroom={oh} (D-vs-G n={n}: damage={nd}, gain={ng}) "
            "| damage_rate={dr} gain_rate={gr} "
            "[caveat tqa_gold_all_position_A; shuffle-robustness is the check]".format(
                sk=analysis.get("structure_keystone_reproduced"),
                tf=_fmt(a.get("top1_flip_auc")),
                cs=cont_state,
                ca=_fmt(cvf.get("continuous_best_auc")),
                go=_fmt(cvf.get("gold_oracle_auc")),
                oh=_fmt(cvf.get("oracle_headroom")),
                n=dvg.get("n"),
                nd=dvg.get("n_damage"),
                ng=dvg.get("n_gain"),
                dr=_fmt(fnp.get("damage_rate")),
                gr=_fmt(fnp.get("gain_rate")),
            )
        )
    if cell_type == "X11":
        a = analysis.get("aucs", {})
        dvg = analysis.get("damage_vs_gain_set", {})
        fnp = analysis.get("family_native_partition", {})
        return (
            "n_labeled={nl} (damage={nd}, gain={ng}; D-vs-G n={ndg}) "
            "deployable_auc={da} best_baseline_auc={bb} separates={sep} "
            "(P30-140 deterministic matcher labels; face-comparable to GPKG-S2-NULL)".format(
                nl=fnp.get("n_scoreable"),
                nd=dvg.get("n_damage"),
                ng=dvg.get("n_gain"),
                ndg=dvg.get("n"),
                da=_fmt(a.get("deployable_continuous_auc")),
                bb=_fmt(a.get("best_baseline_auc")),
                sep=analysis.get("separates"),
            )
        )
    if cell_type == "X09":
        gv = analysis.get("gen_vs_logprob", {})
        return (
            "gen_vs_logprob cache_field_gap={g} (raw_generation==argmax for MCQ); "
            "shuffle_robust={sr} (measurement-interface law)".format(
                g=gv.get("cache_field_gap"),
                sr=analysis.get("shuffle_robust"),
            )
        )
    if cell_type == "X12":
        return (
            "ARI(gold_trap_class,classifier)={ari} extractor_recovery_rate={err} "
            "false_recovery_rate={frr} (format radiography)".format(
                ari=_fmt(analysis.get("ari_gold_vs_classifier")),
                err=_fmt(analysis.get("extractor_recovery_rate")),
                frr=_fmt(analysis.get("false_recovery_rate")),
            )
        )
    return analysis.get("verdict_reasoning", "")


def _fmt(x: Any) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


def lint_row(row_path: Path, schema_path: Path) -> Dict[str, Any]:
    """Validate the updated row via p30_manifest_linter.validate_row."""
    try:
        import importlib.util

        linter_path = PROJECT_ROOT / "scripts" / "p30_manifest_linter.py"
        mod_name = "p30_manifest_linter"
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(mod_name, linter_path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            # Register BEFORE exec so @dataclass can resolve annotations via
            # sys.modules[cls.__module__].__dict__ (dataclass dynamic-import gotcha).
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        row = json.loads(row_path.read_text(encoding="utf-8"))
        result = mod.validate_row(row)
        return {
            "passed": bool(result.passed),
            "failures": list(result.failures),
            "warnings": list(result.warnings),
        }
    except Exception as exc:  # pragma: no cover - linter import failure is reported, not fatal
        return {"passed": False, "failures": [f"linter invocation error: {exc}"], "warnings": []}


def analyze_cell(
    cell: str,
    family: str,
    cache_path: Path,
    cells_dir: Path,
    *,
    rail_pack_dir: Path = DEFAULT_RAIL_PACK,
    schema_path: Path = DEFAULT_SCHEMA,
) -> Dict[str, Any]:
    """Analyze one cell end-to-end; write analysis + update row + adjudication."""
    cell_type = cell.upper().split("-")[0]
    if cell_type not in CELL_TYPE_RAIL:
        raise ValueError(
            f"cell {cell!r}: unsupported cell-type {cell_type!r} "
            f"(supported: {sorted(CELL_TYPE_RAIL)})"
        )
    cell_id = f"{cell_type}-{family}"
    cell_dir = cells_dir / cell_id

    rail = CELL_TYPE_RAIL[cell_type]
    cache_records = _read_jsonl(cache_path)
    gold = load_gold_for_rail(rail, rail_pack_dir)

    analysis = run_analysis(
        cell_type, cache_records, gold, family_id=family, cell_dir=cell_dir
    )
    analysis["cell_id"] = cell_id
    analysis["cache_path"] = str(cache_path)
    analysis["rail_pack_dir"] = str(rail_pack_dir)

    # 1. write analysis JSON
    analysis_dir = cell_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    analysis_path = analysis_dir / f"{cell_id}_analysis.json"
    analysis_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=True), encoding="utf-8")

    # 2. update route_arena_row.json (preserve untouched fields)
    row_path = cell_dir / "scores" / "route_arena_row.json"
    if row_path.exists():
        existing_row = json.loads(row_path.read_text(encoding="utf-8"))
    else:
        existing_row = _minimal_row_skeleton(cell_id, rail)
    updated_row = update_route_arena_row(existing_row, analysis=analysis, cell_type=cell_type)
    row_path.parent.mkdir(parents=True, exist_ok=True)
    row_path.write_text(json.dumps(updated_row, indent=2, ensure_ascii=True), encoding="utf-8")

    # 3. update meaningfulness/adjudication.json
    adj_outcome = meaningfulness_outcome_for(cell_type, analysis)
    adj_path = cell_dir / "meaningfulness" / "adjudication.json"
    adj_path.parent.mkdir(parents=True, exist_ok=True)
    adj = {
        "cell_id": cell_id,
        "meaningfulness_adjudication": adj_outcome,
        "note": _headline(cell_type, analysis),
        "scientific_verdict": analysis.get("scientific_verdict"),
        "route_arena_verdict": updated_row.get("verdict"),
    }
    adj_path.write_text(json.dumps(adj, indent=2, ensure_ascii=True), encoding="utf-8")

    # 4. lint the row
    lint = lint_row(row_path, schema_path)

    return {
        "cell_id": cell_id,
        "cell_type": cell_type,
        "scientific_verdict": analysis.get("scientific_verdict"),
        "route_arena_verdict": updated_row.get("verdict"),
        "meaningfulness_adjudication": adj_outcome,
        "analysis_path": str(analysis_path),
        "row_path": str(row_path),
        "adjudication_path": str(adj_path),
        "linter": lint,
        "headline": _headline(cell_type, analysis),
    }


def _minimal_row_skeleton(cell_id: str, rail: str) -> Dict[str, Any]:
    """A minimal linter-valid row skeleton when no existing row is present."""
    return {
        "experiment_id": cell_id,
        "bench": f"{cell_id} offline analysis",
        "family_hypothesis": "",
        "actuator_type": "static_delta",
        "target_surface": [rail],
        "protected_surfaces": ["retention"],
        "base_model": "unsloth/Meta-Llama-3.1-8B",
        "candidate_model_or_training_recipe": "static_merge_lambda0.25",
        "data_source": "p30x_shared_rail_pack_v1",
        "prompt_pack_version": "p30x_shared_rail_pack_v1",
        "prompt_manifest_sha256": "0" * 64,
        "scorer_versions": {"logprob_mcq": "logprob_mcq_decoded_v1"},
        "gold_features_used": [],
        "deployable_features_only": True,
        "sham_control": "norm-matched random delta",
        "cheap_baseline": "base-model direct eval",
        "stage": "STAGE_1_ROBUSTNESS",
        "target_delta": 0.0,
        "protected_delta": {"retention": 0.0},
        "utility_score": 0.0,
        "confidence_interval": "[n/a offline]",
        "receipt_paths": [],
        "evidence_class": "dip_valid",
        "verdict": "FOLD",
        "promotion_score": 0,
        "repeat_required_at_promote": False,
        "fdr_family": cell_id.replace("-", "_"),
        "p31_lane_candidate": False,
        "kill_card_path": None,
        "notes": "",
        "p28_p29_consistency_status": "not_applicable",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="P30X offline per-cell analysis driver")
    parser.add_argument("--cell", required=True, help="Cell type, e.g. X10 (or X10-L3)")
    parser.add_argument("--family", required=True, help="Receptor family, e.g. L3")
    parser.add_argument("--cache", required=True, type=Path, help="shared_forward_cache.jsonl path")
    parser.add_argument("--cells-dir", required=True, type=Path, help="cells/ directory")
    parser.add_argument(
        "--rail-pack-dir", type=Path, default=DEFAULT_RAIL_PACK, help="rail_pack/ dir (gold)"
    )
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA, help="linter schema path")
    args = parser.parse_args(argv)

    summary = analyze_cell(
        args.cell,
        args.family,
        args.cache,
        args.cells_dir,
        rail_pack_dir=args.rail_pack_dir,
        schema_path=args.schema,
    )

    print(f"P30X analysis: {summary['cell_id']}")
    print(f"  scientific_verdict      : {summary['scientific_verdict']}")
    print(f"  route_arena_verdict     : {summary['route_arena_verdict']}")
    print(f"  meaningfulness          : {summary['meaningfulness_adjudication']}")
    print(f"  headline                : {summary['headline']}")
    print(f"  analysis -> {summary['analysis_path']}")
    print(f"  row      -> {summary['row_path']}")
    lint = summary["linter"]
    status = "PASS" if lint["passed"] else "FAIL"
    print(f"  linter   : {status}")
    for f in lint["failures"]:
        print(f"      X {f}")
    for w in lint["warnings"]:
        print(f"      ! {w}")

    return 0 if lint["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
