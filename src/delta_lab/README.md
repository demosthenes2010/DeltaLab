# `delta_lab/` — the reusable framework package

The importable core of the lab (`import delta_lab`). Per-phase **runners** live in `../scripts/`
(see [`scripts/README.md`](../scripts/README.md)); per-experiment **historical snapshots** live under
`../runs/` and must never be edited or imported as current code. This package is the canonical home
for the reusable pieces. Every module carries a docstring; this README is the map.

**Entry points:** `cli.py` (the `delta-lab` CLI) · `eval_runner.py` (the eval harness) ·
`materializer.py` (candidate materialization) · `schemas.py` + `modification_manifest.py` + `registry.py`
(the data model) · `scorers/` + `sensors/` + `judging/` (measurement).

## Functional map

### Core data model & registry
- `schemas.py` — core data schemas. · `modification_manifest.py` — route-agnostic record of one modification.
- `registry.py` — base/donor model references. · `model_family.py` — model-family adapters (Llama/OLMo/Gemma/…).
- `model_paths.py` — local HF-cache snapshot paths. · `ledger.py` — JSONL event ledger (run auditability).
- `config_parsing.py` — shared config primitives. · `script_hashes.py` — source SHA-256 for the audit trail.

### Merge / materialize / distill (operators)
- `materializer.py` — streaming candidate materializer (the core write path).
- `merge_methods.py` · `budgets.py` · `planner.py` — merge recipes, drift budgets, candidate planning.
- `dare.py` · `tsv_compress.py` · `oplora.py` — off-the-shelf operators (DARE / TSV-Compress / OPLoRA+ρ_k).
- `distiller.py` + `distiller_yaml_loader.py` — delta-distillation (structural compression) + its YAML loader.
- `operator_autopsy_loader.py` — Operator-Autopsy (Lane C) YAML loader.

### Eval harness
- `eval_runner.py` — Tier 0/1/2/3 evaluation harness. · `eval_config.py` — unified eval config schema.
- `eval_validation.py` — pre/post-run validity checks. · `launcher_suite_loader.py` — shared suite loading.
- `partial_score.py` — crash-resilient partial-score writing for cloud launchers.

### Scorers (`scorers/` subpackage)
`mcq_utils` · `logprob_mcq` (+ `logprob_mcq_runner`) · `freeform` · `format_robust` ·
`structural_constraints` · `llm_extractor` (LLM-as-extractor baseline; run as `python -m`) ·
and the P30X rails: `p30x_code_exec` · `p30x_official_ifeval` · `p30x_safety_judge` ·
`p30x_option_shuffle` · `p30x_pkg_features` · `p30x_task_arithmetic` · `tqa_truthfulness_matcher`.

### Judging (`judging/` subpackage) — the CoT-integrity instrument (P31)
`completion_gate` (INSTRUMENT_INVALID on truncated corpora) · `extract` (`<think>` answer extraction) ·
`validity` (judge degeneracy detection) · `ai_judge` (governed Gemini canary) · `cache` (frozen replay cache).

### Sensors / fingerprints / diagnostics
- `sensors/bimodal.py` — modality detector. · `fingerprints.py` · `tensor_stream.py` — delta fingerprinting.
- `interface_metrics.py` · `failure_classifier.py` · `answer_lens.py` — P19 interface-transduction metrics.
- `pd_signals.py` — precision-debt signals. · `active_variable.py` · `donor_advantage.py` — Front-C cartography.
- `lineage.py` — donor base-lineage discipline.

### Sensitivity / policy (Front B / C)
`sensitivity.py` (R_t/A_t) · `gradient_sensitivity.py` (Sens-Merging port) · `derived_policy.py` ·
`policy_preview.py` (R7; predict class-share) · `pd_signals.py`.

### Forecast (R11 Direction-One)
`forecast_card.py` · `forecast_model_v0.py` (mechanistic) · `forecast_model_v1.py` (ridge+tree) ·
`beta_forecast_v0.py` (β-elasticity). *(v0/v1 are distinct forecast levels, not duplicates.)*

### Training-time (`training/` subpackage + drivers)
`training/chronometer_callback.py` (drop-in `TrainerCallback`) · `training_chronometer.py` (LoRA-SFT telemetry) ·
`pdtune.py` (precision-debt-aware LoRA, scaffold).

### P30X cross-receptor (`p30x/` subpackage)
`receipts` · `forward_cache` · `gate0/*` (family/donor intake, silent-correctness, op-matrix, smoke gates;
run as `python -m`) · `analysis/*` (X09/X10-keystone/X11/X12 offline analysis).

### I/O
`model_io.py` · `hf_io.py` (`SafetensorsReader`) · `safetensors_io.py` (P17 helper; overlaps hf_io, both live).

### Cloud / vast / safety
`cloud_bootstrap.py` · `cloud_launch_gate.py` · `cloud_phase_runner.py` · `vast_utils.py` · `remote_utils.py` ·
`preflight.py` · `donor_screening.py` · `safety.py` (checkpoint security checks) · `verifier.py`.

### Controls / statistics / reporting
`controls.py` · `controls_safe.py` (bit-identical-rerun copy — intentional, see its docstring) ·
`statistics.py` · `scoring.py` (Pareto/bootstrap CIs) · `reports.py` · `probe_construction.py` ·
`geometry_sweep_config.py`.

## Notes
- **`orchestration.py`** is a multi-GPU job-orchestration scaffold with TODOs that is **not currently
  imported anywhere** (no consumers, no tests). It is un-wired design intent — see the housekeeping
  report; do not assume it is live.
- **`sensors/surface_vector.py`** is referenced as a *pending-promotion* default by `distiller_yaml_loader.py`
  + `run_distiller_eval.py` but does not exist yet (Lane J / R15 work). Latent, not load-bearing today.
- A machine-readable module→docstring map regenerates with:
  `python -c "import ast,glob; [print(f, ast.get_docstring(ast.parse(open(f,encoding='utf-8-sig').read())).splitlines()[0]) for f in sorted(glob.glob('delta_lab/**/*.py',recursive=True)) if '__pycache__' not in f]"`
