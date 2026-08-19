# Code

The measurement code behind the paper. This is not a general-purpose library; it is the
apparatus that produced the numbers in `../data`, trimmed to what a reviewer needs to
understand or re-derive them.

```
delta_lab/     the measurement package
scripts/       the run drivers -- one or more per paper result
dip/           receipt schema and integrity checks (Appendix B)
```

## Where each paper claim's machinery lives

| Paper | What it describes | Code |
|---|---|---|
| §3.2 | Task-vector interpolation `c = b + λ(d − b)`, per-tensor budgets | `delta_lab/merge_methods.py`, `budgets.py`, `materializer.py` |
| §3.3 | The behavioral partition into D+ / D− | `delta_lab/donor_advantage.py` |
| §3.4 | Matched-random controls at equal **realized** magnitude | `delta_lab/controls.py` (three generators), `dare.py` |
| §3.5, App B | Per-prompt receipts, evidence classes | `delta_lab/p30x/receipts.py`, `dip/schema.py`, `dip/auditor.py` |
| §4.2 | Log-probability MCQ scorer; the corrected letter handling | `delta_lab/scorers/logprob_mcq.py`, `scorers/mcq_utils.py`, `scorers/format_robust.py` |
| §4.2 | Free-form answer lens (acquisition surface) | `delta_lab/answer_lens.py`, `scorers/freeform.py` |
| §4.2 | IFEval constraint scorer | `delta_lab/scoring.py`, `scorers/p30x_official_ifeval.py` |
| §4.3 | The eight-feature free-form panel | `delta_lab/scorers/p30x_pkg_features.py` |
| §4.4 | AUC, flip residualization, held-out fitting | `delta_lab/p30x/analysis/common.py`, `analysis_x10.py` |
| §4.4, §5.4 | Wilson/Jeffreys intervals, McNemar | `delta_lab/statistics.py` |
| §5.1, Table 2 | The held-out direction adjudication | `scripts/p30x_heldout_x10_adjudication.py` |
| §5.2 | The certified route's strictest rerun | `scripts/p29_ds_l25_evidence_lock.py` |
| §5.2 | Cross-rail damage/gain profile (Figure 2's source run) | `scripts/p25_cross_rail_damage_profile.py` |
| §5.4 | The topic-framing prefix check (McNemar p = 0.853) | `scripts/p24_t3_template_mitigation.py`, `run_t3_raw.py` |
| §5.4 | The second-donor TruthfulQA re-score (50.4%, n=817) | `scripts/run_tulu_tqa.py` |
| §5.5 | Execution-based code scoring (HumanEval / MBPP) | `delta_lab/scorers/p30x_code_exec.py` |
| §5.5, §6.2 | Training-time monitoring and the canary rollback | `delta_lab/training_chronometer.py`, `training/chronometer_callback.py` |
| §3.1 | Model-family adapters (what makes cross-family replication possible) | `delta_lab/model_family.py` |
| §3.5 | Recompute-from-receipts validators | `scripts/p29_recompute_final.py`, `p30_recompute_final.py` |

## Running it

The verification scripts in `../verify` need nothing but Python 3 -- start there. This
package is heavier: reproducing a measurement run needs PyTorch, `transformers`,
`safetensors`, a GPU, and the public base and donor checkpoints named in §3.1.

```bash
pip install torch transformers safetensors pyyaml numpy
export PYTHONPATH=src           # delta_lab and dip live here
```

Scripts read paths from environment variables where the originals had machine-specific
locations (`DELTA_LAB_ROOT`, `DELTA_LAB_OUT`, `DELTA_LAB_EVAL_DATA`).

## Honest notes about this code

**It is research code.** It was written to answer questions under time pressure on rented
GPUs, not to be a library. Naming is inconsistent across phases (`p23_`, `p29_`, `p30x_`
prefixes are chronological, not semantic). Some modules carry more configuration surface
than any single result used.

**Two modules are present only to satisfy imports.** `probe_construction.py` and
`scorers/p30x_safety_judge.py` are imported unconditionally by their packages'
`__init__.py`. Their own content (memory/long-context probe generators; safety-refusal
drift) is not among the paper's four task families. They are here so `import delta_lab`
works, not because the paper rests on them.

**Cloud-environment references are deliberate.** `cloud_bootstrap.py` names specific
public Docker images. That is environment provenance for the measurement runs, and it is
kept for exactly that reason.

**Packaging changes made for this release** (all recorded in
`../docs/PROVENANCE_AND_PREPARATION.md`): machine-specific absolute paths were replaced
with environment variables; the TruthfulQA matcher shim, which originally loaded its
implementation by absolute path from inside a run directory, now loads the same two files
vendored at `scorers/_vendor_tqa/`; internal role words in comments were replaced with
neutral engineering terms. No measurement logic was altered.

**What was removed:** cloud rental orchestration, instance watchdogs, cost ledgers,
product/forecast lanes that no paper claim rests on, and the experiment lanes for donors
and studies outside this paper's scope. Roughly 300 of 355 files in the working archive
did not ship.
