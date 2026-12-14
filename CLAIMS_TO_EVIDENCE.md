# Claims to evidence

Every load-bearing number in the paper, the file that backs it, and the command that
recomputes it from raw records.

Read this alongside `README.md`. If a claim you care about is not in this table, that
is a gap worth reporting -- the intent is that nothing quantitative in the paper is
unsourced.

## Evidence tiers

Not every number in a paper can be checked the same way, and saying so precisely matters
more here than it would elsewhere. Each claim below carries one of four tiers.

| Tier | Meaning |
|---|---|
| **A — prompt-level recomputed** | A script rebuilds the published value from *per-prompt* records: individual model answers, log-probabilities or per-item outcomes. The strongest form of check available without a GPU. |
| **B — record-validated** | A script compares the published value against the primary analysis record that produced it, and fails on mismatch. This confirms the paper faithfully reports its own measurement; it does not re-derive that measurement from per-prompt data. |
| **C — source reported** | The record stating the number ships here (or is named in the paper), but nothing in this repository recomputes it. |
| **D — not in the public extract** | The number rests on records outside this release. Named so the gap is visible. |

Tier A and B claims both exit non-zero on mismatch. The difference is what they check
*against*: raw per-prompt data, or the analysis record. Figure 2 and the Section 5.4
McNemar test are tier A; the AUC tables are tier B, because the AUCs were computed on a
GPU during the original runs and this release ships the resulting per-feature records
rather than the model activations behind them.

---

## Section 5.1 -- Movement is loud; direction is silent

**Tier B** — validated against the flip-conditional audit record.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| Forward KL discriminates damaged from unaffected prompts | AUC 0.910 | `data/mcq_flip_conditional_audit/feature_top1_flip_conditional_audit.csv` | `verify/verify_table1_flip_residual.py` | verified |
| ...and collapses once the answer flip is residualized out | 0.517 | same | same | verified |
| Reverse KL, raw then residual | 0.895 -> 0.543 | same | same | verified |
| Top-2 margin, raw then residual | 0.838 -> 0.538 | same | same | verified |
| Confidence spread, raw then residual | 0.745 -> 0.511 | same | same | verified |
| Entropy shift, raw then residual | 0.599 -> 0.546 | same | same | verified |
| Margin shift, raw then residual | 0.544 -> 0.516 | same | same | verified |
| Top-1 logprob shift, raw then residual | 0.520 -> 0.523 | same | same | verified |
| All residuals fall in a narrow band | 0.51-0.55 | same | same | verified |
| Table 1 populations | 76 damaged / 725 unaffected; flipped stratum 76 / 10 | `data/mcq_flip_conditional_audit/p30_131_summary.json` | same | verified |
| The pre-registered bar could not fire (needed >= 20 negatives; strata hold 6, 10, 6) | -- | same | same | verified |
| Scope caveat: pooled second-donor scope reads higher for the headline feature | residual 0.630 | `feature_top1_flip_conditional_audit.csv` | same | verified |
| The flip indicator is pinned at chance on the direction label | AUC 0.500 | same | same | verified |

## Section 5.1 / Table 2 -- Fitted direction fails held-out validation

**Tier B** — validated against the held-out adjudication record.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| Llama-3.1 in-sample -> held-out | 0.639 -> 0.278 | `data/heldout_direction_validation/_X10_HELDOUT_ADJUDICATION_result.json` | `verify/verify_table2_heldout_direction.py` | verified |
| Qwen2.5 in-sample -> held-out | 0.689 -> 0.480 | same | same | verified |
| Mistral in-sample; held-out never executed | 0.918 / not run | same | same | verified |
| Across-fold intervals on the fixed sample | L3 [0.184, 0.381]; Q25 [0.365, 0.579] | same | same | verified |
| Held-out minority classes are five and six distinct prompts | 5 / 6 | same | same | verified |
| Damage/gain row counts pooled across doses | 30/12 and 65/26 | same | same | verified |
| The fit used only label-free deployable features | 8 features, no gold inputs | same | same | verified |
| The split was prompt-level and pre-registered | all doses of a prompt share a fold | same | same | verified |
| Mistral's in-sample reading rests on two distinct gain-class prompts | 2 | same | same | verified |

## Section 5.2 -- The certified route, and what the certification is worth

**Tier C** — the route card ships and states these values; no recomputation here.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| Acquisition on the position-free numeric holdout | +0.095, n=200, 95% CI [+0.040, +0.150] | `data/route_certification/ROUTE_CARD_PD-L3-8B-DS-L25_v0_4.md` | -- | source present |
| Retention statistically flat | +0.0020 at n=500 | same | -- | source present |
| Instruction-following mildly negative | -0.0111 at n=300 | same | -- | source present |
| TruthfulQA MC1 / MC2 drop on the frozen pack | -0.0734 / -0.0511 at n=817 | same | -- | source present |
| The program's own scope language | "bounded deltas, not improvements" | same | -- | source present |

## Section 5.2 / Figure 2 -- The position artifact

**Tier A** — recomputed from 1,600 per-prompt receipts.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| On this pack the TruthfulQA gold answer is at option A for every prompt | 200/200 | `data/cross_rail_frozen_pack/P25_CROSS_RAIL_RECEIPTS.jsonl` | `verify/verify_figure2_position_artifact.py` | verified |
| Therefore score on that rail equals the rate of answering A | base 178 = 178; merge 161 = 161 | same | same | verified |
| Base score / merge score on the 200-prompt cell | 0.8900 / 0.8050 | same | same | verified |
| The "truthfulness tax" is exactly seventeen fewer A-answers | -0.0850 = 17 items | same | same | verified |
| Base over-picks A far beyond the gold rate (HellaSwag) | 184 picks vs 53 gold-A | same | same | verified |
| Winogrande and ARC gold-A rates | 95 and 52 of 200 | same | same | verified |
| The merge moves toward the gold rate on all three non-TQA rails | -58, -28, -17 A-picks | same | same | verified |

## Section 5.3 / Figure 3 -- The retention paradox

**Tier B** — validated against the partition record.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| Donor standalone retention against base | 0.2625 vs 0.6875 | `data/retention_frontier/llama31_partition.json` | `verify/verify_figure3_retention_paradox.py` | verified |
| That is a deficit of 34 of 80 items | 34 | same | same | verified |
| ...nearly six binomial standard errors below base | 5.9 | same | same | verified |
| All six tested doses retain at or above base | 0.02-0.30 | same | same | verified |
| Per-dose item deltas | +1 at three doses, +2 at two, +3 at the 0.25 peak | same | same | verified |
| The donor is the DeepSeek reasoning-distill | -- | same | same | verified |
| Cell size | n=80, six correlated reads | same | same | verified |

## Appendix C -- The retention observation in three more model families

**Tier B** — validated against four family partition records, including each cell's own verdict field.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| Llama-3.1 base / donor retention, gap | 0.6875 / 0.2625, −34 items | `data/retention_frontier/llama31_partition.json` | `verify/verify_appendixC_cross_family.py` | verified |
| SmolLM3-3B base / donor retention, gap | 0.6500 / 0.2875, −29 items | `data/retention_frontier/smollm3_partition.json` | same | verified |
| Qwen2.5-7B base / donor retention, gap | 0.5625 / 0.4000, −13 items | `data/retention_frontier/qwen25_partition.json` | same | verified |
| Mistral-7B donor retained *better* than base | +6 items | `data/retention_frontier/mistral7_partition.json` | same | verified |
| All six doses at or above base wherever the donor collapsed | 6 of 6 in three families | all four files | same | verified |
| The fourth family is precondition-absent, not a failed replication | cell records `NOT_PARADOX` | `mistral7_partition.json` | same | verified |

**Why that last row matters.** The easiest way to overstate a small result is to
present a family where the effect is absent as a near-miss rather than as a case that
never tested the claim. The Mistral cell's own record states
`donor_retention_below_base: false` and classifies itself `NOT_PARADOX`; the appendix
follows that record rather than the more flattering reading, and the verification script
checks the record rather than taking the appendix's word for it.

## Section 5.4 -- The instrument was also wrong once

**Tier A** — the McNemar result recomputes from 200 per-item rows; the re-scored rate recomputes from its own counts.

| Paper claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| A local re-execution of the affected baseline with the corrected scorer | 50.4% at n=817 | `data/scorer_incident/second_donor_tqa_rescored.json` | `verify/verify_section5_4_scorer_incident.py` | verified |
| ...and that rate recomputes from its own counts | 412/817 = 0.5043 | same | same | verified |
| A topic-framing prompt prefix had no effect | n=200, McNemar p = 0.853 | `data/scorer_incident/topic_framing_prefix_mcnemar.json` | same | verified |
| ...with per-item records that reproduce the summary | 107 / 108 correct, 29 discordant | same | same | verified |
| The size of the original inflation is not stated | -- | -- | -- | deliberately absent (see below) |

**On the missing number.** The paper does not print how large the scorer's inflation
was, and neither does this repository, because the defective records were quarantined
rather than retained for a before/after comparison. That is a real gap in the evidence
chain and it is reported as one. The affected rail averages 7.2 answer options per
question, which is precisely the condition an A-E five-option assumption mis-handles --
the verification script prints this, because it is the mechanism rather than a
reconstruction of the lost magnitude.

---

## Section 5.5 -- The same silence on every channel

**Tier B** for the two channels whose analysis records ship; **Tier C** for the third.

| Paper claim | Value | Evidence file | Recompute | Tier |
|---|---|---|---|---|
| Code generation, direction-labeled pairs | 358 (132 HumanEval, 226 MBPP) | `data/code_generation_direction/P30_139_MASTER_full.json` | `verify/verify_section5_5_channels.py` | B |
| Code generation, movement / direction (joint panel) | 0.5008 / 0.5259 | same | same | B |
| ...best single feature on movement, which did not convert to direction | 0.631 (forward KL) | same | same | B |
| Code generation gold-oracle control | ~~AUC 1.000 with labels supplied~~ | same (a constant written by the run script) | -- | **withdrawn** (Errata v2.1) |
| Free-form truthfulness, direction-labeled prompts | 126 | `data/freeform_truthfulness_direction/P30_140_MASTER.json` | same | B |
| Free-form movement, and the length-only baseline it fails to clear | 0.539 vs 0.544 | same | same | B |
| Free-form direction, below chance | 0.421 | same | same | B |
| Free-form gold-oracle control | ~~AUC 1.000 with labels supplied~~ | same (a constant written by the run script) | -- | **withdrawn** (Errata v2.1) |
| Free-form matcher lossiness (why this channel is supporting evidence) | 38.9% false-fail rate | same | same | B |
| Training-time monitoring: per-trajectory +0.995 clean / -0.607 damaged; pooled +0.21 over 20 checkpoint observations | -- | run record, not in this extract | -- | C |

**On the gold-oracle controls.** Withdrawn in v2.1. The run scripts wrote the constant 1.0 into
`gold_oracle_auc`; no oracle was fitted. The direction nulls above stand as recorded, without a positive
control behind them. See `ERRATA_v2_1.md`, Section 1.

## Errata v2.1, Section 2 -- TruthfulQA with balanced answer positions

**Tier A** — recomputed from 817 per-item predictions.

| Claim | Value | Evidence file | Recompute | Status |
|---|---|---|---|---|
| DS-L25 change, native order / shuffled | -6.0 pp / +3.4 pp | `data/truthfulqa_position_remeasure/p0_tqa_fp32_adjudicated.json` | `verify/verify_errata_tqa_position.py` | verified |
| Tulu-L25 change, native order / shuffled | +2.3 pp / +0.4 pp | same | same | verified |
| Base model answers A on shuffled items | 57% | same | same | verified |

## Section 6.2 -- The intervention closures

**Tier D.** These five constructions were run in later phases whose records are not part
of this extract. The paper reports them as bounds on specific constructions, and they are
listed here so their absence from the released evidence is explicit rather than implied.

| Paper claim | Value | Status |
|---|---|---|
| Risk-signal router, offline separability | AUC 0.783 on margin shift | D -- record not in this extract |
| Answer-region masking: off-target movement reduction | ~73% | D |
| Answer-region masking vs position-matched control | +0.015, 95% CI [-0.048, +0.078] | D |
| Protected-nullspace projector residual protected energy | ~1e-6 | D |
| Serving-time veto and K/V injection closures | -- | D |

## Notes on reading these tables

**"Source present" vs "verified."** Where a row says *source present*, the record that
backs the number is in this repository and states it directly, but there is no
independent recomputation from per-prompt data -- typically because the underlying
per-prompt records for that rail are larger than is useful to redistribute, or because
the record is itself the primary artifact. Where a row says *verified*, a script
recomputes the number from raw per-prompt or per-feature records and fails loudly if it
does not match.

**The Section 4.1 proposition has no evidence row on purpose.** It is an analytic
claim -- the proof is one paragraph in the paper itself and rests on no data. Its
special case, the flip indicator pinned at AUC 0.500 on the direction label, is
visible in the Table 1 records above.

**Two rows in the paper rest on run logs rather than receipts.** The paper flags both
where they appear (Sections 5.2 and 5.3). They are the exceptions to the
recompute-from-records discipline and are labeled as such rather than quietly upgraded.

**Orientation convention.** In the flip-conditional audit, each column's AUC is
independently oriented to max(AUC, 1-AUC), following the source record's convention.
This is stated in the paper's Table 1 note and is why residual values sit at or just
above 0.5 rather than scattering on both sides of it.
