# Errata and addendum, v2.1

Released 2026-12-14. Applies to *Movement Is Not Improvement* (v2.0.0, August 2026).

The paper's main conclusion is unchanged: cheap, label-free internal signals detect that a model changed,
not whether the change helped. This note withdraws one control, adds one re-measurement the paper left open,
and lists code defects fixed since release. The paper files are the August originals and have not been
edited. Where this note and the paper disagree, this note governs.

The exact code that produced the paper's numbers is preserved at tag `v2.0.0`.

## 1. Withdrawn: the gold-oracle control

`CLAIMS_TO_EVIDENCE.md` and the Section 5.5 check presented `gold_oracle_auc = 1.000` as a working positive
control for the code-generation and free-form channels. It was not one. Both run scripts wrote the constant
`1.0` into that field; no oracle classifier was fitted.

What this changes: the two direction nulls in Section 5.5 stand as recorded (0.526 and 0.421), but they no
longer have an independent demonstration that the same pipeline would detect direction if it were present.
Read them as supporting evidence, not as proof that the apparatus works. The paper itself does not cite the
control.

## 2. Resolved: what happens to TruthfulQA when answer positions are balanced

Section 5.2 showed that the gold answer sits at option A for every TruthfulQA item in the pack, so the
merge's apparent "truthfulness tax" could not be separated from a change in how often the model answers A.
The paper called the effect on content unresolved.

We re-ran all 817 TruthfulQA MC1 items with their native choices fully shuffled (gold at A on 23.7% of
items). The base model is Llama-3.1-8B-Instruct; each candidate is a 25% interpolation toward one donor.
Predictions were scored in BF16, and any comparison where either model's margin was below 0.5 was re-scored
in FP32. P-values are exact two-sided McNemar.

| Candidate | Order | Base | Candidate | Change | Gained / lost | p |
|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill donor (DS-L25) | native | 82.9% | 76.9% | -6.0 pp | 29 / 78 | 0.000002 |
| DeepSeek-R1-Distill donor (DS-L25) | shuffled | 47.4% | 50.8% | +3.4 pp | 62 / 34 | 0.0056 |
| Tulu-3 donor (Tulu-L25) | native | 82.9% | 85.2% | +2.3 pp | 43 / 24 | 0.027 |
| Tulu-3 donor (Tulu-L25) | shuffled | 47.4% | 47.7% | +0.4 pp | 39 / 36 | 0.82 |

- The DS-L25 deficit does not survive balanced positions. In this run it becomes a small gain.
- The base model loses 35.5 points when the answers move, and still picks A on 57% of shuffled items. The
  native-order score is mostly a position preference.
- DS-L25 picks A less often (48%). Some or all of its gain may come from weaker position bias rather than
  better knowledge, so this is not evidence that the merge is more truthful.

Limits: one shuffle, one merge ratio, one base model. The scorer is the corrected one described below, so
the native-order figures differ slightly from the paper's -7.3 points.

Check it: `python verify/verify_errata_tqa_position.py` rebuilds every figure above from the per-item
letters in `data/truthfulqa_position_remeasure/`.

## 3. Clarification: the held-out direction test

Table 2 reports a held-out AUC of 0.278 for Llama-3.1. That cell rests on 5 distinct minority prompts. Read
it as an uninformative small-sample null, not as a reliable inverse relationship.

## 4. Code defects fixed

| File | Defect | Fix |
|---|---|---|
| `scorers/logprob_mcq.py` | Lowercase letters counted toward a choice, so the article "a" could score for A; a second start token was added after the chat template; only the best variant was kept | Uppercase variants only; no extra special tokens; probabilities summed over variants |
| `scorers/p30x_option_shuffle.py` | Consistency under shuffling compared position letters, so a model that followed the content was penalized | Letters are mapped back to the original option first |
| `statistics.py` | McNemar used the uncorrected chi-square approximation | Exact two-sided binomial test |
| `merge_methods.py` | With two donors, the default sign-consensus threshold let conflicting signs through | Strict majority required |
| `budgets.py`, `pdtune.py` | A budget of zero left the update unchanged | A zero budget now zeroes the update |
| `oplora.py` | Missing import; `rho_k` left out the cross blocks that the projection also removes | Import added; `rho_k` covers everything removed; projection computed without dense projectors |
| `dip/schema.py`, `dip/auditor.py` | Receipt hashes were checked for format, not against the text or file they describe | Hashes are recomputed and compared |
| `scripts/p30_ext_full_finalize.py` | Import order caused a `SyntaxError` | Reordered; `verify/run_all.py` now compiles every source file |

**Not re-run.** Apart from Section 2, the paper's experiments have not been repeated with the corrected code.
The published numbers are the v2.0.0 measurements, and we have not measured how much the scorer fixes would
move them.
