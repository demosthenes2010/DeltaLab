# Movement Is Not Improvement

**Label-free internal signals detect that a model changed, not whether it got better.**

Charles Hisey · Delta Lab Research Program · August 2026 (v2.1 errata, December 2026)

> **Read with [`ERRATA_v2_1.md`](ERRATA_v2_1.md).** The main conclusion is unchanged. v2.1 withdraws one control,
> reports the TruthfulQA result with balanced answer positions, and fixes code defects found after release.

This repository is the evidence behind the paper of that name. It contains the paper,
the per-prompt evidence records ("receipts") behind every headline number, the
measurement code, the evaluation configurations, and scripts that recompute the
published results from the raw records.

The central finding is negative, so the burden of proof sits unusually high. The
repository is organized around that: you should be able to check the paper's four
exhibits yourself, from raw records, in under a minute, without a GPU.

---

## The result in one paragraph

Every method that modifies a language model -- merging, adapters, further fine-tuning --
raises the same expensive question afterward: did that help or hurt? The model's own
internals appear to answer it for free, since log-probabilities, divergences, margins
and entropies all respond vigorously to modification. Across a 28-phase measurement
program spanning four task families and three model families at the 7-8B scale, they
do not. These signals reliably detect **that** a model changed and carry no usable
information about **whether** the change helped. Signals that look like damage
detectors (AUC up to 0.91) turn out to be re-measuring the answer flip they ride on;
controlled for it, their residual AUC falls to 0.51-0.55. Direction classifiers fitted
in-sample fail or invert on pre-registered held-out prompts. If you gate model updates
on internal drift metrics, you are gating on motion, not on quality.

---

## Verify it yourself

Requires Python 3 with no third-party packages for the verification scripts
(`matplotlib` and `numpy` only if you want to regenerate the figures).

```bash
cd verify
python run_all.py          # runs all eight checks, compiles src/, and summarizes
```

Or one at a time:

```bash
python verify_table1_flip_residual.py          # Table 1 / Figure 1a
python verify_table2_heldout_direction.py      # Table 2 / Figure 1b
python verify_figure2_position_artifact.py     # Figure 2 / Section 5.2
python verify_figure3_retention_paradox.py     # Figure 3 / Section 5.3
python verify_section5_4_scorer_incident.py    # Section 5.4
python verify_appendixC_cross_family.py        # Appendix C
python verify_section5_5_channels.py           # Section 5.5
python verify_errata_tqa_position.py           # Errata v2.1, Section 2
```

Each script reads only the records in `data/`, compares them against the numbers
printed in the paper, and exits non-zero on any mismatch.

**What "verified" means here, precisely.** Three of these checks rebuild a published
number from *per-prompt* records: Figure 2 from 1,600 individual model answers, the
Section 5.4 McNemar test from 200 per-item outcomes, and the errata's TruthfulQA
re-measurement from 817 items. The rest compare the paper against
the analysis record that produced it -- which catches misreporting, but does not
re-derive an AUC from model activations, since those runs needed GPUs and the release
ships the resulting records rather than the activations. `CLAIMS_TO_EVIDENCE.md` assigns
every claim one of four evidence tiers on exactly this basis, including the claims
nothing here reproduces. Each also prints the result's known weaknesses -- sample sizes, what a
confidence interval does and does not represent, and disclosed measurement-interface
artifacts -- because several of these results are small and the paper's claims are
deliberately scoped to their size.

The most direct check is `verify_figure2_position_artifact.py`. It demonstrates from
the receipts that on this evaluation pack the gold answer sits at option A for every
TruthfulQA prompt, so the widely-quoted "truthfulness tax" of this merge route is
arithmetically identical to seventeen fewer answers of "A". That result is in the paper
because it survived our own inspection, not because it flattered us.

---

## What is here

```
paper/          the paper, plus its figures and the script that draws them
  movement-is-not-improvement.pdf    typeset, searchable, 29 pp
  movement-is-not-improvement.html   the same paper for reading in a browser
  movement-is-not-improvement-print.html   print stylesheet; source of the PDF
  figures/      PNG + vector PDF for each figure; make_figures.py regenerates them
data/           per-prompt evidence records behind the published numbers
  mcq_flip_conditional_audit/       Table 1, Figure 1a
  heldout_direction_validation/     Table 2, Figure 1b
  cross_rail_frozen_pack/           Figure 2, Section 5.2 (1600 per-prompt receipts)
  retention_frontier/               Figure 3, Section 5.3, Appendix C (four families)
  route_certification/              Section 5.2 certification
  scorer_incident/                  Section 5.4
  truthfulqa_position_remeasure/    Errata v2.1, Section 2 (817 per-item predictions)
  code_generation_direction/        Section 5.5 code channel
  freeform_truthfulness_direction/  Section 5.5 free-form channel
  eval_rails/                       the evaluation prompts themselves
verify/         recompute scripts: raw records in, published numbers out
src/            the measurement code (see src/README.md for the claim-to-code map)
  delta_lab/    the measurement package
  scripts/      run drivers, one or more per paper result
  dip/          receipt schema and integrity checks (Appendix B)
configs/        evaluation suite definitions used by the measurement runs
docs/           provenance record: exactly what was changed in preparing this release
```

`CLAIMS_TO_EVIDENCE.md` maps each numbered claim in the paper to the file that backs it,
the command that checks it, and an explicit evidence tier -- including the Section 6.2
intervention closures, whose records are *not* in this extract and are marked as such.

### Figures are receipts too

`paper/figures/make_figures.py` carries every plotted value as a literal in the source,
with a comment naming the record it came from. You can check any point on any figure by
reading the script; you do not have to trust the image.

---

## What is deliberately not here

- **Model weights.** The candidate checkpoints are ordinary task-vector interpolations
  of public models. The recipe is in the paper (Section 3.2) and the code is in `src/`;
  the merged weights themselves are hundreds of gigabytes and are reconstructible.
  Base and donor models are named in Section 3.1 and are publicly available.
- **Third-party papers.** Prior work is cited, not redistributed.
- **Operational infrastructure.** Machinery for renting and babysitting cloud GPUs is
  not science and is not included.

---

## Scope, stated plainly

This is a bounded negative result and it is worth being precise about its edges:

- Everything here is at the **7-8B scale**. Larger models are untested.
- The tested feature class is the **cheap deployable family** -- divergences, margins,
  entropies, log-probability shifts, and a text-surface panel. Trained probes with
  supplied targets, sparse-autoencoder features, and interpretability lenses are
  explicitly outside it, and several of them demonstrably work at their own objectives.
- The **modification family** is task-vector merges plus one training-time monitoring
  setting.
- The headline multiple-choice analysis carries two structural properties, disclosed
  in the paper (Section 4.1) and re-printed by the verification scripts: every
  direction-labeled prompt is by definition a flipped prompt, and the frozen evaluation
  pack keeps its gold answers in the first position. The cross-channel results in
  Section 5.5 -- code generation and free-form -- have neither property, and direction
  stayed silent there too.
- One cell central to Section 5.3 is **n=80**. The paper claims only the direction of
  that surprise, and the verification script prints the result in items rather than
  percentages so the size is impossible to miss.

The paper also reports a defect in our own evaluation scorer that ran silently for
twelve phases before a cross-donor reconciliation exposed it (Section 5.4). It is
included as a result, not an appendix, because the correction chain is part of what
makes the rest of the record checkable.

---

## License

Code (`src/`, `verify/`, `paper/figures/make_figures.py`) is MIT — see `LICENSE`.

The paper, the evidence records and the documentation are CC BY 4.0 — see
`LICENSE-DATA`. Use them for anything, including commercially; just credit the source.

Redistributed benchmark items in `data/eval_rails/` remain under their own licenses.
See `data/eval_rails/ATTRIBUTION.md`.

## Citation

See `CITATION.cff`.
