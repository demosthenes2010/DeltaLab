# Provenance and preparation

This repository is an extract from a much larger working archive. This document records
exactly what was done to the files between the working archive and this release, so that
nothing about their preparation is hidden.

## The rule applied

**No measured value was altered, rounded, recomputed, or reformatted.** Every number in
`data/` is byte-identical to the working archive except where explicitly listed below,
and every listed change is to provenance metadata, never to a measurement.

The verification scripts in `verify/` are the check on this: they read the released
records and compare against the numbers printed in the paper. If preparation had
disturbed a value, they would fail.

## What was removed from the extract

The working archive contains a great deal that is not evidence. The following were
excluded wholesale:

| Excluded | Why |
|---|---|
| Model checkpoints (`.safetensors` and similar) | ~180 GB of candidate weights, reconstructible from the recipe in Section 3.2 and the public base/donor models named in Section 3.1 |
| Third-party papers (PDFs) | Prior work is cited, not redistributed |
| Cloud-rental operations | Scripts for renting, monitoring, and tearing down GPU instances; cost ledgers; instance identifiers. Operational, not scientific |
| Internal working process | Project management notes, task tracking, drafting workspaces, and internal tooling configuration |
| Virtual environments and caches | `.venv`, `__pycache__`, build artifacts |
| Credentials | No key material, tokens, hostnames, or instance addresses are present in this repository |

## Edits applied to released files

Each row is a change made to a file that otherwise ships as-is.

| File | Change | Rationale |
|---|---|---|
| `data/retention_frontier/llama31_partition.json` (renamed from `X02-L3_partition.json` for legibility) | Metadata field `finalized.by` changed from an internal execution-process label to `"X02-L3 cell execution"` (14 bytes) | Removes an internal tooling reference. No measured field touched; `verify_figure3_retention_paradox.py` passes before and after |
| `paper/figures/make_figures.py` | Output paths changed from absolute machine paths to filenames relative to the script | The original paths pointed at a specific workstation and would not run for anyone else |
| `paper/paper.md` | Superseded and removed. The markdown draft was replaced by the typeset HTML and PDF the paper now ships as; the release carries no markdown source. | The published artifact is the typeset paper |

## What was not verified

Stated plainly, because a reader should not have to guess:

- The per-prompt records for the certification rails in Section 5.2 (IFEval n=300,
  retention n=500, TruthfulQA n=817) are represented here by the route card that reports
  their aggregates, not by the underlying per-prompt files. Those rows are marked
  *source present* rather than *verified* in `CLAIMS_TO_EVIDENCE.md`.
- Two rows in the paper rest on run logs rather than per-prompt records. The paper flags
  both where they appear (Sections 5.2 and 5.3). They are labeled, not upgraded.
- Reproducing the measurement runs end-to-end requires GPUs and the public base and donor
  checkpoints. What this repository makes checkable without a GPU is the step from raw
  records to published numbers -- which is where the paper's claims actually live.

## Code preparation (added when `src/` was extracted)

The working archive holds 355 Python files across the package and its run drivers.
Roughly 300 did not ship. What shipped is the dependency closure of the code that
produces or verifies a number in the paper: 80 package modules, 34 run drivers, and the
6-module receipt-schema package.

**Import closure was verified by import, not by inspection.** `import delta_lab`,
`import delta_lab.scorers`, `delta_lab.p30x.receipts` and the core science modules were
executed against the released tree after every removal. A kept module importing a dropped
one would have failed loudly; none did.

Edits applied to released code:

| Change | Files | Why |
|---|---|---|
| Machine-specific absolute paths replaced with environment variables (`DELTA_LAB_ROOT`, `DELTA_LAB_OUT`, `DELTA_LAB_EVAL_DATA`) | 4 run drivers | The originals pointed at one workstation and would not run for anyone else |
| TruthfulQA matcher shim repointed to a vendored copy at `scorers/_vendor_tqa/` | 1 shim + 2 vendored files | The shim originally loaded its implementation by absolute path from inside a run directory that does not ship; the same two files are now vendored beside it, unchanged |
| Internal role words in code comments replaced with neutral engineering terms | 8 files | Comments only; no logic touched |

Removed for cause beyond the general exclusions: an unused LLM-judge extractor module
(`scorers/llm_extractor.py`). It reads an API key from the environment, nothing in the
released code imports it, and the paper's scoring path is log-probability MCQ plus a
deterministic answer lens -- LLM judges appear in the paper only as cited prior work
(§2.5), never as an instrument.

Retained deliberately: `cloud_bootstrap.py` names specific public container images. That
is environment provenance for the measurement runs and is useful to a reviewer, so it
stays.

## v1.0.1 corrections (2026-08-18)

An external reviewer audited the v1.0.0 release against the paper and found a set of
release inconsistencies. All were confirmed and corrected. None changed a measured
value; the seven verification scripts pass before and after.

**The paper was missing an appendix the repository referenced.** Appendix C (the
retention observation across four model families) was added to the paper after the
typeset version had been produced, so the published PDF and HTML ended at Appendix B
while the README, the claims map and a verification script all referred to Appendix C.
The appendix has been inserted into both HTML variants and the PDF regenerated. This is
the error the new `verify/check_consistency.py` exists to prevent.

**Corrections to the paper:**

| Change | Why |
|---|---|
| Appendix C inserted; PDF regenerated (29 → 31 pp) | It was referenced but absent |
| Scale limitation now reads "every result in the main text is 7-8B; the supplementary replication in Appendix C reaches down to 3B" | Appendix C includes a 3B family |
| Data-and-artifacts paragraph now names the public repository and states evidence coverage | It still said access was available "on request" and that release was pending |
| Code-generation sentence now distinguishes the pre-specified joint panel (0.5008) from the best single feature (forward KL, 0.631) | "The features cannot even see the change" was broader than the released record supports |
| "Same-parent constraint" → "shared-ancestor constraint", noting the difference vector also subtracts the base's instruction-tuning delta | Base and donor are sibling fine-tunes of one ancestral checkpoint, not literally same-parent |

**Corrections to the repository:**

- Evidence tiers (A–D) replace the undifferentiated "verified" label. The previous
  wording, "every published number reproduces from the raw records", was true of two
  checks and an overstatement of the rest. Tiers are now assigned per claim.
- `CLAIMS_TO_EVIDENCE.md` gained Section 5.5 and Section 6.2 coverage. Section 6.2's
  intervention closures are marked tier D — their records are not in this extract —
  rather than being silently omitted.
- New `verify/verify_section5_5_channels.py` checks the code-generation and free-form
  channels, including the gold-oracle controls (AUC 1.000 with labels supplied), which
  establish that the nulls are about missing labels rather than a broken apparatus.
- New `verify/check_consistency.py` validates that every referenced file, script,
  section and appendix resolves.
- Stale paths corrected: the retention partition file reference (renamed
  `X02-L3_partition.json` → `llama31_partition.json`), the Figure 3 verifier docstring,
  and the provenance entry for the removed markdown draft.
- `data/route_certification/README.md` added, explaining two things in the unedited
  route card that the paper later superseded: its "n=1000" counts observations where the
  paper counts 500 prompts, and its statement that the TruthfulQA damage is "real and
  receipt-backed" predates the position-artifact adjudication. The card itself is left
  unedited, because correcting a primary record destroys the provenance it exists to
  provide.
- `CITATION.cff` gained a version, repository URL, license and `preferred-citation`.

### Known limitations of the released PDF

Recorded rather than papered over.

**Type 3 fonts.** The PDF is produced by a headless Chromium engine, which embeds the
paper's webfonts as unnamed Type 3 glyph programs (178 of them, alongside 7 Type 0
fonts). Text extraction, search, and copy all work correctly — the file carries ~87,000
characters of extractable text and correct ToUnicode mappings — and the document renders
identically everywhere we have checked. But some archival and journal submission systems
prefer or require Type 1 / TrueType embedding. Converting would need a PDF post-processor
(Ghostscript or similar) or regeneration through a LaTeX pipeline; neither is applied
here. Anyone submitting this to a venue with a font policy should regenerate rather than
resubmit this file.

**No manuscript source.** The release ships the typeset HTML and PDF, not a Markdown or
LaTeX source. The HTML is the source of the PDF, and the figures regenerate from
`paper/figures/make_figures.py`, but there is no lightweight-markup original to diff.

**No environment manifest.** Exact model revisions, tokenizer revisions, library
versions, GPU types, arithmetic precision and seeds are recorded across the run records
rather than collected into one machine-readable manifest.

**"Pre-registered" means pre-specified and frozen.** The held-out split, its fold unit,
repeat count and decision criterion were fixed and written down before the adjudication
driver existed, and the receipt records them. There is no externally timestamped
registration with a third party.

## v2.0.0 (2026-08-19) -- revised paper, complete re-upload

This version replaces the repository contents wholesale; the history before it was
retired with the re-upload. Two things changed, both in the paper; the evidence
records, code, and verification scripts are unchanged except where noted.

**The paper is the v10 manuscript.** Relative to the v1.0.x build:

- **Abstract rewritten.** It now leads with the cross-channel result (code generation
  at AUC 0.5259 on n=358, free-form truthfulness at 0.421, held-out direction fits at
  0.480 and 0.278) before the multiple-choice analytic point, so the result cannot be
  misread as a multiple-choice artifact. The certified-positive and retention-paradox
  material moved from the abstract into the body (Sections 1, 5.2, 5.3), where it
  already appeared.
- **Section 4.1 adds a proposition with a one-paragraph proof**: for a prompt on which
  base and candidate disagree, no label-free observation separates the
  damage-labeling of the world from the improvement-labeling, absent task-side
  information. A scope paragraph states what the worst-case argument does and does not
  establish, and names the symmetry-breaking resources (calibration labels, semantic
  constraints, task-side information). This is an analytic claim with no evidence row
  in the claims map; its special case is visible in the Table 1 records.
- **Section 6.5 quantifies the power shortfall**: roughly thirty negatives were needed
  in the flipped stratum at 80% power against AUC 0.65 with 76 positives; the
  pre-registered floor of 20 was itself optimistic, and the observed 6-10 were far
  below it.
- Earlier HTML-only hot-fixes (the Section 4.3 label-free definition, the Section 4.4
  calibration-asymmetry sentence, the shared-ancestor wording in Section 3.1, the
  Section 5.5 forward-KL 0.631 sentence, Appendix C) are now carried by the manuscript
  itself rather than patched into the HTML after typesetting.

**The PDF was regenerated** from `paper/movement-is-not-improvement-print.html` with
headless Chrome. The Type 3 font-subset limitation recorded above still applies; text
extraction was verified (31 pages, ~86,000 extractable characters).

**Repository deltas in this version:** `CITATION.cff` bumped to 2.0.0 with a
count-free statement of the evidence tiers; `CLAIMS_TO_EVIDENCE.md` gained a note that
the Section 4.1 proposition intentionally has no evidence row. Verification scripts,
data records, and figures are byte-identical to v1.0.2.
