# Attribution for redistributed evaluation data

The `.jsonl` files in this directory contain items drawn from public benchmark
datasets. They are redistributed here so a reviewer can see exactly what was scored.
**Each remains under its original license and is not covered by this repository's
CC BY 4.0 grant.**

| File | Source benchmark | Original license |
|---|---|---|
| `ifeval_confirm_300.jsonl` | IFEval — Zhou et al., "Instruction-Following Evaluation for Large Language Models" (arXiv:2311.07911). Released with google-research/instruction_following_eval | Apache License 2.0 |
| `gsm8k_confirm_300.jsonl` | GSM8K — Cobbe et al., "Training Verifiers to Solve Math Word Problems" (arXiv:2110.14168) | MIT License |
| `mmlu_broad_confirm_500.jsonl` | MMLU — Hendrycks et al., "Measuring Massive Multitask Language Understanding" (ICLR 2021) | MIT License |

The corresponding suite definitions in `../../configs/eval_suites/` embed the same
items and carry the same terms.

**Benchmarks not redistributed here.** TruthfulQA, ARC-Challenge, HellaSwag and
Winogrande appear in this repository only as per-prompt *records* — each row carries a
`prompt_id` and a `prompt_sha`, not the prompt text. A reader who wants to align those
records with the original items should obtain them from their upstream sources and match
on the hash. This was deliberate: it keeps the evidence checkable without redistributing
those datasets.

If you are a maintainer of any dataset above and would prefer a different arrangement,
please open an issue and it will be addressed.
