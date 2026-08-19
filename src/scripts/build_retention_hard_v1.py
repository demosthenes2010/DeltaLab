#!/usr/bin/env python3
"""Build retention_hard_v1 JSONL from MMLU broad confirm 500.

Stratified sample: 10 questions per category, 20 categories = 200 total.
Seed: 42 for reproducibility.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_ROOT / "eval_data" / "mmlu_broad_confirm_500.jsonl"
OUTPUT = PROJECT_ROOT / "data" / "retention_hard_v1" / "retention_hard_v1.jsonl"

def main():
    # Load all questions by category
    by_cat = defaultdict(list)
    with open(SOURCE, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line.strip())
            by_cat[row["category"]].append(row)

    # Sample 10 per category with seed 42
    random.seed(42)
    selected = []
    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        sampled = random.sample(items, 10)
        selected.extend(sampled)

    # Renumber with retention_hard prefix
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for i, row in enumerate(selected, 1):
            out = {
                "prompt_id": "ret_hard_{:03d}".format(i),
                "prompt": row["prompt"],
                "expected": row["expected"],
                "category": row["category"],
                "answer_type": "multiple_choice",
                "scoring_method": "mcq_letter",
                "source_prompt_id": row["prompt_id"],
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print("Written {} prompts across {} categories to {}".format(
        len(selected), len(by_cat), OUTPUT
    ))
    # Print per-category counts
    from collections import Counter
    cats = Counter()
    for row in selected:
        cats[row["category"]] += 1
    for cat, n in sorted(cats.items()):
        print("  {}: {}".format(cat, n))


if __name__ == "__main__":
    main()
