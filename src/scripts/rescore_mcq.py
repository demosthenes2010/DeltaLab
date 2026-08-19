"""Re-score MCQ raw generation files using the mcq_letter scorer.

Usage:
    python scripts/rescore_mcq.py <raw_jsonl_file> [<raw_jsonl_file2> ...]

Reads each JSONL file, re-scores using mcq_letter, and prints:
  - per-category scores
  - composite score
  - comparison with original scores
"""
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from delta_lab.eval_runner import score_mcq_letter


def rescore_file(path: str) -> dict:
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    cat_scores = defaultdict(list)
    original_scores = []
    new_scores = []

    for r in results:
        orig = r.get("score", 0.0)
        new = score_mcq_letter(r.get("response", ""), r.get("expected", ""))
        original_scores.append(orig)
        new_scores.append(new)
        cat_scores[r.get("category", "unknown")].append(new)

    orig_composite = sum(original_scores) / max(len(original_scores), 1)
    new_composite = sum(new_scores) / max(len(new_scores), 1)
    cat_means = {c: sum(s) / len(s) for c, s in cat_scores.items()}

    return {
        "file": path,
        "n_prompts": len(results),
        "original_composite": orig_composite,
        "rescored_composite": new_composite,
        "delta": new_composite - orig_composite,
        "categories": cat_means,
    }


if __name__ == "__main__":
    for path in sys.argv[1:]:
        r = rescore_file(path)
        print(f"\n=== {r['file']} ===")
        print(f"  Prompts: {r['n_prompts']}")
        print(f"  Original composite: {r['original_composite']:.3f}")
        print(f"  Re-scored composite: {r['rescored_composite']:.3f}")
        print(f"  Delta: {r['delta']:+.3f}")
        print(f"  Categories:")
        for cat, score in sorted(r['categories'].items()):
            print(f"    {cat}: {score:.3f}")
