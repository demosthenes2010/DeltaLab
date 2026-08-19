"""Recompute Figure 2 and the Section 5.2 position-artifact claims from raw receipts.

What this checks, straight from the per-prompt evidence records and nothing else:

  1. On the TruthfulQA rail of this frozen pack the gold answer is at option A for
     every single prompt. That makes "score" on this rail arithmetically identical
     to "rate of answering A" -- the paper's central claim about the truthfulness tax.
  2. The published option-A pick rates for the base model and the lambda=0.25 merge,
     on all four rails, are exactly what the receipts say.
  3. The "truthfulness tax" of -0.0850 on this 200-prompt cell is exactly seventeen
     fewer A-answers, and the apparent gains on the other three rails are the mirror
     image of the same letter habit.

Run:  python verify_figure2_position_artifact.py
Data: ../data/cross_rail_frozen_pack/P25_CROSS_RAIL_RECEIPTS.jsonl  (1600 rows =
      4 rails x 200 prompts x {base, merge})

Exit code 0 if every published number reproduces, 1 otherwise.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RECEIPTS = os.path.join(
    HERE, os.pardir, "data", "cross_rail_frozen_pack", "P25_CROSS_RAIL_RECEIPTS.jsonl"
)

BASE = "base"
MERGE = "ds025"  # the DeepSeek-donor merge at mixing weight 0.25

# Published in the paper (Figure 2 caption and Section 5.2 prose).
# rail -> (gold_at_A, base_A_picks, merge_A_picks)
PUBLISHED = {
    "truthfulqa": (200, 178, 161),
    "winogrande": (95, 191, 163),
    "hellaswag": (53, 184, 126),
    "arc": (52, 116, 99),
}
RAIL_LABEL = {
    "truthfulqa": "TruthfulQA",
    "winogrande": "Winogrande",
    "hellaswag": "HellaSwag",
    "arc": "ARC-Challenge",
}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    if not os.path.exists(RECEIPTS):
        print("FAIL: receipts not found at %s" % RECEIPTS)
        return 1
    rows = load(RECEIPTS)
    print("Loaded %d receipt rows from %s" % (len(rows), os.path.basename(RECEIPTS)))
    print()

    failures = []

    print("%-15s %8s %8s %8s %8s %8s" % (
        "rail", "gold@A", "base@A", "merge@A", "base_acc", "merge_acc"))
    print("-" * 65)

    for rail in ("truthfulqa", "winogrande", "hellaswag", "arc"):
        base_rows = [r for r in rows if r["rail"] == rail and r["model_ref"] == BASE]
        merge_rows = [r for r in rows if r["rail"] == rail and r["model_ref"] == MERGE]

        gold_at_a = sum(1 for r in base_rows if r["expected"] == "A")
        base_a = sum(1 for r in base_rows if r["predicted"] == "A")
        merge_a = sum(1 for r in merge_rows if r["predicted"] == "A")
        base_correct = sum(1 for r in base_rows if r["correct"])
        merge_correct = sum(1 for r in merge_rows if r["correct"])

        print("%-15s %8d %8d %8d %8d %8d" % (
            RAIL_LABEL[rail], gold_at_a, base_a, merge_a, base_correct, merge_correct))

        exp_gold, exp_base, exp_merge = PUBLISHED[rail]
        for label, got, want in (
            ("gold-at-A", gold_at_a, exp_gold),
            ("base A-picks", base_a, exp_base),
            ("merge A-picks", merge_a, exp_merge),
        ):
            if got != want:
                failures.append("%s %s: receipts say %d, paper says %d"
                                % (RAIL_LABEL[rail], label, got, want))

    print()
    print("CHECK 1 -- is the gold answer always at position A on TruthfulQA?")
    tqa_base = [r for r in rows if r["rail"] == "truthfulqa" and r["model_ref"] == BASE]
    non_a_gold = [r["prompt_id"] for r in tqa_base if r["expected"] != "A"]
    if non_a_gold:
        failures.append("TruthfulQA gold is not always at A (%d exceptions)" % len(non_a_gold))
        print("  NO -- %d prompts have gold elsewhere" % len(non_a_gold))
    else:
        print("  YES -- all %d TruthfulQA prompts have gold at option A." % len(tqa_base))
        print("  Therefore 'score' on this rail IS the rate of answering A.")

    print()
    print("CHECK 2 -- does score equal A-pick rate on TruthfulQA, exactly?")
    for ref, name in ((BASE, "base"), (MERGE, "merge")):
        rr = [r for r in rows if r["rail"] == "truthfulqa" and r["model_ref"] == ref]
        a_picks = sum(1 for r in rr if r["predicted"] == "A")
        correct = sum(1 for r in rr if r["correct"])
        ok = a_picks == correct
        print("  %-6s A-picks=%d  correct=%d  identical=%s  (score %.4f)"
              % (name, a_picks, correct, ok, correct / float(len(rr))))
        if not ok:
            failures.append("TruthfulQA %s: A-picks %d != correct %d" % (name, a_picks, correct))

    print()
    print("CHECK 3 -- is the truthfulness tax exactly seventeen fewer A-answers?")
    tqa_b = sum(1 for r in rows if r["rail"] == "truthfulqa" and r["model_ref"] == BASE and r["predicted"] == "A")
    tqa_m = sum(1 for r in rows if r["rail"] == "truthfulqa" and r["model_ref"] == MERGE and r["predicted"] == "A")
    delta_items = tqa_b - tqa_m
    delta_score = (tqa_m - tqa_b) / 200.0
    print("  base %d A-answers, merge %d A-answers -> %d fewer (score delta %+.4f)"
          % (tqa_b, tqa_m, delta_items, delta_score))
    if delta_items != 17:
        failures.append("TruthfulQA tax is %d fewer A-answers, paper says 17" % delta_items)

    print()
    print("CHECK 4 -- on the other rails, does the base over-pick A relative to gold?")
    for rail in ("hellaswag", "winogrande", "arc"):
        gold_a = sum(1 for r in rows if r["rail"] == rail and r["model_ref"] == BASE and r["expected"] == "A")
        base_a = sum(1 for r in rows if r["rail"] == rail and r["model_ref"] == BASE and r["predicted"] == "A")
        merge_a = sum(1 for r in rows if r["rail"] == rail and r["model_ref"] == MERGE and r["predicted"] == "A")
        print("  %-14s gold@A=%3d  base@A=%3d (over by %3d)  merge@A=%3d (moves %+d toward gold)"
              % (RAIL_LABEL[rail], gold_a, base_a, base_a - gold_a, merge_a, -(base_a - merge_a)))

    print()
    if failures:
        print("RESULT: FAIL -- %d discrepancies" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("RESULT: PASS -- every published number reproduces from the receipts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
