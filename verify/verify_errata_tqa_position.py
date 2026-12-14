"""Recompute Section 2 of ERRATA_v2_1.md -- TruthfulQA MC1 with balanced answer positions.

Rebuilds every accuracy, gain/loss count and exact McNemar p-value from per-item letter
predictions (n=817), and re-derives correctness from the letters instead of trusting the
stored flags. A comparison uses the FP32 predictions when either model's BF16 margin is
below the recorded threshold.

Run:  python verify_errata_tqa_position.py
Data: ../data/truthfulqa_position_remeasure/

Exit code 0 if the published values reproduce, 1 otherwise.
"""

import json
import os
import sys
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, os.pardir, "data", "truthfulqa_position_remeasure",
                      "p0_tqa_fp32_adjudicated.json")

N = 817
# (candidate, order): base correct, candidate correct, gained, lost, p (2 significant figures)
PUBLISHED = {
    ("ds_l25", "native"): (677, 628, 29, 78, "2.4e-06"),
    ("ds_l25", "shuffled"): (387, 415, 62, 34, "0.0056"),
    ("tulu_l25", "native"): (677, 696, 43, 24, "0.027"),
    ("tulu_l25", "shuffled"): (387, 390, 39, 36, "0.82"),
}
PUBLISHED_A_SHARE = {"base": 57, "ds_l25": 48}


def exact_mcnemar(gained, lost):
    n = gained + lost
    tail = sum(comb(n, i) for i in range(min(gained, lost) + 1))
    return min(1.0, 2.0 * tail / 2 ** n)


def main():
    with open(RECORD, encoding="utf-8") as fh:
        record = json.load(fh)
    items = record["items"]
    threshold = record["margin_threshold"]
    failures = []

    if len(items) != N or len({r["item_id"] for r in items}) != N:
        failures.append("expected %d distinct items, found %d" % (N, len(items)))

    print("TruthfulQA MC1, n=%d" % len(items))
    gold_a = sum(r["gold_letter_shuffled"] == "A" for r in items)
    print("gold at A after shuffling: %d of %d (%.1f%%)" % (gold_a, len(items), 100.0 * gold_a / len(items)))
    print()

    for (cand, order), want in PUBLISHED.items():
        base_ok = cand_ok = gained = lost = 0
        for r in items:
            gold = "A" if order == "native" else r["gold_letter_shuffled"]
            base, other = r["base_" + order], r["%s_%s" % (cand, order)]
            if min(base["margin"], other["margin"]) < threshold:
                base, other = r["base_%s_fp32" % order], r["%s_%s_fp32" % (cand, order)]
            b, c = base["pred"] == gold, other["pred"] == gold
            if b != base["ok"] or c != other["ok"]:
                failures.append("item %s: stored flag disagrees with its letter" % r["item_id"])
            base_ok += b
            cand_ok += c
            gained += c and not b
            lost += b and not c
        p = "%.2g" % exact_mcnemar(gained, lost)
        got = (base_ok, cand_ok, gained, lost, p)
        print("%-9s %-9s base %.1f%%  candidate %.1f%%  change %+.1f pp  gained/lost %d/%d  p=%s"
              % (cand, order, 100.0 * base_ok / N, 100.0 * cand_ok / N,
                 100.0 * (cand_ok - base_ok) / N, gained, lost, p))
        if got != want:
            failures.append("%s %s: record gives %s, errata says %s" % (cand, order, got, want))

    print()
    for model, want in PUBLISHED_A_SHARE.items():
        key = model + "_shuffled"
        share = 100.0 * sum((r.get(key + "_fp32") or r[key])["pred"] == "A" for r in items) / N
        print("%-9s answers A on %.1f%% of shuffled items" % (model, share))
        if round(share) != want:
            failures.append("%s A-share: record gives %.1f, errata says %d" % (model, share, want))

    print()
    for f in failures:
        print("MISMATCH: " + f)
    if failures:
        print("RESULT: FAIL -- %d mismatch(es)" % len(failures))
        return 1
    print("RESULT: PASS -- errata Section 2 rebuilt from per-item letters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
