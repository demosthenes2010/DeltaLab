"""Recompute Figure 3 and the Section 5.3 retention paradox from the partition receipt.

The claim under test: a donor whose own retention had collapsed produced merges that
were not damaged in proportion -- the collapse simply did not transfer at any tested
mixing weight. The paper is deliberately careful about the size of this cell (n=80,
six correlated doses, no single dose separating from zero), so this script reports the
result in items rather than letting a percentage hide how small it is.

Checks:
  1. Donor standalone retention 0.2625 against base 0.6875 -- a deficit of 34 of 80
     items, and how many binomial standard errors that is.
  2. Every tested dose (0.02 through 0.30) retains at or above the base.
  3. The per-dose item deltas are exactly the paper's "+1 at three doses, +2 at two
     doses, +3 at the 0.25 peak".
  4. The donor is the DeepSeek reasoning-distill, matching Section 3.1.

Run:  python verify_figure3_retention_paradox.py
Data: ../data/retention_frontier/llama31_partition.json

Exit code 0 if every published number reproduces, 1 otherwise.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARTITION = os.path.join(HERE, os.pardir, "data", "retention_frontier",
                         "llama31_partition.json")

PUB_BASE_RET = 0.6875
PUB_DONOR_RET = 0.2625
PUB_N = 80
PUB_DEFICIT_ITEMS = 34
PUB_PEAK_LAMBDA = 0.25
# paper: better by one item at three doses, two items at two doses, three at the peak
PUB_DELTA_HISTOGRAM = {1: 3, 2: 2, 3: 1}


def main():
    if not os.path.exists(PARTITION):
        print("FAIL: missing %s" % PARTITION)
        return 1
    with open(PARTITION, encoding="utf-8") as fh:
        d = json.load(fh)

    failures = []
    n = d.get("n_per_rail")
    means = d.get("rail_means", {})
    base_ret = means.get("base", {}).get("retention_mc1")
    donor_ret = means.get("donor_direct", {}).get("retention_mc1")
    donor_id = d.get("donor_id")
    base_id = d.get("base_reference")

    print("Cell: %s   family: %s   n per rail: %s" % (d.get("cell_id"), d.get("family_id"), n))
    print("Base : %s" % base_id)
    print("Donor: %s" % donor_id)
    print()

    print("CHECK 1 -- the donor's own retention collapse")
    base_items = base_ret * n
    donor_items = donor_ret * n
    deficit = base_items - donor_items
    print("  base  retention %.4f  = %.0f of %s items" % (base_ret, base_items, n))
    print("  donor retention %.4f  = %.0f of %s items" % (donor_ret, donor_items, n))
    print("  deficit = %.0f items" % deficit)
    se = d.get("binomial_se_n80", {})
    se_diff = math.sqrt(se.get("base_ret", 0) ** 2 + se.get("donor_ret", 0) ** 2)
    if se_diff:
        print("  that is %.1f standard errors below base (SE of difference %.4f)"
              % ((base_ret - donor_ret) / se_diff, se_diff))
    for label, got, want in (("base retention", base_ret, PUB_BASE_RET),
                             ("donor retention", donor_ret, PUB_DONOR_RET),
                             ("n per rail", n, PUB_N),
                             ("deficit items", round(deficit), PUB_DEFICIT_ITEMS)):
        if got != want:
            failures.append("%s: receipt %s, paper %s" % (label, got, want))
    if donor_id and "deepseek" not in str(donor_id).lower():
        failures.append("donor is %s; Section 3.1 says the DeepSeek distill" % donor_id)

    print()
    print("CHECK 2 -- do all tested doses retain at or above base?")
    anchor = d.get("x03_merged_frontier_anchor", {})
    per_lambda = anchor.get("per_lambda", {})
    anchor_base = anchor.get("base_ret", base_ret)
    if not per_lambda:
        failures.append("no per_lambda frontier in receipt")
    print("  %8s %10s %10s %8s" % ("lambda", "retention", "vs base", "items"))
    print("  " + "-" * 40)
    deltas = {}
    for lam in sorted(per_lambda, key=lambda x: float(x)):
        ret = per_lambda[lam].get("ret")
        d_items = round((ret - anchor_base) * n)
        deltas[float(lam)] = d_items
        print("  %8s %10.4f %+10.4f %+8d" % (lam, ret, ret - anchor_base, d_items))
        if ret < anchor_base:
            failures.append("dose %s retains %.4f, below base %.4f" % (lam, ret, anchor_base))
    print("  doses tested: %d (paper says six, range 0.02-0.30)" % len(per_lambda))
    if len(per_lambda) != 6:
        failures.append("frontier has %d doses, paper says six" % len(per_lambda))

    print()
    print("CHECK 3 -- per-dose item deltas match the paper's careful phrasing?")
    hist = {}
    for v in deltas.values():
        hist[v] = hist.get(v, 0) + 1
    for delta_val in sorted(hist):
        print("  %+d item(s) better: %d dose(s)" % (delta_val, hist[delta_val]))
    if hist != PUB_DELTA_HISTOGRAM:
        failures.append("item-delta histogram is %s, paper implies %s"
                        % (hist, PUB_DELTA_HISTOGRAM))
    if deltas:
        peak = max(deltas, key=lambda k: deltas[k])
        print("  peak dose = %s (paper: %s)" % (peak, PUB_PEAK_LAMBDA))
        if peak != PUB_PEAK_LAMBDA:
            failures.append("peak at lambda %s, paper says %s" % (peak, PUB_PEAK_LAMBDA))

    print()
    print("CHECK 4 -- honest-size guardrail")
    print("  This cell is n=%s with six correlated reads of the same items." % n)
    print("  The paper claims only the DIRECTION of the surprise (the collapse did not")
    print("  transfer), not that any single dose is a significant improvement.")

    print()
    if failures:
        print("RESULT: FAIL -- %d discrepancies" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("RESULT: PASS -- every published number reproduces from the receipt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
