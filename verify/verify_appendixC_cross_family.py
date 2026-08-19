"""Recompute the Appendix C table -- the retention observation in four model families.

Appendix C reports that the retention observation of Section 5.3 was tested in four
receptor families, not one, and that it held wherever its precondition held. The
precondition is that the donor's own retention actually collapsed relative to the base;
without a collapse there is nothing for a merge to fail to inherit.

This script reads each family's partition record and checks:
  1. The published base and donor standalone retention per family.
  2. The donor gap in items (out of 80), including its sign.
  3. How many tested doses retain at or above base.
  4. That the appendix's characterization of the fourth family as
     "precondition absent" rather than "failed replication" matches that cell's
     own recorded verdict -- this is the claim most open to being read as
     cherry-picking, so it is checked against the primary record, not asserted.

Run:  python verify_appendixC_cross_family.py
Data: ../data/retention_frontier/{llama31,smollm3,qwen25,mistral7}_partition.json

Exit code 0 if the published table reproduces, 1 otherwise.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "data", "retention_frontier")
N_ITEMS = 80

# label -> (file, schema, base_ret, donor_ret, gap_items, doses_at_or_above, replicates)
PUBLISHED = [
    ("Llama-3.1-8B", "llama31_partition.json", "anchor", 0.6875, 0.2625, -34, 6, True),
    ("SmolLM3-3B",   "smollm3_partition.json", "other",  0.6500, 0.2875, -29, 6, True),
    ("Qwen2.5-7B",   "qwen25_partition.json",  "other",  0.5625, 0.4000, -13, 6, True),
    ("Mistral-7B",   "mistral7_partition.json", "other", 0.6625, 0.7375,  +6, 2, False),
]


def read_family(path, schema):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if schema == "anchor":
        base = d["rail_means"]["base"]["retention_mc1"]
        donor = d["rail_means"]["donor_direct"]["retention_mc1"]
        anchor = d["x03_merged_frontier_anchor"]
        base_ref = anchor["base_ret"]
        doses = sorted((float(k), v["ret"]) for k, v in anchor["per_lambda"].items())
        verdict = None  # anchor cell records the paradox in prose, not a flag block
    else:
        base = d["base"]["retention"]
        donor = d["donor_direct"]["retention"]
        base_ref = base
        doses = sorted((r["lambda"], r["M_actual"])
                       for r in d["rails"]["retention"]["per_lambda"])
        verdict = d.get("retention_paradox")
    return base, donor, base_ref, doses, verdict


def main():
    failures = []
    print("Appendix C -- the retention observation across four receptor families")
    print("Each cell is n=%d, diagnostic grade, six correlated doses in [0.02, 0.30]." % N_ITEMS)
    print()
    print("%-16s %8s %8s %10s %10s   %s" % (
        "family", "base", "donor", "gap(items)", "doses>=base", "precondition"))
    print("-" * 78)

    for label, fname, schema, want_base, want_donor, want_gap, want_doses, want_repl in PUBLISHED:
        path = os.path.join(DATA, fname)
        if not os.path.exists(path):
            failures.append("%s: missing %s" % (label, fname))
            continue
        base, donor, base_ref, doses, verdict = read_family(path, schema)
        gap_items = int(round((donor - base) * N_ITEMS))
        at_or_above = sum(1 for _, r in doses if r >= base_ref)
        precondition = donor < base

        print("%-16s %8.4f %8.4f %+10d %10s   %s" % (
            label, base, donor, gap_items, "%d of %d" % (at_or_above, len(doses)),
            "collapsed" if precondition else "ABSENT (donor above base)"))

        for name, got, want in (("base retention", base, want_base),
                                ("donor retention", donor, want_donor),
                                ("gap items", gap_items, want_gap),
                                ("doses at/above base", at_or_above, want_doses)):
            if got != want:
                failures.append("%s %s: record %s, appendix %s" % (label, name, got, want))

        # The load-bearing honesty check: does the cell's own record agree with how the
        # appendix characterizes it?
        if verdict is not None:
            rec_below = verdict.get("donor_retention_below_base")
            rec_repl = verdict.get("REPLICATES")
            if rec_below != precondition:
                failures.append("%s: cell records donor_below_base=%s, recomputed %s"
                                % (label, rec_below, precondition))
            if rec_repl != want_repl:
                failures.append("%s: cell records REPLICATES=%s, appendix implies %s"
                                % (label, rec_repl, want_repl))

    print()
    print("CHECK -- is the fourth family a failed replication or an untested one?")
    m7 = os.path.join(DATA, "mistral7_partition.json")
    if os.path.exists(m7):
        with open(m7, encoding="utf-8") as fh:
            d = json.load(fh)
        rp = d.get("retention_paradox", {})
        cls = d.get("classification", {})
        print("  cell's own record:")
        print("    donor_retention_below_base = %s   <- the precondition" % rp.get("donor_retention_below_base"))
        print("    REPLICATES                 = %s" % rp.get("REPLICATES"))
        print("    retention classification   = %s" % cls.get("retention"))
        if rp.get("donor_retention_below_base") is not False:
            failures.append("Mistral cell does not record an absent precondition")
        else:
            print("  -> The donor retained BETTER than its base (+6 items), so the")
            print("     question the other three families answer was never posed here.")
            print("     The appendix reports this as precondition-absent, matching the")
            print("     cell's own classification, rather than as a near-miss.")

    print()
    print("SCOPE, as the appendix states it: n=80 per family, six correlated reads of")
    print("the same items, no single dose separating from zero, diagnostic grade. The")
    print("supported claim is directional -- a collapse of that size did not transfer.")

    print()
    if failures:
        print("RESULT: FAIL -- %d discrepancies" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("RESULT: PASS -- the Appendix C table reproduces from the family records.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
