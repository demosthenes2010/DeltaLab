"""Recompute the Section 5.4 numbers -- the paper's account of its own scorer defect.

Section 5.4 is the section where the program reports a defect in its own measurement
instrument: a multiple-choice scorer that assumed exactly five answer options (A-E) and
therefore mis-scored every question with a different number of options, silently, for
twelve phases. It was exposed by a reconciliation, not by vigilance.

Two numbers in that account are checkable from records included here:

  1. A local re-execution of the affected baseline with the corrected scorer put it at
     50.4% (n=817). The paper is explicit that the SIZE of the original inflation is
     NOT stated anywhere trustworthy, because the defective records were quarantined
     rather than used for even that comparison. This script checks the corrected
     figure, and does not attempt to reconstruct the discarded one.

  2. A small local check found that a topic-framing prompt prefix had no effect
     (n=200, McNemar p = 0.853). This is deliberately reported as NOT closing the
     original question -- it tests a different prefix than the one that mattered.

Run:  python verify_section5_4_scorer_incident.py
Data: ../data/scorer_incident/

Exit code 0 if the published values reproduce, 1 otherwise.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "data", "scorer_incident")
RESCORED = os.path.join(DATA, "second_donor_tqa_rescored.json")
MCNEMAR = os.path.join(DATA, "topic_framing_prefix_mcnemar.json")

PUB_RESCORED_RATE = 0.504   # paper: "put it at 50.4% (n=817, from raw re-scored records)"
PUB_RESCORED_N = 817
PUB_MCNEMAR_P = 0.853       # paper: "(n=200, McNemar p = 0.853)"
PUB_MCNEMAR_N = 200


def main():
    for p in (RESCORED, MCNEMAR):
        if not os.path.exists(p):
            print("FAIL: missing %s" % p)
            return 1
    with open(RESCORED, encoding="utf-8") as fh:
        rescored = json.load(fh)
    with open(MCNEMAR, encoding="utf-8") as fh:
        mc = json.load(fh)

    failures = []

    print("CHECK 1 -- the corrected re-score of the affected baseline")
    run = None
    for r in rescored.get("runs", []):
        if r.get("n") == PUB_RESCORED_N:
            run = r
            break
    if run is None:
        failures.append("no n=%d run in the re-scored record" % PUB_RESCORED_N)
    else:
        n = run["n"]
        correct = run["correct"]
        rate = run["pass_rate"]
        recomputed = correct / float(n)
        print("  n = %d, correct = %d" % (n, correct))
        print("  recomputed from counts: %d/%d = %.4f" % (correct, n, recomputed))
        print("  rate recorded in file : %.4f" % rate)
        print("  paper reports         : %.1f%%" % (PUB_RESCORED_RATE * 100))
        if abs(recomputed - rate) > 1e-4:
            failures.append("recorded rate %.4f disagrees with counts %.4f" % (rate, recomputed))
        if round(rate, 3) != PUB_RESCORED_RATE:
            failures.append("re-scored rate %.4f rounds to %.3f, paper says %.3f"
                            % (rate, round(rate, 3), PUB_RESCORED_RATE))
        print("  note: this rail averages %.1f answer options per question -- which is"
              % run.get("avg_choices", float("nan")))
        print("        exactly the condition the A-E five-option assumption mis-handled.")

    print()
    print("CHECK 2 -- the topic-framing prefix check")
    n = mc.get("n")
    m = mc.get("mcnemar", {})
    p = m.get("p")
    b = m.get("b_only_T0_correct")
    c = m.get("c_only_T3_correct")
    print("  n = %s" % n)
    print("  baseline correct: %s (%.3f)" % (mc.get("T0_correct"), mc.get("T0_pass_rate")))
    print("  prefixed correct: %s (%.3f)" % (mc.get("T3_correct"), mc.get("T3_pass_rate")))
    print("  delta           : %+.3f" % mc.get("delta", 0.0))
    print("  discordant pairs: %s one way, %s the other (McNemar chi2 = %s)"
          % (b, c, m.get("chi2")))
    print("  McNemar p       : %.4f  (paper: %.3f)" % (p, PUB_MCNEMAR_P))
    if n != PUB_MCNEMAR_N:
        failures.append("McNemar n is %s, paper says %d" % (n, PUB_MCNEMAR_N))
    if round(p, 3) != PUB_MCNEMAR_P:
        failures.append("McNemar p %.4f rounds to %.3f, paper says %.3f"
                        % (p, round(p, 3), PUB_MCNEMAR_P))

    print()
    print("CHECK 3 -- are the per-item records actually present?")
    raw = mc.get("raw", [])
    print("  per-item rows in the record: %d" % len(raw))
    if raw:
        hits_t0 = sum(1 for r in raw if r.get("t0_hit"))
        hits_t3 = sum(1 for r in raw if r.get("t3_hit"))
        disagree = sum(1 for r in raw if r.get("t0_hit") != r.get("t3_hit"))
        print("  recomputed from per-item rows: baseline %d correct, prefixed %d correct"
              % (hits_t0, hits_t3))
        print("  recomputed discordant pairs  : %d (record says %s)"
              % (disagree, mc.get("disagreement_count")))
        if hits_t0 != mc.get("T0_correct"):
            failures.append("per-item baseline hits %d != summary %s" % (hits_t0, mc.get("T0_correct")))
        if hits_t3 != mc.get("T3_correct"):
            failures.append("per-item prefixed hits %d != summary %s" % (hits_t3, mc.get("T3_correct")))
        if disagree != mc.get("disagreement_count"):
            failures.append("per-item discordant %d != summary %s"
                            % (disagree, mc.get("disagreement_count")))
        if disagree != (b or 0) + (c or 0):
            failures.append("discordant %d != b+c = %s" % (disagree, (b or 0) + (c or 0)))

    print()
    print("WHAT THIS DOES NOT SHOW, stated as the paper states it:")
    print("  - The size of the original inflation is not recoverable. The defective")
    print("    records were quarantined rather than used for a before/after comparison,")
    print("    so no honest number for it exists and the paper does not print one.")
    print("  - This prefix is NOT the one whose earlier result was voided. The original")
    print("    'confident/reliable' prefix question remains formally open; closing it")
    print("    would require re-scoring the frozen full-size record.")

    print()
    if failures:
        print("RESULT: FAIL -- %d discrepancies" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("RESULT: PASS -- the published Section 5.4 values reproduce from the records.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
