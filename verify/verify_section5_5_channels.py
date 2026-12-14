"""Recompute the Section 5.5 cross-channel results from their analysis records.

Section 5.5 is what stops the paper from being a statement about multiple choice.
Two of its three channels ship here with their full analysis records:

  Code generation      execution-scored HumanEval + MBPP, no answer letters at all
  Free-form truthful.  generated text, scored by a deterministic matcher

Both are direction nulls. This script checks the published values and, just as
importantly, the two facts that decide how much those nulls are worth:

  * NOTE ON gold_oracle_auc (Errata v2.1): the historical P30_139 / P30_140
    runner scripts recorded a hardcoded constant 1.0 in the ``gold_oracle_auc``
    field rather than training a held-out oracle model. This script therefore
    does NOT treat ``gold_oracle_auc == 1.0`` as an empirical pipeline control.
  * the difference between the pre-specified JOINT panel and the best single
    feature. On code generation the joint panel sits at chance for movement, but
    one individual feature does show modest movement sensitivity. The paper says
    so; this script prints both so the distinction cannot be lost.

The third channel (training-time monitoring) is not reproduced here -- see the
note at the end of this script and the evidence tiers in CLAIMS_TO_EVIDENCE.md.

Run:  python verify_section5_5_channels.py
Data: ../data/code_generation_direction/P30_139_MASTER_full.json
      ../data/freeform_truthfulness_direction/P30_140_MASTER.json

Exit code 0 if the published values reproduce, 1 otherwise.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, os.pardir, "data", "code_generation_direction",
                    "P30_139_MASTER_full.json")
FREE = os.path.join(HERE, os.pardir, "data", "freeform_truthfulness_direction",
                    "P30_140_MASTER.json")

# published in Section 5.5
PUB = {
    "code": {"n": 358, "movement": 0.5008, "direction": 0.5259},
    "free": {"n": 126, "movement": 0.539, "direction": 0.421, "length": 0.544},
}


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    for p in (CODE, FREE):
        if not os.path.exists(p):
            print("FAIL: missing %s" % p)
            return 1
    code = load(CODE)["analysis"]
    free = load(FREE)["analysis"]
    failures = []

    print("CHANNEL 1 -- code generation (execution-scored, no answer letters)")
    n = code.get("directional_n")
    t1 = code["T1"]["operative_joint_auc"]
    t2 = code["T2"]["operative_joint_auc"]
    best = code["T1"]["operative_best_single_feature"]
    print("  direction-labeled pairs      : %s" % n)
    print("  movement AUC (joint panel)   : %.4f  -> published %.4f" % (t1, PUB["code"]["movement"]))
    print("  direction AUC (joint panel)  : %.4f  -> published %.4f" % (t2, PUB["code"]["direction"]))
    print("  best SINGLE feature, movement: %.4f  (%s)" % (best["auc"], best.get("feature", "?")))
    print("     -> the joint panel is the pre-specified statistic; one feature does")
    print("        see movement, and it still yields no directional discrimination.")
    print("  gold_oracle_auc (RECORDED)   : %.3f  (hardcoded constant in upstream runner; not a live control)" % code["T1"]["gold_oracle_auc"])
    for label, got, want in (("n", n, PUB["code"]["n"]),
                             ("movement", round(t1, 4), PUB["code"]["movement"]),
                             ("direction", round(t2, 4), PUB["code"]["direction"])):
        if got != want:
            failures.append("code %s: record %s, paper %s" % (label, got, want))

    print()
    print("CHANNEL 2 -- free-form truthfulness (generated text)")
    n = free.get("directional_n")
    t1 = free["T1"]["operative_joint_auc"]
    t2 = free["T2"]["operative_joint_auc"]
    ln = free["T1"]["length_auc"]
    print("  direction-labeled prompts    : %s" % n)
    print("  movement AUC (joint panel)   : %.4f  -> published %.3f" % (t1, PUB["free"]["movement"]))
    print("  length-only baseline         : %.4f  -> published %.3f" % (ln, PUB["free"]["length"]))
    print("     -> movement is only 'partially detectable': the panel does not clear")
    print("        a baseline that looks at answer length alone.")
    print("  direction AUC (joint panel)  : %.4f  -> published %.3f  (below chance)"
          % (t2, PUB["free"]["direction"]))
    print("  gold_oracle_auc (RECORDED)   : %.3f  (hardcoded constant in upstream runner; not a live control)" % free["T1"]["gold_oracle_auc"])
    for label, got, want in (("n", n, PUB["free"]["n"]),
                             ("movement", round(t1, 3), PUB["free"]["movement"]),
                             ("length baseline", round(ln, 3), PUB["free"]["length"]),
                             ("direction", round(t2, 3), PUB["free"]["direction"])):
        if got != want:
            failures.append("free-form %s: record %s, paper %s" % (label, got, want))

    print()
    print("CAVEAT ON gold_oracle_auc")
    print("  The 1.000 gold_oracle_auc fields in P30_139_MASTER_full.json and")
    print("  P30_140_MASTER.json were hardcoded constants emitted by the upstream")
    print("  runners rather than evaluated by a held-out oracle classifier. They")
    print("  are disclosed here and excluded from empirical verification assertions.")

    print()
    print("NOT REPRODUCED HERE")
    print("  The training-time channel (per-trajectory r = +0.995 clean / -0.607 damaged,")
    print("  pooled +0.21 over 20 checkpoint observations) is reported in the paper from")
    print("  its run record, which is not part of this extract. It is listed at the")
    print("  'source reported' tier in CLAIMS_TO_EVIDENCE.md, not as a verified row.")
    print("  The free-form matcher is lossy (its own record logs a 38.9% false-fail")
    print("  rate), which is why the paper treats this channel as supporting evidence")
    print("  and flags the caveat on exact magnitudes.")

    print()
    if failures:
        print("RESULT: FAIL -- %d discrepancies" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("RESULT: PASS -- the published Section 5.5 values reproduce from the records.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
