"""Recompute Table 2 and Figure 1b from the held-out direction adjudication receipt.

The claim under test: direction signals fitted on one set of prompts do not survive a
pre-registered, prompt-level held-out split -- one family falls to chance, the other
inverts below it.

This is the paper's most attackable result, because the held-out minority classes are
tiny. So this script deliberately surfaces the weaknesses alongside the numbers:
distinct minority prompt counts, what the confidence interval actually measures, and
the fact that one family's held-out run was never executed.

Checks:
  1. Published in-sample and held-out AUCs per model family.
  2. The fit used only label-free deployable features (no gold-derived inputs).
  3. The split was prompt-level (all doses of a prompt in the same fold) -- otherwise
     the same prompt could sit on both sides and the test would be worthless.
  4. Power honesty: distinct minority prompts, and what the interval represents.

Run:  python verify_table2_heldout_direction.py
Data: ../data/heldout_direction_validation/_X10_HELDOUT_ADJUDICATION_result.json

Exit code 0 if every published number reproduces, 1 otherwise.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RECEIPT = os.path.join(HERE, os.pardir, "data", "heldout_direction_validation",
                       "_X10_HELDOUT_ADJUDICATION_result.json")

# family key -> (paper label, in-sample AUC, held-out AUC or None if not run)
PUBLISHED = {
    "L3": ("Llama-3.1-8B", 0.639, 0.278),
    "Q25": ("Qwen2.5-7B", 0.689, 0.480),
    "M7": ("Mistral-7B", 0.918, None),
}


def main():
    if not os.path.exists(RECEIPT):
        print("FAIL: missing %s" % RECEIPT)
        return 1
    with open(RECEIPT, encoding="utf-8") as fh:
        d = json.load(fh)

    failures = []
    fams = d.get("per_family", {})

    print("Adjudication: %s" % d.get("adjudication"))
    print("Fold unit   : %s" % d.get("fold_unit"))
    print("CI method   : %s" % d.get("ci_method"))
    print()

    print("%-14s %12s %12s %22s %10s" % (
        "family", "in-sample", "held-out", "held-out CI95", "min-prompts"))
    print("-" * 76)

    for key, (label, want_in, want_out) in PUBLISHED.items():
        f = fams.get(key)
        if f is None:
            print("%-14s %12s %12s %22s %10s" % (label, "-", "not in receipt", "-", "-"))
            if want_out is not None:
                failures.append("%s missing from receipt" % label)
            continue
        got_in = f.get("in_sample_continuous_best_auc")
        got_out = f.get("continuous_heldout_auc_mean")
        ci = f.get("continuous_heldout_auc_ci95")
        nmin = f.get("distinct_minority_prompts")
        decision = f.get("decision")

        ci_s = "[%.3f, %.3f]" % (ci[0], ci[1]) if ci else "(not run)"
        print("%-14s %12s %12s %22s %10s" % (
            label,
            "%.3f" % got_in if got_in is not None else "-",
            "%.3f" % got_out if got_out is not None else "not run",
            ci_s, nmin if nmin is not None else "-"))

        if got_in is not None and round(got_in, 3) != want_in:
            failures.append("%s in-sample: receipt %.4f, paper %.3f" % (label, got_in, want_in))
        if want_out is None:
            if got_out is not None:
                failures.append("%s: paper says held-out never ran, receipt has %.4f"
                                % (label, got_out))
            else:
                print("               -> decision on record: %s" % decision)
        else:
            if got_out is None:
                failures.append("%s: paper reports held-out %.3f, receipt has none"
                                % (label, want_out))
            elif round(got_out, 3) != want_out:
                failures.append("%s held-out: receipt %.4f, paper %.3f"
                                % (label, got_out, want_out))

    print()
    print("CHECK 1 -- was the fit label-free?")
    gold_used = d.get("gold_features_used")
    deployable_only = d.get("deployable_features_only")
    feats = d.get("feature_names", [])
    print("  deployable_features_only = %s" % deployable_only)
    print("  gold_features_used       = %s" % gold_used)
    print("  %d features: %s" % (len(feats), ", ".join(feats)))
    if gold_used:
        failures.append("fit used gold-derived features: %s" % gold_used)
    if deployable_only is not True:
        failures.append("receipt does not assert deployable-features-only")
    if len(feats) != 8:
        failures.append("panel has %d features; Section 4.3 describes eight" % len(feats))

    print()
    print("CHECK 2 -- was the split prompt-level (not row-level)?")
    fold_unit = str(d.get("fold_unit", ""))
    print("  fold unit: %s" % fold_unit)
    if "prompt" not in fold_unit.lower():
        failures.append("fold unit is %r, not prompt-level" % fold_unit)
    else:
        print("  -> All doses of a prompt share a fold, so no prompt appears on both sides.")

    print()
    print("CHECK 3 -- power honesty (the paper's own caveat)")
    for key, (label, _, want_out) in PUBLISHED.items():
        f = fams.get(key) or {}
        if want_out is None:
            continue
        print("  %-14s n_damage=%-4s n_gain=%-4s distinct minority prompts=%s"
              % (label, f.get("n_dmg"), f.get("n_gain"), f.get("distinct_minority_prompts")))
    print("  The interval is: %s" % d.get("ci_method"))
    print("  That is variability across fold assignments of a FIXED sample, not")
    print("  sampling error. The paper states this and declines to claim the")
    print("  inversion's magnitude as a population parameter.")

    print()
    print("CHECK 4 -- the pack's own disclosed interface caveat")
    for k, v in (d.get("caveats") or {}).items():
        print("  [%s]" % k)
        print("  %s" % str(v)[:300].replace("\n", " "))

    print()
    ks = d.get("keystone_synthesis", {})
    if ks:
        print("Recorded verdict: %s" % ks.get("keystone_verdict"))
        print("Families escalated for further work: %s" % (ks.get("escalate_families") or "none"))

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
