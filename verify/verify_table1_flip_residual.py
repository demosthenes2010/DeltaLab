"""Recompute Table 1 and Figure 1a from the flip-conditional audit receipts.

The paper's central negative is that deployable distributional features look like
damage detectors until you control for the one thing they are really tracking --
whether the model's top answer changed. This script reads the per-feature audit
table and checks three things:

  1. The published raw and post-residualization AUCs are exactly what the audit says.
  2. The pre-registered success bar (within-flip AUC >= 0.65 AND >= 20 negatives in
     the flipped stratum) could not have fired, because the strata hold 6, 10 and 6
     negatives. The paper reports this as a design defect rather than dressing it
     up as a null; this check makes that auditable.
  3. The flip indicator itself is pinned at AUC 0.500 on the direction label -- an
     identity, not a measurement.

Run:  python verify_table1_flip_residual.py
Data: ../data/mcq_flip_conditional_audit/
      feature_top1_flip_conditional_audit.csv  (per-feature, per-scope AUCs)
      p30_131_summary.json                     (pre-registered bar + populations)

Exit code 0 if every published number reproduces, 1 otherwise.
"""

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "data", "mcq_flip_conditional_audit")
CSV_PATH = os.path.join(DATA, "feature_top1_flip_conditional_audit.csv")
SUM_PATH = os.path.join(DATA, "p30_131_summary.json")

# The paper reports Table 1 on the within_DS scope (the DeepSeek-donor cell).
SCOPE = "within_DS"

# feature key -> (label in paper, raw, after-flip-removed, within-flipped-stratum)
PUBLISHED = [
    ("kl_base_to_cand", "KL divergence (forward)", 0.910, 0.517, 0.555),
    ("kl_cand_to_base", "KL divergence (reverse)", 0.895, 0.543, 0.530),
    ("top2_margin_cand", "Top-2 margin", 0.838, 0.538, 0.532),
    ("conf_spread_cand", "Confidence spread", 0.745, 0.511, 0.570),
    ("entropy_shift", "Entropy shift", 0.599, 0.546, 0.712),
    ("margin_shift", "Margin shift", 0.544, 0.516, 0.605),
    ("top1_logprob_shift", "Top-1 logprob shift", 0.520, 0.523, 0.697),
]

# Paper: "76 damaged / 725 unaffected prompts; flipped stratum 76 damaged / 10 unaffected"
PUBLISHED_POP = {"n_pos": 76, "n_neg": 725, "flip1_n_pos": 76, "flip1_n_neg": 10}

# Paper note: the pooled-Tulu scope reads higher for the headline feature (0.630).
PUBLISHED_TULU_RESIDUAL = 0.630


def main():
    for p in (CSV_PATH, SUM_PATH):
        if not os.path.exists(p):
            print("FAIL: missing %s" % p)
            return 1

    with open(CSV_PATH, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with open(SUM_PATH, encoding="utf-8") as fh:
        summary = json.load(fh)

    by_key = {(r["feature"], r["scope"]): r for r in rows}
    failures = []

    print("Table 1 -- movement AUC collapses under flip residualization")
    print("Scope: %s   (source: feature_top1_flip_conditional_audit.csv)" % SCOPE)
    print()
    print("%-24s %10s %10s %10s" % ("feature", "raw", "residual", "in-flip"))
    print("-" * 58)

    for key, label, want_raw, want_res, want_flip in PUBLISHED:
        row = by_key.get((key, SCOPE))
        if row is None:
            failures.append("%s: no row for scope %s" % (label, SCOPE))
            continue
        got_raw = float(row["raw_auc"])
        got_res = float(row["residual_auc"])
        got_flip = float(row["within_flip1_auc"])
        print("%-24s %10.3f %10.3f %10.3f" % (label, got_raw, got_res, got_flip))
        for name, got, want in (("raw", got_raw, want_raw),
                                ("residual", got_res, want_res),
                                ("within-flip", got_flip, want_flip)):
            if round(got, 3) != want:
                failures.append("%s %s: audit %.6f (rounds to %.3f), paper %.3f"
                                % (label, name, got, round(got, 3), want))

    print()
    print("CHECK 1 -- do the residual AUCs land in the paper's stated 0.51-0.55 band?")
    res_vals = [float(by_key[(k, SCOPE)]["residual_auc"]) for k, _, _, _, _ in PUBLISHED
                if (k, SCOPE) in by_key]
    lo, hi = min(res_vals), max(res_vals)
    print("  observed range: %.3f to %.3f across %d features" % (lo, hi, len(res_vals)))
    if not (0.505 <= lo and hi <= 0.555):
        failures.append("residual band is %.3f-%.3f, paper claims 0.51-0.55" % (lo, hi))

    print()
    print("CHECK 2 -- could the pre-registered bar have fired at all?")
    method = summary.get("method", {})
    auc_min = method.get("beyond_flip_auc_min")
    neg_min = method.get("flip1_neg_min")
    print("  pre-registered bar: within-flip AUC >= %s AND >= %s negatives in stratum"
          % (auc_min, neg_min))
    pops = summary.get("scope_populations", {})
    negs = []
    for scope in ("cross_donor", "within_DS", "within_Tulu_pooled"):
        if scope in pops:
            n = pops[scope].get("flip1_n_neg")
            negs.append(n)
            print("  %-20s flipped-stratum negatives = %s" % (scope, n))
    if neg_min is not None and negs:
        if max(negs) >= neg_min:
            failures.append("a scope met the negative-count floor; paper says none could")
        else:
            print("  -> No scope reaches %s negatives (max observed %s)."
                  % (neg_min, max(negs)))
            print("     The bar was unfireable by construction. The paper reports this")
            print("     as an instrument defect, not as a null result.")

    print()
    print("CHECK 3 -- is the flip indicator itself pinned at 0.500 on direction?")
    taut = [r for r in rows if r["tautological"].lower() == "true" and r["scope"] == SCOPE]
    for r in taut:
        print("  %-30s residual=%.3f  within-flip=%.3f  (%s)"
              % (r["feature"], float(r["residual_auc"]), float(r["within_flip1_auc"]),
                 r["mcq_redundancy_mechanism"]))
    flipfeat = by_key.get(("donor_base_top1_disagreement", SCOPE))
    if flipfeat and float(flipfeat["within_flip1_auc"]) != 0.5:
        failures.append("flip indicator within-flip AUC is %s, expected 0.500"
                        % flipfeat["within_flip1_auc"])

    print()
    print("CHECK 4 -- population counts match the table caption?")
    dspop = pops.get("within_DS", {})
    for k, want in PUBLISHED_POP.items():
        got = dspop.get(k)
        ok = "ok" if got == want else "MISMATCH"
        print("  %-12s audit=%-6s paper=%-6s %s" % (k, got, want, ok))
        if got != want:
            failures.append("population %s: audit %s, paper %s" % (k, got, want))

    print()
    print("CHECK 5 -- the paper's scope caveat: pooled-Tulu reads higher (0.630)?")
    tulu = by_key.get(("kl_base_to_cand", "within_Tulu_pooled"))
    if tulu:
        got = round(float(tulu["residual_auc"]), 3)
        print("  pooled-Tulu residual for forward KL = %.3f (paper: %.3f)"
              % (got, PUBLISHED_TULU_RESIDUAL))
        if got != PUBLISHED_TULU_RESIDUAL:
            failures.append("pooled-Tulu residual %.3f, paper %.3f"
                            % (got, PUBLISHED_TULU_RESIDUAL))

    print()
    if failures:
        print("RESULT: FAIL -- %d discrepancies" % len(failures))
        for f in failures:
            print("  - %s" % f)
        return 1
    print("RESULT: PASS -- every published number reproduces from the audit receipts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
