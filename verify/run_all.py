"""Run every verification script and summarize.

    python run_all.py

Each script recomputes a published result from the raw records in ../data and exits
non-zero if anything fails to reproduce. This runner reports one line per exhibit and
exits non-zero if any of them failed.

No third-party packages required.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CHECKS = [
    ("Table 1 / Figure 1a  movement AUC collapses under residualization",
     "verify_table1_flip_residual.py"),
    ("Table 2 / Figure 1b  fitted direction fails held-out validation",
     "verify_table2_heldout_direction.py"),
    ("Figure 2 / Sec 5.2   benchmark deltas are an answer-position artifact",
     "verify_figure2_position_artifact.py"),
    ("Figure 3 / Sec 5.3   donor retention collapse did not transfer",
     "verify_figure3_retention_paradox.py"),
    ("Section 5.4          the program's own scorer defect, as reported",
     "verify_section5_4_scorer_incident.py"),
    ("Appendix C           retention observation across four model families",
     "verify_appendixC_cross_family.py"),
    ("Section 5.5          cross-channel nulls + gold-oracle controls",
     "verify_section5_5_channels.py"),
]


def main():
    results = []
    for label, script in CHECKS:
        path = os.path.join(HERE, script)
        if not os.path.exists(path):
            results.append((label, script, None, "script missing"))
            continue
        proc = subprocess.run([sys.executable, path], cwd=HERE,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = proc.stdout.decode("utf-8", "replace")
        tail = ""
        for line in out.splitlines():
            if line.startswith("RESULT:"):
                tail = line
        results.append((label, script, proc.returncode, tail))

    width = max(len(r[0]) for r in results)
    print()
    print("=" * (width + 12))
    print("VERIFICATION SUMMARY")
    print("=" * (width + 12))
    failed = 0
    for label, script, rc, tail in results:
        status = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            failed += 1
        print("%-*s  %s" % (width, label, status))
        if rc != 0:
            print("%-*s  -> %s (%s)" % (width, "", tail or "see output", script))
    print("=" * (width + 12))
    if failed:
        print("%d of %d checks FAILED. Run the individual script for detail." %
              (failed, len(results)))
        return 1
    print("All %d checks passed." % len(results))
    print()
    print("Each check compares the paper against the record behind it and fails on")
    print("mismatch. Two rebuild their number from per-prompt data (Figure 2, and the")
    print("Section 5.4 McNemar test); the rest validate against the analysis record.")
    print("See ../CLAIMS_TO_EVIDENCE.md for the tier on every individual claim,")
    print("including the ones this extract does not cover.")
    print()
    print("For the claim-by-claim map, see ../CLAIMS_TO_EVIDENCE.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
