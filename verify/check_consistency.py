"""Repository self-consistency check.

The failure this exists to prevent actually happened: an appendix was referenced by the
README, the claims map and a verification script while being absent from the published
paper. Nothing caught it except a careful human reader.

This script checks that the repository's promises match its contents:

  1. Every file path mentioned in README.md and CLAIMS_TO_EVIDENCE.md exists.
  2. Every script referenced as a recompute command exists and is registered in run_all.
  3. Every paper section and appendix cited by the claims map appears in the paper.
  4. No verification script points at a data file that is missing.

Run:  python check_consistency.py
Exit code 0 if the repository is internally consistent, 1 otherwise.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))

DOCS = ["README.md", "CLAIMS_TO_EVIDENCE.md", "src/README.md",
        "docs/PROVENANCE_AND_PREPARATION.md"]

PATH_RE = re.compile(r"`([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:py|md|json|jsonl|csv|yaml|cff|pdf|html))`")
SECTION_RE = re.compile(r"Section (\d+(?:\.\d+)?)")
APPENDIX_RE = re.compile(r"Appendix ([A-Z])\b")


def read(p):
    with open(p, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def paper_text():
    """Extract readable text from the published paper HTML."""
    p = os.path.join(ROOT, "paper", "movement-is-not-improvement.html")
    if not os.path.exists(p):
        return None
    s = read(p)
    s = s.replace("<" + chr(92) + "u002F", "</")
    return re.sub(r"<[^>]+>", " ", s)


def main():
    problems = []
    checked = 0

    # 1 + 2 -- referenced paths exist
    for doc in DOCS:
        dp = os.path.join(ROOT, doc)
        if not os.path.exists(dp):
            problems.append("missing doc: %s" % doc)
            continue
        text = read(dp)
        for m in PATH_RE.finditer(text):
            rel = m.group(1)
            # historical references: files this document records as gone or renamed.
            # Context is a window, not a line: the qualifying verb often sits in the
            # preceding sentence.
            ctx = text[max(0, m.start() - 220):m.end() + 120].lower()
            if any(w in ctx for w in ("removed", "superseded", "no longer", "renamed",
                                      "did not ship", "not ship", "removed for cause")):
                continue
            if rel.startswith(("http", "github.com")):
                continue
            cands = [os.path.join(ROOT, rel),
                     os.path.join(ROOT, "verify", rel),
                     os.path.join(ROOT, "data", rel),
                     os.path.join(ROOT, "src", rel)]
            # allow bare filenames resolved anywhere in the tree
            found = any(os.path.exists(c) for c in cands)
            if not found:
                base = os.path.basename(rel)
                for dirpath, _, files in os.walk(ROOT):
                    if base in files:
                        found = True
                        break
            checked += 1
            if not found:
                problems.append("%s references missing file: %s" % (doc, rel))

    # 2b -- every verify script is registered in run_all
    run_all = read(os.path.join(HERE, "run_all.py"))
    for f in sorted(os.listdir(HERE)):
        if f.startswith("verify_") and f.endswith(".py"):
            checked += 1
            if f not in run_all:
                problems.append("%s exists but is not registered in run_all.py" % f)

    # 3 -- sections and appendices cited by the claims map exist in the paper
    txt = paper_text()
    if txt is None:
        problems.append("published paper HTML not found")
    else:
        claims = read(os.path.join(ROOT, "CLAIMS_TO_EVIDENCE.md"))
        for app in sorted(set(APPENDIX_RE.findall(claims))):
            checked += 1
            if ("Appendix " + app) not in txt:
                problems.append("claims map cites Appendix %s; the paper has no such appendix" % app)
        for sec in sorted(set(SECTION_RE.findall(claims))):
            checked += 1
            if ("Section " + sec) not in txt and (" " + sec + " ") not in txt:
                problems.append("claims map cites Section %s; not found in the paper" % sec)

    # 4 -- verifier data paths resolve
    for f in sorted(os.listdir(HERE)):
        if not (f.startswith("verify_") and f.endswith(".py")):
            continue
        src = read(os.path.join(HERE, f))
        for m in re.finditer(r'"([A-Za-z0-9_.-]+\.(?:json|jsonl|csv))"', src):
            name = m.group(1)
            checked += 1
            hit = False
            for dirpath, _, files in os.walk(os.path.join(ROOT, "data")):
                if name in files:
                    hit = True
                    break
            if not hit:
                problems.append("%s references data file not present: %s" % (f, name))

    print("Repository consistency check")
    print("  %d references checked" % checked)
    print()
    if problems:
        print("RESULT: FAIL -- %d problem(s)" % len(problems))
        for p in problems:
            print("  - %s" % p)
        return 1
    print("RESULT: PASS -- every referenced file, script, section and appendix resolves.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
