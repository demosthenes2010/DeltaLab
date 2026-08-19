"""P23 Lane 2: IFEval constraint family audit.

Analyzes ifeval_subset_100.jsonl and ifeval_confirm_300.jsonl to determine
exact coverage of score_ifeval_constraints vs the full IFEval constraint set.
"""
import json
import collections
import os

IMPLEMENTED = {
    "length_constraints:number_words",
    "length_constraints:number_sentences",
    "length_constraints:number_paragraphs",
    "keywords:existence",
    "keywords:frequency",
    "keywords:forbidden_words",
    "keywords:letter_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "change_case:capital_word_frequency",
    "startend:quotation",
    "startend:end_checker",
    "punctuation:no_comma",
    "combination:repeat_prompt",
    "combination:two_responses",
    "detectable_format:title",
}

def audit_file(path):
    families = collections.Counter()
    total_constraints = 0
    prompts_with_unsupported = 0
    total_prompts = 0

    with open(path, encoding="utf-8") as f:
        prompts = [json.loads(line) for line in f if line.strip()]

    total_prompts = len(prompts)
    for p in prompts:
        meta = json.loads(p["expected"])
        ids = meta.get("instruction_id_list", [])
        has_unsupported = False
        for iid in ids:
            families[iid] += 1
            total_constraints += 1
            if iid not in IMPLEMENTED:
                has_unsupported = True
        if has_unsupported:
            prompts_with_unsupported += 1

    implemented_count = sum(v for k, v in families.items() if k in IMPLEMENTED)
    unsupported_count = sum(v for k, v in families.items() if k not in IMPLEMENTED)

    print("File: %s" % os.path.basename(path))
    print("  Total prompts: %d" % total_prompts)
    print("  Total constraints: %d" % total_constraints)
    print("  Implemented constraints: %d (%.1f%%)" % (implemented_count, 100 * implemented_count / max(total_constraints, 1)))
    print("  Unsupported constraints: %d (%.1f%%)" % (unsupported_count, 100 * unsupported_count / max(total_constraints, 1)))
    print("  Prompts with >= 1 unsupported: %d/%d (%.1f%%)" % (prompts_with_unsupported, total_prompts, 100 * prompts_with_unsupported / max(total_prompts, 1)))
    print()
    print("  IMPLEMENTED families:")
    for k in sorted(families):
        if k in IMPLEMENTED:
            print("    %s: %d" % (k, families[k]))
    print()
    print("  UNSUPPORTED families:")
    for k in sorted(families):
        if k not in IMPLEMENTED:
            print("    %s: %d" % (k, families[k]))
    print()
    return {
        "file": os.path.basename(path),
        "total_prompts": total_prompts,
        "total_constraints": total_constraints,
        "implemented_count": implemented_count,
        "unsupported_count": unsupported_count,
        "prompts_with_unsupported": prompts_with_unsupported,
        "implemented_pct": 100 * implemented_count / max(total_constraints, 1),
        "families": dict(families),
    }


if __name__ == "__main__":
    base = os.environ.get("DELTA_LAB_EVAL_DATA", "data/eval_rails")
    results = []
    for fname in ["ifeval_subset_100.jsonl", "ifeval_confirm_300.jsonl"]:
        path = os.path.join(base, fname)
        if os.path.exists(path):
            results.append(audit_file(path))
        else:
            print("NOT FOUND: %s" % path)

    # Summary across both
    if len(results) == 2:
        all_families = set()
        for r in results:
            all_families.update(r["families"].keys())
        print("=" * 60)
        print("COMBINED UNSUPPORTED FAMILY LIST (union across both files):")
        for fam in sorted(all_families):
            if fam not in IMPLEMENTED:
                counts = [r["families"].get(fam, 0) for r in results]
                print("  %s: subset=%d, confirm=%d" % (fam, counts[0], counts[1]))
