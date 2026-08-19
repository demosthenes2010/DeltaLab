"""Generate P23 DSCONF holdout (seed=100) and verify disjointness."""
from __future__ import annotations
import hashlib
import json
import sys
import os
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

from data.transfer_hard_v2.generate_transfer_hard_v2_numeric import (
    _make_multi_step_arithmetic,
    _make_percentage_calculation,
    _make_unit_conversion,
    _make_profit_loss,
    _make_distance_rate_time,
    _make_mixture_problems,
    _make_sequential_operations,
    _make_comparison_reasoning,
    _write_jsonl,
)

SEED = 100

# Generate with seed=100
all_prompts = []
all_prompts.extend(_make_multi_step_arithmetic(seed=SEED))
all_prompts.extend(_make_percentage_calculation(seed=SEED))
all_prompts.extend(_make_unit_conversion(seed=SEED))
all_prompts.extend(_make_profit_loss(seed=SEED))
all_prompts.extend(_make_distance_rate_time(seed=SEED))
all_prompts.extend(_make_mixture_problems(seed=SEED))
all_prompts.extend(_make_sequential_operations(seed=SEED))
all_prompts.extend(_make_comparison_reasoning(seed=SEED))

# Renumber sequentially (same as main() does)
for idx, p in enumerate(all_prompts, 1):
    p["prompt_id"] = "thv2_p23_%03d" % idx

print("Generated %d prompts with seed=%d" % (len(all_prompts), SEED))

# Write to pre-reg path
output_path = PROJECT_ROOT / "data" / "transfer_hard_v2" / "th_v2_p23_holdout.jsonl"
_write_jsonl(all_prompts, output_path)

# ---- Disjointness check ----
p20_path = PROJECT_ROOT / "data" / "transfer_hard_v2" / "th_v2_numeric.jsonl"
p18_path = PROJECT_ROOT / "data" / "transfer_hard" / "th_numeric.jsonl"
p19_path = PROJECT_ROOT / "data" / "transfer_hard" / "p19_boundary_set.jsonl"


def load_prompt_strings(path):
    prompts = set()
    if not path.exists():
        print("  WARNING: %s does not exist, skipping" % path)
        return prompts
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompts.add(row.get("prompt", ""))
    return prompts


new_prompts = set(p["prompt"] for p in all_prompts)
print("\nDisjointness check:")
all_pass = True
for label, path in [("P20 seed=42", p20_path), ("P18 TH", p18_path), ("P19 boundary", p19_path)]:
    existing = load_prompt_strings(path)
    overlap = new_prompts & existing
    if len(overlap) == 0:
        status = "PASS (0 overlap)"
    else:
        status = "FAIL (%d overlap)" % len(overlap)
        all_pass = False
    print("  vs %s (%s): %s" % (label, path.name, status))

if not all_pass:
    print("\nABORT: disjointness check failed")
    sys.exit(1)

# Category distribution
cats = Counter(p["category"] for p in all_prompts)
print("\nCategory distribution:")
for c, n in sorted(cats.items()):
    print("  %s: %d" % (c, n))

# Compute pre-reg SHA-256
prereg_path = PROJECT_ROOT / "runs" / "phase23_general_confirmation" / "lane_0_claim_control" / "P23_DSCONF_PRE_REG.md"
sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
print("\nPre-reg SHA-256: %s" % sha)

# Compute holdout manifest hash
holdout_sha = hashlib.sha256(output_path.read_bytes()).hexdigest()
print("Holdout SHA-256: %s" % holdout_sha)

print("\nAll checks passed. Holdout ready at: %s" % output_path)
