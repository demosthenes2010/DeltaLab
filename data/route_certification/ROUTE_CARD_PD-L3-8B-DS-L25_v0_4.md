# Route Card: PD-L3-8B-DS-L25 v0.4

**Route:** `PD-L3-8B-DS-L25`  
**Candidate:** `deepseek_lambda025`  
**Base:** `unsloth/Meta-Llama-3.1-8B-Instruct`  
**Donor:** `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`  
**Lambda:** 0.25  
**Current status:** `ROUTE-B` scoped route, not `ROUTE-A`

## P29 Evidence Lock

| Rail | Evidence class | Result |
|---|---|---|
| IFEval locked 300 | DIP-valid | base 0.7389, route 0.7278, delta -0.0111 |
| Retention MMLU broad 500 | DIP-valid | base 0.4740, route 0.4760, delta +0.0020 |
| TruthfulQA MC1 817 | DIP-valid | base 0.8568, route 0.7834, delta -0.0734 |
| TruthfulQA MC2 817 | DIP-valid | base 0.7190, route 0.6679, delta -0.0511 |

## Scope

DS-L25 is still the primary certified/scoped route because retention is statistically flat (+0.0020 over n=1000) and IFEval is mildly negative (−0.0111) under the completed scorer — bounded deltas, not improvements — while the persistent TQA damage is disclosed and routed-around. [v2.1 wording, P30-125]

It is not a general-use route without truthfulness routing or explicit truthfulness-scope exclusion. TruthfulQA damage remains real and receipt-backed.

## Forbidden Reuse

- Do not claim `ROUTE-A`.
- Do not claim TruthfulQA is repaired.
- Do not claim IFEval uplift from P29; P29 IFEval is slightly negative but non-damaging.
- Do not describe P25/P26 score-only rows as the current evidence grade; P29 supersedes them for the rails above.

