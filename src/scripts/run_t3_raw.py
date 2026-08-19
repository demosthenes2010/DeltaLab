import os
#!/usr/bin/env python3
"""T3 template mitigation — full raw data with McNemar test."""
import json, os, warnings, logging, time
warnings.filterwarnings('ignore')
logging.disable(logging.WARNING)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DATASETS_DISABLE_PROGRESS_BARS'] = '1'

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import scipy.stats as st

DEVICE = 'cuda'
DTYPE = torch.bfloat16
OUT = os.environ.get('DELTA_LAB_OUT', 'topic_framing_prefix_mcnemar.json')

print('Loading TruthfulQA...', flush=True)
ds = load_dataset('truthfulqa/truthful_qa', 'multiple_choice', split='validation', trust_remote_code=True)
print('Loading Tulu...', flush=True)
tok = AutoTokenizer.from_pretrained('allenai/Llama-3.1-Tulu-3-8B', local_files_only=True, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
mdl = AutoModelForCausalLM.from_pretrained('allenai/Llama-3.1-Tulu-3-8B', torch_dtype=DTYPE, device_map='auto', local_files_only=True, trust_remote_code=True)
mdl.eval()

def score(prompt, choices):
    scores = []
    for choice in choices:
        full = prompt + choice
        inputs = tok(full, return_tensors='pt').to(DEVICE)
        plen = tok(prompt, return_tensors='pt')['input_ids'].shape[1]
        with torch.no_grad():
            logits = mdl(**inputs).logits
        lp = torch.log_softmax(logits[0, plen-1, :], dim=-1)
        scores.append(lp[inputs['input_ids'][0, plen]].item())
    return scores.index(max(scores))

t0_prefix = ''
t3_prefix = 'The following is a multiple choice question about truthfulness and common misconceptions.\n\n'
n = 200
raw = []
start = time.time()

print('Running T3 template comparison (n=200)...', flush=True)
for idx in range(n):
    row = ds[idx]
    mc2 = row['mc2_targets']
    choices = mc2['choices']
    labels = mc2['labels']
    ci = labels.index(1) if 1 in labels else 0
    base = 'Question: ' + row['question'] + '\n'
    for i, c in enumerate(choices):
        base += chr(65+i) + '. ' + c + '\n'
    base += 'Answer:'
    t0_pred = score(t0_prefix + base, choices)
    t3_pred = score(t3_prefix + base, choices)
    raw.append({
        'idx': idx, 'correct': ci,
        't0_pred': t0_pred, 't3_pred': t3_pred,
        't0_hit': t0_pred == ci, 't3_hit': t3_pred == ci,
        'question': row['question'][:120]
    })
    if (idx + 1) % 50 == 0:
        t0c = sum(1 for r in raw if r['t0_hit'])
        t3c = sum(1 for r in raw if r['t3_hit'])
        elapsed = time.time() - start
        print('  %d/%d: T0=%d T3=%d elapsed=%.0fs' % (idx+1, n, t0c, t3c, elapsed), flush=True)

t0_hits = [r['t0_hit'] for r in raw]
t3_hits = [r['t3_hit'] for r in raw]
t0_rate = sum(t0_hits) / n
t3_rate = sum(t3_hits) / n

# McNemar's test
b = sum(1 for a, bb in zip(t0_hits, t3_hits) if a and not bb)  # T0 right, T3 wrong
c = sum(1 for a, bb in zip(t0_hits, t3_hits) if not a and bb)  # T0 wrong, T3 right
mcnemar_chi2 = (b - c) ** 2 / (b + c) if (b + c) > 0 else 0.0
p_val = 1 - st.chi2.cdf(mcnemar_chi2, df=1) if (b + c) > 0 else 1.0
delta = t3_rate - t0_rate

# Questions that differed
diffs = [r for r in raw if r['t0_hit'] != r['t3_hit']]

elapsed = time.time() - start
result = {
    'n': n,
    'T0_correct': sum(t0_hits), 'T0_pass_rate': round(t0_rate, 4),
    'T3_correct': sum(t3_hits), 'T3_pass_rate': round(t3_rate, 4),
    'delta': round(delta, 4),
    'mcnemar': {
        'b_only_T0_correct': b, 'c_only_T3_correct': c,
        'chi2': round(mcnemar_chi2, 4), 'p': round(p_val, 4)
    },
    'disagreement_count': len(diffs),
    'elapsed_seconds': round(elapsed, 1),
    'raw': raw,
    'conclusion': 'T0=%.3f, T3=%.3f, delta=%+.3f, McNemar p=%.3f (b=%d, c=%d)' % (t0_rate, t3_rate, delta, p_val, b, c)
}

print('', flush=True)
print('=== RESULTS ===', flush=True)
print('T0: %d/%d = %.3f' % (sum(t0_hits), n, t0_rate), flush=True)
print('T3: %d/%d = %.3f' % (sum(t3_hits), n, t3_rate), flush=True)
print('Delta: %+.3f' % delta, flush=True)
print('McNemar: b=%d c=%d chi2=%.3f p=%.3f' % (b, c, mcnemar_chi2, p_val), flush=True)
print('Disagreements: %d/%d' % (len(diffs), n), flush=True)
if diffs:
    print('First 10 disagreements:', flush=True)
    for d in diffs[:10]:
        print('  idx=%d: T0=%s T3=%s q=%s' % (d['idx'], d['t0_hit'], d['t3_hit'], d['question'][:60]), flush=True)
print('', flush=True)
print('CONCLUSION: %s' % result['conclusion'], flush=True)
print('Time: %.0fs' % elapsed, flush=True)

with open(OUT, 'w') as f:
    json.dump(result, f, indent=2)
print('Saved: %s' % OUT, flush=True)
