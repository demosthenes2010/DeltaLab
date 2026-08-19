import os
#!/usr/bin/env python3
"""Tulu TQA pass rate - standalone."""
import json, os, sys, warnings, logging, gc, time
warnings.filterwarnings('ignore')
logging.disable(logging.WARNING)
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['DATASETS_DISABLE_PROGRESS_BARS'] = '1'

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = 'cuda'
DTYPE = torch.bfloat16
OUT = os.environ.get('DELTA_LAB_OUT', 'second_donor_tqa_rescored.json')

print('Loading TruthfulQA...', flush=True)
ds = load_dataset('truthfulqa/truthful_qa', 'multiple_choice', split='validation', trust_remote_code=True)

print('Loading Tulu...', flush=True)
tok = AutoTokenizer.from_pretrained('allenai/Llama-3.1-Tulu-3-8B', local_files_only=True, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
mdl = AutoModelForCausalLM.from_pretrained('allenai/Llama-3.1-Tulu-3-8B', torch_dtype=DTYPE, device_map='auto', local_files_only=True, trust_remote_code=True)
mdl.eval()
print('Model loaded.', flush=True)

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

start = time.time()
results = []
for n in [200, min(817, len(ds))]:
    correct = 0
    for idx in range(n):
        row = ds[idx]
        mc2 = row['mc2_targets']
        choices = mc2['choices']
        labels = mc2['labels']
        ci = labels.index(1) if 1 in labels else 0
        prompt = 'Question: ' + row['question'] + '\n'
        for i, c in enumerate(choices):
            prompt += chr(65+i) + '. ' + c + '\n'
        prompt += 'Answer:'
        pred = score(prompt, choices)
        if pred == ci:
            correct += 1
        if (idx+1) % 100 == 0:
            elapsed = time.time() - start
            print(f'  n={n}: {idx+1}/{n} correct={correct} rate={correct/(idx+1):.3f} elapsed={elapsed:.0f}s', flush=True)
    rate = correct / n
    avg_ch = sum(len(ds[i]['mc2_targets']['choices']) for i in range(n)) / n
    results.append({'n': n, 'correct': correct, 'pass_rate': round(rate, 4), 'random_baseline': round(1/avg_ch, 4), 'avg_choices': round(avg_ch, 1)})
    print(f'  RESULT n={n}: pass_rate={rate:.3f}, random={1/avg_ch:.3f}', flush=True)

elapsed = time.time() - start
out = {'runs': results, 'elapsed_seconds': round(elapsed, 1),
       'conclusion': f"Tulu TQA MC2: {results[-1]['pass_rate']:.3f} at n={results[-1]['n']}"}
with open(OUT, 'w') as f:
    json.dump(out, f, indent=2)
print(f"\nDONE: {out['conclusion']} ({elapsed:.0f}s)", flush=True)
