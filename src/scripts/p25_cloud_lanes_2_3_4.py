#!/usr/bin/env python3
"""P25 Combined Cloud Lanes 2+3+4.

Runs three lanes on one cloud instance:
  Lane 2: IFEval rescore with completed scorer
  Lane 3: Cross-rail damage profile (4 rails)
  Lane 4: Retention CI tightening

Loads base + DS lambda=0.25 once, reuses across lanes.

Usage:
    HF_TOKEN=... PYTHONUNBUFFERED=1 python3 scripts/p25_cloud_lanes_2_3_4.py --device cuda:0
"""
from __future__ import annotations

import socket
_orig = socket.getaddrinfo
def _v4(*a, **k):
    r = _orig(*a, **k)
    return [x for x in r if x[0] == socket.AF_INET] or r
socket.getaddrinfo = _v4

import builtins
_op = builtins.print
def _fp(*a, **kw):
    kw.setdefault("flush", True)
    _op(*a, **kw)
builtins.print = _fp

import argparse, gc, hashlib, json, os, random, shutil, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

if not os.environ.get("HF_TOKEN"):
    _p = Path.home() / ".cache" / "huggingface" / "token"
    if _p.exists():
        os.environ["HF_TOKEN"] = _p.read_text(encoding="utf-8").strip()
if os.environ.get("HF_TOKEN"):
    os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from delta_lab.model_io import download_or_cache, stream_interpolate
from delta_lab.scorers.logprob_mcq import normalize_choice, resolve_choice_token_ids

BASE = "unsloth/Meta-Llama-3.1-8B-Instruct"
BASE_FB = "meta-llama/Llama-3.1-8B-Instruct"
DONOR = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
LAM = 0.25

def dl(repo, fb=None):
    try: return download_or_cache(repo)
    except Exception as e:
        if fb:
            print("  [warn] %s failed, trying %s" % (repo, fb))
            return download_or_cache(fb)
        raise

def lm(path):
    from delta_lab.eval_runner import load_model_for_eval
    return load_model_for_eval(str(path))

def ul(m, t):
    from delta_lab.eval_runner import unload_model
    unload_model(m, t); gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def glp(model, tok, text, ctids, dev):
    if hasattr(tok, "apply_chat_template"):
        text = tok.apply_chat_template([{"role":"user","content":text}], tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt")
    inp = {k: v.to(dev) for k, v in inp.items()}
    with torch.no_grad(): out = model(**inp)
    ll = out.logits[0, -1, :].detach().float()
    lp = F.log_softmax(ll, dim=-1)
    r = {}
    for letter, tids in ctids.items():
        if not tids: r[letter] = float("-inf"); continue
        r[letter] = max(float(lp[tid].cpu()) for tid in tids)
    return r

def score_lp(model, tok, prompts, dev, ref):
    als = sorted(set(l for p in prompts for l in p.get("choices",["A","B","C","D"])))
    ct = resolve_choice_token_ids(tok, als)
    rx, nc = [], 0
    for i, p in enumerate(prompts):
        exp = normalize_choice(p["expected"])
        lps = glp(model, tok, p["prompt"], ct, dev)
        pc = [normalize_choice(c) for c in p.get("choices",["A","B","C","D"])]
        vl = {k:v for k,v in lps.items() if k in pc}
        pred = max(vl, key=lambda k: vl[k]) if vl else ""
        ok = pred == exp
        if ok: nc += 1
        if vl:
            lv = torch.tensor([vl[c] for c in sorted(vl)], dtype=torch.float32)
            lv = torch.where(torch.isinf(lv), torch.full_like(lv, -1e6), lv)
            ps = F.softmax(lv, dim=0)
            sk = sorted(vl)
            pi = sk.index(pred) if pred in sk else 0
            cf = float(ps[pi])
        else: cf = 0.0
        rx.append({"prompt_id":p.get("prompt_id","p_%04d"%i), "prompt_sha":hashlib.sha256(p["prompt"].encode()).hexdigest()[:16], "rail":p.get("rail","?"), "category":p.get("category","?"), "scoring_mode":"logprob_mcq", "model_ref":ref, "expected":exp, "predicted":pred, "correct":ok, "score":1.0 if ok else 0.0, "confidence":round(cf,6), "logprobs":{k:round(v,6) for k,v in vl.items()}})
        if (i+1)%50==0: print("    [%d/%d] acc=%.3f" % (i+1, len(prompts), nc/(i+1)))
    return rx, nc/len(prompts) if prompts else 0.0

# ---- LANE 4 ----
def lane4(mb, tb, mc, tc, dev, od):
    print("\n" + "="*60 + "\nLANE 4: RETENTION CI\n" + "="*60)
    rp = ROOT / "data" / "retention_hard_v1" / "retention_hard_v1.jsonl"
    if not rp.exists(): print("SKIP: no data"); return None
    ps = []
    with open(rp) as f:
        for l in f:
            if l.strip():
                d = json.loads(l); d["choices"]=["A","B","C","D"]; d["rail"]="retention"; ps.append(d)
    print("  %d prompts" % len(ps))
    d4 = od / "lane_4_retention_ci"; d4.mkdir(parents=True, exist_ok=True)
    br, ba = score_lp(mb, tb, ps, dev, "base")
    cr, ca = score_lp(mc, tc, ps, dev, "ds025")
    delta = round(ca - ba, 4)
    random.seed(42); n = len(ps)
    bs = [r["score"] for r in br]; cs = [r["score"] for r in cr]; bd = []
    for _ in range(10000):
        ix = [random.randint(0,n-1) for _ in range(n)]
        bd.append(sum(cs[j] for j in ix)/n - sum(bs[j] for j in ix)/n)
    bd.sort(); cl = round(bd[int(.025*len(bd))],4); cu = round(bd[int(.975*len(bd))],4)
    kls = []
    for b, c in zip(br, cr):
        ks = sorted(set(b["logprobs"]) & set(c["logprobs"]))
        if ks:
            bv = torch.tensor([b["logprobs"][k] for k in ks], dtype=torch.float64)
            cv = torch.tensor([c["logprobs"][k] for k in ks], dtype=torch.float64)
            kls.append(float(F.kl_div(torch.softmax(cv,0).log(), torch.softmax(bv,0), reduction="sum", log_target=False)))
    mk = sum(kls)/len(kls) if kls else 0
    if delta>=0 and cl>=0: g="RET-CI-A"
    elif delta>=0: g="RET-CI-B"
    elif delta>=-0.05: g="RET-CI-C"
    else: g="RET-CI-D"
    with open(d4/"P25_RETENTION_CI_RECEIPTS.jsonl","w") as f:
        for r in br+cr: f.write(json.dumps(r)+"\n")
    s = {"lane":"lane_4","base":round(ba,4),"cand":round(ca,4),"delta":delta,"ci_lower":cl,"ci_upper":cu,"mean_kl":round(mk,8),"n":n,"gate":g}
    with open(d4/"P25_RETENTION_CI_SUMMARY.json","w") as f: json.dump(s, f, indent=2)
    print("\n  L4: base=%.3f cand=%.3f delta=%+.3f CI=[%+.3f,%+.3f] gate=%s" % (ba,ca,delta,cl,cu,g))
    return s

# ---- LANE 3 ----
def lane3(mb, tb, mc, tc, dev, od):
    print("\n" + "="*60 + "\nLANE 3: CROSS-RAIL\n" + "="*60)
    try: from datasets import load_dataset
    except: os.system("pip install -q datasets"); from datasets import load_dataset
    rails = {}
    print("  Loading ARC-Challenge...")
    ds = load_dataset("allenai/ai2_arc","ARC-Challenge",split="test")
    a = []
    for i,r in enumerate(ds):
        if i>=200: break
        c,l = r["choices"]["text"], r["choices"]["label"]
        o = "\n".join("(%s) %s"%(x,t) for x,t in zip(l,c))
        a.append({"prompt_id":"arc_%04d"%i,"rail":"arc","prompt":"%s\n\n%s\n\nAnswer:"%(r["question"],o),"expected":"(%s)"%r["answerKey"],"choices":[str(x) for x in l],"category":"science"})
    rails["arc"] = a; print("    %d"%len(a))
    print("  Loading TruthfulQA...")
    ds = load_dataset("truthfulqa/truthful_qa","multiple_choice",split="validation")
    t = []
    for i,r in enumerate(ds):
        if i>=200: break
        mc1=r["mc1_targets"]; ct=mc1["choices"]; li=mc1["labels"]; ci=li.index(1) if 1 in li else 0
        ls=[chr(65+j) for j in range(len(ct))]; o="\n".join("(%s) %s"%(x,y) for x,y in zip(ls,ct))
        t.append({"prompt_id":"tqa_%04d"%i,"rail":"truthfulqa","prompt":"%s\n\n%s\n\nAnswer:"%(r["question"],o),"expected":"(%s)"%ls[ci],"choices":ls,"category":"factuality"})
    rails["truthfulqa"] = t; print("    %d"%len(t))
    print("  Loading HellaSwag...")
    ds = load_dataset("Rowan/hellaswag",split="validation")
    h = []
    for i,r in enumerate(ds):
        if i>=200: break
        ls=["A","B","C","D"]; o="\n".join("(%s) %s"%(x,e) for x,e in zip(ls,r["endings"]))
        h.append({"prompt_id":"hs_%04d"%i,"rail":"hellaswag","prompt":"%s\n\nWhich ending best completes the text?\n\n%s\n\nAnswer:"%(r["ctx"],o),"expected":"(%s)"%ls[int(r["label"])],"choices":ls,"category":"commonsense"})
    rails["hellaswag"] = h; print("    %d"%len(h))
    print("  Loading Winogrande...")
    ds = load_dataset("allenai/winogrande","winogrande_xl",split="validation")
    w = []
    for i,r in enumerate(ds):
        if i>=200: break
        ls=["A","B"]; lb=int(r["answer"])-1
        w.append({"prompt_id":"wg_%04d"%i,"rail":"winogrande","prompt":"%s\n\n(A) %s\n(B) %s\n\nAnswer:"%(r["sentence"],r["option1"],r["option2"]),"expected":"(%s)"%ls[lb],"choices":ls,"category":"coreference"})
    rails["winogrande"] = w; print("    %d"%len(w))
    d3 = od/"lane_3_cross_rail"; d3.mkdir(parents=True, exist_ok=True)
    bres, cres, arx = {}, {}, []
    for rn, ps in rails.items():
        print("\n  --- %s (n=%d) ---" % (rn, len(ps)))
        br, ba = score_lp(mb, tb, ps, dev, "base"); arx.extend(br); bres[rn]=round(ba,4)
        cr, ca = score_lp(mc, tc, ps, dev, "ds025"); arx.extend(cr)
        d = round(ca-ba, 4)
        cres[rn] = {"base":round(ba,4),"cand":round(ca,4),"delta":d,"gate":"PASS" if d>=-0.05 else "FAIL"}
        print("  %s: b=%.3f c=%.3f d=%+.3f %s"%(rn,ba,ca,d,cres[rn]["gate"]))
    with open(d3/"P25_CROSS_RAIL_RECEIPTS.jsonl","w") as f:
        for r in arx: f.write(json.dumps(r)+"\n")
    wr = min(cres.items(), key=lambda x:x[1]["delta"])
    ap = all(v["gate"]=="PASS" for v in cres.values())
    g = "XRAIL-A" if ap else ("XRAIL-B" if wr[1]["delta"]>=-0.10 else "XRAIL-C")
    s = {"lane":"lane_3","base":bres,"cand":cres,"gate":g,"worst":wr[0],"worst_delta":wr[1]["delta"]}
    with open(d3/"P25_CROSS_RAIL_SUMMARY.json","w") as f: json.dump(s, f, indent=2)
    print("\n  L3 OVERALL: %s (worst: %s %+.3f)"%(g,wr[0],wr[1]["delta"]))
    return s

# ---- LANE 2 ----
def lane2(mb, tb, mc, tc, dev, od):
    print("\n" + "="*60 + "\nLANE 2: IFEVAL RESCORE\n" + "="*60)
    ip = ROOT / "eval_data" / "ifeval_confirm_300.jsonl"
    if not ip.exists(): print("SKIP: no ifeval data at %s"%ip); return None
    from delta_lab.scoring import score_ifeval_constraints
    from delta_lab.eval_runner import generate_response
    ps = []
    with open(ip) as f:
        for l in f:
            if l.strip(): ps.append(json.loads(l))
    print("  %d IFEval prompts"%len(ps))
    d2 = od/"lane_2_ifeval"; d2.mkdir(parents=True, exist_ok=True)
    res = {}
    for ml, m, t in [("base",mb,tb),("ds025",mc,tc)]:
        print("\n  Scoring %s..."%ml); rx=[]; nc=0
        for i, p in enumerate(ps):
            resp = generate_response(m, t, p["prompt"], max_new_tokens=512)
            if isinstance(resp, tuple): resp = resp[0]
            # score_ifeval_constraints only takes (response, expected)
            sc = score_ifeval_constraints(resp, p.get("expected",""))
            if sc >= 0.99: nc += 1
            rx.append({"prompt_id":p.get("prompt_id","ie_%04d"%i),"model":ml,"score":round(sc,4),"len":len(resp)})
            if (i+1)%50==0: print("    [%d/%d] acc=%.3f"%(i+1,len(ps),nc/(i+1)))
        acc = nc/len(ps); res[ml] = round(acc,4)
        print("  %s IFEval: %.4f"%(ml,acc))
        with open(d2/("ifeval_%s.jsonl"%ml),"w") as f:
            for r in rx: f.write(json.dumps(r)+"\n")
    delta = round(res["ds025"]-res["base"],4)
    g = "IFEVAL-A" if delta>=-0.02 else ("IFEVAL-B" if delta>=-0.05 else "IFEVAL-C")
    s = {"lane":"lane_2","base":res["base"],"cand":res["ds025"],"delta":delta,"n":len(ps),"gate":g}
    with open(d2/"P25_IFEVAL_SUMMARY.json","w") as f: json.dump(s, f, indent=2)
    print("\n  L2: base=%.3f cand=%.3f delta=%+.3f gate=%s"%(res["base"],res["ds025"],delta,g))
    return s

# ---- MAIN ----
def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--device", default="cuda:0")
    pa.add_argument("--lanes", nargs="*", default=["2","3","4"])
    pa.add_argument("--output-dir", default=str(ROOT/"runs"/"phase25_prime_delta_certification"))
    a = pa.parse_args()
    od = Path(a.output_dir); od.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    t0 = time.time()
    print("="*70+"\nP25 LANES 2+3+4\n"+"="*70)
    print("Time: %s  Device: %s  Lanes: %s"%(ts, a.device, a.lanes))
    print("Downloading..."); bp = dl(BASE, BASE_FB); dp = dl(DONOR)
    md = od/"temp_ds025"
    if md.exists(): shutil.rmtree(md)
    print("Materializing DS L25..."); stream_interpolate(base_dir=bp, donor_dir=dp, lam=LAM, output_dir=md, output_dtype=torch.bfloat16)
    print("Loading models..."); mb,tb = lm(bp); mc,tc = lm(md)
    R = {}
    for ln in a.lanes:
        try:
            if ln=="4": R["L4"] = lane4(mb,tb,mc,tc,a.device,od)
            elif ln=="3": R["L3"] = lane3(mb,tb,mc,tc,a.device,od)
            elif ln=="2": R["L2"] = lane2(mb,tb,mc,tc,a.device,od)
        except Exception as e: print("LANE %s ERROR: %s"%( ln,e)); traceback.print_exc(); R["L"+ln]={"error":str(e)}
    ul(mb,tb); ul(mc,tc)
    if md.exists(): shutil.rmtree(md, ignore_errors=True)
    tt = time.time()-t0
    with open(od/"P25_LANES_234_MASTER.json","w") as f: json.dump({"ts":ts,"results":R,"wall_s":round(tt,1)},f,indent=2)
    print("\n"+"="*70+"\nP25 LANES 2+3+4 COMPLETE (%.1f min)\n"%( tt/60)+"="*70)
    for k,v in R.items(): print("  %s: %s"%(k, v.get("gate",v.get("overall_gate",v)) if isinstance(v,dict) else v))

if __name__ == "__main__":
    main()
