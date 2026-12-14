#!/usr/bin/env python3
"""Strict, deterministic, offline validation of held-out model outputs."""
import argparse, hashlib, json, math
from pathlib import Path
REQUIRED={"action","size_pct","stop_loss_pct","take_profit_pct","rationale"}; ACTIONS={"LONG","SHORT","HOLD"}
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def decision(x):
    if isinstance(x,str): x=json.loads(x)
    if isinstance(x,dict) and "messages" in x: x=json.loads(x["messages"][-1]["content"])
    if not isinstance(x,dict) or set(x)!=REQUIRED: raise ValueError("output schema must contain exactly required fields")
    if x["action"] not in ACTIONS: raise ValueError("invalid action")
    for k in REQUIRED-{"action","rationale"}:
        if not isinstance(x[k],(int,float)) or isinstance(x[k],bool) or not math.isfinite(x[k]): raise ValueError(f"invalid numeric field: {k}")
        if x[k] < 0 or x[k] > 100: raise ValueError(f"numeric field out of range: {k}")
    if x["action"]=="HOLD" and x["size_pct"]!=0: raise ValueError("HOLD must have zero size")
    return x
def main():
    p=argparse.ArgumentParser(); p.add_argument("--test-input",required=True); p.add_argument("--outputs",required=True); p.add_argument("--artifact-dir",required=True); p.add_argument("--model"); p.add_argument("--seed",type=int,default=42); p.add_argument("--max-tokens",type=int,default=256); a=p.parse_args()
    test,out=Path(a.test_input),Path(a.outputs)
    if not test.is_file() or not out.is_file(): raise SystemExit("held-out input/output unavailable; evaluation is offline")
    ins=[x for x in test.read_text().splitlines() if x.strip()]; outs=[x for x in out.read_text().splitlines() if x.strip()]
    if len(ins)!=len(outs): raise SystemExit(f"output count {len(outs)} does not match test count {len(ins)}")
    try: parsed=[decision(x) for x in outs]
    except (ValueError,json.JSONDecodeError) as e: raise SystemExit(f"strict output validation failed: {e}")
    art=Path(a.artifact_dir); art.mkdir(parents=True,exist_ok=True)
    (art/"parsed_decisions.jsonl").write_text("\n".join(json.dumps(x,separators=(",",":")) for x in parsed)+"\n")
    m={"kind":"offline_evaluation","seed":a.seed,"temperature":0,"max_tokens":a.max_tokens,"test_sha256":digest(test),"outputs_sha256":digest(out),"records":len(parsed),"valid_outputs":len(parsed),"model":a.model,"no_live_or_paper_trading":True}
    (art/"manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n"); print(json.dumps(m,indent=2))
if __name__=="__main__": main()
