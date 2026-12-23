#!/usr/bin/env python3
"""Build a deterministic, point-in-time JEPA dataset for offline MLX-LM training."""
from __future__ import annotations
import argparse, hashlib, json, random, math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION="trading-mlx.dataset.v2"
SYSTEM="You are a disciplined BTC perpetuals trading assistant. Output structured JSON with action, size_pct, stop_loss_pct, take_profit_pct, and rationale."
ASSISTANT_KEYS=("action","size_pct","stop_loss_pct","take_profit_pct","rationale")
ALLOWED_ACTIONS={"LONG","SHORT","HOLD"}
JEPA_ALLOWLIST={"latent_vector","latent_summary","regime","regime_confidence","predicted_drift","latent_momentum"}
FORBIDDEN={"paper","paper_trading","paper-trade","live","live_trading","exchange_order","order_id"}

def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: yield n,json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
def epoch(value:Any)->float:
    if isinstance(value,(int,float)) and not isinstance(value,bool):
        result=float(value)
        if not math.isfinite(result): raise ValueError(f"non-finite timestamp rejected: {value}")
        return result
    if isinstance(value,str):
        try:
            result=float(value.strip())
            if math.isfinite(result): return result
        except ValueError: pass
    d=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if d.tzinfo is None: raise ValueError(f"naive timestamp rejected: {value}")
    result=d.timestamp()
    if not math.isfinite(result): raise ValueError(f"non-finite timestamp rejected: {value}")
    return result
def iso(t): return datetime.fromtimestamp(t,timezone.utc).isoformat().replace("+00:00","Z")
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False)
def forbidden(v,key=""):
    k=key.lower().replace("-","_")
    if any(x in k for x in FORBIDDEN): return True
    if isinstance(v,dict): return any(forbidden(x,str(y)) for y,x in v.items())
    if isinstance(v,list): return any(forbidden(x,key) for x in v)
    return isinstance(v,str) and v.lower() in FORBIDDEN
def get(d,*names):
    for n in names:
        if n in d:return d[n]
    return None
def number(v,name):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not 0<=float(v)<=100 or not (float(v)==float(v)) or float(v) in (float("inf"),float("-inf")): raise ValueError(f"invalid {name}")
    return v

def build(args):
    bt,jf,out=Path(args.backtest_input),Path(args.jepa_input),Path(args.output_dir)
    if forbidden(str(bt)) or forbidden(str(jf)): raise ValueError("paper/live-trading input path rejected")
    rej,features,dupes=Counter(),{},set()
    for _,f in load_jsonl(jf):
        if forbidden(f): rej["paper_or_live_field"]+=1; continue
        try:
            av=get(f,"available_at","feature_timestamp"); ev=get(f,"event_at","timestamp","feature_timestamp")
            if av is None or ev is None: raise ValueError("missing_feature_timestamp")
            av,ev=epoch(av),epoch(ev)
            if ev>av: raise ValueError("event_at_after_available_at")
            key=(get(f,"symbol") or "BTCUSDT",get(f,"venue") or "offline",get(f,"timeframe") or "1h",av)
            if key in features: dupes.add(key)
            features[key]=(f,ev,av)
        except (ValueError,TypeError) as e: rej[str(e)]+=1
    for k in dupes: features.pop(k,None)
    rej["duplicate_feature_key"]+=len(dupes)
    rows=[]; seen=set()
    for _,ep in load_jsonl(bt):
        if forbidden(ep): rej["paper_or_live_field"]+=1; continue
        try:
            raw=get(ep,"decision_at","decision_timestamp","decision_time","timestamp")
            if raw is None: raise ValueError("missing_decision_timestamp")
            t=epoch(raw); symbol=get(ep,"symbol") or "BTCUSDT"; venue=get(ep,"venue") or "offline"; timeframe=get(ep,"timeframe") or "1h"; eid=get(ep,"episode_id")
            if not eid: raise ValueError("missing_episode_id")
            if eid in seen: raise ValueError("duplicate_episode_id")
            seen.add(eid)
            candidates=[(a,x) for (s,v,tf,a),x in features.items() if (s,v,tf)==(symbol,venue,timeframe) and a<=t]
            if not candidates: raise ValueError("missing_or_future_feature")
            av,(feat,ev,av)=max(candidates,key=lambda x:x[0]); label=ep.get("label",ep); action=get(label,"action","label_action")
            if action not in ALLOWED_ACTIONS: raise ValueError("invalid_action")
            size=number(get(label,"size_pct","position_size_pct"),"size_pct"); sl=number(get(label,"stop_loss_pct"),"stop_loss_pct"); tp=number(get(label,"take_profit_pct"),"take_profit_pct")
            horizon=get(ep,"label_horizon_end","horizon_end")
            if horizon is not None and epoch(horizon)<=t: raise ValueError("invalid_label_horizon")
            allowed=JEPA_ALLOWLIST|{"event_at","available_at","timestamp","feature_timestamp","symbol","venue","timeframe","feature_set_id","encoder_id","encoder_revision","schema_version"}
            unknown=set(feat)-allowed
            if unknown: raise ValueError("unknown_jepa_fields:"+",".join(sorted(unknown)))
            latent={k:feat[k] for k in JEPA_ALLOWLIST if k in feat}; market=get(ep,"market","state") or {}; rationale=get(label,"rationale") or "Historical offline action using point-in-time JEPA state."
            answer={"action":action,"size_pct":size,"stop_loss_pct":sl,"take_profit_pct":tp,"rationale":rationale}; user="Market State:\n"+canonical(market)+"\n\nJEPA Latent Summary:\n"+canonical(latent)
            chat={"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":user},{"role":"assistant","content":canonical(answer)}]}; eid2=hashlib.sha256(canonical({"episode_id":eid,"feature_available_at":av,"feature_event_at":ev}).encode()).hexdigest()
            meta={"example_id":eid2,"episode_id":eid,"decision_at":iso(t),"label_horizon_end":iso(epoch(horizon)) if horizon is not None else None,"symbol":symbol,"venue":venue,"timeframe":timeframe,"regime":feat.get("regime","unknown"),"feature_event_at":iso(ev),"feature_available_at":iso(av),"feature_age_seconds":t-av,"feature_set_id":feat.get("feature_set_id"),"encoder_id":feat.get("encoder_id"),"source_record_hash":hashlib.sha256(canonical(ep).encode()).hexdigest()}
            rows.append((t,eid,chat,meta))
        except (ValueError,TypeError) as e: rej[str(e)]+=1
    rows.sort(key=lambda x:(x[0],x[1])); n=len(rows); a=n*70//100; b=a+n*15//100; splits={"train":rows[:a],"valid":rows[a:b],"test":rows[b:]}; natural=Counter(x[3]["regime"] for x in splits["train"])
    if getattr(args,"balance",True) and natural:
        cap=min(natural.values()); groups={k:[] for k in natural}
        for x in splits["train"]: groups[x[3]["regime"]].append(x)
        splits["train"]=[x for k in sorted(groups) for x in sorted(groups[k],key=lambda z:z[1])[:cap]]; splits["train"].sort(key=lambda x:(x[0],x[1]))
    out.mkdir(parents=True,exist_ok=True)
    for name,items in splits.items():
        (out/f"{name}.jsonl").write_text("".join(json.dumps(x[2],ensure_ascii=False)+"\n" for x in items)); (out/f"{name}.metadata.jsonl").write_text("".join(json.dumps(x[3],ensure_ascii=False)+"\n" for x in items))
    def bounds(items): return {"start":iso(items[0][0]),"end":iso(items[-1][0])} if items else {"start":None,"end":None}
    m={"schema":SCHEMA_VERSION,"seed":args.seed,"builder":"dataset-hardening-v2","source":{"backtest":str(bt),"jepa":str(jf),"backtest_sha256":sha(bt),"jepa_sha256":sha(jf)},"counts":{k:len(v) for k,v in splits.items()},"boundaries":{k:bounds(v) for k,v in splits.items()},"regime_counts":{k:dict(Counter(x[3]["regime"] for x in v)) for k,v in splits.items()},"natural_training_regime_counts":dict(natural),"training_sampling_policy":"deterministic per-regime downsample to minority count" if getattr(args,"balance",True) else "none","rejections":dict(rej),"total_input_episodes":len(seen),"forbidden_scope":"paper/live trading rejected","output_sha256":{},"metadata_sha256":{}}
    for name in splits: m["output_sha256"][name]=sha(out/f"{name}.jsonl"); m["metadata_sha256"][name]=sha(out/f"{name}.metadata.jsonl")
    (out/"manifest.json").write_text(json.dumps(m,indent=2,sort_keys=True)+"\n"); return m
def main():
    p=argparse.ArgumentParser(); p.add_argument("--backtest-input",required=True); p.add_argument("--jepa-input",required=True); p.add_argument("--output-dir",required=True); p.add_argument("--seed",type=int,default=42); p.add_argument("--balance-regimes",dest="balance",action="store_true"); p.add_argument("--no-balance-regimes",dest="balance",action="store_false"); p.set_defaults(balance=True)
    try: print(json.dumps(build(p.parse_args()),indent=2))
    except (ValueError,OSError) as e: p.error(str(e))
if __name__=="__main__": main()
