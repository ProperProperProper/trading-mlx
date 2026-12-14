#!/usr/bin/env python3
"""Deterministic historical replay; never connects to a venue."""
import argparse,json
from pathlib import Path
def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--decisions",required=True); p.add_argument("--bars",required=True); p.add_argument("--output",required=True); p.add_argument("--fee-bps",type=float,required=True); p.add_argument("--slippage-bps",type=float,required=True); p.add_argument("--funding-bps",type=float,required=True); p.add_argument("--initial-equity",type=float,default=1.0); a=p.parse_args()
    if min(a.fee_bps,a.slippage_bps,a.funding_bps)<0 or a.initial_equity<=0: raise SystemExit("costs must be non-negative and equity positive")
    ds,bs=rows(a.decisions),rows(a.bars)
    if not ds or not bs: raise SystemExit("decisions and historical bars are required")
    equity=a.initial_equity; cost=(2*a.fee_bps+2*a.slippage_bps+a.funding_bps)/10000; trades=[]
    for i,d in enumerate(ds):
        if d.get("action") not in {"LONG","SHORT","HOLD"}: raise SystemExit("invalid decision action")
        if d["action"]=="HOLD": continue
        if i>=len(bs) or not all(k in bs[i] for k in ("entry","exit")): raise SystemExit("bars require entry and exit prices")
        entry,exit=float(bs[i]["entry"]),float(bs[i]["exit"])
        if entry<=0 or exit<=0: raise SystemExit("bar prices must be positive")
        gross=(exit/entry-1)*(1 if d["action"]=="LONG" else -1)*float(d["size_pct"])/100; net=gross-cost; equity*=1+net
        trades.append({"index":i,"action":d["action"],"gross_return":gross,"net_return":net,"equity":equity})
    result={"initial_equity":a.initial_equity,"final_equity":equity,"total_return":equity/a.initial_equity-1,"trade_count":len(trades),"costs":{"fee_bps":a.fee_bps,"slippage_bps":a.slippage_bps,"funding_bps":a.funding_bps},"trades":trades,"offline_only":True}
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps({k:result[k] for k in ("final_equity","total_return","trade_count")},indent=2))
if __name__=="__main__": main()
