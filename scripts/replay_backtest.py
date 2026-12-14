#!/usr/bin/env python3
"""Deterministic historical replay; never connects to a venue."""
import argparse,json,math
from datetime import datetime, timezone
from pathlib import Path
def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def key(row):
    value = row.get("decision_ts", row.get("timestamp", row.get("ts")))
    if value is None: raise ValueError("every decision and bar must have a timestamp")
    if isinstance(value, bool): raise ValueError("boolean timestamp")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)): raise ValueError("timestamp must be finite")
        timestamp = float(value)
    elif isinstance(value, str):
        try: timestamp = float(value.strip())
        except ValueError:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is None: raise ValueError("timestamp must include timezone")
            timestamp = parsed.astimezone(timezone.utc).timestamp()
        if not math.isfinite(timestamp): raise ValueError("timestamp must be finite")
    else: raise ValueError("invalid timestamp")
    return (row.get("symbol", "BTCUSDT"), row.get("venue", "BYBIT"), row.get("timeframe", "4m"), timestamp)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--decisions",required=True); p.add_argument("--bars",required=True); p.add_argument("--output",required=True); p.add_argument("--fee-bps",type=float,required=True); p.add_argument("--slippage-bps",type=float,required=True); p.add_argument("--funding-bps",type=float,required=True); p.add_argument("--initial-equity",type=float,default=1.0); a=p.parse_args()
    if min(a.fee_bps,a.slippage_bps,a.funding_bps)<0 or a.initial_equity<=0: raise SystemExit("costs must be non-negative and equity positive")
    ds,bs=rows(a.decisions),rows(a.bars)
    if not ds or not bs: raise SystemExit("decisions and historical bars are required")
    try:
        bar_map = {key(b): b for b in bs}
        if len(bar_map) != len(bs): raise ValueError("duplicate historical bar timestamp")
        decision_keys = [key(d) for d in ds]
        if len(set(decision_keys)) != len(decision_keys): raise ValueError("duplicate decision timestamp")
        missing = [item[-1] for item in decision_keys if item not in bar_map]
        if missing: raise ValueError(f"no historical bar for decision timestamp: {missing[0]}")
    except ValueError as error:
        raise SystemExit(str(error))
    equity=a.initial_equity; cost=(2*a.fee_bps+2*a.slippage_bps+a.funding_bps)/10000; trades=[]
    for i,(d, decision_key) in enumerate(zip(ds, decision_keys)):
        if d.get("action") not in {"LONG","SHORT","HOLD"}: raise SystemExit("invalid decision action")
        if d["action"]=="HOLD": continue
        size = d.get("size_pct")
        if isinstance(size, bool) or not isinstance(size, (int, float)) or not math.isfinite(size) or not 0 <= size <= 100:
            raise SystemExit("non-HOLD decisions require finite size_pct between 0 and 100")
        bar = bar_map[decision_key]
        if not all(k in bar for k in ("entry","exit")): raise SystemExit("bars require entry and exit prices")
        entry,exit=float(bar["entry"]),float(bar["exit"])
        if not math.isfinite(entry) or not math.isfinite(exit) or entry<=0 or exit<=0: raise SystemExit("bar prices must be finite and positive")
        gross=(exit/entry-1)*(1 if d["action"]=="LONG" else -1)*float(size)/100; net=gross-cost; equity*=1+net
        trades.append({"index":i,"timestamp":decision_key[-1],"action":d["action"],"gross_return":gross,"net_return":net,"equity":equity})
    result={"initial_equity":a.initial_equity,"final_equity":equity,"total_return":equity/a.initial_equity-1,"trade_count":len(trades),"costs":{"fee_bps":a.fee_bps,"slippage_bps":a.slippage_bps,"funding_bps":a.funding_bps},"trades":trades,"offline_only":True}
    Path(a.output).write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps({k:result[k] for k in ("final_equity","total_return","trade_count")},indent=2))
if __name__=="__main__": main()
