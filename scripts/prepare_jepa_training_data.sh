#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CARGO_NET_OFFLINE=true
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
BARS=""; RESEARCH=""; REPORT=""; LABELS=""; REFINEMENTS=""; LATENTS=""; OUT=""; DRY=0; SKIP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bars-snapshot) BARS="$2"; shift 2 ;;
    --research-dir) RESEARCH="$2"; shift 2 ;;
    --report) REPORT="$2"; shift 2 ;;
    --labels) LABELS="$2"; shift 2 ;;
    --refinements) REFINEMENTS="$2"; shift 2 ;;
    --latents) LATENTS="$2"; shift 2 ;;
    --output-dir) OUT="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --skip-export) SKIP=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$OUT" && -n "$LATENTS" ]] || { echo "--latents and --output-dir are required" >&2; exit 2; }
[[ -n "$LABELS" || "$SKIP" == 1 ]] || { echo "standalone mode requires a pre-exported offline labels file via --labels" >&2; exit 2; }
[[ -r "$LABELS" && -r "$LATENTS" ]] || { echo "explicit labels and readable neural latents are required" >&2; exit 2; }
if [[ -z "$REFINEMENTS" ]]; then REFINEMENTS="${LABELS}.refinements.json"; fi
[[ -r "$REFINEMENTS" ]] || { echo "refined profitable-candidate artifact is required before training: $REFINEMENTS" >&2; exit 2; }
RISK_TARGETS="$(mktemp -d)/risk-targets.jsonl"
trap 'rm -f "$RISK_TARGETS"' EXIT
"$PYTHON" "$ROOT/scripts/prepare_risk_targets.py" --input "$REFINEMENTS" --output "$RISK_TARGETS" >/dev/null
"$PYTHON" - "$ROOT" "$LATENTS" "$LABELS" "$OUT" "$BARS" "$DRY" "$RISK_TARGETS" "$REFINEMENTS" <<'PY'
import hashlib,json,math,sqlite3,subprocess,sys,tempfile
from datetime import datetime
from pathlib import Path
root,latent_path,label_path,out,bars,dry,risk_targets_path,refinements_path=sys.argv[1:]
dry = dry == "1"
def read(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
lat,lab=read(latent_path),read(label_path)
if not lat or not lab: raise SystemExit("empty labels or latents")
def bad(x):
 if isinstance(x,dict): return any(bad(k) or bad(v) for k,v in x.items())
 if isinstance(x,list): return any(bad(v) for v in x)
 return isinstance(x,str) and any(s in x.lower() for s in ("paper","live","order_id","exchange_order"))
if any(bad(x) for x in lat+lab): raise SystemExit("paper/live/order content rejected")
def epoch(x):
 if isinstance(x,bool) or x is None: raise ValueError("missing or invalid timestamp")
 if isinstance(x,(int,float)):
  value=float(x)
  if not math.isfinite(value): raise ValueError("timestamp must be finite")
  return value
 if isinstance(x,str):
  try:
   value=float(x)
   if math.isfinite(value): return value
  except ValueError: pass
  parsed=datetime.fromisoformat(x.replace("Z","+00:00"))
  if parsed.tzinfo is None: raise ValueError("timestamp must include timezone")
  return parsed.timestamp()
 raise ValueError("invalid timestamp")
def key(x):
 return (x.get("symbol","BTCUSDT"),x.get("venue","BYBIT"),x.get("timeframe","4m"),epoch(x.get("decision_ts",x.get("decision_at"))))
lk={key(x):x for x in lat}; yk={key(x):x for x in lab}
if len(lk)!=len(lat) or len(yk)!=len(lab): raise SystemExit("duplicate decision key")
# The neural exporter may include warmup/unscored windows. Restrict the final
# supervised set to the exact decisions emitted by the causal BYBIT replay,
# then assign chronological 70/15/15 membership from those decisions. This
# prevents warmup rows from becoming accidental training examples.
ordered=sorted(yk, key=lambda k: k[3] if isinstance(k[3], (int,float)) else epoch(k[3]))
n=len(ordered); cut_train=(max(1,int(n*.70)) if n else 0); cut_valid=min(n, cut_train + (max(1,int(n*.15)) if n > 1 else 0))
split_by_key={k:("train" if i<cut_train else "valid" if i<cut_valid else "test") for i,k in enumerate(ordered)}
if set(yk)-set(lk): raise SystemExit(f"missing neural latent coverage: {len(set(yk)-set(lk))}")
lat=[dict(lk[k], split=split_by_key[k]) for k in ordered]
lk={key(x):x for x in lat}
refinement_bytes=Path(refinements_path).read_bytes()
risk_target_bytes=Path(risk_targets_path).read_bytes()
risk_targets=read(risk_targets_path)
if not risk_targets: raise SystemExit("empty risk-target artifact")
for target in risk_targets:
 if target.get("objective_metadata",{}).get("schema") != "trading-mlx.risk-targets.v1":
  raise SystemExit("invalid risk-target provenance")
refinements_sha256=hashlib.sha256(refinement_bytes).hexdigest()
risk_targets_sha256=hashlib.sha256(risk_target_bytes).hexdigest()
for x in lab:
 if x.get("schema_version")!="bybit-trading-mlx-decision-v1" or not isinstance(x.get("label"),dict): raise SystemExit("labels must be Bybit v5 per-decision records")
 if set(("action","size_pct","stop_loss_pct","take_profit_pct","rationale"))-set(x["label"]): raise SystemExit("incomplete explicit label")
 if x["label"]["action"] not in {"LONG","SHORT","HOLD"}: raise SystemExit("invalid action")
if bars:
 p=Path(bars)
 if p.name!="bars.sqlite3" or not p.is_file() or any(s in str(p).lower() for s in ("state.sqlite3","paper","live")): raise SystemExit("invalid snapshot")
 db=sqlite3.connect(f"file:{p}?mode=ro",uri=True); tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
 if "bars" not in tables or "state" in tables: raise SystemExit("snapshot lacks safe bars table")
 db.close()
with tempfile.TemporaryDirectory() as td:
 aligned=Path(td)/"aligned_latents.jsonl"
 aligned.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in lat))
 joined=subprocess.run([sys.executable,str(Path(root)/"scripts/integrate_jepa_labels.py"),"--latents",str(aligned),"--labels",label_path,"--output-dir",td],capture_output=True,text=True)
 if joined.returncode:
  raise SystemExit(joined.stderr or joined.stdout or "JEPA label integration failed")
 for split in ("train","valid","test"):
  mp=Path(td)/f"{split}.metadata.jsonl"; rows=[]
  for line in mp.read_text().splitlines():
   m=json.loads(line); t=m["decision_at"]
   candidates=[x for x in lab if key(x)==(m["symbol"],m["venue"],m["timeframe"],epoch(t))]
   if len(candidates)!=1: raise SystemExit("cannot uniquely attribute joined row to label source")
   src=candidates[0]
   z=lk[key(src)]; prov=src.get("provenance",{})
   m.update({"episode_id":src.get("episode_id",f"{m['symbol']}-{m['timeframe']}-{t}"),"feature_event_at":z.get("event_at",z.get("available_at",t)),"feature_available_at":z.get("available_at",z.get("available_ts",t)),"label_horizon_end":src.get("label_horizon_end_ts",src.get("label_horizon_end")),"source_record_hash":hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest(),"exporter_schema":src["schema_version"],"causal_provenance":prov})
   rows.append(m)
  mp.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in rows))
 man={"schema":"trading-mlx.dataset.v2","counts":{},"output_sha256":{},"metadata_sha256":{},"phase":"2.75","strict_bybit_per_decision":True,"refinement_provenance":{"schema":"trading-mlx.custom-refinement.v1","sha256":refinements_sha256,"candidate_count":len(risk_targets),"risk_targets_schema":"trading-mlx.risk-targets.v1","risk_targets_sha256":risk_targets_sha256,"risk_lambda":risk_targets[0].get("objective_metadata",{}).get("risk_lambda")}}
 for split in ("train","valid","test"):
  op=Path(td)/f"{split}.jsonl"; mp=Path(td)/f"{split}.metadata.jsonl"; man["counts"][split]=sum(1 for _ in op.open()); man["output_sha256"][split]=hashlib.sha256(op.read_bytes()).hexdigest(); man["metadata_sha256"][split]=hashlib.sha256(mp.read_bytes()).hexdigest()
 (Path(td)/"manifest.json").write_text(json.dumps(man,indent=2)+"\n")
 if dry: print(json.dumps({"dry_run":True,"counts":man["counts"]})); raise SystemExit(0)
 Path(out).mkdir(parents=True,exist_ok=True)
 for p in Path(td).glob("*"): p.replace(Path(out)/p.name)
subprocess.run([sys.executable,str(Path(root)/"scripts/validate_dataset.py"),"--data-dir",out,"--strict"],check=True)
PY
