#!/usr/bin/env python3
"""Strict validation for offline MLX-LM datasets and audit sidecars."""
import argparse,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from build_dataset import ASSISTANT_KEYS,ALLOWED_ACTIONS,SCHEMA_VERSION,epoch,forbidden
def validate(data_dir,strict=False):
 d=Path(data_dir); errors=[]; rows={}; metas={}; ids={}
 for name in ("train","valid","test"):
  p=d/f"{name}.jsonl"; mp=d/f"{name}.metadata.jsonl"; rows[name]=[]; metas[name]=[]
  if not p.exists(): errors.append(f"missing {p}"); continue
  if p.stat().st_size == 0: errors.append(f"empty {p}")
  if not mp.exists(): errors.append(f"missing {mp}")
  for n,line in enumerate(p.open(),1):
   try:
    x=json.loads(line); msgs=x["messages"]
    if [m.get("role") for m in msgs]!=["system","user","assistant"]: errors.append(f"{p}:{n}: roles")
    ans=json.loads(msgs[2]["content"])
    if set(ans)!=set(ASSISTANT_KEYS): errors.append(f"{p}:{n}: assistant keys")
    if ans.get("action") not in ALLOWED_ACTIONS: errors.append(f"{p}:{n}: action")
    for k in ASSISTANT_KEYS[1:4]:
     if not isinstance(ans.get(k),(int,float)) or not math.isfinite(ans[k]) or not 0<=ans[k]<=100: errors.append(f"{p}:{n}: numeric {k}")
    if forbidden(x): errors.append(f"{p}:{n}: forbidden field")
    rows[name].append(x)
   except Exception as e: errors.append(f"{p}:{n}: invalid record: {e}")
  if mp.exists():
   for n,line in enumerate(mp.open(),1):
    try: metas[name].append(json.loads(line))
    except Exception as e: errors.append(f"{mp}:{n}: {e}")
  if len(rows[name])!=len(metas[name]): errors.append(f"{name}: metadata alignment")
  decision_times=[]
  for m in metas[name]:
   if m.get("example_id") in ids: errors.append("duplicate example_id")
   ids[m.get("example_id")]=name
   try: epoch(m["decision_at"]); epoch(m["feature_event_at"]); epoch(m["feature_available_at"])
   except Exception as e: errors.append(f"{name}: bad metadata timestamp: {e}")
   if epoch(m.get("feature_event_at"))>epoch(m.get("feature_available_at")) or epoch(m.get("feature_available_at"))>epoch(m.get("decision_at")): errors.append(f"{name}: JEPA availability invariant")
   decision_times.append(epoch(m.get("decision_at")))
  if decision_times != sorted(decision_times): errors.append(f"{name}: metadata not chronological")
 for left,right in (("train","valid"),("valid","test"),("train","test")):
  overlap={m.get("episode_id") for m in metas[left]}&{m.get("episode_id") for m in metas[right]}
  if overlap: errors.append(f"episode overlap: {left}/{right}")
 man=d/"manifest.json"
 if not man.exists(): errors.append("missing manifest.json")
 else:
  try:
   m=json.loads(man.read_text())
   if m.get("schema")!=SCHEMA_VERSION: errors.append("manifest schema mismatch")
   for name in rows:
    if m.get("counts",{}).get(name)!=len(rows[name]): errors.append(f"manifest count mismatch: {name}")
    if (d/f"{name}.jsonl").exists() and m.get("output_sha256",{}).get(name)!=hashlib.sha256((d/f"{name}.jsonl").read_bytes()).hexdigest(): errors.append(f"output hash mismatch: {name}")
    if (d/f"{name}.metadata.jsonl").exists() and m.get("metadata_sha256",{}).get(name)!=hashlib.sha256((d/f"{name}.metadata.jsonl").read_bytes()).hexdigest(): errors.append(f"metadata hash mismatch: {name}")
  except Exception as e: errors.append(f"invalid manifest: {e}")
 if errors and strict: raise ValueError("; ".join(errors))
 return errors
def main():
 p=argparse.ArgumentParser(); p.add_argument("--data-dir",required=True); p.add_argument("--strict",action="store_true"); a=p.parse_args(); e=validate(a.data_dir,a.strict); print(json.dumps({"valid":not e,"errors":e},indent=2)); raise SystemExit(bool(e))
if __name__=="__main__": main()
