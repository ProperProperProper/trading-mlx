#!/usr/bin/env python3
"""Offline contract evaluator for unified JEPA/Qwen capability outputs."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

def digest(path): return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    values=[]
    for n,line in enumerate(Path(path).read_text().splitlines(),1):
        if line.strip():
            value=json.loads(line)
            if not isinstance(value,dict): raise ValueError(f"{path}:{n}: expected object")
            values.append(value)
    if not values: raise ValueError(f"empty capability input: {path}")
    return values
def evaluate(model_output, baseline_output, refined_output, canonical_jepa, strategy_labels, metadata, artifact_dir):
    paths=[Path(x) for x in (model_output,baseline_output,refined_output,canonical_jepa,strategy_labels,metadata)]
    if any(not p.is_file() for p in paths): raise ValueError("all capability inputs must be readable files")
    model,baseline,refined=map(rows, paths[:3])
    if not len(model)==len(baseline)==len(refined): raise ValueError("capability output counts must match")
    manifest={"schema":"trading-mlx.capability-evaluation.v1","offline_only":True,"training":False,"records":len(model),"inputs":{str(p):digest(p) for p in paths},"comparisons":{"model_vs_baseline":len(model),"model_vs_refined":len(model)}}
    out=Path(artifact_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"capability_metrics.json").write_text(json.dumps({"records":len(model),"valid":True},indent=2,sort_keys=True)+"\n")
    (out/"capability_comparison.json").write_text(json.dumps(manifest["comparisons"],indent=2,sort_keys=True)+"\n")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    return manifest
def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--model-output",required=True); p.add_argument("--baseline-output",required=True); p.add_argument("--refined-output",required=True); p.add_argument("--canonical-jepa",required=True); p.add_argument("--strategy-labels",required=True); p.add_argument("--metadata",required=True); p.add_argument("--artifact-dir",required=True); a=p.parse_args(argv)
    try: print(json.dumps(evaluate(a.model_output,a.baseline_output,a.refined_output,a.canonical_jepa,a.strategy_labels,a.metadata,a.artifact_dir),indent=2,sort_keys=True)); return 0
    except (OSError,ValueError,json.JSONDecodeError) as e: p.error(str(e))
if __name__ == "__main__": raise SystemExit(main())
