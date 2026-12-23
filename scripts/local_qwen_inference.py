#!/usr/bin/env python3
"""Deterministic, offline Qwen/MLX generation over prepared chat JSONL."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, tempfile
from pathlib import Path
from offline_env import offline_environment
from mlx_tools import resolve_executable, validate_executable

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_write(path, text):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); fd,tmp=tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd,"w") as handle: handle.write(text); handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp,path)
    except BaseException:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
        raise
def infer(model, inputs, outputs, generator=None, max_tokens=256):
    model, inputs, outputs = map(Path, (model, inputs, outputs))
    if not model.exists() or not inputs.is_file(): raise ValueError("model and input JSONL are required")
    if max_tokens < 1 or outputs.exists(): raise ValueError("max_tokens must be positive and output must not already exist")
    rows=[json.loads(x) for x in inputs.read_text().splitlines() if x.strip()]
    if not rows: raise ValueError("input JSONL is empty")
    executable = str(validate_executable(generator, label="MLX generator")) if generator else resolve_executable("MLX_GENERATE_BIN", "mlx_lm.generate", label="MLX generator")
    results=[]
    for row in rows:
        prompt=row["messages"][1]["content"] if isinstance(row,dict) and isinstance(row.get("messages"),list) and len(row["messages"]) >= 2 else row.get("prompt") if isinstance(row,dict) else None
        if not isinstance(prompt,str): raise ValueError("each input requires chat messages or prompt")
        command=[executable,"--model",str(model),"--temp","0","--max-tokens",str(max_tokens),"--prompt",prompt]
        result=subprocess.run(command, check=True, capture_output=True, text=True, env=offline_environment())
        results.append({"input_sha256":hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),"raw_output":result.stdout.strip()})
    atomic_write(outputs, "".join(json.dumps(x,sort_keys=True)+"\n" for x in results))
    manifest={"schema":"trading-mlx.deterministic-inference.v1","model":str(model),"model_sha256":digest(model) if model.is_file() else None,"input_sha256":digest(inputs),"temperature":0,"max_tokens":max_tokens,"records":len(results),"offline_only":True}
    atomic_write(outputs.parent/"inference-manifest.json", json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    return manifest
def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--model",required=True,type=Path); p.add_argument("--inputs",required=True,type=Path); p.add_argument("--outputs",required=True,type=Path); p.add_argument("--generator"); p.add_argument("--max-tokens",type=int,default=256); a=p.parse_args(argv)
    try: print(json.dumps(infer(a.model,a.inputs,a.outputs,a.generator,a.max_tokens),indent=2)); return 0
    except (OSError,ValueError,subprocess.CalledProcessError) as e: p.error(str(e))
if __name__ == "__main__": raise SystemExit(main())
