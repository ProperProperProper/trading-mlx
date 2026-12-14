#!/usr/bin/env python3
"""Safely plan or execute an offline MLX adapter fusion."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata, json, os, shlex, shutil, subprocess, sys
import re
from pathlib import Path
from offline_env import offline_environment

FORBIDDEN = ("runtime", "paper", "live", "order", "execution", "state.sqlite", "fallback")
FUSER = os.environ.get("MLX_FUSE_BIN") or shutil.which("mlx_lm.fuse") or "mlx_lm.fuse"

def reject_path(path: Path, output=False):
    if any(term in str(path).lower() for term in FORBIDDEN): raise ValueError(f"refusing runtime/paper/live/order path: {path}")
    if output and path.exists(): raise ValueError(f"output path already exists: {path}")

def digest(path: Path) -> str:
    h = hashlib.sha256()
    paths = sorted(path.rglob("*") if path.is_dir() else [path], key=lambda p: str(p.relative_to(path)) if path.is_dir() else str(p))
    for item in paths:
        if item.is_file():
            rel = item.relative_to(path) if path.is_dir() else Path(item.name)
            h.update(str(rel).encode()); h.update(b"\0"); h.update(item.read_bytes())
    return f"sha256:{h.hexdigest()}"

def is_huggingface_reference(path: Path) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", str(path)))

def version(name: str):
    try: return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: return None

def build_commands(model: Path, adapter: Path, output: Path, *, dequantize=False, export_gguf=None):
    for path in (model, adapter, output): reject_path(path, output=path == output)
    if not model.exists() and not is_huggingface_reference(model): raise ValueError(f"model path does not exist: {model}")
    if not adapter.is_dir(): raise ValueError(f"adapter path is not a directory: {adapter}")
    if not (adapter / "adapter_config.json").is_file(): raise ValueError(f"adapter_config.json missing: {adapter}")
    if not output.parent.is_dir(): raise ValueError(f"output parent directory does not exist: {output.parent}")
    command = [FUSER, "--model", str(model), "--adapter-path", str(adapter), "--save-path", str(output)]
    if dequantize: command.append("--dequantize")
    commands = [command]
    if export_gguf is not None:
        reject_path(export_gguf, output=True)
        if not export_gguf.parent.is_dir(): raise ValueError(f"GGUF output parent directory does not exist: {export_gguf.parent}")
        command.extend(["--export-gguf", "--gguf-path", str(export_gguf)])
    return commands

def main(argv=None):
    p = argparse.ArgumentParser(description="Plan or execute offline MLX adapter fusion")
    p.add_argument("--model", type=Path, required=True); p.add_argument("--adapter", "--adapter-path", dest="adapter", type=Path, required=True)
    p.add_argument("--output", "--save-path", dest="output", type=Path, required=True); p.add_argument("--dequantize", action="store_true")
    p.add_argument("--export-gguf", type=Path); p.add_argument("--dataset", type=Path); p.add_argument("--jepa", type=Path)
    p.add_argument("--manifest", type=Path); p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    try: commands = build_commands(args.model, args.adapter, args.output, dequantize=args.dequantize, export_gguf=args.export_gguf)
    except ValueError as error: print(f"recompile_local_model: {error}", file=sys.stderr); return 2
    for command in commands: print("Offline command:", shlex.join(command))
    if not args.execute: print("Dry run only. Recompilation requires explicit --execute."); return 0
    manifest = args.manifest or args.output.parent / "recompilation-manifest.json"
    if manifest.exists():
        print(f"recompile_local_model: manifest already exists: {manifest}", file=sys.stderr); return 2
    for source, label in ((args.dataset, "dataset"), (args.jepa, "jepa")):
        if source is not None and not source.exists():
            print(f"recompile_local_model: {label} path does not exist: {source}", file=sys.stderr); return 2
    for executable in (FUSER,):
        if executable and not os.access(executable, os.X_OK): print(f"recompile_local_model: missing executable: {executable}", file=sys.stderr); return 2
    child_env = offline_environment()
    for command in commands: subprocess.run(command, check=True, env=child_env)
    payload = {
        "schema": "trading-mlx.recompilation.v1", "mode": "execute",
        "base_model": {"path": str(args.model), "sha256": None if is_huggingface_reference(args.model) else digest(args.model)},
        "adapter": {"path": str(args.adapter), "sha256": digest(args.adapter)},
        "dataset": None if args.dataset is None else {"path": str(args.dataset), "sha256": digest(args.dataset)},
        "jepa": None if args.jepa is None else {"path": str(args.jepa), "sha256": digest(args.jepa)},
        "versions": {"mlx": version("mlx"), "mlx-lm": version("mlx-lm")},
        "commands": commands,
        "options": {"dequantize": args.dequantize, "export_gguf": None if args.export_gguf is None else str(args.export_gguf)},
        "outputs": {"fused_model": {"path": str(args.output), "sha256": digest(args.output)}},
    }
    if args.export_gguf is not None and args.export_gguf.exists(): payload["outputs"]["gguf"] = {"path": str(args.export_gguf), "sha256": digest(args.export_gguf)}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Wrote manifest: {manifest}")
    return 0

if __name__ == "__main__": raise SystemExit(main())
