#!/usr/bin/env python3
"""Safely plan or execute an offline MLX adapter fusion."""
from __future__ import annotations
import argparse, os, shlex, subprocess, sys
from pathlib import Path

FORBIDDEN = ("runtime", "paper", "live", "order", "execution", "state.sqlite", "fallback")
FUSER = os.environ.get("MLX_FUSE_BIN", "/Users/local.local/.local/bin/mlx_lm.fuse")

def reject_path(path: Path, output=False):
    if any(term in str(path).lower() for term in FORBIDDEN): raise ValueError(f"refusing runtime/paper/live/order path: {path}")
    if output and path.exists(): raise ValueError(f"output path already exists: {path}")

def build_commands(model: Path, adapter: Path, output: Path, *, dequantize=False, export_gguf=None):
    for path in (model, adapter, output): reject_path(path, output=path == output)
    if not model.exists(): raise ValueError(f"model path does not exist: {model}")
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
    p.add_argument("--export-gguf", type=Path); p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    try: commands = build_commands(args.model, args.adapter, args.output, dequantize=args.dequantize, export_gguf=args.export_gguf)
    except ValueError as error: print(f"recompile_local_model: {error}", file=sys.stderr); return 2
    for command in commands: print("Offline command:", shlex.join(command))
    if not args.execute: print("Dry run only. Recompilation requires explicit --execute."); return 0
    for executable in (FUSER,):
        if executable and not os.access(executable, os.X_OK): print(f"recompile_local_model: missing executable: {executable}", file=sys.stderr); return 2
    for command in commands: subprocess.run(command, check=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
