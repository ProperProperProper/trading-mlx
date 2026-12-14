#!/usr/bin/env python3
"""Train/export the local Neural JEPA capability model for every 1m..35m view.

This is offline and reads only a copied bars.sqlite3 snapshot. Each interval is
written to its own persistent artifact directory; no trading or order code is
called.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

def parse_timeframe(value: str) -> int:
    text = str(value).strip().lower()
    if not text.endswith("m") or not text[:-1].isdigit() or not 1 <= int(text[:-1]) <= 35:
        raise argparse.ArgumentTypeError("timeframe must be Nm where N is 1..35")
    return int(text[:-1])


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bars-db", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", type=parse_timeframe, default=1)
    p.add_argument("--end", type=parse_timeframe, default=35)
    args = p.parse_args(argv)
    if args.bars_db.name != "bars.sqlite3" or not args.bars_db.is_file():
        p.error("--bars-db must be a readable copied bars.sqlite3")
    if any(part.lower() in {"paper", "live", "order", "orders", "state.sqlite3", "paper_state.sqlite3"} for part in args.bars_db.resolve().parts):
        p.error("paper/live/order/state paths are forbidden")
    if args.steps <= 0:
        p.error("--steps must be positive")
    if not 1 <= args.start <= args.end <= 35:
        p.error("interval range must be within 1m..35m")
    script = Path(__file__).with_name("neural_jepa") / "pipeline.py"
    source_hash = file_hash(args.bars_db)
    for minutes in range(args.start, args.end + 1):
        timeframe = f"{minutes}m"
        output = args.output_root / timeframe
        manifest = output / "manifest.json"
        required = (manifest, output / "neural_jepa.safetensors", output / "neural_jepa.safetensors.json", output / "latents.jsonl")
        if manifest.is_file():
            try:
                existing = json.loads(manifest.read_text())
                config = existing.get("config", {})
                if (all(path.is_file() and path.stat().st_size > 0 for path in required)
                        and existing.get("source_sha256") == source_hash
                        and existing.get("timeframe") == timeframe
                        and config.get("steps") == args.steps
                        and config.get("window") == args.window
                        and config.get("horizon") == args.horizon
                        and config.get("seed") == args.seed):
                    continue
            except (OSError, json.JSONDecodeError):
                pass
        command = [sys.executable, str(script), "--bars-db", str(args.bars_db),
                   "--output-dir", str(output), "--timeframe", timeframe,
                   "--steps", str(args.steps), "--window", str(args.window),
                   "--horizon", str(args.horizon), "--seed", str(args.seed)]
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
