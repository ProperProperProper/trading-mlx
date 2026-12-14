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
import os
import subprocess
import sys
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from offline_env import offline_environment
from mlx_tools import resolve_executable

REQUIRED_LATENT_KEYS = {"schema_version", "split", "symbol", "venue", "timeframe", "decision_ts", "available_ts", "latent_vector", "capabilities", "provenance"}
LATENT_SCHEMA = "neural-jepa-capability-v1"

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

def validate_bars_db(path: Path) -> None:
    con = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    try:
        if con.execute("pragma integrity_check").fetchone()[0] != "ok": raise ValueError("bars database failed integrity check")
        tables = {row[0] for row in con.execute("select name from sqlite_master where type='table'")}
        if "bars" not in tables or not tables <= {"bars", "market_events", "sqlite_sequence"}:
            raise ValueError("bars database has invalid tables")
        if not {row[1] for row in con.execute("pragma table_info(bars)")} >= {"symbol","tf","ts","o","h","l","c","v"}:
            raise ValueError("bars table has an invalid schema")
    finally: con.close()

def _valid_latents(path: Path, timeframe: str, symbol: str) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank latent record at line {line_number}")
            row = json.loads(line)
            if not isinstance(row, dict) or not REQUIRED_LATENT_KEYS <= row.keys():
                raise ValueError(f"invalid latent record at line {line_number}")
            if row["schema_version"] != LATENT_SCHEMA or row["timeframe"] != timeframe or row["symbol"] != symbol or row["split"] not in {"train", "valid", "test"}:
                raise ValueError(f"latent identity mismatch at line {line_number}")
            if not isinstance(row["latent_vector"], list) or not row["latent_vector"]:
                raise ValueError(f"invalid latent vector at line {line_number}")
            caps = row["capabilities"]
            if not isinstance(caps, dict) or not {"uncertainty", "regime_logits", "counterfactual"} <= caps.keys():
                raise ValueError(f"invalid capabilities at line {line_number}")
            cf = caps["counterfactual"]
            if not isinstance(cf, dict) or not {"entry", "exit", "exposure_grid", "drawdown"} <= cf.keys():
                raise ValueError(f"invalid counterfactual at line {line_number}")
            count += 1
    if not count:
        raise ValueError("latent artifact is empty")
    return count

def validate_completed_interval(output: Path, expected: dict, source_hash: str) -> bool:
    paths = {name: output / name for name in ("manifest.json", "neural_jepa.safetensors", "neural_jepa.safetensors.json", "latents.jsonl")}
    try:
        manifest = json.loads(paths["manifest.json"].read_text(encoding="utf-8"))
        if manifest.get("source_sha256") != source_hash or manifest.get("timeframe") != expected["timeframe"] or manifest.get("config") != expected["config"]:
            return False
        if not all(path.is_file() and path.stat().st_size > 0 for path in paths.values()):
            return False
        metadata = json.loads(paths["neural_jepa.safetensors.json"].read_text(encoding="utf-8"))
        if metadata.get("checkpoint_sha256") != file_hash(paths["neural_jepa.safetensors"]):
            return False
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, dict):
            return False
        for name, path in paths.items():
            if name == "manifest.json":
                continue
            record = artifacts.get(name)
            if not isinstance(record, dict) or record.get("sha256") != file_hash(path) or record.get("size") != path.stat().st_size:
                return False
        return artifacts["latents.jsonl"].get("records") == _valid_latents(paths["latents.jsonl"], expected["timeframe"], expected["config"]["symbol"])
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False

def record_artifact_integrity(output: Path, manifest: dict) -> None:
    artifacts = {}
    for name in ("neural_jepa.safetensors", "neural_jepa.safetensors.json", "latents.jsonl"):
        path = output / name
        record = {"sha256": file_hash(path), "size": path.stat().st_size}
        if name == "latents.jsonl":
            record["records"] = _valid_latents(path, manifest["timeframe"], manifest["config"]["symbol"])
        artifacts[name] = record
    manifest["artifacts"] = artifacts
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bars-db", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--ema-decay", type=float, default=.996)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--python", dest="python_executable", default=None,
                   help="MLX Python executable (defaults to MLX_PYTHON, then PATH)")
    p.add_argument("--start", type=parse_timeframe, default=1)
    p.add_argument("--end", type=parse_timeframe, default=35)
    args = p.parse_args(argv)
    if args.bars_db.name != "bars.sqlite3" or not args.bars_db.is_file():
        p.error("--bars-db must be a readable copied bars.sqlite3")
    if any(part.lower() in {"paper", "live", "order", "orders", "state.sqlite3", "paper_state.sqlite3"} for part in args.bars_db.resolve().parts):
        p.error("paper/live/order/state paths are forbidden")
    try: validate_bars_db(args.bars_db)
    except (OSError, sqlite3.Error, ValueError) as error: p.error(str(error))
    if args.steps <= 0:
        p.error("--steps must be positive")
    if args.window <= 0 or args.horizon <= 0 or args.batch_size <= 0 or args.learning_rate <= 0 or not 0 < args.ema_decay < 1:
        p.error("window, horizon, batch-size, learning-rate must be positive and ema-decay must be between 0 and 1")
    try:
        interpreter = Path(args.python_executable) if args.python_executable else Path(
            resolve_executable("MLX_PYTHON", "python", label="MLX Python interpreter")
        )
    except ValueError as error:
        p.error(str(error))
    if not interpreter.is_file():
        p.error(f"MLX Python interpreter not found: {interpreter}")
    try:
        probe = subprocess.run([str(interpreter), "-c", "import mlx"], capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        p.error(f"MLX interpreter probe timed out: {interpreter}")
    if probe.returncode:
        p.error(f"interpreter does not provide MLX: {interpreter}")
    if not 1 <= args.start <= args.end <= 35:
        p.error("interval range must be within 1m..35m")
    script = Path(__file__).with_name("neural_jepa") / "pipeline.py"
    source_hash = file_hash(args.bars_db)
    for minutes in range(args.start, args.end + 1):
        timeframe = f"{minutes}m"
        output = args.output_root / timeframe
        manifest = output / "manifest.json"
        expected = {"timeframe": timeframe, "config": {"symbol": args.symbol, "timeframe": timeframe,
            "window": args.window, "horizon": args.horizon, "steps": args.steps, "seed": args.seed,
            "batch_size": args.batch_size, "learning_rate": args.learning_rate, "ema_decay": args.ema_decay,
            "output_dir": str(output)}}
        if manifest.is_file() and validate_completed_interval(output, expected, source_hash):
            continue
        command = [str(interpreter), str(script), "--bars-db", str(args.bars_db),
                   "--output-dir", str(output), "--timeframe", timeframe,
                   "--steps", str(args.steps), "--window", str(args.window),
                   "--horizon", str(args.horizon), "--seed", str(args.seed),
                   "--batch-size", str(args.batch_size), "--learning-rate", str(args.learning_rate),
                   "--ema-decay", str(args.ema_decay), "--symbol", args.symbol]
        subprocess.run(command, check=True, env=offline_environment())
        record_artifact_integrity(output, json.loads(manifest.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
