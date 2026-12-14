#!/usr/bin/env python3
"""Resumable, offline-only trading-mlx pipeline orchestrator.

Dry-run is the default. Execution is opt-in and may invoke only the existing
offline repository scripts; this module never connects to an exchange or
starts paper/live/order execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import sqlite3
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from mlx_tools import resolve_executable
from ingest_offline_labels import validate_refinements

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_SCRIPTS = {
    "labels": ROOT / "scripts/ingest_offline_labels.py",
    "prepare": ROOT / "scripts/prepare_jepa_training_data.sh",
    "validate": ROOT / "scripts/validate_dataset.py",
    "train": ROOT / "scripts/train_models.sh",
    "neural": ROOT / "scripts/neural_jepa/pipeline.py",
    "capability": ROOT / "scripts/evaluate_capabilities.py",
}
FORBIDDEN = ("state.sqlite", "paper", "live", "order", "execution", "fallback")
LEGACY_EXPORTER_NAMES = {"run_bybit_label_export.sh", "export_bybit_jepa.sh"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def safe_input(path: Path, label: str) -> Path:
    path = path.resolve()
    if path.name in LEGACY_EXPORTER_NAMES:
        raise ValueError(f"{label} is a disabled legacy exporter and cannot be executed")
    if any(term in str(path).lower() for term in FORBIDDEN):
        raise ValueError(f"{label} contains forbidden live/paper/order path: {path}")
    if not path.is_file():
        raise ValueError(f"{label} does not exist: {path}")
    return path


def safe_output(path: Path) -> Path:
    path = path.resolve()
    if any(term in str(path).lower() for term in FORBIDDEN):
        raise ValueError(f"output contains forbidden live/paper/order path: {path}")
    return path

def validate_bars_snapshot(path: Path) -> None:
    """Fail closed before copying anything that is not a bars-only snapshot."""
    uri = f"file:{path.resolve()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("bars database failed SQLite integrity check")
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        allowed = {"bars", "market_events", "sqlite_sequence"}
        if "bars" not in tables:
            raise ValueError(f"bars database is missing required bars table: {path}")
        if not tables <= allowed:
            raise ValueError(f"bars database has unexpected tables: {sorted(tables - allowed)}")
        columns = {row[1] for row in con.execute("PRAGMA table_info(bars)")}
        required = {"symbol", "tf", "ts", "o", "h", "l", "c", "v"}
        if not required <= columns:
            raise ValueError(f"bars table missing columns: {sorted(required - columns)}")
    finally:
        con.close()

def validate_standalone_labels(path: Path, refinements: Path) -> None:
    count = 0
    seen = set()
    def timestamp(value: Any) -> float:
        if isinstance(value, bool): raise ValueError("boolean timestamp")
        if isinstance(value, (int, float)): return float(value)
        if isinstance(value, str):
            try: return float(value.strip())
            except ValueError:
                try: return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
                except ValueError as error: raise ValueError("invalid timestamp") from error
        raise ValueError("invalid timestamp")
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("schema_version") != "bybit-trading-mlx-decision-v1" or "decision_ts" not in row or not isinstance(row.get("label"), dict):
            raise ValueError(f"invalid standalone labels file: {path}")
        try: decision_ts = timestamp(row["decision_ts"])
        except ValueError as error: raise ValueError(f"invalid standalone label timestamp: {path}") from error
        if row["label"].get("action") not in {"LONG", "SHORT", "HOLD"}:
            raise ValueError(f"invalid standalone label action: {path}")
        key = (row.get("symbol", "BTCUSDT"), row.get("venue", "BYBIT"), row.get("timeframe", "4m"), decision_ts)
        if key in seen: raise ValueError(f"duplicate standalone label decision key: {path}")
        seen.add(key)
        count += 1
    if not count: raise ValueError(f"standalone labels file is empty: {path}")
    try:
        validate_refinements(refinements)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid standalone refinements file: {refinements}: {error}") from error
def automatic_inputs(args: argparse.Namespace) -> None:
    if not getattr(args, "auto", False):
        return
    source_value = getattr(args, "bars_snapshot", None) or os.environ.get("TRADING_MLX_BARS_DB")
    report_value = getattr(args, "report", None) or os.environ.get("TRADING_MLX_REPORT")
    if not source_value or not report_value:
        raise ValueError("standalone automatic mode requires TRADING_MLX_BARS_DB and TRADING_MLX_REPORT copied offline inputs")
    source = safe_input(Path(source_value), "standalone bars snapshot")
    report_path = safe_input(Path(report_value), "standalone report")
    label_source = getattr(args, "label_source", None) or os.environ.get("TRADING_MLX_LABELS")
    refinements_source = getattr(args, "refinements_source", None) or os.environ.get("TRADING_MLX_REFINEMENTS")
    if not label_source or not refinements_source:
        raise ValueError("standalone automatic mode requires TRADING_MLX_LABELS and TRADING_MLX_REFINEMENTS copied offline inputs")
    args.label_source = str(safe_input(Path(label_source), "standalone labels"))
    args.refinements_source = str(safe_input(Path(refinements_source), "standalone refinements"))
    validate_standalone_labels(Path(args.label_source), Path(args.refinements_source))
    source = source.resolve()
    if source.name != "bars.sqlite3" or any(term in str(source).lower() for term in FORBIDDEN):
        raise ValueError(f"automatic mode requires a safe copied bars.sqlite3 source: {source}")
    if not source.is_file():
        raise ValueError(f"automatic mode source does not exist: {source}")
    validate_bars_snapshot(source)
    snapshot = ROOT / "artifacts/auto-snapshot/bars.sqlite3"
    if not getattr(args, "execute", False):
        args.bars_snapshot = str(source)
        latents = [Path(args.latents)] if getattr(args, "latents", None) else sorted((ROOT / "artifacts").glob("neural-jepa-*/latents.jsonl"))
        if not source.is_file() or not report_path.is_file() or not latents:
            raise ValueError("standalone automatic mode requires copied bars, report, and Neural JEPA latents")
        args.report = str(report_path); args.latents = str(safe_input(latents[-1], "standalone latents")); return
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        temp = snapshot.with_suffix(".tmp.sqlite3")
        source_db = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        target_db = sqlite3.connect(temp)
        try:
            source_db.backup(target_db)
        finally:
            target_db.close(); source_db.close()
        temp.replace(snapshot)
    latents = [Path(args.latents)] if getattr(args, "latents", None) else sorted((ROOT / "artifacts").glob("neural-jepa-*/latents.jsonl"))
    if not snapshot.is_file() or not report_path.is_file() or not latents:
        raise ValueError("standalone automatic mode requires copied bars, report, and Neural JEPA latents")
    args.bars_snapshot = str(snapshot)
    args.report = str(report_path)
    args.latents = str(safe_input(latents[-1], "standalone latents"))


def output_hashes(paths: list[Path]) -> dict[str, str]:
    hashes = {}
    for path in paths:
        if path.is_file():
            if path.stat().st_size > 0:
                hashes[str(path)] = sha256(path)
        elif path.is_dir():
            if path.name.startswith("adapters-"):
                required = (path / "adapter_config.json", path / "adapters.safetensors")
                if not all(item.is_file() and item.stat().st_size > 0 for item in required):
                    continue
            digest = hashlib.sha256()
            files = sorted(p for p in path.rglob("*") if p.is_file())
            if not files or any(p.stat().st_size == 0 for p in files):
                continue
            for child in files:
                digest.update(str(child.relative_to(path)).encode())
                digest.update(sha256(child).encode())
            hashes[str(path)] = f"sha256:{digest.hexdigest()}"
    return hashes


class FileLock:
    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.fd, json.dumps({"pid": os.getpid(), "created_at": time.time()}).encode() + b"\n")
        except FileExistsError as exc:
            owner = None
            try:
                owner = json.loads(self.path.read_text(encoding="utf-8")).get("pid")
            except (OSError, json.JSONDecodeError, AttributeError):
                pass
            if isinstance(owner, int) and owner > 0:
                try:
                    os.kill(owner, 0)
                except ProcessLookupError:
                    self.path.unlink(missing_ok=True)
                    return self.__enter__()
                except PermissionError:
                    pass
            raise RuntimeError(f"pipeline lock exists: {self.path}" + (f" (owner pid {owner})" if owner else "")) from exc
        return self

    def __exit__(self, *_args):
        if self.fd is not None:
            os.close(self.fd)
        self.path.unlink(missing_ok=True)


@dataclass(frozen=True)
class Stage:
    name: str
    command: list[str]
    inputs: list[Path]
    outputs: list[Path]


def build_stages(args: argparse.Namespace) -> list[Stage]:
    bars = safe_input(Path(args.bars_snapshot), "bars snapshot")
    report = safe_input(Path(args.report), "staged report")
    latents_path = Path(args.latents) if args.latents else None
    neural_output = ROOT / "artifacts/auto-neural-jepa"
    auto = bool(getattr(args, "auto", False))
    if auto:
        validate_bars_snapshot(bars)
    if not auto:
        provided_labels = getattr(args, "label_source", None)
        provided_refinements = getattr(args, "refinements_source", None)
        if not provided_labels or not provided_refinements:
            raise ValueError("standalone mode requires explicit --label-source and --refinements-source copied offline inputs")
        if bool(provided_labels) != bool(provided_refinements):
            raise ValueError("--label-source and --refinements-source must be supplied together")
        if provided_labels and provided_refinements:
            label_source = safe_input(Path(provided_labels), "standalone labels")
            refinement_source = safe_input(Path(provided_refinements), "standalone refinements")
            if refinement_source == label_source:
                raise ValueError("refinement source must differ from label source")
            validate_standalone_labels(label_source, refinement_source)
            if label_source.resolve() == Path(args.labels).resolve():
                raise ValueError("label source and label output must be different files")
    if auto:
        latents = safe_input(Path(args.latents), "standalone latents") if getattr(args, "latents", None) else neural_output / "latents.jsonl"
    else:
        latents = safe_input(latents_path, "neural latents")
    output = safe_output(Path(args.output_dir).resolve())
    labels = safe_output(Path(args.labels).resolve())
    data = [output / name for name in ("train.jsonl", "valid.jsonl", "test.jsonl", "manifest.json")]
    scripts = {name: safe_input(path, f"offline script {name}") for name, path in OFFLINE_SCRIPTS.items() if name != "neural" or (auto and not getattr(args, "latents", None))}
    stages = []
    if auto and not getattr(args, "latents", None):
        try:
            mlx_python = Path(resolve_executable("MLX_PYTHON", "python", label="MLX Python interpreter"))
        except ValueError as error:
            raise ValueError(str(error)) from error
        if not mlx_python.is_file() or any(term in str(mlx_python).lower() for term in FORBIDDEN):
            raise ValueError(f"MLX Python does not exist or is unsafe: {mlx_python}")
        stages.append(Stage("neural_jepa", [str(mlx_python), str(scripts["neural"]), "--bars-db", str(bars), "--output-dir", str(neural_output), "--window", "32", "--horizon", "3", "--steps", "1000", "--seed", "42"], [bars, scripts["neural"]], [latents, neural_output / "manifest.json"]))
    stages.extend([
        Stage("labels", [str(scripts["labels"]), "--source", str(args.label_source), "--output", str(labels), "--refinements-source", str(args.refinements_source)], [Path(args.label_source), Path(args.refinements_source), scripts["labels"]], [labels, Path(str(labels) + ".refinements.json")]),
        Stage("prepare", [str(scripts["prepare"]), "--bars-snapshot", str(bars), "--report", str(report), "--labels", str(labels), "--latents", str(latents), "--output-dir", str(output)], [bars, report, labels, latents, scripts["prepare"]], data),
        Stage("validate", [sys.executable, str(scripts["validate"]), "--data-dir", str(output), "--strict"], data + [scripts["validate"]], []),
    ])
    if args.train:
        train_command = [str(scripts["train"]), "--execute"] + (["--small-only"] if getattr(args, "small_only", False) else [])
        train_outputs = [ROOT / "adapters-0.5b-trading"] if getattr(args, "small_only", False) else [ROOT / "adapters-7b-trading", ROOT / "adapters-0.5b-trading"]
        stages.append(Stage("train", train_command, data + [scripts["train"]], train_outputs))
    capability_inputs = [getattr(args, name, None) for name in ("model_output", "baseline_output", "refined_output", "canonical_jepa", "strategy_labels", "metadata")]
    if all(capability_inputs):
        capability = safe_input(scripts["capability"], "offline script capability")
        evaluation_dir = safe_output(Path(getattr(args, "evaluation_dir", ROOT / "evaluation")).resolve())
        stages.append(Stage("capability_evaluation", [sys.executable, str(capability), "--model-output", str(safe_input(Path(args.model_output), "model output")), "--baseline-output", str(safe_input(Path(args.baseline_output), "baseline output")), "--refined-output", str(safe_input(Path(args.refined_output), "refined output")), "--canonical-jepa", str(safe_input(Path(args.canonical_jepa), "canonical JEPA")), "--strategy-labels", str(safe_input(Path(args.strategy_labels), "strategy labels")), "--metadata", str(safe_input(Path(args.metadata), "evaluation metadata")), "--artifact-dir", str(evaluation_dir)], [capability, *[safe_input(Path(value), "capability input") for value in capability_inputs]], [evaluation_dir / "manifest.json", evaluation_dir / "capability_metrics.json", evaluation_dir / "capability_comparison.json"]))
    return stages


def state_path(path: Path) -> Path:
    return path.resolve()


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema": "trading-mlx.orchestrator.v1", "stages": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != "trading-mlx.orchestrator.v1":
        raise ValueError("invalid orchestrator state")
    return value


def save_state(path: Path, state: dict[str, Any]) -> None:
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def stage_fingerprint(stage: Stage) -> dict[str, Any]:
    return {"command": stage.command, "inputs": {str(p): sha256(p) for p in stage.inputs if p.is_file()}}


def already_complete(stage: Stage, record: dict[str, Any]) -> bool:
    if record.get("status") != "completed" or record.get("fingerprint") != stage_fingerprint(stage):
        return False
    for path in stage.outputs:
        if path.is_dir():
            required = (path / "adapter_config.json", path / "adapters.safetensors")
            if not all(item.is_file() and item.stat().st_size > 0 for item in required):
                return False
        elif not path.is_file() or path.stat().st_size == 0:
            return False
    recorded = record.get("outputs")
    if not isinstance(recorded, dict) or recorded != output_hashes(stage.outputs):
        return False
    return True


def run_pipeline(args: argparse.Namespace, runner: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    automatic_inputs(args)
    stages = build_stages(args)
    state_file = state_path(Path(args.state))
    state = load_state(state_file)
    effective_latents = Path(args.latents)
    capability_config = {
        name: str(Path(getattr(args, name)).resolve())
        for name in ("model_output", "baseline_output", "refined_output", "canonical_jepa", "strategy_labels", "metadata")
        if getattr(args, name, None)
    }
    state["config"] = {"bars_snapshot": str(Path(args.bars_snapshot).resolve()), "report": str(Path(args.report).resolve()), "latents": str(effective_latents.resolve()), "output_dir": str(Path(args.output_dir).resolve()), "train": bool(args.train), "capability_inputs": capability_config, "evaluation_dir": str(Path(getattr(args, "evaluation_dir", ROOT / "evaluation")).resolve())}
    state["stages"] = state.get("stages", {})
    watching = bool(getattr(args, "watch", False))
    state.update({"status": "running" if args.execute else "dry-run", "last_run": time.time(), "next_action": "waiting_for_next_watch_interval" if watching else "manual_restart", "errors": []})
    plan = []
    for stage in stages:
        if any(Path(part).name in LEGACY_EXPORTER_NAMES for part in stage.command):
            raise RuntimeError(f"stage {stage.name} references a disabled legacy exporter")
        fingerprint = stage_fingerprint(stage)
        if already_complete(stage, state["stages"].get(stage.name, {})):
            plan.append({"stage": stage.name, "status": "skipped_completed", "command": stage.command})
            continue
        plan.append({"stage": stage.name, "status": "planned", "command": stage.command})
        if not args.execute:
            continue
        record = {"status": "running", "fingerprint": fingerprint, "attempts": 0, "command": stage.command}
        state["stages"][stage.name] = record
        state["current_stage"] = stage.name
        save_state(state_file, state)
        last_error = None
        for attempt in range(1, args.retries + 2):
            record["attempts"] = attempt
            try:
                offline_env = os.environ.copy()
                offline_env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CARGO_NET_OFFLINE": "true"})
                for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                    offline_env.pop(key, None)
                runner(stage.command, cwd=ROOT, check=True, env=offline_env)
                produced = output_hashes(stage.outputs)
                expected = {str(path) for path in stage.outputs}
                if expected != set(produced):
                    raise RuntimeError(f"stage {stage.name} did not produce all declared outputs")
                record.update({"status": "completed", "outputs": produced, "completed_at": time.time()})
                state["current_stage"] = None
                save_state(state_file, state)
                break
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                last_error = str(exc)
                record["last_error"] = last_error
                save_state(state_file, state)
                if attempt <= args.retries:
                    time.sleep(args.retry_delay)
        else:
            record["status"] = "failed"
            state.update({"status": "failed", "current_stage": stage.name, "errors": [f"stage {stage.name} failed: {last_error}"], "next_action": "review_failed_stage"})
            save_state(state_file, state)
            raise RuntimeError(f"stage {stage.name} failed: {last_error}")
    if args.execute:
        state["status"] = "completed"
        save_state(state_file, state)
    return {"mode": "execute" if args.execute else "dry_run", "state": str(state_file), "stages": plan}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline trading-mlx pipeline orchestrator")
    parser.add_argument("--auto", action="store_true", help="use explicitly supplied copied offline inputs and refresh a read-only snapshot")
    parser.add_argument("--bars-snapshot")
    parser.add_argument("--report")
    parser.add_argument("--latents")
    parser.add_argument("--model-output")
    parser.add_argument("--baseline-output")
    parser.add_argument("--refined-output")
    parser.add_argument("--canonical-jepa")
    parser.add_argument("--strategy-labels")
    parser.add_argument("--metadata")
    parser.add_argument("--evaluation-dir", default=str(ROOT / "evaluation"))
    parser.add_argument("--labels", default=str(ROOT / "source-export/bybit_decisions.jsonl"))
    parser.add_argument("--label-source", default=None, help="copied offline labels input; no trading-bot workspace is accessed")
    parser.add_argument("--refinements-source", default=None, help="copied offline refinement sidecar")
    parser.add_argument("--output-dir", default=str(ROOT / "data"))
    parser.add_argument("--state", default=str(ROOT / "artifacts/orchestrator-state.json"))
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=1.0)
    parser.add_argument("--train", action="store_true", help="include opt-in offline MLX training stage")
    parser.add_argument("--small-only", action="store_true", help="train and test only the 0.5B local model")
    parser.add_argument("--execute", action="store_true", help="execute existing offline stages; dry-run is default")
    parser.add_argument("--watch", action="store_true", help="repeat execution after each interval; requires --execute")
    parser.add_argument("--interval", type=float, default=300.0, help="seconds between watch cycles")
    args = parser.parse_args(argv)
    if not args.auto and not all((args.bars_snapshot, args.report, args.latents)):
        parser.error("--bars-snapshot, --report, and --latents are required unless --auto is used")
    if args.retries < 0 or args.retry_delay < 0 or args.interval <= 0:
        parser.error("retries/retry-delay must be non-negative and interval must be positive")
    if args.watch and not args.execute:
        parser.error("--watch requires --execute")
    lock = FileLock(state_path(Path(args.state).with_suffix(Path(args.state).suffix + ".lock")))
    while True:
        with lock if args.execute else _NullContext():
            try:
                print(json.dumps(run_pipeline(args), indent=2, sort_keys=True))
            except ValueError as exc:
                parser.error(str(exc))
        if not args.watch:
            break
        time.sleep(args.interval)
    return 0


class _NullContext:
    def __enter__(self): return self
    def __exit__(self, *_args): return False


if __name__ == "__main__":
    raise SystemExit(main())
