#!/usr/bin/env python3
"""Deterministic offline capability gate for generated trading decisions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ACTIONS = {"LONG", "SHORT", "HOLD"}
REQUIRED = {"action", "size_pct", "stop_loss_pct", "take_profit_pct", "rationale"}
FORBIDDEN = {"live", "paper", "execute", "bybit", "order", "position"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"missing input: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: expected object")
        lowered = {str(k).lower() for k in value}
        if lowered & FORBIDDEN:
            raise ValueError(f"{path}:{line_no}: live/paper execution fields are forbidden")
        rows.append(value)
    if not rows:
        raise ValueError(f"empty input: {path}")
    return rows


def key(row: dict[str, Any]) -> tuple[Any, ...]:
    ts = row.get("decision_ts", row.get("decision_at"))
    if ts is None:
        raise ValueError("record missing decision timestamp")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    return (row.get("symbol", "BTCUSDT"), row.get("venue", "BYBIT"), row.get("timeframe", "4m"), str(ts))


def decision(row: dict[str, Any]) -> dict[str, Any]:
    value: Any = row
    if "messages" in value:
        value = json.loads(value["messages"][-1]["content"])
    else:
        value = {name: row[name] for name in REQUIRED if name in row}
    if set(value) != REQUIRED or value["action"] not in ACTIONS:
        raise ValueError("generated output has invalid exact decision schema")
    for name in REQUIRED - {"action", "rationale"}:
        if isinstance(value[name], bool) or not isinstance(value[name], (int, float)) or not math.isfinite(value[name]) or not 0 <= value[name] <= 100:
            raise ValueError(f"invalid decision field: {name}")
    if value["action"] == "HOLD" and value["size_pct"] != 0:
        raise ValueError("HOLD must have zero size")
    return value


def action(row: dict[str, Any]) -> str | None:
    value = row.get("label", row)
    candidate = value.get("action") if isinstance(value, dict) else None
    return candidate if candidate in ACTIONS else None


def regime(row: dict[str, Any]) -> str:
    jepa = row.get("jepa", row)
    return str(jepa.get("regime", row.get("regime", "unknown"))) if isinstance(jepa, dict) else "unknown"


def outcome_return(row: dict[str, Any]) -> float | None:
    value = row.get("trade_outcome", row.get("outcome"))
    if isinstance(value, list):
        values = [outcome_return({"outcome": x}) for x in value]
        values = [x for x in values if x is not None]
        return sum(values) if values else None
    if not isinstance(value, dict):
        return None
    for name in ("return_pct", "net_return", "net_pnl"):
        if isinstance(value.get(name), (int, float)) and math.isfinite(value[name]):
            return float(value[name]) / (100.0 if name == "return_pct" else 1.0)
    return None


def attribution(rows: list[dict[str, Any]], outputs: list[dict[str, Any]], labels: dict[tuple[Any, ...], dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for source, generated in zip(rows, outputs):
        value = outcome_return(source)
        if value is None:
            continue
        label_action = action(source)
        match = "correct" if label_action and generated["action"] == label_action else "incorrect"
        groups[f"action:{generated['action']}"] .append(value)
        groups[f"label_agreement:{match}"] .append(value)
        groups[f"regime:{regime(source)}"] .append(value)
    result = {}
    for name, values in sorted(groups.items()):
        equity = 1.0; peak = 1.0; drawdown = 0.0
        for value in values:
            equity *= 1.0 + value
            peak = max(peak, equity); drawdown = max(drawdown, (peak - equity) / peak)
        result[name] = {"records": len(values), "net_return": equity - 1.0, "max_drawdown": drawdown}
    return result


def capability(rows: list[dict[str, Any]], outputs: list[dict[str, Any]], labels: dict[tuple[Any, ...], dict[str, Any]]) -> dict[str, Any]:
    label_pairs = [(action(source), generated["action"]) for source, generated in zip(rows, outputs) if action(source)]
    jepa_pairs = [(source.get("canonical_action"), generated["action"]) for source, generated in zip(rows, outputs) if source.get("canonical_action") in ACTIONS]
    regimes = Counter(regime(row) for row in rows)
    return {
        "records": len(outputs),
        "valid_outputs": len(outputs),
        "strategy_label_coverage": len(label_pairs) / len(outputs) if outputs else 0.0,
        "strategy_label_agreement": sum(a == b for a, b in label_pairs) / len(label_pairs) if label_pairs else None,
        "canonical_jepa_action_coverage": len(jepa_pairs) / len(outputs) if outputs else 0.0,
        "canonical_jepa_action_agreement": sum(a == b for a, b in jepa_pairs) / len(jepa_pairs) if jepa_pairs else None,
        "canonical_jepa_regimes": dict(sorted(regimes.items())),
        "drawdown_attribution": attribution(rows, outputs, labels),
    }


def sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline model capability evaluation")
    parser.add_argument("--model-output", required=True, type=Path)
    parser.add_argument("--baseline-output", required=True, type=Path)
    parser.add_argument("--refined-output", required=True, type=Path)
    parser.add_argument("--canonical-jepa", required=True, type=Path)
    parser.add_argument("--strategy-labels", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--artifact-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    canonical_rows = read_jsonl(args.canonical_jepa)
    label_rows = read_jsonl(args.strategy_labels)
    metadata_rows = read_jsonl(args.metadata)
    canonical = {key(row): row for row in canonical_rows}
    labels = {key(row): row for row in label_rows}
    metadata = {key(row): row for row in metadata_rows}
    if len(canonical) != len(canonical_rows) or len(labels) != len(label_rows) or len(metadata) != len(metadata_rows):
        raise SystemExit("capability input keys must be unique")
    if len(canonical) != len(labels) or len(labels) != len(metadata):
        raise SystemExit("canonical JEPA, strategy labels, and metadata keys must be unique and equal")
    ordered = list(labels)
    if set(canonical) != set(labels) or set(metadata) != set(labels):
        raise SystemExit("canonical JEPA, strategy labels, and metadata coverage differ")
    sources = []
    for item in ordered:
        merged = dict(labels[item]); merged.update(metadata[item])
        merged["jepa"] = canonical[item]
        if "canonical_action" in canonical[item]:
            merged["canonical_action"] = canonical[item]["canonical_action"]
        sources.append(merged)
    all_outputs = {}
    for name, path in (("model", args.model_output), ("baseline", args.baseline_output), ("refined", args.refined_output)):
        raw = read_jsonl(path)
        output_map = {key(row): row for row in raw}
        if len(output_map) != len(raw) or set(output_map) != set(ordered):
            raise SystemExit(f"{name} output keys do not match capability inputs")
        if len(raw) != len(ordered):
            raise SystemExit(f"{name} output count does not match capability inputs")
        all_outputs[name] = [decision(output_map[item]) for item in ordered]
    results = {name: capability(sources, values, labels) for name, values in all_outputs.items()}
    model = results["model"]
    comparison = {name: {metric: results[name][metric] - model[metric] for metric in ("strategy_label_agreement", "canonical_jepa_action_agreement") if isinstance(results[name][metric], (int, float)) and isinstance(model[metric], (int, float))} for name in ("baseline", "refined")}
    out = args.artifact_dir; out.mkdir(parents=True, exist_ok=True)
    (out / "capability_metrics.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "capability_comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    manifest = {"schema": "trading-mlx.capability-evaluation.v1", "offline_only": True, "training_run": False, "records": len(ordered), "inputs": {name: sha(path) for name, path in (("model", args.model_output), ("baseline", args.baseline_output), ("refined", args.refined_output), ("canonical_jepa", args.canonical_jepa), ("strategy_labels", args.strategy_labels), ("metadata", args.metadata))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2, sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
