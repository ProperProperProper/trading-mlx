#!/usr/bin/env python3
"""Prepare deterministic risk-aware targets from refined offline outcomes.

This is a pre-training data step only. It does not train or alter any model.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "trading-mlx.risk-targets.v1"


def _records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            value = value.get("records", value.get("candidates", value))
        if isinstance(value, list):
            rows = value
        else:
            rows = [value]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("refined outcomes must be JSON objects")
    return rows


def _number(row: dict[str, Any], name: str) -> float:
    value = row.get(name)
    if value is None and name == "profit": value = row.get("total_return_pct")
    if value is None and name == "max_drawdown": value = row.get("max_drawdown_pct")
    if value is None and isinstance(row.get("outcome"), dict):
        value = row["outcome"].get(name)
    if value is None and isinstance(row.get("metrics"), dict):
        value = row["metrics"].get(name)
        if value is None and name == "profit": value = row["metrics"].get("total_return_pct")
        if value is None and name == "max_drawdown": value = row["metrics"].get("max_drawdown_pct")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"missing_or_invalid_{name}")
    value = float(value)
    if name == "max_drawdown" and value < 0:
        raise ValueError("max_drawdown_must_be_nonnegative")
    return value


def prepare(input_path: str | Path, output_path: str | Path, risk_lambda: float = 1.0) -> dict[str, Any]:
    if not math.isfinite(risk_lambda) or risk_lambda < 0:
        raise ValueError("lambda must be finite and nonnegative")
    rows = _records(Path(input_path))
    prepared = []
    for index, source in enumerate(rows):
        profit = _number(source, "profit")
        drawdown = _number(source, "max_drawdown")
        reward = profit - risk_lambda * drawdown
        candidate_id = source.get("candidate_id", source.get("id", f"candidate-{index:06d}"))
        record = dict(source)
        record["profit"] = profit
        record["max_drawdown"] = drawdown
        record["risk_target"] = {
            "objective": "profit_minus_lambda_max_drawdown",
            "lambda": risk_lambda,
            "profit": profit,
            "max_drawdown": drawdown,
            "reward": reward,
            "profitable": profit > 0,
            "preserved": True,
        }
        record["objective_metadata"] = {
            "schema": SCHEMA,
            "candidate_id": candidate_id,
            "profit": profit,
            "max_drawdown": drawdown,
            "reward": reward,
            "risk_lambda": risk_lambda,
        }
        prepared.append(record)

    # Stable ranking is metadata only; it does not remove or reorder candidates.
    ranked = sorted(range(len(prepared)), key=lambda i: (-prepared[i]["risk_target"]["reward"], str(prepared[i].get("candidate_id", i))))
    ranks = {index: rank + 1 for rank, index in enumerate(ranked)}
    for index, record in enumerate(prepared):
        record["risk_target"]["rank"] = ranks[index]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        for record in prepared:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
    return {
        "schema": SCHEMA,
        "risk_lambda": risk_lambda,
        "objective": "profit - lambda * max_drawdown",
        "input_count": len(rows),
        "output_count": len(prepared),
        "profitable_count": sum(r["risk_target"]["profitable"] for r in prepared),
        "preserved_all_candidates": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--lambda", dest="risk_lambda", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.output, args.risk_lambda), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
