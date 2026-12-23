#!/usr/bin/env python3
"""Validate and ingest offline Bybit v5 custom-strategy refinement candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "trading-mlx.custom-refinement.v1"
OBJECTIVE = "profit_minus_lambda_max_drawdown"


def _records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    try:
        value = json.loads(text)
        rows = value.get("candidates", value.get("records", value)) if isinstance(value, dict) else value
        rows = rows if isinstance(rows, list) else [rows]
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("custom refinement input must contain JSON objects")
    return rows


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"invalid_{name}")
    return float(value)


def _required_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing_{name}")
    return value


def validate_candidate(row: dict[str, Any], risk_lambda: float) -> dict[str, Any]:
    candidate_id = _required_text(row.get("candidate_id"), "candidate_id")
    profit = _number(row.get("profit", row.get("outcome", {}).get("profit") if isinstance(row.get("outcome"), dict) else None), "profit")
    drawdown = _number(row.get("max_drawdown", row.get("outcome", {}).get("max_drawdown") if isinstance(row.get("outcome"), dict) else None), "max_drawdown")
    if profit <= 0: raise ValueError(f"candidate_not_profitable:{candidate_id}")
    if drawdown < 0: raise ValueError(f"negative_max_drawdown:{candidate_id}")
    attribution = row.get("attribution")
    if not isinstance(attribution, dict) or not attribution:
        raise ValueError(f"missing_attribution:{candidate_id}")
    strategy_hash = _required_text(row.get("strategy_spec_hash", row.get("strategy_hash")), "strategy_hash")
    provenance = row.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("completed_candles_only") is not True or provenance.get("next_candle_execution") is not True:
        raise ValueError(f"invalid_causal_provenance:{candidate_id}")
    for name in ("source_report_hash", "candle_data_hash"):
        _required_text(provenance.get(name), name)
    reward = profit - risk_lambda * drawdown
    supplied = row.get("reward_metadata")
    if not isinstance(supplied, dict) or supplied.get("objective") != OBJECTIVE:
        raise ValueError(f"missing_reward_metadata:{candidate_id}")
    if _number(supplied.get("lambda"), "reward_lambda") != risk_lambda or _number(supplied.get("profit"), "reward_profit") != profit or _number(supplied.get("max_drawdown"), "reward_max_drawdown") != drawdown or _number(supplied.get("reward"), "reward") != reward:
        raise ValueError(f"non_deterministic_reward_metadata:{candidate_id}")
    result = dict(row)
    result["schema"] = SCHEMA
    result["profit"] = profit
    result["max_drawdown"] = drawdown
    result["reward_metadata"] = {"objective": OBJECTIVE, "lambda": risk_lambda, "profit": profit, "max_drawdown": drawdown, "reward": reward}
    return result


def ingest(input_path: str | Path, output_path: str | Path, risk_lambda: float = 1.0) -> dict[str, Any]:
    if not math.isfinite(risk_lambda) or risk_lambda < 0: raise ValueError("lambda must be finite and nonnegative")
    rows = [validate_candidate(row, risk_lambda) for row in _records(Path(input_path))]
    ids = [row["candidate_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate_id")
    rows.sort(key=lambda row: (-(row["reward_metadata"]["reward"]), row["candidate_id"]))
    output = Path(output_path); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))
    return {"schema": SCHEMA, "objective": OBJECTIVE, "risk_lambda": risk_lambda, "count": len(rows), "output_sha256": "sha256:" + hashlib.sha256(output.read_bytes()).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and ingest offline Bybit v5 custom refinement candidates")
    parser.add_argument("--input", required=True); parser.add_argument("--output", required=True); parser.add_argument("--lambda", dest="risk_lambda", type=float, default=1.0)
    args = parser.parse_args()
    try: print(json.dumps(ingest(args.input, args.output, args.risk_lambda), indent=2, sort_keys=True))
    except ValueError as error: print(f"ingest_custom_refinement: {error}", file=__import__("sys").stderr); return 2
    return 0


if __name__ == "__main__": raise SystemExit(main())
