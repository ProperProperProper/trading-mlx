#!/usr/bin/env python3
"""Evaluate generated trading JSON offline against aligned historical bars.

This script never trains, connects to a venue, or reads account/paper state.
Each strategy is evaluated on the same ordered output/bar rows and identical
fee, slippage, and funding assumptions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

REQUIRED = {"action", "size_pct", "stop_loss_pct", "take_profit_pct", "rationale"}
ACTIONS = {"LONG", "SHORT", "HOLD"}
FORBIDDEN = ("paper", "live", "order_id", "exchange_order", "state.sqlite", "account")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"missing input: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(value)
    if not rows:
        raise ValueError(f"empty input: {path}")
    return rows


def reject_forbidden(value: Any, path: str = "input") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            reject_forbidden(key, f"{path}.key")
            reject_forbidden(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_forbidden(child, f"{path}[{index}]")
    elif isinstance(value, str) and any(term in value.lower() for term in FORBIDDEN):
        raise ValueError(f"forbidden live/paper/account content in {path}")


def parse_decision(value: Any, source: str = "output") -> dict[str, Any]:
    if isinstance(value, dict) and "messages" in value:
        messages = value["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{source}: invalid messages")
        try:
            value = json.loads(messages[-1]["content"])
        except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{source}: invalid JSON message content") from exc
    if not isinstance(value, dict) or set(value) != REQUIRED:
        raise ValueError(f"{source}: output schema must contain exactly {sorted(REQUIRED)}")
    if value["action"] not in ACTIONS:
        raise ValueError(f"{source}: invalid action")
    for field in REQUIRED - {"action", "rationale"}:
        number = value[field]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"{source}: invalid numeric field {field}")
        if not 0 <= number <= 100:
            raise ValueError(f"{source}: {field} outside [0, 100]")
    if not isinstance(value["rationale"], str):
        raise ValueError(f"{source}: rationale must be a string")
    if value["action"] == "HOLD" and value["size_pct"] != 0:
        raise ValueError(f"{source}: HOLD must have zero size")
    return value

def row_key(value: dict[str, Any]) -> tuple:
    if any(value.get(field) in (None, "") for field in ("symbol", "venue", "timeframe")):
        raise ValueError("keyed evaluation requires symbol, venue, and timeframe")
    timestamp = value.get("decision_ts", value.get("decision_at", value.get("timestamp", value.get("ts"))))
    if timestamp is None:
        raise ValueError("keyed evaluation requires decision_ts/decision_at/timestamp/ts")
    if isinstance(timestamp, bool): raise ValueError("invalid evaluation timestamp")
    if isinstance(timestamp, (int, float)):
        timestamp = float(timestamp)
        if not math.isfinite(timestamp): raise ValueError("invalid evaluation timestamp")
    else:
        parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if parsed.tzinfo is None: raise ValueError("timestamp must include timezone")
        timestamp = parsed.timestamp()
    return (value.get("symbol"), value.get("venue"), value.get("timeframe"), timestamp)

def align_decisions(raw: list[dict[str, Any]], bars: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    raw_keyed = any(any(field in row for field in ("decision_ts", "decision_at", "timestamp", "ts")) for row in raw)
    bar_keyed = any(any(field in row for field in ("decision_ts", "decision_at", "timestamp", "ts")) for row in bars)
    if raw_keyed != bar_keyed:
        raise ValueError(f"{name}/bars timestamp metadata mismatch")
    if not raw_keyed:
        return [parse_decision(row, f"{name}:{i + 1}") for i, row in enumerate(raw)]
    bar_map = {}
    for row in bars:
        key = row_key(row)
        if key in bar_map: raise ValueError("duplicate bar evaluation key")
        bar_map[key] = row
    decision_map = {}
    for i, row in enumerate(raw, 1):
        key = row_key(row)
        if key in decision_map: raise ValueError(f"duplicate {name} evaluation key")
        decision_map[key] = parse_decision(row, f"{name}:{i}")
    if set(decision_map) != set(bar_map):
        raise ValueError(f"{name}/bars evaluation keys do not match")
    return [decision_map[row_key(row)] for row in bars]


def metrics(trades: list[dict[str, Any]], equity: list[float], initial: float, annualization: float) -> dict[str, Any]:
    returns = [trade["net_return"] for trade in trades]
    wins = [x for x in returns if x > 0]
    losses = [x for x in returns if x < 0]
    mean = sum(returns) / len(returns) if returns else 0.0
    variance = sum((x - mean) ** 2 for x in returns) / len(returns) if returns else 0.0
    deviation = math.sqrt(variance)
    peak = initial
    max_drawdown = 0.0
    for value in equity:
        peak = max(peak, value)
        max_drawdown = max(max_drawdown, (peak - value) / peak if peak else 0.0)
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor = gross_wins / gross_losses if gross_losses else (math.inf if gross_wins else 0.0)
    return {
        "total_return": equity[-1] / initial - 1.0,
        "max_drawdown": max_drawdown,
        "sharpe": (mean / deviation * math.sqrt(annualization)) if deviation else 0.0,
        "win_rate": len(wins) / len(returns) if returns else 0.0,
        "profit_factor": profit_factor if math.isfinite(profit_factor) else "inf",
        "trade_count": len(trades),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "exposure_rate": len(trades) / len(equity) if equity else 0.0,
        "drawdown_attribution": drawdown_attribution(trades),
    }


def drawdown_attribution(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize explicit causal entry/exit drawdown components.

    Replay bars may provide ``drawdown_attribution`` with non-negative
    ``entry`` and ``exit`` values.  The simple entry/exit price contract does
    not contain enough intra-trade path information to infer these values, so
    missing components are reported as unsupported rather than guessed.
    """
    if not trades:
        return {"supported": False, "reason": "no_trades", "trade_count": 0}
    components = []
    for trade in trades:
        attribution = trade.get("drawdown_attribution")
        if not isinstance(attribution, dict) or not all(name in attribution for name in ("entry", "exit")):
            return {"supported": False, "reason": "missing_explicit_entry_exit_components", "trade_count": len(trades)}
        values = {name: attribution[name] for name in ("entry", "exit")}
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("drawdown attribution components must be finite and non-negative")
        components.append(values)
    totals = {name: round(sum(item[name] for item in components), 12) for name in ("entry", "exit")}
    total = sum(totals.values())
    return {
        "supported": True,
        "method": "explicit_trade_drawdown_components",
        "trade_count": len(trades),
        "entry": {"total": totals["entry"], "max": max(item["entry"] for item in components), "share": totals["entry"] / total if total else 0.0},
        "exit": {"total": totals["exit"], "max": max(item["exit"] for item in components), "share": totals["exit"] / total if total else 0.0},
        "total_attributed_drawdown": total,
    }


def replay(decisions: list[dict[str, Any]], bars: list[dict[str, Any]], fee_bps: float, slippage_bps: float, funding_bps: float, initial: float, annualization: float) -> dict[str, Any]:
    if len(decisions) != len(bars):
        raise ValueError(f"decision/bar count mismatch: {len(decisions)} != {len(bars)}")
    equity = [initial]
    timestamps = [row_key(bar)[-1] for bar in bars if any(field in bar for field in ("decision_ts", "decision_at", "timestamp", "ts"))]
    if timestamps and any(timestamps[i] >= timestamps[i + 1] for i in range(len(timestamps) - 1)):
        raise ValueError("bars must be strictly chronological")
    trades = []
    cost = (2 * fee_bps + 2 * slippage_bps + funding_bps) / 10000.0
    for index, (decision, bar) in enumerate(zip(decisions, bars)):
        if not all(field in bar for field in ("entry", "exit")):
            raise ValueError(f"bar {index} requires entry and exit prices")
        entry, exit_price = float(bar["entry"]), float(bar["exit"])
        if not math.isfinite(entry) or not math.isfinite(exit_price) or entry <= 0 or exit_price <= 0:
            raise ValueError(f"bar {index} has invalid prices")
        action, size = decision["action"], decision["size_pct"]
        net_return = 0.0
        if action != "HOLD":
            gross = (exit_price / entry - 1.0) * (1.0 if action == "LONG" else -1.0) * size / 100.0
            net_return = gross - cost
            trade = {"index": index, "action": action, "size_pct": size, "gross_return": gross, "net_return": net_return}
            if "drawdown_attribution" in bar:
                trade["drawdown_attribution"] = bar["drawdown_attribution"]
            trades.append(trade)
        equity.append(equity[-1] * (1.0 + net_return))
    return {"metrics": metrics(trades, equity, initial, annualization), "trades": trades, "equity_curve": equity}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline generated-output evaluation")
    parser.add_argument("--bars", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--refined", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--artifact-dir", required=True, type=Path)
    parser.add_argument("--fee-bps", required=True, type=float)
    parser.add_argument("--slippage-bps", required=True, type=float)
    parser.add_argument("--funding-bps", required=True, type=float)
    parser.add_argument("--initial-equity", type=float, default=1.0)
    parser.add_argument("--sharpe-annualization", type=float, default=1.0)
    args = parser.parse_args(argv)
    numeric_args = (args.fee_bps, args.slippage_bps, args.funding_bps, args.initial_equity, args.sharpe_annualization)
    if any(not math.isfinite(value) for value in numeric_args) or min(args.fee_bps, args.slippage_bps, args.funding_bps) < 0 or args.initial_equity <= 0 or args.sharpe_annualization <= 0:
        raise SystemExit("costs, initial equity, and Sharpe annualization must be positive/non-negative")
    bar_rows = read_jsonl(args.bars)
    reject_forbidden(bar_rows, "bars")
    decisions = {}
    raw_decisions = {}
    for name, path in (("baseline", args.baseline), ("refined", args.refined), ("model", args.model)):
        raw = read_jsonl(path)
        reject_forbidden(raw, name)
        raw_decisions[name] = raw
    for name, raw in raw_decisions.items():
        decisions[name] = align_decisions(raw, bar_rows, name)
    counts = {name: len(rows) for name, rows in decisions.items()}
    if len(set(counts.values()) | {len(bar_rows)}) != 1:
        raise SystemExit(f"all outputs and bars must have equal rows: {counts} bars={len(bar_rows)}")
    results = {name: replay(rows, bar_rows, args.fee_bps, args.slippage_bps, args.funding_bps, args.initial_equity, args.sharpe_annualization) for name, rows in decisions.items()}
    reference = results["baseline"]["metrics"]
    comparison = {name: {metric: result["metrics"][metric] - reference[metric] for metric in ("total_return", "max_drawdown", "sharpe", "win_rate") if isinstance(result["metrics"][metric], (int, float))} for name, result in results.items()}
    out = args.artifact_dir; out.mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        (out / f"{name}.trades.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in result["trades"]))
        (out / f"{name}.equity.json").write_text(json.dumps(result["equity_curve"], indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps({name: result["metrics"] for name, result in results.items()}, indent=2, sort_keys=True) + "\n")
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    manifest = {"schema": "trading-mlx.generated-evaluation.v1", "offline_only": True, "training_run": False, "inputs": {"bars": digest(args.bars), "baseline": digest(args.baseline), "refined": digest(args.refined), "model": digest(args.model)}, "costs": {"fee_bps": args.fee_bps, "slippage_bps": args.slippage_bps, "funding_bps": args.funding_bps}, "initial_equity": args.initial_equity, "sharpe_annualization": args.sharpe_annualization, "records": len(bar_rows)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({name: result["metrics"] for name, result in results.items()}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
