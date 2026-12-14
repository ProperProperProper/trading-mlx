"""Canonical keys shared by offline evaluation and replay tools."""
from datetime import datetime, timezone
import math
from typing import Any


def timestamp(value: Any) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError("invalid timestamp")
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        text = value.strip()
        try:
            result = float(text)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("invalid timestamp") from exc
            if parsed.tzinfo is None:
                raise ValueError("timestamp must include timezone")
            result = parsed.astimezone(timezone.utc).timestamp()
    else:
        raise ValueError("invalid timestamp")
    if not math.isfinite(result):
        raise ValueError("timestamp must be finite")
    return result


def record_key(row: dict[str, Any]) -> tuple[str, str, str, float]:
    value = row.get("decision_ts", row.get("decision_at", row.get("timestamp", row.get("ts"))))
    if value is None:
        raise ValueError("record missing timestamp")
    return (
        row.get("symbol", "BTCUSDT"),
        row.get("venue", "BYBIT"),
        row.get("timeframe", "4m"),
        timestamp(value),
    )
