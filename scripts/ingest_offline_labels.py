#!/usr/bin/env python3
"""Ingest a pre-exported offline label file without accessing the trading bot."""
from __future__ import annotations
import argparse, json, math, shutil
from pathlib import Path

def validate(path: Path) -> int:
    count = 0
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("schema_version") != "bybit-trading-mlx-decision-v1":
            raise ValueError(f"invalid offline label schema at line {line_no}")
        timestamp = row.get("decision_ts")
        if (timestamp is None or isinstance(timestamp, bool) or
                not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or
                not isinstance(row.get("label"), dict)):
            raise ValueError(f"invalid offline label at line {line_no}")
        if row["label"].get("action") not in {"LONG", "SHORT", "HOLD"}:
            raise ValueError(f"invalid action at line {line_no}")
        count += 1
    if not count: raise ValueError("offline label file is empty")
    return count

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--source", required=True, type=Path); p.add_argument("--output", required=True, type=Path); p.add_argument("--refinements-source", type=Path); a=p.parse_args(argv)
    if not a.source.is_file(): p.error(f"label source does not exist: {a.source}")
    try: count=validate(a.source)
    except (OSError, ValueError, json.JSONDecodeError) as exc: p.error(str(exc))
    a.output.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(a.source, a.output)
    if a.refinements_source:
        if not a.refinements_source.is_file(): p.error(f"refinement source does not exist: {a.refinements_source}")
        try:
            refinement = json.loads(a.refinements_source.read_text())
        except (OSError, ValueError, json.JSONDecodeError) as exc: p.error(f"invalid refinement source: {exc}")
        if not isinstance(refinement, (list, dict)):
            p.error("refinement source must be a JSON object or array")
        shutil.copyfile(a.refinements_source, Path(str(a.output) + ".refinements.json"))
    print(json.dumps({"records": count, "source": str(a.source), "output": str(a.output), "offline_only": True}))
    return 0
if __name__ == "__main__": raise SystemExit(main())
