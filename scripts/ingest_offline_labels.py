#!/usr/bin/env python3
"""Ingest a pre-exported offline label file without accessing the trading bot."""
from __future__ import annotations
import argparse, json, math, shutil
from pathlib import Path

from ingest_custom_refinement import _records, validate_candidate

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


def validate_refinements(path: Path, risk_lambda: float = 1.0) -> int:
    """Validate copied refinement candidates with the canonical strict validator."""
    # An empty sidecar is a valid pre-refinement snapshot.  The training-data
    # builder separately requires generated risk targets, so accepting it here
    # preserves orchestration/dry-run semantics without allowing malformed
    # candidates through.
    raw = path.read_text()
    try:
        value = json.loads(raw)
        if value == [] or value == {"candidates": []} or value == {"records": []}:
            return 0
    except json.JSONDecodeError:
        if not any(line.strip() for line in raw.splitlines()):
            return 0
    rows = [validate_candidate(row, risk_lambda) for row in _records(path)]
    ids = [row["candidate_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate_id")
    return len(rows)

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--source", required=True, type=Path); p.add_argument("--output", required=True, type=Path); p.add_argument("--refinements-source", type=Path); a=p.parse_args(argv)
    if not a.source.is_file(): p.error(f"label source does not exist: {a.source}")
    try: count=validate(a.source)
    except (OSError, ValueError, json.JSONDecodeError) as exc: p.error(str(exc))
    a.output.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(a.source, a.output)
    if a.refinements_source:
        if not a.refinements_source.is_file(): p.error(f"refinement source does not exist: {a.refinements_source}")
        try:
            validate_refinements(a.refinements_source)
        except (OSError, ValueError, json.JSONDecodeError) as exc: p.error(f"invalid refinement source: {exc}")
        shutil.copyfile(a.refinements_source, Path(str(a.output) + ".refinements.json"))
    print(json.dumps({"records": count, "source": str(a.source), "output": str(a.output), "offline_only": True}))
    return 0
if __name__ == "__main__": raise SystemExit(main())
