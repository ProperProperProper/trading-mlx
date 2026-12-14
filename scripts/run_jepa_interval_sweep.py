#!/usr/bin/env python3
"""Train/export the local Neural JEPA capability model for every 1m..35m view.

This is offline and reads only a copied bars.sqlite3 snapshot. Each interval is
written to its own persistent artifact directory; no trading or order code is
called.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from neural_jepa.pipeline import parse_timeframe


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--bars-db", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--start", type=parse_timeframe, default=1)
    p.add_argument("--end", type=parse_timeframe, default=35)
    args = p.parse_args(argv)
    if args.bars_db.name != "bars.sqlite3" or not args.bars_db.is_file():
        p.error("--bars-db must be a readable copied bars.sqlite3")
    if not 1 <= args.start <= args.end <= 35:
        p.error("interval range must be within 1m..35m")
    script = Path(__file__).with_name("neural_jepa") / "pipeline.py"
    for minutes in range(args.start, args.end + 1):
        timeframe = f"{minutes}m"
        output = args.output_root / timeframe
        command = [sys.executable, str(script), "--bars-db", str(args.bars_db),
                   "--output-dir", str(output), "--timeframe", timeframe,
                   "--steps", str(args.steps)]
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
