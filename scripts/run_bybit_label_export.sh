#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BYBIT_ROOT="${BYBIT_ROOT:-$ROOT/../BYBIT-BTC-Unified-Grid-Trader}"
BARS_DB="${1:-}"; REPORT="${2:-}"; OUTPUT="${3:-}"
fail(){ echo "run_bybit_label_export: $*" >&2; exit 2; }
[[ -n "$BARS_DB" && -n "$REPORT" && -n "$OUTPUT" ]] || fail "usage: $0 bars.sqlite3 staged-backtest.json labels.jsonl"
[[ "$(basename "$BARS_DB")" == "bars.sqlite3" && -r "$BARS_DB" ]] || fail "expected readable bars.sqlite3 snapshot"
[[ -r "$REPORT" ]] || fail "staged backtest report is not readable"
case "$BARS_DB $REPORT" in *state.sqlite3*|*paper*|*live*|*order*) fail "paper/live/order state is forbidden";; esac
[[ -d "$BYBIT_ROOT" ]] || fail "BYBIT repository not found: $BYBIT_ROOT"
 BARS_DB="$(cd "$(dirname "$BARS_DB")" && pwd)/$(basename "$BARS_DB")"
 REPORT="$(cd "$(dirname "$REPORT")" && pwd)/$(basename "$REPORT")"
 OUTPUT="$(cd "$(dirname "$OUTPUT")" && pwd)/$(basename "$OUTPUT")"
mkdir -p "$(dirname "$OUTPUT")"
cd "$BYBIT_ROOT"
cargo run --offline -p tr-strategy --example export_offline_decisions -- --bars-db "$BARS_DB" --report "$REPORT" --output "$OUTPUT"
"${PYTHON:-python3}" - "$OUTPUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); n=0
for i,line in enumerate(p.read_text().splitlines(),1):
 if not line.strip(): continue
 x=json.loads(line); n+=1
 if x.get("schema_version")!="bybit-trading-mlx-decision-v1" or not x.get("decision_ts") or not isinstance(x.get("label"),dict): raise SystemExit(f"unverifiable label at line {i}")
 if x["label"].get("action") not in {"LONG","SHORT","HOLD"}: raise SystemExit(f"invalid action at line {i}")
 p=x.get("provenance",{})
 if p.get("completed_candles_only") is not True or p.get("next_candle_execution") is not True: raise SystemExit(f"non-causal provenance at line {i}")
if not n: raise SystemExit("exporter produced no per-decision labels")
PY
