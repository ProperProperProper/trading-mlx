#!/usr/bin/env bash
set -euo pipefail

# Read-only bridge to the canonical JEPA implementation in the published app.
# It accepts only a copied bars.sqlite3 snapshot and never touches paper/live state.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BYBIT_ROOT="${BYBIT_ROOT:-$ROOT/../BYBIT-BTC-Unified-Grid-Trader}"
BARS_DB="${1:-}"
OUTPUT="${2:-$ROOT/source-export/jepa_features.jsonl}"

if [[ -z "$BARS_DB" ]]; then
  echo "usage: $0 /path/to/read-only/bars.sqlite3 [output.jsonl]" >&2
  exit 2
fi
if [[ "$(basename "$BARS_DB")" != "bars.sqlite3" ]]; then
  echo "refusing non-canonical input; expected a copied bars.sqlite3" >&2
  exit 2
fi
if [[ "$BARS_DB" == *state.sqlite3* || "$BARS_DB" == *paper* || "$BARS_DB" == *live* ]]; then
  echo "refusing paper/live state input" >&2
  exit 2
fi
if [[ ! -r "$BARS_DB" ]]; then
  echo "bars snapshot is not readable: $BARS_DB" >&2
  exit 1
fi
BARS_DB="$(cd "$(dirname "$BARS_DB")" && pwd)/$(basename "$BARS_DB")"
OUTPUT="$(cd "$(dirname "$OUTPUT")" && pwd)/$(basename "$OUTPUT")"

cd "$BYBIT_ROOT"
cargo run --offline -p tr-strategy --example export_jepa_dataset -- \
  --bars-db "$BARS_DB" \
  --output "$OUTPUT"
