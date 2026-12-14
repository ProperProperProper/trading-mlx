#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; DATA="${1:-$ROOT/data}"
[[ -d "$DATA" ]] || { echo "dataset unavailable: $DATA" >&2; exit 2; }
for f in train.jsonl valid.jsonl test.jsonl; do [[ -s "$DATA/$f" ]] || { echo "missing dataset: $DATA/$f" >&2; exit 2; }; done
PYTHONPATH="$ROOT/scripts" python3 "$ROOT/scripts/validate_dataset.py" --data-dir "$DATA" --strict
"$ROOT/scripts/train_models.sh"
echo "Offline scaffold ready; no training or inference was run." >&2
