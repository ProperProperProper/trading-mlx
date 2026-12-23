#!/usr/bin/env bash
set -euo pipefail
echo "Standalone trading-mlx does not execute the trading bot exporter." >&2
echo "Use scripts/ingest_offline_labels.py with a copied offline label export." >&2
exit 2
