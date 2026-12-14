# trading-mlx

`trading-mlx` is an offline Apple-Silicon workspace for training, refining, evaluating, and recompiling local trading models. It turns the BYBIT BTC Unified Grid Trader's historical strategy behavior into JEPA-informed MLX model artifacts that can be retrained locally without placing trades.

## Purpose

The project exists to turn causal market states and historical strategy behavior into improved local model artifacts. Its objective is to learn profitable decisions while identifying and reducing unnecessary drawdown.

It achieves this by combining four layers:

1. The published BYBIT trader supplies the canonical causal JEPA features and deterministic strategy replay.
2. A learned Neural JEPA compresses completed-candle history into predictive latent representations using an EMA target encoder.
3. Offline strategy refinement investigates whether drawdown comes from entries, exits, or grid/exposure construction, then scores profitable lower-drawdown variants.
4. MLX-LM fine-tunes local Qwen models on point-in-time JEPA states and explicit per-decision strategy labels, evaluates them chronologically, and produces local artifacts for recompilation.

The model is never trained directly from aggregate rankings or summary statistics. Every training decision must have an explicit action, causal timestamp, strategy provenance, and replayable label.

This repository trains and recompiles local model artifacts only. It does not place orders, connect to an exchange, paper-trade, or deploy a trading model.

## Related repository

The canonical deterministic JEPA and strategy replay live in:

```text
../BYBIT-BTC-Unified-Grid-Trader
```

`trading-mlx` consumes read-only exports; it does not duplicate or silently approximate the BYBIT strategy implementation.

## Hard rules

- No live trading, paper trading, exchange connectivity, or order submission.
- Completed candles only; no future feature or label leakage.
- Chronological train/validation/test splits; never random shuffling.
- The final test split is immutable once model decisions begin.
- Never use runtime state, fills, order recovery, credentials, or account DBs.
- Aggregate profitability and rankings are not per-decision labels.
- Refinements must use identical candles, fees, slippage, and provenance.

## Repository layout

```text
PLAN.md                                Detailed phases and gates
scripts/neural_jepa/pipeline.py       Learned Neural JEPA training/export
scripts/export_bybit_jepa.sh           Canonical BYBIT JEPA export wrapper
scripts/run_bybit_label_export.sh      Offline per-decision label export
scripts/prepare_risk_targets.py        Profit/drawdown target preparation
scripts/prepare_jepa_training_data.sh  JEPA/label join and dataset build
scripts/validate_dataset.py            Schema and leakage validation
scripts/train_models.sh                MLX-LM 7B/0.5B LoRA commands
scripts/evaluate_model.py              Held-out model evaluation
scripts/replay_backtest.py             Offline decision replay
tests/                                 Pipeline and contract tests
```

Generated datasets, Neural JEPA checkpoints, adapters, compiled model files, databases, and caches are ignored by Git and must be regenerated locally from an approved snapshot.

## Requirements

- macOS with Apple Silicon and Metal support
- Rust toolchain for the BYBIT exporter
- Python 3, MLX, and MLX-LM
- A read-only copy of BYBIT `bars.sqlite3`
- A matching offline staged-backtest report

The current launcher expects MLX-LM at `/Users/local.local/.local/bin/mlx_lm.lora` and managed Python at `/Users/local.local/.local/share/uv/tools/mlx-lm/bin/python`. Adjust these paths for another machine; never commit credentials.

## Workflow

### 1. Train Neural JEPA

```sh
/Users/local.local/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/neural_jepa/pipeline.py \
  --bars-db /path/to/copied/bars.sqlite3 \
  --output-dir ./artifacts/neural-jepa \
  --window 32 --horizon 3 --steps 1000 --seed 42
```

The artifact uses a context encoder, predictor, EMA target encoder, stop-gradient targets, multi-step prediction loss, train-only normalization, causal timestamps, and source hashes.

### 2. Export BYBIT decisions and refinements

```sh
./scripts/run_bybit_label_export.sh \
  /path/to/copied/bars.sqlite3 \
  /path/to/research/staged-backtest-BTCUSDT-<stamp>-<attempt>.json \
  ./source-export/bybit_decisions.jsonl
```

This also writes `bybit_decisions.jsonl.refinements.json`, containing candidate parameters, return, drawdown, profit factor, strategy hashes, seeds, and refinement eligibility. Profitable/high-drawdown candidates are refinement inputs, not automatic final labels. The selected post-refinement candidate must remain profitable under risk and robustness gates.

### 3. Prepare the supervised dataset

```sh
./scripts/prepare_jepa_training_data.sh \
  --bars-snapshot /path/to/copied/bars.sqlite3 \
  --report /path/to/research/staged-backtest-BTCUSDT-<stamp>-<attempt>.json \
  --labels ./source-export/bybit_decisions.jsonl \
  --latents ./artifacts/neural-jepa/latents.jsonl \
  --output-dir ./data
python3 scripts/validate_dataset.py --data-dir ./data --strict
```

Preparation fails closed if the refinement sidecar is absent, labels are not explicit, timestamps are future-dated, latent coverage is incomplete, or forbidden live/paper/order content is present.

### 4. Fine-tune and evaluate

Review commands first with `./scripts/train_models.sh`. Execute only after the dataset gates pass:

```sh
./scripts/train_models.sh --execute
```

The launcher trains the local 7B target and 0.5B draft with deterministic LoRA settings and a 1,024-token cap chosen to cover observed examples without truncation, then runs held-out evaluation. The resulting local adapters can be merged/recompiled using installed MLX tooling. All work is offline.

## Risk refinement semantics

JEPA refinement is intended to diagnose whether drawdown comes from entry timing/filtering, exit behavior, or grid/exposure construction. Variants must be compared on identical data and costs. An improvement is valid only when it preserves positive profit while reducing max drawdown.

Risk-target preparation records:

```text
reward = profit - lambda * max_drawdown
```

It preserves all candidates as metadata and does not train a model itself. Multi-exit search and custom constrained strategy generation are roadmap work; any such candidate must pass the same causal replay, profit, drawdown, and robustness checks before entering training data.

## Tests

```sh
python3 -m pytest -q
bash -n scripts/*.sh
```

The Neural JEPA test is skipped when the active interpreter lacks MLX; run MLX-specific checks with the managed MLX interpreter. See [PLAN.md](PLAN.md) for complete phases, artifact contracts, leakage gates, and criteria.
