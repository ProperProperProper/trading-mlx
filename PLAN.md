# Trading-Specific MLX Fine-Tuning Plan

## Goal
Fine-tune a **7B target model** (`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`) and an aligned **0.5B speculative draft model** (`mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit`) on Apple Silicon using **JEPA** state representations and historical backtest outcomes. Training and evaluation are strictly offline: JEPA features, historical episodes, and held-out tests only. Paper trading is out of scope.

---

## Execution Rules

- Work only in this repository.
- Use JEPA representations, historical/offline data, and held-out tests only.
- All experiments are blind walk-forward backtests: each decision can use only
  data available before its timestamp; later validation/test windows are never
  used to train, select, or tune the model.
- Paper trading, live exchange connectivity, live orders, and deployment are out of scope.
- Do not train a model until the dataset and leakage gates below pass.
- The final test split is immutable once model or evaluation decisions begin.
- Profitable/high-drawdown candidates are refinement inputs, not LM labels by
  themselves. Only the exact post-refinement staged-backtest candidate may be
  handed to the per-decision exporter.
- Do not consume `backtest_stats.json`, `backtest_result_metadata.json`,
  `profitable_strategy_params`, or randomized-research rankings as training
  labels; they are aggregate/seed evidence and lack per-decision attribution.

## Phase 0: Repository & Environment Gate

- Confirm the installed MLX-LM version and supported CLI flags.
- Use `/Users/local.local/.local/bin/mlx_lm.*` executables; system `python3` does not provide `mlx_lm`.
- Freeze Python/MLX/model identifiers and seeds in manifests.
- Keep all generated artifacts under this repository and out of version control where appropriate.

Gate: environment report exists and commands use supported flags.

## Phase 1: Dataset Schema & Export (Backtesting + JEPA)

### 1.0 Canonical JEPA integration

The canonical JEPA source is the deterministic Rust implementation in
`../BYBIT-BTC-Unified-Grid-Trader/crates/strategy/src/jepa.rs`. It computes
causal features from completed 4-minute candles. `trading-mlx` consumes its
read-only export; it does not recreate or approximate the encoder in Python.

Create a copied SQLite snapshot of `bars.sqlite3`, then run:

```sh
./scripts/export_bybit_jepa.sh /path/to/snapshot/bars.sqlite3 ./source-export/jepa_features.jsonl
```

The exporter reads only `bars`, emits `bybit-jepa-v1` JSONL, and excludes
`state.sqlite3`, paper state, live fills, and exchange/order paths. Historical
labels must still come from offline candle/backtest replay, not aggregate
research summaries alone.

### 1.1 Episode Format (`messages` JSONL)
Each line in `data/train.jsonl`, `data/valid.jsonl`, and `data/test.jsonl` should follow `mlx_lm.lora` chat format:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a disciplined BTC perpetuals trading assistant. Output structured JSON with action, size_pct, stop_loss_pct, take_profit_pct, and rationale."
    },
    {
      "role": "user",
      "content": "Market State:\n- Symbol: BTCUSDT\n- Price: 92450.0\n- 1h/4h/24h Return: +0.4% / +1.2% / +3.1%\n- Realized Vol (24h): 2.8%\n- Funding Rate: 0.012%\n- Open Interest Delta: +1.8%\n\nJEPA Latent Summary:\n- Regime: trending_up (conf: 0.81)\n- Latent Momentum: +0.64\n- Predicted 4h Drift: +0.9%"
    },
    {
      "role": "assistant",
      "content": "{\"action\": \"LONG\", \"size_pct\": 15, \"stop_loss_pct\": 1.2, \"take_profit_pct\": 2.8, \"rationale\": \"Positive JEPA latent momentum aligned with rising OI and moderate funding.\"}"
    }
  ]
}
```

### 1.2 Filtering & Balancing Backtest Episodes
- **Quality filter**: Select episodes from backtests with positive risk-adjusted return (e.g., trade Sharpe > 0, no excessive drawdown).
- **Regime balance**: Sample evenly across `trending_up`, `trending_down`, and `chop/range` so the model does not develop a directional bias.
- **No lookahead**: Only include features available *at or before* decision timestamp `t`.
- Require stable episode/instrument identifiers, explicit UTC timestamps, labels, and JEPA provenance.
- Join by instrument/timeframe and point-in-time availability, not timestamp alone.
- Pass only an explicit JEPA payload allowlist into the model prompt; keep provenance in sidecar metadata.
- Reject missing labels; never silently convert missing labels to `HOLD`.

### 1.3 Walk-Forward Time Split
Split strictly by timestamp (never random shuffle):
- `data/train.jsonl`: oldest ~70% of episodes
- `data/valid.jsonl`: middle ~15% of episodes (used for validation loss / early stopping)
- `data/test.jsonl`: most recent ~15% of episodes (held out for final out-of-sample evaluation)

Phase 1 deliverables: versioned input contracts, deterministic exporter, sidecar metadata, manifest, and representative fixtures.

Gate: strict schema validation, no-lookahead audit, split isolation, and byte-identical regeneration pass.

## Phase 2: Dataset Hardening & Leakage Audit

- Validate action and numeric ranges, finite values, timestamp ordering, IDs, and split boundaries.
- Enforce feature invariants: `event_at <= available_at <= decision_at`.
- Add label-horizon purge/embargo rules where episode windows overlap split boundaries.
- Balance training data only after chronological splitting; leave validation/test distributions natural.
- Record input/output hashes, rejection reasons, source schema, encoder identity, sampling policy, and configuration.
- Add golden fixtures and an independent leakage report.

Gate: the strict validator and leakage audit pass on the full available historical dataset.

## Phase 2.5: Train the Neural JEPA Artifact

The published app's Rust JEPA remains the causal reference. The learned JEPA
is a separate MLX artifact trained from completed candles in a copied,
read-only `bars.sqlite3` snapshot.

```sh
/Users/local.local/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/neural_jepa/pipeline.py \
  --bars-db /path/to/snapshot/bars.sqlite3 \
  --output-dir ./artifacts/neural-jepa \
  --window 32 \
  --horizon 3 \
  --steps 1000
```

The artifact uses a context encoder, EMA target encoder, predictor, stop-
gradient target latents, multi-step future prediction loss, train-only
normalization, and chronological splits. It writes SafeTensors weights,
configuration/normalization metadata, a source-hash manifest, and neural
latent JSONL for all three splits.

Gate: checkpoint reload, deterministic source manifest, causal timestamp
provenance, and held-out representation export pass before Qwen fine-tuning.

## Phase 2.75: Export Per-Decision BYBIT Strategy Labels

The BYBIT staged reports currently contain aggregate trades, but some reports
do not persist `strategy_snapshot.signal_time`. Aggregate `entry_time` values
must never be substituted for decision timestamps.

Add a canonical offline exporter in the BYBIT repository that replays the
completed 4-minute strategy path and emits one record per scored decision:

- decision timestamp and observation window;
- causal Rust JEPA features/forecast;
- explicit `LONG`, `SHORT`, or `HOLD` action;
- next-candle execution timestamp;
- stop-loss/take-profit values;
- label horizon and purge metadata;
- matched trade outcome and provenance hashes.

The exporter may read only a copied `bars.sqlite3` snapshot, `bars`,
`market_events`, and selected staged research configuration. It must not read
paper/live state or order/fill recovery databases.

Gate: every scored decision has an auditable label or explicit replay rejection,
all trade-to-signal mappings use `signal_time`, and the output passes the
`trading-mlx` JEPA-label integration validator.

## Phase 2.8: Pre-training Risk-Target Preparation

`scripts/prepare_risk_targets.py` consumes refined offline candidate outcomes
and records the deterministic objective:

```text
reward = profit - lambda * max_drawdown
```

It requires finite profit and nonnegative max drawdown, preserves every input
candidate, records profitability and ranking metadata, and does not train or
modify a model. The output is an intermediate risk-target artifact used by the
handoff gate. Deterministic output and explicit numeric fields are required.

Gate: risk-target tests pass and the artifact is generated from the matching
refinement sidecar before LM training.

## Phase 2.9: Profitable / High-Drawdown Refinement Handoff

This phase is the required bridge between BYBIT research refinement and LM
training. It gates existing artifacts without modifying the BYBIT repository.

The refinement implementation and eligibility rules live in:

```text
../BYBIT-BTC-Unified-Grid-Trader/crates/strategy/src/staged_research.rs
```

The staged app cycle persists:

```text
$BYBIT_BTC_GRID_DATA_DIR/research/staged-jepa-BTCUSDT-*.json
$BYBIT_BTC_GRID_DATA_DIR/research/staged-backtest-BTCUSDT-*.json
```

The authoritative LM source is the matching `staged-backtest-*.json` whose
`full_window` candidate is the exact selected post-refinement candidate. It
must show positive full-window net return, satisfy the active staged drawdown
gate, preserve exact candidate/parameter provenance, and include doubled-cost
robustness bound to the same candidate.

Do not use these aggregate/provenance-only artifacts as labels:

```text
strategies/BTCUSDT/backtest_stats.json
strategies/BTCUSDT/backtest_result_metadata.json
profitable_strategy_params (SQLite table)
research/jepa-randomized-*.json
research/alternative-grid-*.json
```

The standalone command below is exploratory evidence only, not a substitute
for the staged post-refinement report:

```sh
cd /Users/local.local/Projects/BYBIT-BTC-Unified-Grid-Trader
cargo run -p tr-strategy --example jepa_randomized_research
```

The exact offline handoff is:

```sh
cd /Users/local.local/Projects/trading-mlx
./scripts/run_bybit_label_export.sh \
  /path/to/snapshot/bars.sqlite3 \
  /path/to/research/staged-backtest-BTCUSDT-<stamp>-<attempt>.json \
  ./source-export/bybit_decisions.jsonl
./scripts/prepare_jepa_training_data.sh \
  --bars-snapshot /path/to/snapshot/bars.sqlite3 \
  --report /path/to/research/staged-backtest-BTCUSDT-<stamp>-<attempt>.json \
  --labels ./source-export/bybit_decisions.jsonl \
  --refinements /path/to/refined-candidates.jsonl \
  --latents ./artifacts/neural-jepa/latents.jsonl \
  --output-dir ./data
python3 scripts/validate_dataset.py --data-dir ./data --strict
./scripts/train_models.sh
```

The trading-mlx files in this handoff are:

```text
scripts/run_bybit_label_export.sh
scripts/prepare_jepa_training_data.sh
scripts/integrate_jepa_labels.py
scripts/validate_dataset.py
scripts/train_models.sh
tests/test_bybit_label_pipeline.py
tests/test_refinement_lm_gate.py
```

Training is blocked if the staged report, label export, neural latent
manifest, aligned metadata, and strict dataset manifest disagree on symbol,
timeframe, decision timestamps, source hashes, split membership, or the exact
post-refinement candidate.

`run_bybit_label_export.sh` emits per-decision labels only. The refined
candidate artifact is a separate required input to
`prepare_jepa_training_data.sh`; that step invokes `prepare_risk_targets.py`
and fails closed if the artifact is absent or its profit/drawdown fields are
invalid. Risk-target ranking is metadata and does not replace per-decision
labels.

### Phase 2.9 gate

The gate is `FAIL` if the report is aggregate-only, is not
`staged-backtest-*.json`, lacks exact `full_window` provenance, is not the
selected post-refinement candidate, lacks positive full-window return, violates
the active staged drawdown contract, lacks same-candidate doubled-cost
robustness, or contains any trade without `strategy_snapshot.signal_time`.
Labels must never be reconstructed from `entry_time`, aggregate stats, or
rankings. Every exported decision must retain causal completed-candle and
next-candle execution provenance, and neural JEPA latents must cover exactly
the exported decision keys.

`tests/test_refinement_lm_gate.py` is the trading-mlx contract test for this
phase. It does not modify or test the BYBIT core exporter implementation.

---

## Phase 3: Fine-Tune the 7B Target Model

### 2.1 LoRA Training
```sh
/Users/local.local/.local/bin/mlx_lm.lora \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --train \
  --data ./data \
  --iters 600 \
  --batch-size 1 \
  --grad-accumulation-steps 4 \
  --fine-tune-type lora \
  --num-layers 8 \
  --learning-rate 1e-5 \
  --val-batches 25 \
  --steps-per-eval 100 \
  --adapter-path ./adapters-7b-trading \
  --seed 42
```
- Watch `val_loss`: stop or roll back if `val_loss` starts rising while `train_loss` keeps dropping.

### 2.2 Fuse 7B Adapter
```sh
/Users/local.local/.local/bin/mlx_lm.fuse \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter-path ./adapters-7b-trading \
  --save-path ./custom-7b-trading
```

---

## Phase 4: Align the 0.5B Draft Model

Train the 0.5B model on the **exact same** `./data` so its token distribution and JSON output format match `./custom-7b-trading` (maximizing speculative decoding acceptance rate).

### 3.1 LoRA Training
```sh
/Users/local.local/.local/bin/mlx_lm.lora \
  --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit \
  --train \
  --data ./data \
  --iters 600 \
  --batch-size 4 \
  --fine-tune-type lora \
  --num-layers 16 \
  --learning-rate 2e-5 \
  --val-batches 25 \
  --steps-per-eval 100 \
  --adapter-path ./adapters-0.5b-trading \
  --seed 42
```

### 3.2 Fuse 0.5B Adapter
```sh
/Users/local.local/.local/bin/mlx_lm.fuse \
  --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit \
  --adapter-path ./adapters-0.5b-trading \
  --save-path ./custom-0.5b-trading
```

## Phase 4.5: Native Local Model Recompilation

This phase is implemented but intentionally not run. Recompilation means
offline fusion of the approved LoRA adapters into local MLX model directories.
It uses native Python orchestration. No Bash recompilation
implementation or wrapper is permitted.

The required entry point is:

```text
scripts/recompile_local_model.py
```

It is dry-run by default. The dry-run must print the planned fusion command,
verify the base model/adapter/output paths, and write no fused model files.
Writing artifacts requires the explicit `--execute` flag.

### Exact command flow

From `/Users/local.local/Projects/trading-mlx`, first review without writes:

```sh
/Users/local.local/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/recompile_local_model.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter ./adapters-7b-trading \
  --output ./custom-7b-trading

/Users/local.local/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/recompile_local_model.py \
  --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit \
  --adapter ./adapters-0.5b-trading \
  --output ./custom-0.5b-trading
```

Only after all dataset, refinement, leakage, and adapter gates pass:

```sh
/Users/local.local/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/recompile_local_model.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter ./adapters-7b-trading \
  --output ./custom-7b-trading \
  --execute
```

Run the execute command separately for the 0.5B model when ready. The Python
gate may invoke the installed `/Users/local.local/.local/bin/mlx_lm.fuse`
primitive internally. The optional `--dataset` and `--jepa` arguments add
provenance hashes to the manifest; they are not currently required by the
script. Do not add a shell wrapper or bypass the gate with direct
recompilation commands in the end-to-end workflow.

### Required artifacts

Inputs:

```text
data/train.jsonl
data/valid.jsonl
data/test.jsonl
data/manifest.json
data/*.metadata.jsonl
artifacts/neural-jepa/manifest.json
artifacts/neural-jepa/neural_jepa.safetensors
adapters-7b-trading/adapter_config.json
adapters-0.5b-trading/adapter_config.json
```

Outputs per invocation:

```text
custom-7b-trading/  (or custom-0.5b-trading/)
```

The current script validates the base model path, adapter configuration,
distinct output path, forbidden runtime paths, and optional GGUF path. With
`--execute`, it writes a recompilation manifest and records dataset/JEPA hashes
when those optional provenance inputs are supplied. Each fused directory must
contain valid MLX configuration and weight artifacts before Phase 5 begins.

Gate status: `BLOCKED` until the final dataset/test split is frozen and all
prior gates pass; `PASS` after each approved native fusion completes and its
output is inspected. Current status is implemented and intentionally not run.

---

## Phase 5: Held-Out Testing & Offline Inference

- Run MLX-LM held-out loss testing against `data/test.jsonl` without retraining.
- Run deterministic generation with temperature `0` and fixed token limits.
- Validate every generated decision as strict JSON; reject malformed outputs.
- Persist raw outputs, parsed decisions, hashes, latency, and configuration.

The implemented generated-output evaluator is:

```sh
python3 scripts/evaluate_generated_outputs.py \
  --bars /path/to/aligned-bars.jsonl \
  --baseline /path/to/baseline.jsonl \
  --refined /path/to/refined.jsonl \
  --model /path/to/model.jsonl \
  --artifact-dir ./evaluation \
  --fee-bps 1 --slippage-bps 1 --funding-bps 0
```

It performs strict output validation and deterministic same-bar replay for all
three strategies. It writes `metrics.json`, `comparison.json`, per-strategy
trade/equity artifacts, and an offline manifest. It does not train a model or
place paper/live orders. The replay uses aligned `{entry, exit}` rows; it is
an evaluation harness, not a replacement for the BYBIT canonical replay.

### 4.1 Optional local inference with speculative decoding
```sh
/Users/local.local/.local/bin/mlx_lm.server \
  --model ./custom-7b-trading \
  --draft-model ./custom-0.5b-trading \
  --num-draft-tokens 6 \
  --port 8080
```

### 4.2 Evaluation Checklist (`data/test.jsonl` only)
- **Format validity**: 100% valid JSON responses matching the schema.
- **Trading metrics (out-of-sample)**: Sharpe ratio, max drawdown, win rate, profit factor vs. baseline strategy.
- **Inference speed**: Tokens/sec and draft-token acceptance rate with `--num-draft-tokens 6`.
- **JEPA alignment**: Confirm predictions use the supplied JEPA regime, momentum, and drift features without lookahead.
- **Reproducibility**: Record model, adapter, dataset split, seed, and evaluation configuration for every test run.

## Phase 6: Historical Offline Replay & Baselines

- Replay model decisions against immutable historical bars with declared fees, slippage, funding, sizing, and execution rules.
- Compare against flat, always-long, always-short, JEPA-only, historical-policy, and unfine-tuned-model baselines.
- Report results by JEPA regime and rolling time window.
- Report uncertainty and classify fewer than 20 trades as inconclusive.

Gate: deterministic replay, realistic costs included, and baseline/evaluation reports complete.

## Phase 6.5: Local Dashboard

Dashboard status is **implemented, local-only, and read-only**. The native
Python entry point is:

```sh
python3 scripts/dashboard.py --root . --bars-db /path/to/copied/bars.sqlite3
```

Open `http://127.0.0.1:8765`. It auto-refreshes JEPA, dataset, refinement,
evaluation, adapter, recompilation, and safe bars metadata. Do not substitute
`mlx_lm.server` or any BYBIT application server for this dashboard.

The dashboard displays evaluator outputs:

- total return;
- maximum drawdown;
- Sharpe ratio;
- win rate;
- profit factor;
- trade count;
- exposure rate;
- equity curves; and
- baseline/refined/model comparison deltas.

They are stored in `evaluation/metrics.json`, `evaluation/comparison.json`,
per-strategy trade/equity files, and the evaluation manifest when evaluation
has been run.

The dashboard is read-only over local artifacts, exposes no write path, and
has no access to exchange connectivity, live data, order state, paper state,
account state, or credentials. It binds to localhost by default. Its API
endpoints are `/api/status`, `/api/artifacts`, and `/api/bars`.

## Phase 6.75: Autonomous Offline Orchestration

Generated-output evaluation remains an offline, separately invoked gate.

Status: **implemented, resumable, and offline-only**.

The native Python runner is `scripts/orchestrate_pipeline.py`. It supports a
dry-run plan by default and continuous execution only with explicit
`--execute --watch` authorization:

```sh
python3 scripts/orchestrate_pipeline.py \
  --bars-snapshot /path/to/copied/bars.sqlite3 \
  --report /path/to/staged-backtest.json \
  --latents ./artifacts/neural-jepa/latents.jsonl \
  --train --execute --watch --interval 300
```

It fingerprints declared inputs and commands, locks execute-mode runs, retries
failures, atomically records stage state, and skips unchanged completed stages
whose declared file outputs still exist. The dashboard is only a five-second
read-only view of that state; it does not start the runner.

### Planned stage tree

```text
immutable bars.sqlite3 snapshot
└─ source/safety validation
   ├─ canonical BYBIT JEPA export
   ├─ Neural JEPA training and latent export
   ├─ custom refinement ingestion and risk-target preparation
   ├─ per-decision BYBIT label export
   ├─ JEPA/label join and strict dataset validation
   ├─ optional LM training (explicit execution gate)
   └─ capability evaluation (when all capability inputs are supplied)
```

The orchestrator's implemented scope ends at dataset validation, optional
training, and optional capability evaluation. Local adapter recompilation and
dashboard serving are separate manual commands and are not started by this
runner.

Capability evaluation is enabled only when all of these are supplied:

```text
--model-output PATH
--baseline-output PATH
--refined-output PATH
--canonical-jepa PATH
--strategy-labels PATH
--metadata PATH
--evaluation-dir PATH
```

It runs `scripts/evaluate_capabilities.py` after strict dataset validation and
requires identical decision-key coverage across canonical JEPA, labels,
metadata, and all three generated-output files. It writes capability metrics,
baseline/refined comparisons, drawdown attribution by action/agreement/regime,
and an offline manifest. It never trains or executes live/paper trading.

The direct command is:

```sh
python3 scripts/evaluate_capabilities.py \
  --model-output /path/to/model.jsonl \
  --baseline-output /path/to/baseline.jsonl \
  --refined-output /path/to/refined.jsonl \
  --canonical-jepa /path/to/canonical-jepa.jsonl \
  --strategy-labels /path/to/strategy-labels.jsonl \
  --metadata /path/to/aligned-metadata.jsonl \
  --artifact-dir ./evaluation
```

The completed implementation gate is schema validation, stable-key alignment,
canonical-JEPA/strategy-label comparison, drawdown attribution, baseline and
refined comparison, and an `offline_only` manifest. This documents the gate
and its tests; it does not claim a production-data pass without the six aligned
input files.

### Required safety limits

The orchestrator currently enforces:

- path-level rejection of `state.sqlite3`, paper/live, order, execution, and
  fallback paths;
- delegation to the existing exporter, preparation, and strict dataset
  validation gates;
- model training is explicitly authorized with `train_models.sh --execute`;
- no order, paper, live, or exchange execution code is invoked.

It does not itself prove that an explicitly supplied SQLite file is immutable,
run generated-output evaluation, run recompilation, or start the dashboard.
Those are separate stages and retain their own gates.

The orchestrator must not place orders, paper-trade, connect to an exchange,
consume a live network feed, modify account state, or deploy a model. Automatic
mode may read a configured local historical bars database read-only to create
an immutable snapshot; that source access is not exchange connectivity or
execution. It must not use a dashboard refresh or an external scheduler as
implicit authorization.

### Resume contract

Resume state is stored at `artifacts/orchestrator-state.json` by default. A
changed declared input or command fingerprint reruns that stage; matching
completed stages are skipped when declared file outputs exist. State is
written through a temporary file and atomic replace, and the execute-mode
lock blocks concurrent runs. Resume covers only the orchestrator's declared
stages; it does not resume evaluation, recompilation, or dashboard serving.

## Phase 7: Reproducibility & Completion Review

- Re-run the complete offline pipeline from frozen inputs.
- Verify identical input hashes, decisions, trades, and metrics.
- Package manifests, model hashes, dataset hashes, leakage report, metrics, and configuration.
- Final status is `FAIL`, `INCONCLUSIVE`, or `PASS`; never call a result validated if any hard gate fails.
