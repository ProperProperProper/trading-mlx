# trading-mlx

`trading-mlx` is an offline Apple Silicon workspace for training, refining, evaluating, and recompiling local trading models. It turns Bybit BTC Strategy Lab (`bybit-btc-backtester` and `bybit-btc-paper-trader`) historical strategy behavior into JEPA-informed MLX model artifacts that can be retrained locally without placing trades.

## Purpose

The project exists to turn causal market states and historical strategy behavior into improved local model artifacts. Its objective is to learn profitable decisions while identifying and reducing unnecessary drawdown.

It achieves this by combining four layers:

1. Copied offline artifacts supply causal JEPA features and deterministic strategy-replay labels.
2. A learned Neural JEPA compresses completed-candle history into predictive latent representations using an EMA target encoder.
3. Offline strategy refinement investigates whether drawdown comes from entries, exits, or grid/exposure construction, then scores profitable lower-drawdown variants.
4. MLX-LM fine-tunes local Qwen models on point-in-time JEPA states and explicit per-decision strategy labels, evaluates them chronologically, and produces local artifacts for recompilation.

The model is never trained directly from aggregate rankings or summary statistics. Every training decision must have an explicit action, causal timestamp, strategy provenance, and replayable label.

This repository trains and recompiles local model artifacts only. It does not place orders, connect to an exchange, paper trade, or deploy a trading model.

## Standalone input boundary

`trading-mlx` consumes only user-supplied, copied offline artifacts. Prepare
the bars snapshot, staged report, labels, refinements, and JEPA latents outside
this repository, then pass their paths explicitly. This repository never
discovers, opens, or invokes a trading-bot workspace.

## Hard rules

- No live trading, paper trading, exchange connectivity, or order submission.
- Completed candles only; no future feature or label leakage.
- Chronological train/validation/test splits; never random shuffling.
- Blind walk-forward only: training uses past backtest windows, validation is
  later, and the final test window remains unseen until final evaluation.
- The final test split is immutable once model decisions begin.
- Never use runtime state, fills, order recovery, credentials, or account DBs.
- Aggregate profitability and rankings are not per-decision labels.
- Refinements must use identical candles, fees, slippage, and provenance.

## Repository layout

```text
PLAN.md                                Detailed phases and gates
scripts/neural_jepa/pipeline.py       Learned Neural JEPA training/export
scripts/run_jepa_interval_sweep.py     1m..35m Neural JEPA interval sweep
scripts/export_bybit_jepa.sh           Disabled bot-export compatibility stub
scripts/run_bybit_label_export.sh      Disabled bot-export compatibility stub
scripts/ingest_offline_labels.py       Offline label and refinement ingestion
scripts/prepare_risk_targets.py        Profit/drawdown target preparation
scripts/prepare_jepa_training_data.sh  JEPA/label join and dataset build
scripts/validate_dataset.py            Schema and leakage validation
scripts/train_models.sh                MLX-LM 7B/0.5B LoRA commands
scripts/recompile_local_model.py       Native Python local recompilation gate
scripts/evaluate_model.py              Held-out model evaluation
scripts/evaluate_generated_outputs.py  Offline generated-output replay metrics
scripts/evaluate_capabilities.py      Canonical JEPA/label/baseline capability gate
scripts/replay_backtest.py             Offline decision replay
scripts/orchestrate_pipeline.py        Resumable offline pipeline orchestrator
scripts/dashboard.py                   Local read-only pipeline status dashboard
tests/                                 Pipeline and contract tests
```

## Local dashboard

The project includes a native Python, localhost-only, read-only dashboard. It
auto-refreshes pipeline status and displays JEPA, dataset, refinement,
evaluation, adapter, and recompilation state. It never trains, recompiles,
places orders, paper trades, connects to an exchange, or exposes artifact
contents through the UI.

Launch it from the repository root:

```sh
python3 scripts/dashboard.py \
  --root . \
  --bars-db /path/to/copied/bars.sqlite3 \
  --host 127.0.0.1 \
  --port 8765
```

`--host` (default `127.0.0.1`, restricted to loopback `127.0.0.1`, `localhost`, or `::1`) and `--port` (default `8765`) configure the local bind address and port. Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The optional bars
snapshot is read-only and only aggregate bars/market-event metadata is exposed.
The JSON endpoints are `/api/status`, `/api/artifacts`, and `/api/bars`.

The available local evaluation artifacts are produced by:

```sh
python3 scripts/evaluate_generated_outputs.py \
  --bars /path/to/aligned-bars.jsonl \
  --baseline /path/to/baseline.jsonl \
  --refined /path/to/refined.jsonl \
  --model /path/to/model.jsonl \
  --artifact-dir ./evaluation \
  --fee-bps 1 --slippage-bps 1 --funding-bps 0
```

They contain total return, maximum drawdown, Sharpe ratio, win rate, profit
factor, trade count, exposure rate, equity curves, and baseline comparison
deltas in `evaluation/metrics.json`, `evaluation/comparison.json`, and the
per-strategy trade/equity files. These are files for local inspection, not a
dashboard display.

The dashboard reads immutable local artifacts read-only, binds to localhost by
default, and has no exchange, order, paper-state, account-state, or live-data
access.

## Autonomous offline orchestration

Status: **implemented, resumable, and offline-only**.

Run one dry-run plan with:

```sh
python3 scripts/orchestrate_pipeline.py \
  --bars-snapshot /path/to/copied/bars.sqlite3 \
  --report /path/to/staged-backtest.json \
  --latents ./artifacts/neural-jepa/latents.jsonl
```

Run continuously, with a five-minute polling interval, only when you want the
offline stages to execute:

```sh
python3 scripts/orchestrate_pipeline.py \
  --bars-snapshot /path/to/copied/bars.sqlite3 \
  --report /path/to/staged-backtest.json \
  --latents ./artifacts/neural-jepa/latents.jsonl \
  --train --execute --watch --interval 300
```

Neural JEPA supports every integer candle interval from `1m` through `35m`.
It reads a copied `bars.sqlite3` snapshot, uses existing interval data when
available, and otherwise causally aggregates complete contiguous `1m` candles.
To build persistent JEPA artifacts for the full interval matrix (this remains
offline model training; it does not run paper/live trading):

```sh
$HOME/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/run_jepa_interval_sweep.py \
  --bars-db artifacts/auto-snapshot/bars.sqlite3 \
  --output-root artifacts/jepa-intervals --steps 1000
```

Each interval is written under `artifacts/jepa-intervals/{1m..35m}` with its
own manifest and latents. The orchestrator `--interval 300` remains a watch
polling delay in seconds, not a market candle interval.

The runner fingerprints declared stage inputs, uses an exclusive lock during
execution, retries failures, records stage state with an atomic replace, and
skips unchanged completed stages. The dashboard refreshes its read-only view
every five seconds; it does not start the orchestrator.

The stage tree is:

```text
approved immutable bars.sqlite3 snapshot
└─ validate source and safety scope
   ├─ validate copied JEPA export
   ├─ train/export Neural JEPA
   ├─ ingest custom refinement and prepare risk targets
   ├─ ingest copied per-decision strategy labels
   ├─ join labels + latents and validate dataset
   ├─ optional LM training (--execute only)
   ├─ capability evaluation (when all capability inputs are supplied)
   └─ hand off to separate recompilation/dashboard commands
```

The implemented orchestrator stops after dataset validation, optional LM
training, and optional capability evaluation. Local adapter recompilation and
dashboard serving remain separate commands; they are not automatically
launched by `orchestrate_pipeline.py`.

Capability evaluation requires model, baseline, refined, canonical-JEPA,
strategy-label, and aligned metadata JSONL inputs. When all are supplied, the
orchestrator runs `scripts/evaluate_capabilities.py` after validation and
writes `evaluation/capability_metrics.json`,
`evaluation/capability_comparison.json`, and `evaluation/manifest.json`.
The direct deterministic command is:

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

The completed gate validates exact output schemas and identical decision-key
coverage, then records strategy-label agreement, canonical-JEPA action/regime
coverage, drawdown attribution, and baseline/refined comparisons. It is an
offline analysis step only: it does not train, place orders, or run live or
paper execution. A real-data gate is not claimed until these aligned inputs
are supplied and the command completes successfully.

Safety limits enforced by the orchestrator are:

- read-only copied `bars.sqlite3` input only;
- no `state.sqlite3`, paper state, live state, order state, credentials, or
  exchange connectivity;
- path-level rejection of state/paper/live/order/execution/fallback inputs and
  outputs;
- delegation to the existing completed-candle, refinement, dataset, and
  leakage validation scripts before the training stage;
- `train_models.sh` requires explicit `--execute`;
- no paper trading, live trading, order submission, or deployment.

In automatic mode, the orchestrator creates a read-only local snapshot from
the configured historical bars database before processing it. It does not
open an exchange connection or submit orders. The orchestrator itself does not
validate a live SQLite connection, run the
generated-output evaluator, run recompilation, or start the dashboard. Those
remain separate gated steps with their own safety checks.

Resume state is stored in `artifacts/orchestrator-state.json` by default. A
changed declared input or command fingerprint causes that stage to run again;
a matching completed stage is skipped when its declared file outputs exist.
State is written through a temporary file and atomic replace. The execution
lock prevents concurrent execute-mode runs. Resume does not imply evaluation,
recompilation, or deployment; those are separate manual stages.

Generated datasets, Neural JEPA checkpoints, adapters, compiled model files, databases, and caches are ignored by Git and must be regenerated locally from an approved snapshot.

## Requirements

- macOS with Apple Silicon and Metal support
- Python 3.10+, MLX, and MLX-LM
- A copied offline `bars.sqlite3` snapshot
- Matching copied offline report, labels, refinements, and JEPA latents

The training launcher (`scripts/train_models.sh`) resolves `MLX_LM_LORA` or `mlx_lm.lora` from `PATH`. Other examples reference the managed Python environment at `$HOME/.local/share/uv/tools/mlx-lm/bin/python` — adjust paths for your machine.

## Workflow

### 1. Train Neural JEPA

```sh
$HOME/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/neural_jepa/pipeline.py \
  --bars-db /path/to/copied/bars.sqlite3 \
  --output-dir ./artifacts/neural-jepa \
  --window 32 --horizon 3 --steps 1000 --seed 42
```

The artifact uses a context encoder, predictor, EMA target encoder, stop-gradient targets, multi-step prediction loss, train-only normalization, causal timestamps, and source hashes.

### 2. Ingest copied offline labels and refinements

```sh
python3 scripts/ingest_offline_labels.py \
  --source /path/to/copied/bybit_decisions.jsonl \
  --output ./source-export/bybit_decisions.jsonl \
  --refinements-source /path/to/copied/refinements.json
```

The ingestion step validates copied per-decision labels and the matching
refined-candidate artifact. The ingestion step does not connect to or invoke a
trading bot. The refinement artifact must contain finite profit, non-negative
max drawdown, candidate identity, and provenance for the same staged replay.
Profitable/high-drawdown candidates are refinement inputs, not automatic final
labels. The selected post-refinement candidate must remain profitable under
the Bybit replay and robustness gates.

### 3. Prepare the supervised dataset

```sh
./scripts/prepare_jepa_training_data.sh \
  --bars-snapshot /path/to/copied/bars.sqlite3 \
  --report /path/to/copied/staged-backtest.json \
  --labels ./source-export/bybit_decisions.jsonl \
  --refinements /path/to/refined-candidates.jsonl \
  --latents ./artifacts/neural-jepa/latents.jsonl \
  --output-dir ./data
python3 scripts/validate_dataset.py --data-dir ./data --strict
```

Preparation fails closed if the refinement sidecar is absent, labels are not explicit, timestamps are future-dated, latent coverage is incomplete, or forbidden live/paper/order content is present.

The preparation step invokes `scripts/prepare_risk_targets.py` on the supplied
refinement artifact and records the risk target `profit - lambda * max_drawdown`
for every candidate. This metadata is an input gate; it does not train the
model or turn aggregate rankings into labels.

### 4. Fine-tune and evaluate

Review commands first with `./scripts/train_models.sh`. Execute only after the dataset gates pass:

```sh
./scripts/train_models.sh --execute
```

The launcher trains the local 7B target and 0.5B draft with deterministic LoRA settings and a 1,024-token cap chosen to cover observed examples without truncation, then runs MLX-LM's held-out loss test. Full parsed-output evaluation is a separate offline step. The resulting local adapters can be merged/recompiled using installed MLX tooling. All work is offline.

After generating baseline, refined, and model JSONL decisions, run the full
offline **generated-output evaluation** with `scripts/evaluate_generated_outputs.py`. It validates
the strict decision schema and reports total return, max drawdown, Sharpe,
win rate, profit factor, trade count, exposure, equity curves, and baseline
comparisons under identical fees, slippage, and funding assumptions.

```sh
python3 scripts/evaluate_generated_outputs.py \
  --bars /path/to/aligned-bars.jsonl \
  --baseline /path/to/baseline.jsonl \
  --refined /path/to/refined.jsonl \
  --model /path/to/model.jsonl \
  --artifact-dir ./evaluation \
  --fee-bps 1 --slippage-bps 1 --funding-bps 0
```

## Local model recompilation

Local recompilation must use the native Python entry point
`scripts/recompile_local_model.py`. There is deliberately no Bash
recompilation implementation. The command is dry-run by default and cannot
write fused artifacts unless `--execute` is supplied.

Review the exact actions first:

```sh
$HOME/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/recompile_local_model.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter ./adapters-7b-trading \
  --output ./custom-7b-trading

$HOME/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/recompile_local_model.py \
  --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit \
  --adapter ./adapters-0.5b-trading \
  --output ./custom-0.5b-trading
```

After the dataset, refinement, leakage, and adapter gates are approved, opt
in explicitly:

```sh
$HOME/.local/share/uv/tools/mlx-lm/bin/python \
  scripts/recompile_local_model.py \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter ./adapters-7b-trading \
  --output ./custom-7b-trading \
  --execute
```

Run the same command separately for the 0.5B model and adapter when ready.
The Python gate validates one model, one adapter, and one distinct output per
invocation. Dataset and Neural JEPA gates must be completed separately before
this step. With `--execute`, it writes a deterministic recompilation manifest
containing input/output hashes, versions, options, and exact commands. Recompilation
is implemented and opt-in only; it is not executed automatically.

The native Python gate may invoke the installed MLX-LM fusion primitive;
do not replace it with a new shell wrapper or Bash implementation.

## MLX-LM LoRA fuse/export reference

Verified against MLX `0.32.5` and MLX-LM `0.32.2` using the managed executables:

```sh
MLX_BIN="$HOME/.local/bin"
```

After LoRA training has completed and the adapter directory contains its weights/config, fuse the adapter into the matching base Qwen model:

```sh
"$MLX_BIN/mlx_lm.fuse" \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --adapter-path ./adapters-7b-trading \
  --save-path ./fused-7b-trading
```

For the 0.5B model, use the matching base and adapter:

```sh
"$MLX_BIN/mlx_lm.fuse" \
  --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit \
  --adapter-path ./adapters-0.5b-trading \
  --save-path ./fused-0.5b-trading
```

Optional fuse/export flags:

```text
--dequantize                       write a dequantized fused model
--export-gguf --gguf-path PATH     additionally export GGUF weights
--trust-remote-code                only when the model requires trusted remote code
```

The fused MLX directory is the model path for offline generation. Do not run `mlx_lm.convert` on it merely to merge adapters. `mlx_lm.convert` is a separate Hugging Face/MLX conversion tool; its relevant flags are `--hf-path`/`--model`, `--mlx-path`, `--quantize`, `--dequantize`, `--q-bits`, `--q-group-size`, `--q-mode`, and `--dtype`.

If starting from a Hugging Face model that is not already MLX-formatted, convert it first, then train/fuse against that converted model:

```sh
"$MLX_BIN/mlx_lm.convert" \
  --hf-path <HF_MODEL_OR_LOCAL_HF_DIR> \
  --mlx-path ./base-qwen-mlx
```

Do not combine `--quantize` and `--dequantize`. Keep the base model family/quantization compatible with the adapter, preserve the adapter directory, and use a distinct `--save-path`; fusing in place risks overwriting the base or mixing adapter generations. `--lora-layers` is not a valid MLX-LM 0.32.2 flag; training uses `--num-layers`.

These direct commands are reference-only. Normal project recompilation must
go through the native Python gate above; model fusion, dequantization, GGUF
export, and recompilation are not executed by the dataset/evaluation
pipeline.

## Risk refinement semantics

JEPA refinement diagnoses whether drawdown comes from entry timing/filtering,
exit behavior, or grid/exposure construction. The Bybit refinement engine now
supports deterministic causal counterfactual attribution and up to five total
exit families, including the mandatory EMA safety exit. Variants are compared
on identical data and costs. An improvement is valid only when it preserves
positive profit while reducing max drawdown.

Risk-target preparation records:

```text
reward = profit - lambda * max_drawdown
```

It preserves all candidates as metadata and does not train a model itself.
Custom constrained strategy generation remains roadmap work; any such
candidate must pass the same causal replay, profit, drawdown, and robustness
checks before entering training data.

## Tests

```sh
python3 -m pytest -q
bash -n scripts/*.sh
```

The Neural JEPA test is skipped when the active interpreter lacks MLX; run MLX-specific checks with the managed MLX interpreter. See [PLAN.md](PLAN.md) for complete phases, artifact contracts, leakage gates, and criteria.

## Ecosystem

- [Hub (`bybit-btc-strategy-lab`)](https://github.com/ProperProperProper/bybit-btc-strategy-lab)
- [Website](https://properproperproper.github.io/bybit-btc-strategy-lab/)
- [Technical Thesis PDF](https://properproperproper.github.io/bybit-btc-strategy-lab/thesis_paper.pdf)
- [Backtester (`bybit-btc-backtester`)](https://github.com/ProperProperProper/bybit-btc-backtester)
- [Paper & Live Trader (`bybit-btc-paper-trader`)](https://github.com/ProperProperProper/bybit-btc-paper-trader)
