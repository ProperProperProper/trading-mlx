#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; DATA="${DATA_DIR:-$ROOT/data}"
if [[ "${1:-}" != "--execute" ]]; then
  echo "Training disabled by default. Use --execute only after reviewing commands."
  echo "/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --train --data $DATA --iters 600 --batch-size 1 --grad-accumulation-steps 4 --fine-tune-type lora --num-layers 8 --learning-rate 1e-5 --val-batches 25 --steps-per-eval 100 --max-seq-length 1024 --adapter-path $ROOT/adapters-7b-trading --seed 42"
  echo "/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit --train --data $DATA --iters 600 --batch-size 4 --fine-tune-type lora --num-layers 16 --learning-rate 2e-5 --val-batches 25 --steps-per-eval 100 --max-seq-length 1024 --adapter-path $ROOT/adapters-0.5b-trading --seed 42"
  echo "/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --data $DATA --test --test-batches -1 --adapter-path $ROOT/adapters-7b-trading --batch-size 1 --max-seq-length 1024 --seed 42"
  echo "/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit --data $DATA --test --test-batches -1 --adapter-path $ROOT/adapters-0.5b-trading --batch-size 4 --max-seq-length 1024 --seed 42"
  exit 0
fi
for f in train.jsonl valid.jsonl test.jsonl; do [[ -s "$DATA/$f" ]] || { echo "missing dataset: $DATA/$f" >&2; exit 2; }; done
[[ -x /Users/local.local/.local/bin/mlx_lm.lora ]] || { echo "missing MLX-LM executable" >&2; exit 2; }
/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --train --data "$DATA" --iters 600 --batch-size 1 --grad-accumulation-steps 4 --fine-tune-type lora --num-layers 8 --learning-rate 1e-5 --val-batches 25 --steps-per-eval 100 --max-seq-length 1024 --adapter-path "$ROOT/adapters-7b-trading" --seed 42
/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit --train --data "$DATA" --iters 600 --batch-size 4 --fine-tune-type lora --num-layers 16 --learning-rate 2e-5 --val-batches 25 --steps-per-eval 100 --max-seq-length 1024 --adapter-path "$ROOT/adapters-0.5b-trading" --seed 42
/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --data "$DATA" --test --test-batches -1 --adapter-path "$ROOT/adapters-7b-trading" --batch-size 1 --max-seq-length 1024 --seed 42
/Users/local.local/.local/bin/mlx_lm.lora --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit --data "$DATA" --test --test-batches -1 --adapter-path "$ROOT/adapters-0.5b-trading" --batch-size 4 --max-seq-length 1024 --seed 42
