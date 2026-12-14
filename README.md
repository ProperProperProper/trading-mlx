# Trading MLX

Trading-specific fine-tuning pipeline for **Qwen2.5-Coder-7B-Instruct-4bit** (target) and **Qwen2.5-Coder-0.5B-Instruct-4bit** (speculative draft) using **JEPA** latent representations, **backtesting** outcomes, and **MLX-LM**.

## Structure

- `data/` — `train.jsonl`, `valid.jsonl`, and `test.jsonl` (walk-forward time-split)
- `scripts/` — dataset export, training, and evaluation scripts
- `PLAN.md` — full training & validation plan
