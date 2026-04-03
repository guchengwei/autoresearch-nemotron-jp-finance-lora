# AutoResearch Nemotron JP Finance LoRA

[日本語版 README](README.ja.md)

This repository is inspired by Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch): keep the loop short, make the workflow inspectable, and make it easy to rerun end to end on a single machine.

This repo packages an AutoResearch-style workflow for:

- LoRA fine-tuning `nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese` on `Sakaji-Lab/JaFIn`
- benchmarking against a separately cloned and locally patched `japanese-lm-fin-harness`
- keeping the research loop reproducible and inspectable

The current research benchmark contract is:

- `chabsa-1.0-0.2`
- `cma_basics-1.0-0.2.1`
- `cpa_audit-1.0-0.2.1`
- `fp2-1.0-0.2.1`
- `security_sales_1-1.0-0.2.1`

Current best accepted result in this research line:

- run: `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- `score_primary=0.6718348877719228`
- base model: `0.5747012732006603`
- gain over base: `+0.0971336145712625`

## What is in this repo

- `program.md`: root research contract and operating rules
- `scripts/`: implementation shell scripts
- `src/autoresearch_nemotron_jp/`: implementation Python code
- `research/`: preserved benchmark snapshots and experiment ledger
- `japanese-lm-fin-harness/`: separately cloned benchmark harness kept at the repo root

## Quick start

1. Clone this repo.
2. Clone the benchmark harness next to it, or set `BENCHMARK_REPO_DIR` explicitly:

```bash
git clone https://github.com/pfnet-research/japanese-lm-fin-harness.git
```

3. Apply your local harness patches if you need the exact research contract used here.
4. Prepare the benchmark environment:

```bash
bash scripts/setup_env.sh
```

## Local fine-tune workflow

Train:

```bash
RUN_NAME=my_run bash scripts/run_train_jafin.sh --enable_thinking
```

Benchmark the merged checkpoint:

```bash
RUN_NAME=my_run \
BENCH_MODE=merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
```

## Reproduce current best

The current accepted best result in this repo is:

- source family: `attn_mamba_safe + enable_thinking + 2 epochs + lr=5e-5`
- exported checkpoint: `iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100`
- `score_primary=0.6718348877719228`
- base model: `0.5747012732006603`
- gain over base: `+0.0971336145712625`

To reproduce the same recipe family, train the stable source run and then export the earlier checkpoint instead of using the final checkpoint:

```bash
RUN_NAME=scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20 \
WANDB_ENTITY=gu-c \
TARGET_PRESET=attn_mamba_safe \
FORCE_TORCH_MAMBA=0 \
NUM_EPOCHS=2 \
LEARNING_RATE=5e-5 \
bash scripts/run_train_jafin.sh \
  --enable_thinking \
  --save_strategy steps \
  --eval_strategy steps \
  --save_steps 20 \
  --eval_steps 20
```

Then export checkpoint `100`:

```bash
python src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py \
  --output_dir /gen-ai/finance/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --run_name iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --target_preset attn_mamba_safe \
  --enable_thinking \
  --skip_training \
  --merge_and_save \
  --merge_from_checkpoint /gen-ai/finance/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-100 \
  --num_sanity_samples 0
```

Finally benchmark the merged export:

```bash
RUN_NAME=iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
BENCH_MODE=merged \
MODEL_PATH=/gen-ai/finance/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
```

Two details matter:

- the best point is an intermediate checkpoint, not the end-of-training checkpoint
- `research/current_best_benchmark.json` is the canonical accepted-best benchmark snapshot used for comparison

## Important caveats

- CHABSA `f1` is not a standard bounded F1. The harness uses `2class_adjusted_macro_f1_score_for_chabsa`, which multiplies macro F1 by `1.5`.
- The official `japanese-lm-fin-harness` leaderboard mixes local HF models and API-backed models in the same benchmark table, so this repo follows that convention when testing external APIs.
- In `japanese-lm-fin-harness/api_models.py`, the API path does not score multiple-choice options with true token loglikelihood. It generates a response, then resolves the answer by matching candidate choice strings in the output text.
- So API results here are aligned with the official harness convention, but they should still be read as official-harness comparable rather than strictly apples-to-apples with local HF likelihood scoring.

## Optional API checks

This repo keeps `scripts/run_api_fin_benchmark.sh` for cases where you want to test frontier API models under the same official harness setup.

Example:

```bash
RUN_NAME=api_openrouter_sonnet \
API_PROVIDER=openrouter \
API_MODEL=anthropic/claude-sonnet-4 \
OPENROUTER_API_KEY=... \
bash scripts/run_api_fin_benchmark.sh
```

## Publishing notes

This repo is prepared for GitHub upload with generated outputs, logs, local environments, and secrets ignored via `.gitignore`.

Suggested repository name:

- `autoresearch-nemotron-jp-finance-lora`

If you want to publish benchmark artifacts separately, keep them in releases or a dataset bucket rather than committing `outputs/` and `wandb/`.
