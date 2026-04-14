# AutoResearch Nemotron JP Finance LoRA

[日本語版 README](README.ja.md)

This repository is inspired by Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch): keep the loop short, make the workflow inspectable, and make it easy to rerun end to end on a single machine.

This repo packages an AutoResearch-style workflow for:

- LoRA fine-tuning [`nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese) on [`Sakaji-Lab/JaFIn`](https://huggingface.co/datasets/Sakaji-Lab/JaFIn)
- benchmarking against a pinned [`japanese-lm-fin-harness`](https://github.com/guchengwei/japanese-lm-fin-harness) fork submodule
- keeping the research loop reproducible and inspectable

## How to use this repo

- **With an agent** — point it at `program.md` and ask it to run the next iteration.
- **Manually** — set up the environment below, then read `program.md` for the loop contract.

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

## Leaderboard

Scores under the fixed 5-task benchmark contract. CHABSA is shown as normalized F1 (÷1.5) for readability; `score_primary` uses the ×1.5 weighted value internally.

| Model | CHABSA F1† | CMA Basics acc | CPA Audit acc | FP2 acc | Sec.Sales acc | **score_primary** |
|---|---|---|---|---|---|---|
| GPT-5.2 Chat (API, OpenRouter)‡ | 0.958 | 0.789 | 0.403 | 0.792 | 0.702 | **0.8244** |
| Nemotron-Nano-9B-v2-Japanese + LoRA (iter16, best) | 0.925 | 0.553 | 0.328 | 0.406 | 0.684 | **0.6718** |
| GPT-5 Chat (API, OpenRouter)‡ | 0.942 | 0.737 | 0.133 | 0.427 | 0.632 | 0.6683 |
| Nemotron-Nano-9B-v2-Japanese (base) | 0.918 | 0.368 | 0.328 | 0.326 | 0.474 | 0.5747 |
| Nemotron-3-Super-120B (API, [vLLM](https://github.com/vllm-project/vllm))‡ | 0.951 | 0.421 | 0.136 | 0.240 | 0.596 | 0.5640 |

† Normalized macro F1 = harness `f1` ÷ 1.5. `score_primary` uses the raw harness value.  
‡ API path scores via response text matching, not token loglikelihood — see caveats below.

Per-run score snapshots: [`research/runs/`](research/runs/)

## What is in this repo

- `program.md`: root research contract and operating rules
- `scripts/`: implementation shell scripts
- `src/autoresearch_nemotron_jp/`: implementation Python code
- `research/`: preserved benchmark snapshots and experiment ledger
- `japanese-lm-fin-harness/`: pinned benchmark harness submodule kept at the repo root

## Key env vars

| Var | Required | Notes |
|---|---|---|
| `HF_TOKEN` | Yes | Model is gated on Hugging Face |
| `WANDB_PROJECT` | Yes | W&B project name |
| `WANDB_ENTITY` | Yes | W&B entity/username |
| `CUDA_VISIBLE_DEVICES` | No | Default: `0` |
| `ROOT_DIR` | No | Auto-detected; override only if running from outside the repo |

Copy `.env.example` to `.env` and fill in values before running any script.

## Quick start

1. Clone this repo with submodules:

```bash
git clone --recurse-submodules https://github.com/guchengwei/autoresearch-nemotron-jp-finance-lora.git
```

2. If you already cloned the repo without submodules, initialize the pinned harness checkout:

```bash
git submodule update --init --recursive
```

3. Prepare the benchmark environment:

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
  --output_dir $ROOT_DIR/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --run_name iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
  --target_preset attn_mamba_safe \
  --enable_thinking \
  --skip_training \
  --merge_and_save \
  --merge_from_checkpoint $ROOT_DIR/outputs/scan01_attn_mamba_safe_ep2_lr5e-5_enable_thinking_steps20/checkpoint-100 \
  --num_sanity_samples 0
```

Finally benchmark the merged export:

```bash
RUN_NAME=iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100 \
BENCH_MODE=merged \
MODEL_PATH=$ROOT_DIR/outputs/iter16_attn_mamba_safe_ep2_lr5e-5_enable_thinking_ckpt100/merged \
TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' \
bash scripts/run_fin_benchmark.sh
```

Two details matter:

- the best point is an intermediate checkpoint, not the end-of-training checkpoint
- `research/current_best_benchmark.json` is the canonical accepted-best benchmark snapshot used for comparison

## Important caveats

- CHABSA `f1` is not a standard bounded F1. The harness uses `2class_adjusted_macro_f1_score_for_chabsa`, which multiplies macro F1 by `1.5`.
- The benchmark contract in this repo is not byte-identical to upstream [`pfnet-research/japanese-lm-fin-harness`](https://github.com/pfnet-research/japanese-lm-fin-harness). This repo pins the harness as a submodule to the fork [`guchengwei/japanese-lm-fin-harness`](https://github.com/guchengwei/japanese-lm-fin-harness), which carries the task and dataset patches used in the AutoResearch loop:
  CHABSA filters out neutral, empty-target, empty-sentence, and invalid-label rows in [chabsa.py](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/datasets/chabsa/chabsa.py).
  CPA audit normalizes spreadsheet fields and skips malformed rows with missing choices or invalid answers in [cpa_audit.py](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/datasets/cpa/cpa_audit.py).
  Several task YAMLs enable `dataset_kwargs.trust_remote_code: true` in [cpa_audit.yaml](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/tasks/cpa_audit/cpa_audit.yaml), [fp2.yaml](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/tasks/fp2/fp2.yaml), and [security_sales_1.yaml](https://github.com/guchengwei/japanese-lm-fin-harness/blob/main/jlm_fin_eval/tasks/security_sales_1/security_sales_1.yaml).
- The official `japanese-lm-fin-harness` leaderboard mixes local HF models and API-backed models in the same benchmark table, so this repo follows that convention when testing external APIs.
- In `japanese-lm-fin-harness/api_models.py`, the API path does not score multiple-choice options with true token loglikelihood. It generates a response, then resolves the answer by matching candidate choice strings in the output text.
- So API results here are aligned with the official harness convention, but they should still be read as official-harness comparable rather than strictly apples-to-apples with local HF likelihood scoring.
- The API benchmark path needed small local compatibility fixes in this repo. `scripts/run_api_fin_benchmark.sh` now maps OpenAI-compatible providers through the harness `openai` backend and can read API keys from `.env` when needed. The pinned `japanese-lm-fin-harness/api_models.py` checkout also has a compatibility patch so OpenAI-compatible routed model IDs do not fail during tokenizer selection or non-Azure client initialization.
- The best checkpoint for iter16 is intermediate (`checkpoint-100`), not end-of-training — checkpoint scanning may be needed for future runs.
- The harness sometimes writes `result_TIMESTAMP.json` instead of `result.json` — `run_fin_benchmark.sh` handles this with glob detection.

## Optional API checks

See `scripts/run_api_fin_benchmark.sh` for running frontier API models under the same benchmark contract.
