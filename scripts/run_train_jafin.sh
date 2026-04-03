#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-}"
if [[ -z "$ROOT_DIR" ]]; then
  for d in /gen-ai/finance /genai/finance; do
    if [[ -d "$d" ]]; then
      ROOT_DIR="$d"
      break
    fi
  done
fi
ROOT_DIR="${ROOT_DIR:-/gen-ai/finance}"

ENV_SCRIPT="${ENV_SCRIPT:-$SCRIPT_DIR/setup_env.sh}"
QUIET_SETUP=1
if [[ -f "$ENV_SCRIPT" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_SCRIPT"
fi

export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_PROJECT="${WANDB_PROJECT:-nemotron-jafin}"
export BENCH_WANDB_PROJECT="${BENCH_WANDB_PROJECT:-$WANDB_PROJECT}"

RUN_NAME="${RUN_NAME:-jafin_official_full_len1024_r32_lr3e-5_1xh100}"
OUTPUT_BASE="${OUTPUT_BASE:-$ROOT_DIR/outputs}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_BASE/$RUN_NAME}"

TARGET_PRESET="${TARGET_PRESET:-official_hf_names}"
FORCE_TORCH_MAMBA="${FORCE_TORCH_MAMBA:-1}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
TRAIN_BATCH="${TRAIN_BATCH:-1}"
EVAL_BATCH="${EVAL_BATCH:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
LEARNING_RATE="${LEARNING_RATE:-3e-5}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
VAL_SIZE="${VAL_SIZE:-0.15}"
NUM_SANITY_SAMPLES="${NUM_SANITY_SAMPLES:-8}"
REPORT_TO="${REPORT_TO:-wandb}"

cmd=(python "$ROOT_DIR/src/autoresearch_nemotron_jp/train_jafin_nemotron_lora.py"
  --output_dir "$OUTPUT_DIR"
  --target_preset "$TARGET_PRESET"
  --max_length "$MAX_LENGTH"
  --val_size "$VAL_SIZE"
  --lora_r "$LORA_R"
  --lora_alpha "$LORA_ALPHA"
  --lora_dropout "$LORA_DROPOUT"
  --per_device_train_batch_size "$TRAIN_BATCH"
  --per_device_eval_batch_size "$EVAL_BATCH"
  --gradient_accumulation_steps "$GRAD_ACCUM"
  --num_train_epochs "$NUM_EPOCHS"
  --learning_rate "$LEARNING_RATE"
  --logging_steps "$LOGGING_STEPS"
  --save_strategy epoch
  --eval_strategy epoch
  --num_sanity_samples "$NUM_SANITY_SAMPLES"
  --merge_and_save
  --run_name "$RUN_NAME")

if [[ "$FORCE_TORCH_MAMBA" == "1" ]]; then
  cmd+=(--force_torch_mamba)
fi

if [[ -n "$REPORT_TO" ]]; then
  # shellcheck disable=SC2206
  report_arr=($REPORT_TO)
  cmd+=(--report_to "${report_arr[@]}")
fi

if [[ $# -gt 0 ]]; then
  cmd+=("$@")
fi

echo "[train] RUN_NAME=$RUN_NAME"
echo "[train] OUTPUT_DIR=$OUTPUT_DIR"
echo "[train] WANDB_PROJECT=$WANDB_PROJECT"
printf '[train] command='; printf ' %q' "${cmd[@]}"; printf '\n'
"${cmd[@]}"

cat <<MSG
[train] done
[train] merged checkpoint: $OUTPUT_DIR/merged
[train] next benchmark commands:
  RUN_NAME=$RUN_NAME BENCH_MODE=base   TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh
  RUN_NAME=$RUN_NAME BENCH_MODE=merged TASKS='chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1' bash 47_run_fin_benchmark.sh
MSG
