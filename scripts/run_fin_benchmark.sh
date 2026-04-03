#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_autodetect_root() {
  if [[ -n "${ROOT_DIR:-}" ]]; then
    printf '%s\n' "$ROOT_DIR"
    return 0
  fi
  for d in /gen-ai/finance /genai/finance; do
    if [[ -d "$d" ]]; then
      printf '%s\n' "$d"
      return 0
    fi
  done
  printf '%s\n' /gen-ai/finance
}
ROOT_DIR="$(_autodetect_root)"
ENV_SCRIPT="${ENV_SCRIPT:-$SCRIPT_DIR/setup_env.sh}"
OUTPUT_BASE="${OUTPUT_BASE:-$ROOT_DIR/outputs}"
BENCHMARK_REPO_DIR="${BENCHMARK_REPO_DIR:-}"
MODEL_ID="${MODEL_ID:-nvidia/NVIDIA-Nemotron-Nano-9B-v2-Japanese}"
RUN_NAME="${RUN_NAME:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
BENCH_MODE="${BENCH_MODE:-auto}"
MODEL_PATH="${MODEL_PATH:-}"
OUT_JSON="${OUT_JSON:-}"
TASKS="${TASKS:-auto}"
NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EXTRA_MODEL_ARGS="${EXTRA_MODEL_ARGS:-dtype=bfloat16}"
LIST_TASKS="${LIST_TASKS:-0}"
SCORE_SCRIPT="${SCORE_SCRIPT:-$ROOT_DIR/src/autoresearch_nemotron_jp/score_benchmark.py}"
SCORE_JSON="${SCORE_JSON:-}"
BASELINE_JSON="${BASELINE_JSON:-}"
SCORE_EXCLUDE_TASK_PREFIXES="${SCORE_EXCLUDE_TASK_PREFIXES:-}"
RUN_SCORE_AFTER_BENCH="${RUN_SCORE_AFTER_BENCH:-1}"
BENCH_WANDB_LOG="${BENCH_WANDB_LOG:-1}"
BENCH_WANDB_PROJECT="${BENCH_WANDB_PROJECT:-${WANDB_PROJECT:-nemotron-jafin}}"
BENCH_WANDB_ENTITY="${BENCH_WANDB_ENTITY:-${WANDB_ENTITY:-}}"
BENCH_WANDB_GROUP="${BENCH_WANDB_GROUP:-${RUN_NAME:-}}"
BENCH_WANDB_RUN_NAME="${BENCH_WANDB_RUN_NAME:-}"
BENCH_WANDB_MODE="${BENCH_WANDB_MODE:-${WANDB_MODE:-}}"
BENCH_WANDB_TAGS="${BENCH_WANDB_TAGS:-fin-harness}"
BENCH_WANDB_NOTES="${BENCH_WANDB_NOTES:-}"
QUIET_SETUP=1

# shellcheck disable=SC1090
source "$ENV_SCRIPT"
export CUDA_VISIBLE_DEVICES
export QUIET_SETUP=1

if [[ -z "$BENCHMARK_REPO_DIR" ]]; then
  for d in "$ROOT_DIR/japanese-lm-fin-harness" /gen-ai/finance/japanese-lm-fin-harness /genai/finance/japanese-lm-fin-harness; do
    if [[ -d "$d" ]]; then
      BENCHMARK_REPO_DIR="$d"
      break
    fi
  done
fi

if [[ -z "$BENCHMARK_REPO_DIR" || ! -d "$BENCHMARK_REPO_DIR" ]]; then
  echo "[bench] benchmark repo not found. Set BENCHMARK_REPO_DIR explicitly." >&2
  exit 1
fi

if [[ -z "$OUTPUT_DIR" && -n "$RUN_NAME" ]]; then
  OUTPUT_DIR="$OUTPUT_BASE/$RUN_NAME"
fi
if [[ -z "$OUTPUT_DIR" && -z "$MODEL_PATH" ]]; then
  latest="$(find "$OUTPUT_BASE" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"
  if [[ -n "$latest" ]]; then
    OUTPUT_DIR="$latest"
  fi
fi

if [[ "$BENCH_MODE" == "auto" ]]; then
  if [[ "$MODEL_PATH" == "base" ]]; then
    BENCH_MODE=base
  elif [[ "$MODEL_PATH" == "merged" ]]; then
    BENCH_MODE=merged
  elif [[ -n "$MODEL_PATH" ]]; then
    if [[ "$MODEL_PATH" == *"/merged" || "$MODEL_PATH" == "merged" ]]; then
      BENCH_MODE=merged
    else
      BENCH_MODE=custom
    fi
  elif [[ -n "$OUTPUT_DIR" && -d "$OUTPUT_DIR/merged" ]]; then
    BENCH_MODE=merged
  else
    BENCH_MODE=base
  fi
fi

if [[ -z "$MODEL_PATH" && "$BENCH_MODE" == "merged" && -n "$OUTPUT_DIR" && -d "$OUTPUT_DIR/merged" ]]; then
  MODEL_PATH="$OUTPUT_DIR/merged"
fi

case "$MODEL_PATH" in
  ""|base)
    MODEL_PATH="$MODEL_ID"
    ;;
  merged)
    if [[ -z "$OUTPUT_DIR" ]]; then
      echo "[bench] MODEL_PATH=merged needs OUTPUT_DIR or RUN_NAME" >&2
      exit 1
    fi
    MODEL_PATH="$OUTPUT_DIR/merged"
    ;;
esac

if [[ -z "$OUT_JSON" ]]; then
  case "$BENCH_MODE" in
    base)   OUT_JSON="$OUTPUT_DIR/benchmark/base/result.json" ;;
    merged) OUT_JSON="$OUTPUT_DIR/benchmark/merged/result.json" ;;
    *)      OUT_JSON="$OUTPUT_BASE/benchmark-custom/result.json" ;;
  esac
fi
mkdir -p "$(dirname "$OUT_JSON")"

if [[ -z "$SCORE_JSON" ]]; then
  SCORE_JSON="$(dirname "$OUT_JSON")/score_summary.json"
fi

if [[ -z "$BASELINE_JSON" && "$BENCH_MODE" == "merged" && -n "$OUTPUT_DIR" && -f "$OUTPUT_DIR/benchmark/base/result.json" ]]; then
  BASELINE_JSON="$OUTPUT_DIR/benchmark/base/result.json"
fi

_resolve_tasks_from_files() {
  local repo="$1"
  local -a names=()
  while IFS= read -r f; do
    names+=("$(basename "$f" | sed -E 's/\.(yaml|yml)$//')")
  done < <(find "$repo"/jlm_fin_eval/tasks -type f \( -name '*.yaml' -o -name '*.yml' \) 2>/dev/null | sort -u)

  if [[ "$LIST_TASKS" == "1" ]]; then
    printf '%s\n' "${names[@]}" | sort -u
    return 0
  fi

  _pick() {
    local prefix="$1"; shift
    local candidate
    local want
    for want in "$@"; do
      for candidate in "${names[@]}"; do
        if [[ "$candidate" == "$want" ]]; then
          printf '%s\n' "$candidate"
          return 0
        fi
      done
    done
    for candidate in "${names[@]}"; do
      if [[ "$candidate" == "$prefix" || "$candidate" == ${prefix}-* ]]; then
        printf '%s\n' "$candidate"
        return 0
      fi
    done
    return 1
  }

  local chabsa cma cpa fp2 sec
  chabsa="$(_pick chabsa chabsa-1.0-0.2 chabsa-1.0-0.2.1 chabsa-1.0-default chabsa)" || return 1
  cma="$(_pick cma_basics cma_basics-1.0-0.2.1 cma_basics-1.0-0.2 cma_basics-1.0-default cma_basics)" || return 1
  cpa="$(_pick cpa_audit cpa_audit-1.0-0.2.1 cpa_audit-1.0-0.2 cpa_audit-1.0-default cpa_audit)" || return 1
  fp2="$(_pick fp2 fp2-1.0-0.2.1 fp2-1.0-0.2 fp2-1.0-default fp2)" || return 1
  sec="$(_pick security_sales_1 security_sales_1-1.0-0.2.1 security_sales_1-1.0-0.2 security_sales_1-1.0-default security_sales_1)" || return 1
  printf '%s,%s,%s,%s,%s\n' "$chabsa" "$cma" "$cpa" "$fp2" "$sec"
}

if [[ "$LIST_TASKS" == "1" ]]; then
  _resolve_tasks_from_files "$BENCHMARK_REPO_DIR"
  exit 0
fi

if [[ "$TASKS" == "auto" ]]; then
  TASKS="$(_resolve_tasks_from_files "$BENCHMARK_REPO_DIR")" || {
    echo "[bench] could not resolve task names from repo files" >&2
    echo "[bench] try: LIST_TASKS=1 bash $0 | grep -E '^(chabsa|cma_basics|cpa_audit|fp2|security_sales_1)'" >&2
    exit 1
  }
fi

cd "$BENCHMARK_REPO_DIR"
MODEL_ARGS="pretrained=${MODEL_PATH},trust_remote_code=True"
if [[ -n "$EXTRA_MODEL_ARGS" ]]; then
  MODEL_ARGS="${MODEL_ARGS},${EXTRA_MODEL_ARGS}"
fi

LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/bench_${RUN_NAME:-manual}_${BENCH_MODE}_${STAMP}.log"

echo "[bench] BENCHMARK_REPO_DIR=$BENCHMARK_REPO_DIR" | tee "$LOG_FILE"
echo "[bench] MODEL_PATH=$MODEL_PATH" | tee -a "$LOG_FILE"
echo "[bench] OUT_JSON=$OUT_JSON" | tee -a "$LOG_FILE"
echo "[bench] TASKS=$TASKS" | tee -a "$LOG_FILE"
echo "[bench] SCORE_JSON=$SCORE_JSON" | tee -a "$LOG_FILE"
if [[ -n "$BASELINE_JSON" ]]; then
  echo "[bench] BASELINE_JSON=$BASELINE_JSON" | tee -a "$LOG_FILE"
fi

echo "[bench] running benchmark..." | tee -a "$LOG_FILE"
python -u main.py \
  --model hf \
  --model_args "$MODEL_ARGS" \
  --tasks "$TASKS" \
  --num_fewshot "$NUM_FEWSHOT" \
  --output_path "$OUT_JSON" 2>&1 | tee -a "$LOG_FILE"

if [[ ! -f "$OUT_JSON" ]]; then
  out_dir="$(dirname "$OUT_JSON")"
  latest_result="$(find "$out_dir" -maxdepth 1 -type f -name 'result_*.json' | sort | tail -n1)"
  if [[ -n "$latest_result" ]]; then
    echo "[bench] expected $OUT_JSON missing; using timestamped result $latest_result" | tee -a "$LOG_FILE"
    OUT_JSON="$latest_result"
  fi
fi

if [[ "$RUN_SCORE_AFTER_BENCH" == "1" && -f "$SCORE_SCRIPT" ]]; then
  score_cmd=(python "$SCORE_SCRIPT" --benchmark-json "$OUT_JSON" --json-out "$SCORE_JSON")
  if [[ -n "$BASELINE_JSON" && -f "$BASELINE_JSON" ]]; then
    score_cmd+=(--baseline-json "$BASELINE_JSON")
  fi
  if [[ -n "$SCORE_EXCLUDE_TASK_PREFIXES" ]]; then
    # shellcheck disable=SC2206
    exclude_arr=($SCORE_EXCLUDE_TASK_PREFIXES)
    score_cmd+=(--exclude-task-prefixes "${exclude_arr[@]}")
  fi
  if [[ "$BENCH_WANDB_LOG" == "1" ]]; then
    # shellcheck disable=SC2206
    tags_arr=($BENCH_WANDB_TAGS)
    score_cmd+=(--wandb-log --wandb-project "$BENCH_WANDB_PROJECT" --wandb-job-type benchmark)
    if [[ -n "$BENCH_WANDB_ENTITY" ]]; then score_cmd+=(--wandb-entity "$BENCH_WANDB_ENTITY"); fi
    if [[ -n "$BENCH_WANDB_MODE" ]]; then score_cmd+=(--wandb-mode "$BENCH_WANDB_MODE"); fi
    if [[ -n "$BENCH_WANDB_GROUP" ]]; then score_cmd+=(--wandb-group "$BENCH_WANDB_GROUP"); fi
    if [[ -n "$BENCH_WANDB_NOTES" ]]; then score_cmd+=(--wandb-notes "$BENCH_WANDB_NOTES"); fi
    if [[ -n "$BENCH_WANDB_RUN_NAME" ]]; then
      score_cmd+=(--wandb-run-name "$BENCH_WANDB_RUN_NAME")
    else
      score_cmd+=(--wandb-run-name "${RUN_NAME:-$(basename "$MODEL_PATH")}-${BENCH_MODE}")
    fi
    if [[ ${#tags_arr[@]} -gt 0 ]]; then score_cmd+=(--wandb-tags "${tags_arr[@]}"); fi
  fi
  if [[ -n "$RUN_NAME" ]]; then score_cmd+=(--run-name "$RUN_NAME"); fi
  if [[ -n "$BENCH_MODE" ]]; then score_cmd+=(--bench-mode "$BENCH_MODE"); fi
  if [[ -n "$MODEL_PATH" ]]; then score_cmd+=(--model-path "$MODEL_PATH"); fi

  echo "[bench] scoring benchmark..." | tee -a "$LOG_FILE"
  "${score_cmd[@]}" 2>&1 | tee -a "$LOG_FILE"
fi

echo "[bench] done" | tee -a "$LOG_FILE"
echo "[bench] log_file=$LOG_FILE" | tee -a "$LOG_FILE"
