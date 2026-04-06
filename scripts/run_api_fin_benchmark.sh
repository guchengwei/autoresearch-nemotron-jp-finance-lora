#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_dotenv_get() {
  local key="$1"
  shift
  local file
  for file in "$@"; do
    if [[ -f "$file" ]]; then
      python - "$key" "$file" <<'PY'
import sys
from pathlib import Path

key = sys.argv[1]
path = Path(sys.argv[2])

for raw_line in path.read_text().splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    lhs, rhs = line.split("=", 1)
    if lhs.strip() != key:
        continue
    value = rhs.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    print(value)
    break
PY
      return 0
    fi
  done
}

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
RUN_NAME="${RUN_NAME:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
TASKS="${TASKS:-chabsa-1.0-0.2,cma_basics-1.0-0.2.1,cpa_audit-1.0-0.2.1,fp2-1.0-0.2.1,security_sales_1-1.0-0.2.1}"
NUM_FEWSHOT="${NUM_FEWSHOT:-0}"

API_PROVIDER="${API_PROVIDER:-openai}"
API_MODEL="${API_MODEL:-}"
API_BASE_URL="${API_BASE_URL:-}"
API_KEY="${API_KEY:-}"
API_MAX_GEN_TOKS="${API_MAX_GEN_TOKS:-256}"
API_BATCH_SIZE="${API_BATCH_SIZE:-1}"
API_SEED="${API_SEED:-1234}"
API_MAX_LENGTH="${API_MAX_LENGTH:-2048}"
API_EXTRA_MODEL_ARGS="${API_EXTRA_MODEL_ARGS:-}"

OUT_JSON="${OUT_JSON:-}"
SCORE_SCRIPT="${SCORE_SCRIPT:-$ROOT_DIR/src/autoresearch_nemotron_jp/score_benchmark.py}"
SCORE_JSON="${SCORE_JSON:-}"
BASELINE_JSON="${BASELINE_JSON:-$ROOT_DIR/research/current_best_benchmark.json}"
RUN_SCORE_AFTER_BENCH="${RUN_SCORE_AFTER_BENCH:-1}"
CACHE_DB="${CACHE_DB:-}"

BENCH_WANDB_LOG="${BENCH_WANDB_LOG:-1}"
BENCH_WANDB_PROJECT="${BENCH_WANDB_PROJECT:-${WANDB_PROJECT:-nemotron-jafin}}"
BENCH_WANDB_ENTITY="${BENCH_WANDB_ENTITY:-${WANDB_ENTITY:-}}"
BENCH_WANDB_GROUP="${BENCH_WANDB_GROUP:-${RUN_NAME:-}}"
BENCH_WANDB_RUN_NAME="${BENCH_WANDB_RUN_NAME:-}"
BENCH_WANDB_MODE="${BENCH_WANDB_MODE:-${WANDB_MODE:-}}"
BENCH_WANDB_TAGS="${BENCH_WANDB_TAGS:-fin-harness api}"
BENCH_WANDB_NOTES="${BENCH_WANDB_NOTES:-}"

if [[ -z "$RUN_NAME" ]]; then
  echo "[api-bench] RUN_NAME is required." >&2
  exit 1
fi

if [[ -z "$API_MODEL" ]]; then
  echo "[api-bench] API_MODEL is required." >&2
  exit 1
fi

if [[ -z "$BENCHMARK_REPO_DIR" ]]; then
  for d in "$ROOT_DIR/japanese-lm-fin-harness" /gen-ai/finance/japanese-lm-fin-harness /genai/finance/japanese-lm-fin-harness; do
    if [[ -d "$d" ]]; then
      BENCHMARK_REPO_DIR="$d"
      break
    fi
  done
fi

if [[ -z "$BENCHMARK_REPO_DIR" || ! -d "$BENCHMARK_REPO_DIR" ]]; then
  echo "[api-bench] benchmark repo not found. Set BENCHMARK_REPO_DIR explicitly." >&2
  exit 1
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$OUTPUT_BASE/$RUN_NAME"
fi

if [[ -z "$OUT_JSON" ]]; then
  OUT_JSON="$OUTPUT_DIR/benchmark/api/result.json"
fi
mkdir -p "$(dirname "$OUT_JSON")"

if [[ -z "$SCORE_JSON" ]]; then
  SCORE_JSON="$(dirname "$OUT_JSON")/score_summary.json"
fi

if [[ -z "$CACHE_DB" ]]; then
  CACHE_DB="$(dirname "$OUT_JSON")/responses_cache.sqlite"
fi
mkdir -p "$(dirname "$CACHE_DB")"

# shellcheck disable=SC1090
source "$ENV_SCRIPT"
export QUIET_SETUP=1

MODEL_IMPL="$API_PROVIDER"
MODEL_ARGS="model=${API_MODEL},max_gen_toks=${API_MAX_GEN_TOKS},batch_size=${API_BATCH_SIZE},seed=${API_SEED},max_length=${API_MAX_LENGTH}"

case "$API_PROVIDER" in
  openai)
    if [[ -n "$API_KEY" ]]; then export OPENAI_API_KEY="$API_KEY"; fi
    if [[ -n "$API_BASE_URL" ]]; then export OPENAI_API_BASE="$API_BASE_URL"; fi
    ;;
  openrouter)
    if [[ -z "$API_BASE_URL" ]]; then
      API_BASE_URL="https://openrouter.ai/api/v1"
    fi
    MODEL_IMPL="openai"
    if [[ -z "$API_KEY" && -n "${OPENROUTER_API_KEY:-}" ]]; then
      API_KEY="${OPENROUTER_API_KEY}"
    fi
    if [[ -z "$API_KEY" ]]; then
      API_KEY="$(_dotenv_get OPENROUTER_API_KEY "$ROOT_DIR/.env" "$BENCHMARK_REPO_DIR/.env")"
    fi
    if [[ -n "$API_KEY" ]]; then export OPENAI_API_KEY="$API_KEY"; fi
    export OPENAI_API_BASE="$API_BASE_URL"
    ;;
  azure-openai)
    if [[ -n "$API_KEY" ]]; then export AZURE_OPENAI_API_KEY="$API_KEY"; fi
    if [[ -n "$API_BASE_URL" ]]; then export AZURE_OPENAI_API_BASE="$API_BASE_URL"; fi
    if [[ -n "$API_BASE_URL" ]]; then MODEL_ARGS="${MODEL_ARGS},base_url=${API_BASE_URL}"; fi
    ;;
  anthropic)
    if [[ -n "$API_KEY" ]]; then export ANTHROPIC_API_KEY="$API_KEY"; fi
    ;;
  vertexai)
    ;;
  self-hosted-1|self-hosted-chat-1|nvidia-openai)
    if [[ "$API_PROVIDER" == "nvidia-openai" ]]; then
      MODEL_IMPL="self-hosted-chat-1"
    fi
    if [[ -n "$API_KEY" ]]; then export SELFHOSTED_API_KEY="$API_KEY"; fi
    if [[ -n "$API_BASE_URL" ]]; then
      export SELFHOSTED_API_BASE="$API_BASE_URL"
      MODEL_ARGS="${MODEL_ARGS},base_url=${API_BASE_URL}"
    fi
    ;;
  *)
    echo "[api-bench] unsupported API_PROVIDER=$API_PROVIDER" >&2
    echo "[api-bench] supported: openai, openrouter, anthropic, azure-openai, vertexai, self-hosted-1, self-hosted-chat-1, nvidia-openai" >&2
    exit 1
    ;;
esac

if [[ -n "$API_EXTRA_MODEL_ARGS" ]]; then
  MODEL_ARGS="${MODEL_ARGS},${API_EXTRA_MODEL_ARGS}"
fi

cd "$BENCHMARK_REPO_DIR"

LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/bench_${RUN_NAME}_api_${STAMP}.log"

echo "[api-bench] BENCHMARK_REPO_DIR=$BENCHMARK_REPO_DIR" | tee "$LOG_FILE"
echo "[api-bench] API_PROVIDER=$API_PROVIDER" | tee -a "$LOG_FILE"
echo "[api-bench] API_MODEL=$API_MODEL" | tee -a "$LOG_FILE"
echo "[api-bench] OUT_JSON=$OUT_JSON" | tee -a "$LOG_FILE"
echo "[api-bench] CACHE_DB=$CACHE_DB" | tee -a "$LOG_FILE"
echo "[api-bench] TASKS=$TASKS" | tee -a "$LOG_FILE"
echo "[api-bench] SCORE_JSON=$SCORE_JSON" | tee -a "$LOG_FILE"
if [[ -n "$BASELINE_JSON" && -f "$BASELINE_JSON" ]]; then
  echo "[api-bench] BASELINE_JSON=$BASELINE_JSON" | tee -a "$LOG_FILE"
fi

echo "[api-bench] running benchmark..." | tee -a "$LOG_FILE"
python -u api_models.py \
  --model "$MODEL_IMPL" \
  --model_args "$MODEL_ARGS" \
  --tasks "$TASKS" \
  --num_fewshot "$NUM_FEWSHOT" \
  --use_cache "$CACHE_DB" \
  --output_path "$OUT_JSON" 2>&1 | tee -a "$LOG_FILE"

if [[ ! -f "$OUT_JSON" ]]; then
  out_dir="$(dirname "$OUT_JSON")"
  latest_result="$(find "$out_dir" -maxdepth 1 -type f -name 'result_*.json' | sort | tail -n1)"
  if [[ -n "$latest_result" ]]; then
    echo "[api-bench] expected $OUT_JSON missing; using timestamped result $latest_result" | tee -a "$LOG_FILE"
    OUT_JSON="$latest_result"
  fi
fi

if [[ "$RUN_SCORE_AFTER_BENCH" == "1" && -f "$SCORE_SCRIPT" ]]; then
  score_cmd=(python "$SCORE_SCRIPT" --benchmark-json "$OUT_JSON" --json-out "$SCORE_JSON")
  if [[ -n "$BASELINE_JSON" && -f "$BASELINE_JSON" ]]; then
    score_cmd+=(--baseline-json "$BASELINE_JSON")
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
      score_cmd+=(--wandb-run-name "${RUN_NAME}-api")
    fi
    if [[ ${#tags_arr[@]} -gt 0 ]]; then score_cmd+=(--wandb-tags "${tags_arr[@]}"); fi
  fi
  score_cmd+=(--run-name "$RUN_NAME" --bench-mode api --model-path "${API_PROVIDER}:${API_MODEL}")

  echo "[api-bench] scoring benchmark..." | tee -a "$LOG_FILE"
  "${score_cmd[@]}" 2>&1 | tee -a "$LOG_FILE"
fi

echo "[api-bench] done" | tee -a "$LOG_FILE"
echo "[api-bench] log_file=$LOG_FILE" | tee -a "$LOG_FILE"
