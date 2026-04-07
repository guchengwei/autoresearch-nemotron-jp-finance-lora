#!/usr/bin/env bash
# Launch Nemotron-3-Super-120B-A12B-NVFP4 via vLLM on DGX Spark (Grace-Blackwell, 128GB).
# Exposes OpenAI-compatible API at http://localhost:${PORT}/v1
#
# HF_TOKEN must be set (model is gated).
#
# Usage:
#   HF_TOKEN=<your_token> bash scripts/serve_nemotron_spark.sh          # full params
#   HF_TOKEN=<your_token> CONSERVATIVE=1 bash scripts/serve_nemotron_spark.sh  # safe mode
#
# Optional knobs (env vars):
#   MODEL_ID           — HF model id or local path (default: nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4)
#   SERVED_MODEL_NAME  — model name exposed via API (default: nemotron-3-super)
#   PORT               — host port (default: 8000)
#   HF_CACHE_DIR       — host dir to mount as /root/.cache/huggingface (default: ~/.cache/huggingface)
#   REASONING_PARSER   — path to super_v3_reasoning_parser.py (auto-downloaded if missing)
#   GPU_MEM_UTIL       — vLLM gpu_memory_utilization (default: 0.90)
#   MAX_MODEL_LEN      — max context length (default: 32768; 1000000 for full 1M ctx)
#   NVIDIA_IMAGE       — set to 1 to use nvcr.io/nvidia/vllm:26.03-py3 (already pulled, built for GB10)
#   CONSERVATIVE       — set to 1 for safe startup: enforce-eager, no speculative decoding, max_model_len=2048
#   VLLM_IMAGE         — override Docker image entirely

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_ID="${MODEL_ID:-nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nemotron-3-super}"
PORT="${PORT:-8000}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOME/.cache/huggingface}"
REASONING_PARSER="${REASONING_PARSER:-$SCRIPT_DIR/../super_v3_reasoning_parser.py}"
REASONING_PARSER="$(cd "$(dirname "$REASONING_PARSER")" 2>/dev/null && pwd)/$(basename "$REASONING_PARSER")"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
CONSERVATIVE="${CONSERVATIVE:-0}"
NVIDIA_IMAGE="${NVIDIA_IMAGE:-1}"   # default: NVIDIA image; it's already pulled and built for GB10

if [[ "$NVIDIA_IMAGE" == "1" ]]; then
  VLLM_IMAGE="${VLLM_IMAGE:-nvcr.io/nvidia/vllm:26.03-py3}"
  SERVER_CMD=(python -m vllm.entrypoints.openai.api_server)
else
  VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:cu130-nightly}"
  SERVER_CMD=()
fi

# Conservative mode: skip torch.compile, no speculative decoding, short context
# Use this if full mode hangs or OOMs.
if [[ "$CONSERVATIVE" == "1" ]]; then
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
  SPECULATIVE_ARGS=(--enforce-eager)
  echo "[serve] CONSERVATIVE=1: enforce-eager, no speculative decoding, max_model_len=$MAX_MODEL_LEN"
else
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
  SPECULATIVE_ARGS=(
    --speculative_config '{"method":"mtp","num_speculative_tokens":3,"moe_backend":"triton"}'
  )
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[serve] ERROR: HF_TOKEN is not set. The model is gated and requires authentication." >&2
  exit 1
fi

if [[ ! -f "$REASONING_PARSER" ]]; then
  echo "[serve] reasoning parser not found, downloading ..."
  wget -q -O "$REASONING_PARSER" \
    "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4/raw/main/super_v3_reasoning_parser.py"
  echo "[serve] downloaded: $REASONING_PARSER"
fi

echo "[serve] IMAGE=$VLLM_IMAGE"
echo "[serve] MODEL_ID=$MODEL_ID"
echo "[serve] SERVED_MODEL_NAME=$SERVED_MODEL_NAME"
echo "[serve] PORT=$PORT  MAX_MODEL_LEN=$MAX_MODEL_LEN  CONSERVATIVE=$CONSERVATIVE"
echo "[serve] API endpoint: http://localhost:${PORT}/v1"
echo "[serve] benchmark cmd: API_MODEL=$SERVED_MODEL_NAME API_BASE_URL=http://localhost:${PORT}/v1"
echo "[serve] starting container ..."

docker run --rm \
  --gpus all \
  --network host \
  --ipc=host \
  --shm-size=16gb \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e VLLM_NVFP4_GEMM_BACKEND=marlin \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm \
  -e VLLM_USE_FLASHINFER_MOE_FP4=0 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HF_CACHE_DIR":/root/.cache/huggingface \
  -v "$REASONING_PARSER":/app/super_v3_reasoning_parser.py \
  "$VLLM_IMAGE" \
  "${SERVER_CMD[@]}" \
    --model "$MODEL_ID" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --async-scheduling \
    --dtype auto \
    --kv-cache-dtype fp8 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --data-parallel-size 1 \
    --trust-remote-code \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --enable-chunked-prefill \
    --max-num-seqs 4 \
    --max-model-len "$MAX_MODEL_LEN" \
    --moe-backend marlin \
    --mamba_ssm_cache_dtype float32 \
    --quantization fp4 \
    --reasoning-parser-plugin /app/super_v3_reasoning_parser.py \
    --reasoning-parser super_v3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    "${SPECULATIVE_ARGS[@]}"
