#!/usr/bin/env bash
set -euo pipefail

# Single-H100 environment bootstrap for Hugging Face + PEFT fine-tuning of
# NVIDIA-Nemotron-Nano-9B-v2-Japanese on JaFIn, plus the Japanese financial
# benchmark harness.
#
# Works well in NVIDIA NeMo / PyTorch containers where torch is already present.
# It can also bootstrap a user-local CUDA toolchain for Mamba builds when nvcc
# is missing from the container.
#
# Use:
#   source 46_setup_nemotron9b_jafin_env.sh
#
# Optional knobs:
#   ROOT_DIR=/genai/finance
#   VENV_DIR=$ROOT_DIR/.venvs/nemotron-jafin
#   BENCHMARK_REPO_DIR=$ROOT_DIR/japanese-lm-fin-harness
#   INSTALL_FLASH_ATTN=1
#   INSTALL_TOOLCHAIN=auto   # auto|0|1
#   FORCE_REINSTALL_MAMBA_PACKAGES=1
#   PYTHON_BIN=python3

_IS_SOURCED=0
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  _IS_SOURCED=1
fi

_finish() {
  local code="$1"
  if [[ $_IS_SOURCED -eq 1 ]]; then
    return "$code"
  fi
  exit "$code"
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venvs/nemotron-jafin}"
BENCHMARK_REPO_DIR="${BENCHMARK_REPO_DIR:-$ROOT_DIR/japanese-lm-fin-harness}"
TOOLCHAIN_PREFIX="${TOOLCHAIN_PREFIX:-$HOME/mm/toolchain}"
MICROMAMBA_BIN="${MICROMAMBA_BIN:-$HOME/.local/bin/micromamba}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST_TAG="${HOST_TAG:-$(hostname)}"
INSTALL_TOOLCHAIN="${INSTALL_TOOLCHAIN:-auto}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-0}"
INSTALL_BENCHMARK_REPO="${INSTALL_BENCHMARK_REPO:-1}"
FORCE_REINSTALL_MAMBA_PACKAGES="${FORCE_REINSTALL_MAMBA_PACKAGES:-0}"
SKIP_MAMBA="${SKIP_MAMBA:-0}"
REQ_FILE="${REQ_FILE:-$SCRIPT_DIR/requirements_nemotron_jafin.txt}"
MAX_JOBS="${MAX_JOBS:-8}"

mkdir -p "$ROOT_DIR/.cache/huggingface" \
         "$ROOT_DIR/.cache/huggingface/hub" \
         "$ROOT_DIR/.cache/triton/${HOST_TAG}" \
         "$ROOT_DIR/tmp/${HOST_TAG}" \
         "$ROOT_DIR/wandb/${HOST_TAG}" \
         "$ROOT_DIR/logs" \
         "$ROOT_DIR/.venvs"

export HF_HOME="$ROOT_DIR/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$ROOT_DIR/.cache/huggingface/hub"
export TRITON_CACHE_DIR="$ROOT_DIR/.cache/triton/${HOST_TAG}"
export TMPDIR="$ROOT_DIR/tmp/${HOST_TAG}"
export WANDB_DIR="$ROOT_DIR/wandb/${HOST_TAG}"
export WANDB_PROJECT="${WANDB_PROJECT:-nemotron-jafin}"
export BENCH_WANDB_PROJECT="${BENCH_WANDB_PROJECT:-$WANDB_PROJECT}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[setup] creating venv: $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel packaging ninja cmake

if [[ -f "$REQ_FILE" ]]; then
  echo "[setup] installing base Python requirements from $REQ_FILE"
  python -m pip install -r "$REQ_FILE"
else
  echo "[setup] requirements file not found, installing fallback base deps"
  python -m pip install \
    "transformers==4.48.3" \
    "accelerate>=0.34.0" \
    "datasets>=2.18.0" \
    "peft>=0.13.0" \
    "evaluate>=0.4.3" \
    "wandb>=0.19.0" \
    "sentencepiece>=0.1.99" \
    "protobuf<3.21" \
    "safetensors>=0.4.5" \
    "huggingface_hub>=0.27.0" \
    "scipy>=1.11.4" \
    "pandas>=2.2.0"
fi

python -m pip install \
  "evaluate>=0.4.3" \
  "wandb>=0.19.0" \
  "huggingface_hub>=0.27.0" \
  "safetensors>=0.4.5" \
  "pandas>=2.2.0" \
  "tenacity>=9.1.2"

_bootstrap_toolchain() {
  echo "[setup] bootstrapping user-local CUDA build toolchain under $TOOLCHAIN_PREFIX"
  mkdir -p "$(dirname "$MICROMAMBA_BIN")"
  if [[ ! -x "$MICROMAMBA_BIN" ]]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C "$(dirname "$MICROMAMBA_BIN")" --strip-components=1 bin/micromamba
  fi
  if [[ ! -x "$TOOLCHAIN_PREFIX/bin/nvcc" ]]; then
    "$MICROMAMBA_BIN" create -y -p "$TOOLCHAIN_PREFIX" -c nvidia -c conda-forge \
      cuda-nvcc gxx_linux-64 ninja
  fi
  export PATH="$TOOLCHAIN_PREFIX/bin:$PATH"
  export CUDA_HOME="$TOOLCHAIN_PREFIX"
  export CC="$TOOLCHAIN_PREFIX/bin/x86_64-conda-linux-gnu-cc"
  export CXX="$TOOLCHAIN_PREFIX/bin/x86_64-conda-linux-gnu-c++"
}

_prepare_build_toolchain_if_needed() {
  if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}" 
    return 0
  fi

  case "$INSTALL_TOOLCHAIN" in
    1|true|TRUE|yes|YES)
      _bootstrap_toolchain
      ;;
    auto|AUTO)
      _bootstrap_toolchain
      ;;
    0|false|FALSE|no|NO)
      echo "[setup] nvcc not found and INSTALL_TOOLCHAIN=0, skipping toolchain bootstrap"
      ;;
    *)
      echo "[setup] unknown INSTALL_TOOLCHAIN=$INSTALL_TOOLCHAIN" >&2
      _finish 1
      ;;
  esac
}

_need_mamba_install=0
if [[ "$SKIP_MAMBA" == "1" ]]; then
  echo "[setup] SKIP_MAMBA=1: skipping mamba_ssm / causal_conv1d install"
elif [[ "$FORCE_REINSTALL_MAMBA_PACKAGES" == "1" ]]; then
  _need_mamba_install=1
else
  if ! python - <<'PY' >/dev/null 2>&1
import importlib
mods = ["mamba_ssm", "causal_conv1d"]
for m in mods:
    importlib.import_module(m)
PY
  then
    _need_mamba_install=1
  fi
fi

if [[ "$_need_mamba_install" == "1" ]]; then
  _prepare_build_toolchain_if_needed
  echo "[setup] installing Mamba fast-path packages"
  python -m pip install --no-build-isolation --upgrade \
    "causal-conv1d>=1.2.0" \
    "mamba-ssm"
elif [[ "$SKIP_MAMBA" != "1" ]]; then
  echo "[setup] mamba_ssm and causal_conv1d already importable"
fi

if [[ "$INSTALL_FLASH_ATTN" == "1" ]]; then
  _prepare_build_toolchain_if_needed
  echo "[setup] attempting flash-attn install"
  if ! python -m pip install --no-build-isolation --upgrade flash-attn; then
    echo "[setup][warn] flash-attn install failed; continuing without it"
  fi
fi

if [[ "$INSTALL_BENCHMARK_REPO" == "1" ]]; then
  if [[ ! -e "$BENCHMARK_REPO_DIR/.git" ]]; then
    echo "[setup] cloning benchmark harness into $BENCHMARK_REPO_DIR"
    git clone https://github.com/pfnet-research/japanese-lm-fin-harness "$BENCHMARK_REPO_DIR"
  fi

  echo "[setup] installing benchmark harness runtime deps (minimal local-HF path)"
  python -m pip install \
    "lm-eval==0.4.9.1" \
    "fugashi==1.4.0" \
    "unidic-lite==1.0.8" \
    "neologdn>=0.5.2" \
    "emoji>=2.8.0" \
    "openpyxl>=3.1.2" \
    "xlrd>=2.0.1" \
    "tiktoken>=0.7.0" \
    "transformers-stream-generator>=0.0.4" \
    "einops>=0.7.0" \
    "python-dotenv>=1.1.1" \
    "anthropic>=0.40.0" \
    "openai>=1.50.0" \
    "vertexai>=1.49.0" \
    "google-cloud-aiplatform>=1.49.0" \
    "ray>=2.10.0"

  python -m pip install --no-deps -e "$BENCHMARK_REPO_DIR"
fi

cat <<MSG
[setup] done
[setup] ROOT_DIR=$ROOT_DIR
[setup] VENV_DIR=$VENV_DIR
[setup] HF_HOME=$HF_HOME
[setup] TRITON_CACHE_DIR=$TRITON_CACHE_DIR
[setup] TMPDIR=$TMPDIR
[setup] WANDB_DIR=$WANDB_DIR
[setup] WANDB_PROJECT=$WANDB_PROJECT
[setup] BENCH_WANDB_PROJECT=$BENCH_WANDB_PROJECT
[setup] BENCHMARK_REPO_DIR=$BENCHMARK_REPO_DIR
MSG

python - <<'PY'
import os
import importlib
import torch

mods = [
    "transformers",
    "accelerate",
    "datasets",
    "peft",
    "wandb",
    "mamba_ssm",
    "causal_conv1d",
]
print("[env-check] python:", os.sys.version.split()[0])
print("[env-check] torch:", torch.__version__)
print("[env-check] cuda available:", torch.cuda.is_available())
print("[env-check] device_count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print("[env-check]", i, torch.cuda.get_device_name(i))
for name in mods:
    try:
        mod = importlib.import_module(name)
        print(f"[env-check] {name}:", getattr(mod, "__version__", "ok"))
    except Exception as e:
        print(f"[env-check] {name}: IMPORT FAILED -> {e}")
print("[env-check] HF_HOME:", os.environ.get("HF_HOME"))
print("[env-check] CUDA_HOME:", os.environ.get("CUDA_HOME"))
PY
