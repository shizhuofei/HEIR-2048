#!/usr/bin/env bash
# Single-winner HEIR with difficulty-weighted PW, on one host.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  plan|train|queue|smoke|eval) mode=$1 ;;
  *) echo 'Usage: CUDA_VISIBLE_DEVICES=3,4,5,6 bash run_difficulty_8b.sh {plan|queue|train|smoke|eval}' >&2; exit 2 ;;
esac
[[ $# == 1 ]] || exit 2
export PYTHON=${PYTHON:-"$PWD/.venv/bin/python"}
PYTHON=$(command -v "$PYTHON") || { echo '请用 PYTHON 指定已安装 vLLM 的解释器。' >&2; exit 2; }
export MODEL_ROOT WORK_ROOT
MODEL_ROOT=$(realpath -m "${MODEL_ROOT:-$PWD/models}")
WORK_ROOT=$(realpath -m "${WORK_ROOT:-$PWD/work}")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?请指定用于训练的 GPU 编号}
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'GPU 编号请用英文逗号分隔。' >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
prefix=$(dirname "$(dirname "$(realpath "$PYTHON")")")
if [[ -z ${CUDA_HOME:-} && -x $prefix/bin/nvcc ]]; then export CUDA_HOME=$prefix; fi
export TMPDIR="$PWD/runtime/HEIR-$UID"
mkdir -p "$TMPDIR"
export HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/cache" TRITON_CACHE_DIR="$TMPDIR/triton"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled SWANLAB_MODE=disabled VLLM_NO_USAGE_STATS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_ENABLE_V1_MULTIPROCESSING=0
if [[ $("$PYTHON" -c 'from importlib.metadata import version; print(version("vllm"))') == 0.8.* ]]; then
  export VLLM_USE_V1=0
fi
exec "$PYTHON" -u -m scripts.launch_8b "difficulty-$mode"
