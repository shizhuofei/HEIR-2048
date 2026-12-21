#!/usr/bin/env bash
# Entrypoint for the portable HEIR Qwen3-4B experiment archive.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
  echo 'bash run_2048.sh [prepare] {eval|continue|full|controls} [aime24] [aime25] [hmmt25]' >&2
  echo 'bash run_2048.sh verify' >&2
  exit 2
}
if [[ ${1:-} == verify ]]; then
  exec sha256sum --check --quiet SHA256SUMS
fi
prepare_only=0
if [[ ${1:-} == prepare ]]; then prepare_only=1; shift; fi
mode=${1:-}
case "$mode" in eval|continue|full|controls) shift ;; *) usage ;; esac
for ds in "$@"; do
  case "$ds" in aime24|aime25|hmmt25) ;; *) usage ;; esac
done
export PYTHON=${PYTHON:-"$PWD/.venv/bin/python"}
PYTHON=$(command -v "$PYTHON") || { echo '请先运行 bash portable/setup.sh，或设置 PYTHON 为已有解释器路径。' >&2; exit 2; }
# Preserve the venv symlink itself when converting a relative path.
if [[ $PYTHON != /* ]]; then PYTHON="$PWD/$PYTHON"; fi
export MODEL_ROOT WORK_ROOT DATA CHECKPOINT_DIR
MODEL_ROOT=$(realpath -m "${MODEL_ROOT:-$PWD/models}")
WORK_ROOT=$(realpath -m "${WORK_ROOT:-$PWD/work}")
DATA="$WORK_ROOT/$mode"
CHECKPOINT_DIR="$DATA/checkpoints"
mkdir -p "$DATA/runs" "$CHECKPOINT_DIR"
if (( ! prepare_only )); then
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
  [[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || { echo '每个进程只能指定一个 GPU 编号。' >&2; exit 2; }
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.free --format=csv
fi
flock "$WORK_ROOT/prepare.lock" "$PYTHON" portable/prepare.py "$mode"
if (( prepare_only )); then exit 0; fi
unset RESUME
train() {
  local script=scripts/train_local.sh
  # Stage 1 uses the source snapshot saved during the original 100-step run.
  if [[ $1 == heir_group ]]; then script=reference/step100/scripts/train_local.sh; fi
  flock "$DATA/train.lock" bash "$script" "$1" 4B main
}
evaluate() {
  if [[ ${EVAL_AFTER_TRAIN:-1} != 0 || $mode == eval ]]; then
    bash scripts/eval_local.sh "$1" 4B target "${@:2}"
  fi
}
if [[ $mode == controls ]]; then
  for method in opsd pw_opsd; do
    train "$method"
    evaluate "$method" "$@"
  done
else
  if [[ $mode == full ]]; then train heir_group; fi
  if [[ $mode != eval ]]; then train heir_group_2048; fi
  evaluate heir_group_2048 "$@"
fi
echo "本次实验目录 $DATA/runs"
