# Shared settings for a local run, without changing the base conda installation.
: "${CUDA_VISIBLE_DEVICES:?Specify one GPU in CUDA_VISIBLE_DEVICES}"
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || { echo 'Specify one GPU index.' >&2; exit 2; }
export DATA="${DATA:-/data2/$USER/HEIR}" MODEL_ROOT="${MODEL_ROOT:-/data2/models}"
export PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
export TMPDIR="${XDG_RUNTIME_DIR:-/tmp}/HEIR-$UID"
mkdir -p "$TMPDIR" "$DATA/runs"
export HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/cache" TRITON_CACHE_DIR="$TMPDIR/triton"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=disabled SWANLAB_MODE=disabled VLLM_NO_USAGE_STATS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
