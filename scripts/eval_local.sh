#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
method=${1:?expected opsd, pw_opsd, heir, heir_group or heir_group_2048}
size=${2:?expected 4B or 8B}
mode=${3:?expected pilot, main or target}
source scripts/local_env.sh
case "$method" in
  opsd|pw_opsd|heir|heir_group) ;;
  heir_group_2048) [[ $size == 4B ]] || exit 2 ;;
  *) exit 2 ;;
esac
case "$size" in 4B) mem=0.38 ;; 8B) mem=0.43 ;; *) exit 2 ;; esac
top_p=1
eval_dir=eval
summary=("$PYTHON" scripts/summarize_results.py --runs "$DATA/runs")
case "$mode" in
  pilot)
    run="$DATA/runs/pilot_${size}_${method}"
    summary+=(--pilot)
    datasets=(aime24)
    extra=(--max_samples 1 --max_model_len 3072 --max_new_tokens 2048 --no_thinking)
    ;;
  main|target)
    run="$DATA/runs/main_${size}_${method}"
    datasets=(aime24 aime25 hmmt25)
    extra=(--max_model_len 40960 --max_new_tokens 38912 --enable_thinking)
    if [[ $mode == target ]]; then
      [[ $size == 4B && $method != heir ]] || { echo 'target requires 4B and heir_group_2048, heir_group, pw_opsd or opsd'; exit 2; }
      top_p=0.95
      eval_dir=eval_target
      summary+=(--target)
    fi
    ;;
  *) exit 2 ;;
esac
if (( $# > 3 )); then
  [[ $mode == target ]] || { echo 'Dataset selection requires target mode' >&2; exit 2; }
  datasets=("${@:4}")
  for name in "${datasets[@]}"; do
    case "$name" in aime24|aime25|hmmt25) ;; *) echo "Unknown dataset $name" >&2; exit 2 ;; esac
  done
fi
# A pending command can outlive its run, e.g. when chained behind another model.
if [[ $mode == target && -f "$run/$eval_dir/.archived" ]]; then
  echo "Skipping archived evaluation $run/$eval_dir"
  exit 0
fi
required_mib=38000
if [[ $mode == target && -n ${EVAL_GPU_MEMORY:-} ]]; then
  mem=$EVAL_GPU_MEMORY
  total_mib=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits)
  required_mib=$(awk -v total="$total_mib" -v mem="$mem" 'BEGIN {
    if (mem !~ /^0[.][0-9]+$/ || mem <= 0 || total <= 0) exit 2
    print int(total * mem) + 6500
  }')
fi
[[ -s "$run/adapter_model.safetensors" && -s "$run/trainer_state.json" ]] || { echo "Incomplete training: $run"; exit 1; }
mkdir -p "$run/$eval_dir"
run_inference() {
  local log_path=$1 free_mib attempt offset status
  shift
  touch "$log_path"
  for attempt in 1 2 3; do
    # Each dataset starts a fresh engine. Other jobs may have claimed memory
    # since the queue checked capacity for the first dataset.
    if [[ $mode == target ]]; then
      while :; do
        free_mib=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
        (( free_mib >= required_mib )) && break
        echo "Waiting for GPU $CUDA_VISIBLE_DEVICES before $ds ($free_mib MiB free)"
        sleep 120
      done
    fi
    offset=$(stat -c %s "$log_path")
    if "$@" 2>&1 | tee -a "$log_path"; then return 0; else status=$?; fi
    # Only retry memory failures during engine startup, looking at this attempt alone.
    if [[ $mode != target || $attempt == 3 ]] || ! tail -c "+$((offset + 1))" "$log_path" |
        grep -E 'larger than the available KV cache memory|Free memory on device .*desired GPU memory utilization|No available memory for the cache blocks' >/dev/null; then
      return "$status"
    fi
    echo "Insufficient memory starting $ds, retrying after cooldown ($attempt/3)"
    sleep 120
  done
}
for ds in "${datasets[@]}"; do
  out="$run/$eval_dir/$ds.json"
  check=("${summary[@]}" --check "$size" "$method" "$ds")
  if [[ -s "$out" ]] && "${check[@]}"; then
    echo "Validated existing result $out"
  else
    echo "[$(date --iso-8601=seconds)] GPU $CUDA_VISIBLE_DEVICES $run $ds, vLLM memory fraction $mem"
    run_inference "$run/$eval_dir/$ds.log" "$PYTHON" -u eval/evaluate_math.py --base_model "$MODEL_ROOT/Qwen3-$size" --checkpoint_dir "$run" \
      --dataset "$ds" --dataset_file "$DATA/datasets/$ds.parquet" --val_n 12 --temperature 1 --top_p "$top_p" \
      --top_k -1 --min_p 0 --presence_penalty 0 --seed 42 --gpu_memory_utilization "$mem" \
      --tensor_parallel_size 1 --max_num_seqs 48 --enforce_eager "${extra[@]}" --output_file "$out"
    "${check[@]}"
  fi
  if [[ $mode != pilot ]]; then flock "$DATA/runs/summary.lock" "${summary[@]}"; fi
done
