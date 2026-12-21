#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
method=${1:?expected opsd, pw_opsd, heir or heir_group}
size=${2:?expected 4B or 8B}
mode=${3:?expected pilot, main or target}
source scripts/local_env.sh
case "$method" in opsd|pw_opsd|heir|heir_group) ;; *) exit 2 ;; esac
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
      [[ $size == 4B && $method != heir ]] || { echo 'target requires 4B and heir_group, pw_opsd or opsd'; exit 2; }
      top_p=0.95
      eval_dir=eval_target
      summary+=(--target)
    fi
    ;;
  *) exit 2 ;;
esac
[[ -s "$run/adapter_model.safetensors" && -s "$run/trainer_state.json" ]] || { echo "Incomplete training: $run"; exit 1; }
mkdir -p "$run/$eval_dir"
for ds in "${datasets[@]}"; do
  out="$run/$eval_dir/$ds.json"
  check=("${summary[@]}" --check "$size" "$method" "$ds")
  if [[ -s "$out" ]] && "${check[@]}"; then
    echo "Validated existing result $out"
  else
    "$PYTHON" -u eval/evaluate_math.py --base_model "$MODEL_ROOT/Qwen3-$size" --checkpoint_dir "$run" \
      --dataset "$ds" --dataset_file "$DATA/datasets/$ds.parquet" --val_n 12 --temperature 1 --top_p "$top_p" \
      --top_k -1 --min_p 0 --presence_penalty 0 --seed 42 --gpu_memory_utilization "$mem" \
      --tensor_parallel_size 1 --max_num_seqs 48 --enforce_eager "${extra[@]}" --output_file "$out" \
      2>&1 | tee -a "$run/$eval_dir/$ds.log"
    "${check[@]}"
  fi
  if [[ $mode != pilot ]]; then "${summary[@]}"; fi
done
