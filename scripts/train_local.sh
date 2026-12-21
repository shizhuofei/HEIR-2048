#!/usr/bin/env bash
# Single-GPU OPSD / PW-OPSD / HEIR training. Run from any working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
method=${1:?expected opsd, pw_opsd, heir, heir_group or heir_group_2048}
size=${2:?expected 4B or 8B}
mode=${3:?expected pilot or main}
case "$size" in
  4B) clip=0.05; default_batch=4 ;;
  8B) clip=0.06; default_batch=2 ;;
  *) exit 2 ;;
esac
completion_length=1024
learning_rate=5e-6
if [[ $method == heir_group_2048 ]]; then
  [[ $size == 4B ]] || { echo 'heir_group_2048 requires 4B' >&2; exit 2; }
  # Keep the number of padded student tokens per microbatch at 4096.
  completion_length=2048
  default_batch=2
fi
case "$method" in
  opsd) method_args=() ;;
  pw_opsd) method_args=(--use_pw_opsd) ;;
  heir_group|heir_group_2048) method_args=(--use_cr_opsd --use_heir_group --group_feedback_strength 0.5
                        --group_size 4 --cr_opsd_length_margin 0.05
                        --cr_opsd_use_math_verify true --cr_opsd_use_winner_as_student false) ;;
  heir) method_args=(--use_cr_opsd --group_size 4 --cr_opsd_length_margin 0.05
                   --cr_opsd_use_math_verify true --cr_opsd_use_winner_as_student true) ;;
  *) exit 2 ;;
esac
source scripts/local_env.sh
case "$mode" in
  pilot) steps=2; batch=2; accum=1; train=pilot; save=(--save_strategy no) ;;
  main) steps=100; batch=${TRAIN_BATCH:-$default_batch}; accum=$((32/batch)); train=train_clean
        (( batch * accum == 32 )) || exit 2
        save=(--save_strategy steps --save_steps 25 --save_total_limit 1) ;;
  *) exit 2 ;;
esac
tag="${mode}_${size}_${method}"
run="$DATA/runs/$tag"
if [[ -s "$run/adapter_model.safetensors" && -s "$run/trainer_state.json" ]]; then echo "Already trained: $run"; exit 0; fi
mkdir -p "$run"
extra=()
if [[ $method == heir_group_2048 ]]; then
  source_run="$DATA/runs/main_4B_heir_group"
  for required in adapter_config.json adapter_model.safetensors trainer_state.json; do
    [[ -s "$source_run/$required" ]] || { echo "Missing initial LoRA file: $source_run/$required" >&2; exit 1; }
  done
  learning_rate=2e-6
  extra+=(--initial_adapter_path "$source_run" --lr_scheduler_type linear)
  if [[ $mode == main ]]; then
    steps=50
    extra+=(--train_sample_offset 3200)
  fi
fi
if [[ $mode == main ]]; then
  checkpoints="${CHECKPOINT_DIR:-$TMPDIR/checkpoints}/$tag"
  mkdir -p "$checkpoints"
  extra+=(--checkpoint_root "$checkpoints")
  if [[ -z ${RESUME:-} ]]; then
    for ((step=steps; step>=25; step-=25)); do
      candidate="$checkpoints/checkpoint-$step"
      if [[ -s "$candidate/trainer_state.json" && -s "$candidate/optimizer.pt" ]]; then
        RESUME="$candidate"
        break
      fi
    done
  fi
  if [[ $method == heir_group_2048 && -n ${RESUME:-} && $RESUME != "$checkpoints/checkpoint-25" && $RESUME != "$checkpoints/checkpoint-50" ]]; then
    echo "Resume only from checkpoints of this 50-step continuation" >&2; exit 2
  fi
fi
if [[ $size == 4B && ${USE_VLLM:-1} == 1 ]]; then
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  extra+=(--use_vllm --vllm_mode colocate --vllm_tensor_parallel_size 1
          --vllm_gpu_memory_utilization 0.18 --vllm_enforce_eager)
fi
if [[ -n ${RESUME:-} ]]; then extra+=(--resume_from_checkpoint "$RESUME"); fi
cmd=("$PYTHON" -u opsd_train.py
  --model_name_or_path "$MODEL_ROOT/Qwen3-$size" --train_file "$DATA/datasets/$train.parquet"
  --output_dir "$DATA/runs" --run_config "$tag" --report_to none --auto_eval_after_train false
  --seed 42 --data_seed 42 --learning_rate "$learning_rate" --max_grad_norm 0.1
  --per_device_train_batch_size "$batch" --gradient_accumulation_steps "$accum"
  --gradient_checkpointing --max_steps "$steps" --logging_steps 1 --disable_tqdm true
  --max_completion_length "$completion_length" --max_length 20000 --attn_implementation sdpa --dtype bfloat16 --bf16 true
  --beta 0 --lmbda 1 --fixed_teacher --jsd_token_clip "$clip"
  --use_peft --lora_r 64 --lora_alpha 128 --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
  --temperature 1.1 --top_p 0.95 --top_k 20
  "${save[@]}" "${method_args[@]}" "${extra[@]}")
printf '%q ' "${cmd[@]}" > "$run/command.txt"
"${cmd[@]}" 2>&1 | tee -a "$run/train.log"
