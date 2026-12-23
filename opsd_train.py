import os
import gc
import json
import subprocess
import sys

from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from trl import (
    LogCompletionsCallback,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from opsd_gold_config import GOLDConfig
from opsd_trainer import OPSDTrainer
from dataclasses import dataclass, field
from pathlib import Path

# Enable logging in a Hugging Face Space
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")
wandb = None


@dataclass
class CustomScriptArguments(ScriptArguments):
    """Extended script arguments with Thinking Machines loss option."""

    train_file: str | None = field(default=None, metadata={"help": "Local OPSD training parquet."})
    use_pw_opsd: bool = field(default=False, metadata={"help": "Use position-weighted OPSD."})
    use_heir_group: bool = field(default=False, metadata={"help": "Use independent peer hints and group feedback."})
    use_heir_difficulty: bool = field(default=False, metadata={"help": "Distill one verified winner with difficulty-weighted PW."})
    group_feedback_strength: float = field(default=0.5, metadata={"help": "Strength of peer token feedback or winner difficulty weighting."})
    use_tinker_loss: bool = field(
        default=False,
        metadata={
            "help": "Use Thinking Machines style on-policy reverse KL loss instead of GKD's full-vocab JSD loss. "
            "This is much more memory efficient (O(1) vs O(vocab_size) per token)."
        },
    )
    fixed_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use the initial policy (step 0) as a fixed teacher. Only works with use_peft=True. "
            "The teacher will use the base model without LoRA adapters, while the student updates."
        },
    )
    run_config: str = field(
        default=None,
        metadata={
            "help": "Run name for this experiment. Will be used for both the output directory "
            "(appended to output_dir) and WandB run name. If not specified, will generate "
            "automatic name based on hyperparameters."
        },
    )
    presence_penalty: float = field(
        default=0.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the generated text so far. "
            "Values > 0 encourage the model to use new tokens, while values < 0 encourage the model to repeat tokens."
        },
    )
    reason_first: bool = field(
        default=False,
        metadata={
            "help": "Let the teacher model first rationalize (generate rationalization explictly) about the given reasoning first then act as teacher."
        },
    )
    top_k_loss: int = field(
        default=0,
        metadata={
            "help": "Restrict the JSD loss to only the top-k tokens of the teacher distribution. Both student and "
            "teacher distributions are renormalized over these k tokens before computing JSD. "
            "Set to 0 (default) to use the full vocabulary."
        },
    )
    jsd_token_clip: float = field(
        default=0.05,
        metadata={
            "help": "Clip the JSD loss for each token to a maximum value. This can improve stability by preventing "
            "extremely high-loss stylistic tokens from dominating the training signal. Set to 0 for no clipping."
        },
    )

    use_ema_teacher: bool = field(
        default=False,
        metadata={
            "help": "Use an exponential moving average (EMA) of student weights as the teacher. "
            "The EMA teacher is a smoothly-lagged version of the student, avoiding the teacher "
            "collapsing to the current policy (dynamic) or staying frozen (fixed_teacher). "
            "Mutually exclusive with fixed_teacher."
        },
    )
    ema_decay: float = field(
        default=0.999,
        metadata={
            "help": "EMA decay factor. Higher values make the teacher change more slowly. "
            "Typical range: 0.99–0.9999. Only used when use_ema_teacher=True."
        },
    )
    use_cr_opsd: bool = field(
        default=False,
        metadata={
            "help": "Enable Challengeable Reference OPSD (CR-OPSD): dynamically select teacher hints "
            "between the reference solution and shorter correct student rollouts."
        },
    )
    group_size: int = field(
        default=1,
        metadata={
            "help": "Number of on-policy rollouts per prompt used for CR-OPSD teacher selection. "
            "Set to 1 to keep the original OPSD behavior."
        },
    )
    cr_opsd_use_winner_as_student: bool = field(
        default=True,
        metadata={
            "help": "When CR-OPSD is enabled, also use the (shortest correct) winner rollout as the "
            "student sequence for distillation, not only as the teacher hint. Best-of-N self-distillation."
        },
    )
    cr_opsd_length_margin: float = field(
        default=0.0,
        metadata={
            "help": "Relative length margin (in [0,1)) for the on-policy winner to dethrone y* as teacher. "
            "Only swap when len(winner) < len(y*) * (1 - margin). Set 0 for the strict shorter-than rule."
        },
    )
    cr_opsd_use_math_verify: bool = field(
        default=True,
        metadata={
            "help": "Use math_verify (same parser as the offline evaluator) for CR-OPSD correctness gating. "
            "Require a final boxed answer and reject unparseable candidates."
        },
    )
    wandb_cloud: bool = field(
        default=False,
        metadata={
            "help": "If True, upload runs to Weights & Biases cloud. Default False: metrics go to SwanLab "
            "via swanlab.sync_wandb(wandb_run=False), equivalent to wandb offline for W&B servers."
        },
    )
    auto_eval_after_train: bool = field(
        default=True,
        metadata={
            "help": "Run automatic evaluation after training on configured checkpoints and log metrics to W&B/SwanLab."
        },
    )
    auto_eval_every_n_steps: int = field(
        default=20,
        metadata={
            "help": "Evaluate checkpoints whose step is divisible by this value. Set <=0 to evaluate only the final checkpoint."
        },
    )
    auto_eval_datasets: str = field(
        default="aime24,aime25,hmmt25",
        metadata={"help": "Comma-separated dataset names for auto evaluation."},
    )
    auto_eval_val_n: int = field(
        default=12,
        metadata={"help": "Number of sampled solutions per problem during auto evaluation."},
    )
    auto_eval_temperature: float = field(
        default=1.0,
        metadata={"help": "Sampling temperature for auto evaluation."},
    )
    auto_eval_top_p: float = field(
        default=1.0,
        metadata={"help": "Top-p for auto evaluation."},
    )
    auto_eval_tensor_parallel_size: int = field(
        default=2,
        metadata={"help": "Tensor parallel size for vLLM during auto evaluation."},
    )
    auto_eval_max_new_tokens: int = field(
        default=38912,
        metadata={"help": "Maximum generated tokens during auto evaluation."},
    )
    auto_eval_output_dir: str = field(
        default="eval_results",
        metadata={"help": "Relative or absolute directory for auto evaluation outputs."},
    )
    auto_eval_continue_on_error: bool = field(
        default=True,
        metadata={
            "help": "If True, a failure on one (checkpoint,dataset) pair does not abort the whole "
            "auto-eval loop; the failure is recorded and the remaining pairs continue."
        },
    )
    generation_save_frequency: int = field(
        default=20,
        metadata={
            "help": "Save the on-policy generation buffer every N optimizer steps. "
            "Larger values reduce I/O overhead from frequent JSON dumps."
        },
    )


def _parse_checkpoint_step(path: Path) -> int | None:
    name = path.name
    if not name.startswith("checkpoint-"):
        return None
    step_str = name.replace("checkpoint-", "", 1)
    return int(step_str) if step_str.isdigit() else None


def _run_auto_eval(
    script_args: CustomScriptArguments,
    training_args: GOLDConfig,
    model_args: ModelConfig,
    final_step: int,
) -> None:
    # Only rank0 performs evaluation to avoid duplicate runs.
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return

    datasets = [d.strip() for d in script_args.auto_eval_datasets.split(",") if d.strip()]
    if not datasets:
        print("[AutoEval] No datasets configured, skip.")
        return

    output_dir = Path(training_args.output_dir)
    eval_output_dir = Path(script_args.auto_eval_output_dir)
    if not eval_output_dir.is_absolute():
        eval_output_dir = output_dir / eval_output_dir
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dirs: list[Path] = []
    for p in output_dir.glob("checkpoint-*"):
        if not p.is_dir():
            continue
        step = _parse_checkpoint_step(p)
        if step is None:
            continue
        if script_args.auto_eval_every_n_steps > 0:
            if step % script_args.auto_eval_every_n_steps == 0 or step == final_step:
                checkpoint_dirs.append(p)
        elif step == final_step:
            checkpoint_dirs.append(p)

    checkpoint_dirs = sorted(set(checkpoint_dirs), key=lambda x: _parse_checkpoint_step(x) or -1)
    if not checkpoint_dirs:
        final_ckpt = output_dir / f"checkpoint-{final_step}"
        if final_ckpt.exists():
            checkpoint_dirs = [final_ckpt]
        else:
            print("[AutoEval] No checkpoints found for evaluation.")
            return

    eval_script = Path(__file__).resolve().parent / "eval" / "evaluate_math.py"
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    summary: dict[str, dict[str, float]] = {}

    eval_log_dir = eval_output_dir / "logs"
    eval_log_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"AUTO EVAL START: checkpoints={[p.name for p in checkpoint_dirs]}, datasets={datasets}")
    print("=" * 80 + "\n")

    for ckpt_dir in checkpoint_dirs:
        ckpt_step = _parse_checkpoint_step(ckpt_dir) or final_step
        ckpt_metrics: dict[str, float] = {}
        avg_values: list[float] = []
        failures: list[str] = []
        for dataset_name in datasets:
            output_file = eval_output_dir / f"{dataset_name}_{ckpt_dir.name}_val{script_args.auto_eval_val_n}.json"
            log_file = eval_log_dir / f"{dataset_name}_{ckpt_dir.name}_val{script_args.auto_eval_val_n}.log"
            cmd = [
                sys.executable,
                "-u",
                str(eval_script),
                "--base_model",
                model_args.model_name_or_path,
                "--checkpoint_dir",
                str(ckpt_dir),
                "--dataset",
                dataset_name,
                "--val_n",
                str(script_args.auto_eval_val_n),
                "--temperature",
                str(script_args.auto_eval_temperature),
                "--top_p",
                str(script_args.auto_eval_top_p),
                "--max_new_tokens",
                str(script_args.auto_eval_max_new_tokens),
                "--tensor_parallel_size",
                str(script_args.auto_eval_tensor_parallel_size),
                "--output_file",
                str(output_file),
            ]
            print(f"[AutoEval] Running: {' '.join(cmd)}")
            print(f"[AutoEval] Subprocess log: {log_file}")

            with open(log_file, "w", encoding="utf-8") as lf:
                proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)

            if proc.returncode != 0 or not output_file.exists():
                msg = (
                    f"[AutoEval] FAILED: ckpt={ckpt_dir.name} dataset={dataset_name} "
                    f"returncode={proc.returncode} (see {log_file})"
                )
                print(msg)
                failures.append(f"{dataset_name}(rc={proc.returncode})")
                if not script_args.auto_eval_continue_on_error:
                    raise RuntimeError(msg)
                continue

            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    result = json.load(f)
            except Exception as e:
                print(f"[AutoEval] Failed to read result {output_file}: {e}")
                failures.append(f"{dataset_name}(json_err)")
                if not script_args.auto_eval_continue_on_error:
                    raise
                continue

            pass_at_n_pct = float(result.get("pass_at_n_pct", 0.0))
            avg_at_n_pct = float(result.get("average_at_n_pct", 0.0))
            ckpt_metrics[f"{dataset_name}_pass_at_{script_args.auto_eval_val_n}"] = pass_at_n_pct
            ckpt_metrics[f"{dataset_name}_avg_at_{script_args.auto_eval_val_n}"] = avg_at_n_pct
            avg_values.append(avg_at_n_pct)

            if wandb is not None and wandb.run is not None:
                wandb.log(
                    {
                        f"eval/{dataset_name}/pass_at_{script_args.auto_eval_val_n}": pass_at_n_pct,
                        f"eval/{dataset_name}/avg_at_{script_args.auto_eval_val_n}": avg_at_n_pct,
                    },
                    step=ckpt_step,
                )

        if avg_values and not failures and len(avg_values) == len(datasets):
            overall_avg = sum(avg_values) / len(avg_values)
            ckpt_metrics[f"average_avg_at_{script_args.auto_eval_val_n}"] = overall_avg
            if wandb is not None and wandb.run is not None:
                wandb.log(
                    {f"eval/average/avg_at_{script_args.auto_eval_val_n}": overall_avg},
                    step=ckpt_step,
                )
            print(f"[AutoEval] {ckpt_dir.name}: Average@{script_args.auto_eval_val_n}={overall_avg:.2f}")
        else:
            print(f"[AutoEval] {ckpt_dir.name}: incomplete evaluation, skipping average.")
        if failures:
            ckpt_metrics["failures"] = ",".join(failures)
            print(f"[AutoEval] {ckpt_dir.name}: failed datasets: {failures}")

        summary[ckpt_dir.name] = ckpt_metrics

    summary_path = eval_output_dir / f"auto_eval_summary_val{script_args.auto_eval_val_n}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[AutoEval] Summary saved: {summary_path}")


if __name__ == "__main__":
    parser = TrlParser((CustomScriptArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    ################
    # WandB Run Name & Output Directory
    ################
    # Format learning rate (e.g., 2e-4 -> "2e-4" or 0.0002 -> "2e-4")
    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")

    # Get number of processes from environment (set by accelerate launch)
    num_processes = int(os.environ.get("WORLD_SIZE", 1))

    # Calculate effective batch size
    effective_batch_size = (
        training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps * num_processes
    )

    # Use custom run_config if provided, otherwise generate automatic name
    if script_args.run_config:
        full_wandb_run_config = f"{script_args.run_config}_lr{lr_str}_bs{effective_batch_size}"
        # Append run_config to output_dir if it doesn't already end with it
        if not training_args.output_dir.endswith(script_args.run_config):
            training_args.output_dir = str(Path(training_args.output_dir) / script_args.run_config)
    else:
        # Extract model name from path (e.g., "Qwen3-1.7B" from "/home/siyanzhao/models/Qwen3-1.7B")
        model_name = model_args.model_name_or_path.split("/")[-1]

        # Create concise run name
        full_wandb_run_config = (
            f"opsd_{model_name}_"
            f"lr{lr_str}_"
            f"bs{effective_batch_size}_"
            f"tok{training_args.max_completion_length}"
        )

        # Add fixed_teacher to wandb name if enabled
        if script_args.fixed_teacher:
            full_wandb_run_config += "_fixteach"

    # Print configuration info
    print(f"\n{'='*80}")
    print(f"RUN CONFIGURATION")
    print(f"{'='*80}")
    print(f"WandB Run Name: {full_wandb_run_config}")
    print(f"Output Directory: {training_args.output_dir}")
    print(f"{'='*80}\n")

    ################
    # WandB Initialization
    ################
    # Validate fixed_teacher argument
    if script_args.fixed_teacher and not model_args.use_peft:
        raise ValueError(
            "fixed_teacher=True requires use_peft=True. As the fixed teacher is implemented by disabling LoRA adapters."
        )

    # Only initialize wandb on main process (LOCAL_RANK 0 or not set)
    if os.environ.get("LOCAL_RANK", "0") == "0" and ("wandb" in training_args.report_to or script_args.wandb_cloud):
        import swanlab
        import wandb
        # Default: suppress W&B SDK console noise (override with e.g. WANDB_SILENT=false)
        os.environ.setdefault("WANDB_SILENT", "true")
        # Sync W&B API calls to SwanLab; default wandb_run=False → no W&B cloud upload (≈ wandb offline)
        swanlab.sync_wandb(wandb_run=script_args.wandb_cloud)
        wandb.init(
            entity=training_args.wandb_entity,
            project=training_args.wandb_project,
            name=full_wandb_run_config,
            config={
                "model_name": model_args.model_name_or_path,
                "learning_rate": training_args.learning_rate,
                "per_device_train_batch_size": training_args.per_device_train_batch_size,
                "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                "effective_batch_size": effective_batch_size,
                "num_train_epochs": training_args.num_train_epochs,
                "max_completion_length": training_args.max_completion_length,
                "temperature": training_args.temperature,
                "beta": training_args.beta,
                "lmbda": training_args.lmbda,
                "max_length": training_args.max_length,
                "use_peft": model_args.use_peft,
                "lora_r": model_args.lora_r if model_args.use_peft else None,
                "lora_alpha": model_args.lora_alpha if model_args.use_peft else None,
                "gradient_checkpointing": training_args.gradient_checkpointing,
                "num_processes": num_processes,
                "use_tinker_loss": script_args.use_tinker_loss,
                "fixed_teacher": script_args.fixed_teacher,
                "top_k_loss": script_args.top_k_loss if script_args.top_k_loss > 0 else None,
                "use_ema_teacher": script_args.use_ema_teacher,
                "ema_decay": script_args.ema_decay if script_args.use_ema_teacher else None,
                "use_cr_opsd": script_args.use_cr_opsd,
                "use_pw_opsd": script_args.use_pw_opsd,
                "use_heir_group": script_args.use_heir_group,
                "use_heir_difficulty": script_args.use_heir_difficulty,
                "group_feedback_strength": script_args.group_feedback_strength,
                "group_size": script_args.group_size,
                "cr_opsd_use_winner_as_student": script_args.cr_opsd_use_winner_as_student,
                "cr_opsd_length_margin": script_args.cr_opsd_length_margin,
                "cr_opsd_use_math_verify": script_args.cr_opsd_use_math_verify,
            },
        )

    ################
    # Model & Tokenizer
    ################
    import torch

    # Determine dtype - handle both old torch_dtype and new dtype attributes
    if hasattr(model_args, "torch_dtype") and model_args.torch_dtype is not None:
        if isinstance(model_args.torch_dtype, str):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            model_dtype = dtype_map.get(model_args.torch_dtype.lower(), torch.bfloat16)
        else:
            model_dtype = model_args.torch_dtype
    elif hasattr(model_args, "dtype") and model_args.dtype is not None:
        model_dtype = model_args.dtype
    else:
        model_dtype = torch.bfloat16

    print(f"\n{'='*80}")
    print(f"Loading model with dtype: {model_dtype}")
    print(f"Using attention implementation: {model_args.attn_implementation or 'flash_attention_2'}")
    print(f"{'='*80}\n")

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=model_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    training_args.model_init_kwargs = model_kwargs

    # No separate teacher model needed - we use the same model with privileged info

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    # Align special token ids with model config.json before Trainer loads weights (reduces HF alignment logs).
    _mcfg = AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )
    if getattr(_mcfg, "pad_token_id", None) is not None:
        tokenizer.pad_token_id = _mcfg.pad_token_id
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(_mcfg, "eos_token_id", None) is not None:
        tokenizer.eos_token_id = _mcfg.eos_token_id
    # Qwen/chat models often use bos_token_id=None; keep tokenizer and config consistent.
    if hasattr(tokenizer, "bos_token_id"):
        tokenizer.bos_token_id = getattr(_mcfg, "bos_token_id", None)

    ################
    # Dataset
    ################
    # Load the math dataset with ground truth solutions
    ################
    # Training
    ################
    # Add presence_penalty to training_args so it can be accessed in the trainer
    training_args.presence_penalty = script_args.presence_penalty

    # LoRA + gradient checkpointing: non-reentrant checkpoint avoids "inputs have requires_grad=False" noise.
    if getattr(training_args, "gradient_checkpointing", False):
        gckw = dict(getattr(training_args, "gradient_checkpointing_kwargs", None) or {})
        gckw.setdefault("use_reentrant", False)
        training_args.gradient_checkpointing_kwargs = gckw

    if script_args.train_file:
        train_dataset = load_dataset("parquet", data_files=script_args.train_file, split="train")
    else:
        train_dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd", split="train")
    # The distillation collator tokenizes both prompts and needs the raw problem and solution.
    training_args.remove_unused_columns = False
    training_args.dataset_kwargs = {"skip_prepare_dataset": True}

    peft_config = get_peft_config(model_args)
    if training_args.initial_adapter_path:
        from peft import LoraConfig

        source = Path(training_args.initial_adapter_path)
        if not model_args.use_peft or source.resolve() == Path(training_args.output_dir).resolve():
            raise ValueError("LoRA continuation requires PEFT and a separate output directory.")
        if training_args.train_sample_offset:
            previous = json.loads((source / "trainer_state.json").read_text())
            if previous["global_step"] * effective_batch_size != training_args.train_sample_offset:
                raise ValueError("Initial adapter step and requested data offset are inconsistent.")
            print(f"Continuing {source} at step {previous['global_step']} for {training_args.max_steps} updates")
        peft_config = LoraConfig.from_pretrained(str(source), local_files_only=True)
        if peft_config.base_model_name_or_path != model_args.model_name_or_path:
            raise ValueError("The initial adapter was trained on a different base model.")
        peft_config.inference_mode = False

    trainer = OPSDTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
        use_thinking_machines_loss=script_args.use_tinker_loss,
        fixed_teacher=script_args.fixed_teacher,
        reason_first=script_args.reason_first,
        top_k_loss=script_args.top_k_loss if script_args.top_k_loss > 0 else None,
        jsd_token_clip=script_args.jsd_token_clip if script_args.jsd_token_clip > 0 else None,
        use_ema_teacher=script_args.use_ema_teacher,
        ema_decay=script_args.ema_decay,
        use_cr_opsd=script_args.use_cr_opsd,
        use_pw_opsd=script_args.use_pw_opsd,
        use_heir_group=script_args.use_heir_group,
        use_heir_difficulty=script_args.use_heir_difficulty,
        group_feedback_strength=script_args.group_feedback_strength,
        group_size=script_args.group_size,
        cr_opsd_use_winner_as_student=script_args.cr_opsd_use_winner_as_student,
        cr_opsd_length_margin=script_args.cr_opsd_length_margin,
        cr_opsd_use_math_verify=script_args.cr_opsd_use_math_verify,
    )

    if script_args.generation_save_frequency and script_args.generation_save_frequency > 0:
        trainer._generation_save_frequency = int(script_args.generation_save_frequency)

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_completion_length,
            do_sample=True,
            temperature=training_args.temperature,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        completions_callback = LogCompletionsCallback(trainer, generation_config, num_prompts=8)
        trainer.add_callback(completions_callback)

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    trainer.save_model(training_args.output_dir)
    trainer.save_state()
    trainer._save_generation_outputs(trainer.state.global_step)

    if script_args.auto_eval_after_train:
        # Release memory before vLLM-based eval subprocesses.
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _run_auto_eval(
            script_args=script_args,
            training_args=training_args,
            model_args=model_args,
            final_step=int(getattr(training_args, "max_steps", 0) or 0),
        )
