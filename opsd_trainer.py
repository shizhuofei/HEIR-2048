# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import random
import re
import textwrap
import warnings
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate import PartialState
from accelerate.utils import DistributedType, broadcast_object_list, gather_object, is_peft_model
from datasets import Dataset, IterableDataset
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers.data.data_collator import DataCollator
from transformers.feature_extraction_utils import FeatureExtractionMixin
from transformers.generation.configuration_utils import GenerationConfig
from transformers.image_processing_utils import BaseImageProcessor
from transformers.integrations.integration_utils import is_wandb_available
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.trainer_utils import EvalPrediction
from transformers.utils import (
    is_flash_attn_2_available,
    is_liger_kernel_available,
    is_peft_available,
    is_rich_available,
)

from trl.data_utils import is_conversational, maybe_convert_to_chatml, pack_dataset, truncate_dataset
from trl.extras.profiling import profiling_decorator
from trl.import_utils import is_vllm_available
from trl.models import prepare_deepspeed
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.utils import (
    DataCollatorForChatML,
    disable_dropout_in_model,
    empty_cache,
    ensure_master_addr_port,
    pad,
)
from opsd_gold_config import GOLDConfig
from data_collator import SelfDistillationDataCollator
from pw_opsd import position_weights, pw_opsd_loss
from heir_group import choose_peer, correction_signal, feedback_weights
from heir_difficulty import choose_winner, difficulty_weights, per_response_pw_loss
from vllm_compat import (
    build_sampling_params,
    completion_token_ids,
    filter_engine_kwargs,
    make_guided_decoding_params,
    safe_reset_prefix_cache,
    safe_vllm_sleep,
    safe_vllm_wake_up,
    try_import_trl_vllm_client,
)

if is_peft_available():
    from peft import PeftConfig

if is_wandb_available():
    import wandb

if is_vllm_available():
    from vllm import LLM, SamplingParams

if is_rich_available():
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text


def load_initial_lora(model, directory):
    """Copy saved weights into the existing trainable adapter, leaving the base teacher frozen."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    path = os.path.join(directory, "adapter_model.safetensors")
    weights = load_file(path, device="cpu")
    target = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
    if not weights or weights.keys() != target.keys():
        raise ValueError(f"Initial LoRA tensors do not match the model: {path}")
    for name, value in weights.items():
        if value.shape != target[name].shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid initial LoRA tensor: {name}")
    set_peft_model_state_dict(model, dict(weights), adapter_name="default")
    loaded = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
    for name, value in weights.items():
        if not torch.equal(loaded[name].detach().cpu(), value):
            raise ValueError(f"LoRA tensor did not load exactly: {name}")
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != sum(t.numel() for t in weights.values()):
        raise ValueError("Expected only the loaded LoRA parameters to be trainable.")
    print(f"Loaded and verified {len(weights)} trainable LoRA tensors from {path}")


class EMAUpdateCallback(TrainerCallback):
    """Update EMA teacher weights after each optimizer step."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        # Only update when the optimizer actually stepped (end of a gradient accumulation cycle)
        if self.trainer.use_ema_teacher and self.trainer.accelerator.sync_gradients:
            self.trainer._update_ema()


class GOLDVLLMSyncCallback(TrainerCallback):
    """Sync the model weights to vLLM after training steps when it's safe to do so."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        # vLLM starts with the base model. A fresh optimizer can still have a trained student.
        if state.global_step > 0 or args.initial_adapter_path:
            self.trainer._move_model_to_vllm()
            self.trainer._last_vllm_sync_step = state.global_step

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        """Sync weights after training step when DeepSpeed is stable."""
        if (
            self.trainer.use_vllm
            and state.global_step != self.trainer._last_vllm_sync_step
            and state.global_step % self.trainer.vllm_sync_frequency == 0
        ):
            # Check if this is a step where gradients are synchronized
            # This happens at the end of gradient accumulation cycles
            if (
                hasattr(self.trainer.accelerator, "sync_gradients")
                and self.trainer.accelerator.sync_gradients
            ):
                self.trainer._move_model_to_vllm()
                self.trainer._last_vllm_sync_step = state.global_step


class OPSDTrainer(SFTTrainer):
    _tag_names = ["trl", "opsd"]
    _name = "OPSD"

    def __init__(
        self,
        model: PreTrainedModel | nn.Module | str | None = None,
        args: GOLDConfig | None = None,
        data_collator: DataCollator | None = None,  # type: ignore
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: (
            PreTrainedTokenizerBase | BaseImageProcessor | FeatureExtractionMixin | ProcessorMixin | None
        ) = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: Optional["PeftConfig"] = None,
        use_thinking_machines_loss: bool = False,
        fixed_teacher: bool = False,
        reason_first: bool = False,
        top_k_loss: int | None = None,
        jsd_token_clip: float | None = None,
        use_ema_teacher: bool = False,
        ema_decay: float = 0.999,
        use_cr_opsd: bool = False,
        group_size: int = 1,
        cr_opsd_use_winner_as_student: bool = True,
        cr_opsd_length_margin: float = 0.0,
        cr_opsd_use_math_verify: bool = True,
        use_pw_opsd: bool = False,
        use_heir_group: bool = False,
        group_feedback_strength: float = 0.5,
        use_heir_difficulty: bool = False,
    ):
        if use_heir_difficulty and (
            not use_cr_opsd or group_size < 2 or not cr_opsd_use_math_verify or not cr_opsd_use_winner_as_student
            or use_heir_group or use_pw_opsd or reason_first or use_thinking_machines_loss or args.beta != 0 or top_k_loss
            or not 0 <= group_feedback_strength < float("inf") or not 0 <= cr_opsd_length_margin < 1
        ):
            raise ValueError("HEIR difficulty needs verified CR-OPSD, G>=2, winner-as-student and full forward KL.")
        self.use_heir_difficulty = use_heir_difficulty
        self._difficulty_totals = None
        if use_heir_group and (
            not use_cr_opsd or group_size < 2 or not cr_opsd_use_math_verify or cr_opsd_use_winner_as_student
            or reason_first or use_thinking_machines_loss or args.beta != 0 or top_k_loss
            or not 0 <= group_feedback_strength < 1 or not 0 <= cr_opsd_length_margin < 1
        ):
            raise ValueError("Group feedback needs verified CR-OPSD, G>=2, first student, forward KL, strength/margin in [0,1).")
        self.use_heir_group = use_heir_group
        self.group_feedback_strength = group_feedback_strength
        if use_pw_opsd and (use_cr_opsd or use_thinking_machines_loss or args.beta != 0 or top_k_loss):
            raise ValueError("PW-OPSD requires standalone full-vocabulary forward KL (--beta 0).")
        self.use_pw_opsd = use_pw_opsd
        self.model_name_or_path = model if isinstance(model, str) else model.config._name_or_path
        self.model_revision = getattr(args, "student_model_revision", None)
        if isinstance(model, str) and self.model_revision is not None:
            args.model_init_kwargs = args.model_init_kwargs or {}
            args.model_init_kwargs.setdefault("revision", self.model_revision)

        # Custom data collator for self-distillation
        if data_collator is None:
            data_collator = SelfDistillationDataCollator(
                tokenizer=processing_class, max_length=args.max_length, reason_first=reason_first
            )

        super().__init__(
            model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            peft_config=peft_config,
        )

        if args.initial_adapter_path and not args.resume_from_checkpoint:
            load_initial_lora(self.model, args.initial_adapter_path)

        if args.disable_dropout:
            disable_dropout_in_model(self.model)

        self.lmbda = args.lmbda
        self.beta = args.beta
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.seq_kd = args.seq_kd
        self.use_thinking_machines_loss = use_thinking_machines_loss
        self.fixed_teacher = fixed_teacher
        self.reason_first = reason_first
        self.top_k_loss = top_k_loss
        self.jsd_token_clip = jsd_token_clip
        self.use_ema_teacher = use_ema_teacher
        self.ema_decay = ema_decay
        self._ema_params = None  # lazily initialized on first optimizer step

        # CR-OPSD configuration
        self.use_cr_opsd = use_cr_opsd
        self.group_size = max(1, int(group_size))
        # CR-OPSD upgrades (gated, default-on but harmless when use_cr_opsd is False)
        self._cr_opsd_use_winner_as_student = bool(cr_opsd_use_winner_as_student)
        self._cr_opsd_length_margin = float(cr_opsd_length_margin)
        self._cr_opsd_use_math_verify = bool(cr_opsd_use_math_verify)
        # Validate fixed_teacher option
        if self.fixed_teacher and peft_config is None:
            raise ValueError(
                "fixed_teacher=True requires a PEFT config (use_peft=True). "
                "The fixed teacher is implemented by disabling LoRA adapters during teacher forward passes."
            )

        if self.use_ema_teacher and self.fixed_teacher:
            raise ValueError(
                "use_ema_teacher=True and fixed_teacher=True are mutually exclusive teacher strategies."
            )

        if self.use_ema_teacher:
            self.add_callback(EMAUpdateCallback(self))
            print(f"\n{'='*80}")
            print("EMA TEACHER MODE ENABLED")
            print(f"EMA decay: {self.ema_decay}")
            print("Teacher is an exponential moving average of the student weights.")
            print("EMA parameters are initialized on the first optimizer step.")
            print(f"{'='*80}\n")

        if self.fixed_teacher:
            print(f"\n{'='*80}")
            print("FIXED TEACHER MODE ENABLED")
            print("Teacher will use the initial policy (base model without LoRA adapters)")
            print("Student will update with LoRA adapters")
            print(f"{'='*80}\n")

        if self.use_cr_opsd and self.group_size > 1:
            print(f"\n{'='*80}")
            print("CR-OPSD MODE ENABLED")
            print(f"Group size G: {self.group_size}")
            if self.use_heir_group:
                print(f"HEIR peer hints, first student, group feedback strength={self.group_feedback_strength}")
            if self.use_heir_difficulty:
                print(f"HEIR winner-as-student, gated winner hint, PW loss, difficulty strength={self.group_feedback_strength}")
            print("Teacher hint will be dynamically selected between y* and on-policy rollouts.")
            print("Correctness is gated; among correct rollouts, shorter ones can dethrone y* as teacher.")
            print(f"{'='*80}\n")

        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASON FIRST MODE ENABLED")
            print("Teacher will first reason about the privileged solution, then evaluate student's response")
            print(f"{'='*80}\n")

        # Track per-step loss statistics for on/off-policy batches (used in logging)
        self._on_policy_loss_total = 0.0
        self._off_policy_loss_total = 0.0
        self._on_policy_step_equiv = 0.0
        self._off_policy_step_equiv = 0.0

        # CR-OPSD teacher statistics (per logging window)
        self._teacher_from_student_total = 0.0
        self._teacher_total = 0.0
        self._y_star_dominated_total = 0.0
        self._y_star_len_total = 0.0
        self._best_correct_len_total = 0.0
        self._best_correct_count = 0.0
        # CR-OPSD: number of prompts in the window where at least one rollout in the group is correct
        self._group_any_correct_total = 0.0
        # CR-OPSD: number of prompts in the window where the winner rollout was used as the student sequence
        self._winner_as_student_total = 0.0

        self.use_transformers_paged = args.use_transformers_paged or False

        # Track generation outputs for saving
        self._generation_outputs_buffer = []
        self._generation_save_frequency = 5  # Save every 5 steps

        # Use the model's generation_config object in-place so `generate()` does not merge a stale
        # copy (e.g. use_cache=False) and emit warnings.
        _mgc = getattr(self.model, "generation_config", None)
        if _mgc is not None:
            self.generation_config = _mgc
        else:
            self.generation_config = GenerationConfig()
            self.model.generation_config = self.generation_config
        self.generation_config.max_new_tokens = args.max_completion_length
        self.generation_config.temperature = args.temperature
        self.generation_config.top_p = args.top_p
        self.generation_config.do_sample = True
        self.generation_config.top_k = args.top_k
        self.generation_config.pad_token_id = self.processing_class.pad_token_id
        self.generation_config.use_cache = True

        # Generation config for reasoning phase (when reason_first=True)
        max_reasoning_length = getattr(args, "max_reasoning_length", 4096)
        self.reasoning_generation_config = copy.deepcopy(self.generation_config)
        self.reasoning_generation_config.max_new_tokens = max_reasoning_length

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.log_completion_steps = args.log_completions_steps
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
            "advantages": deque(maxlen=maxlen),
        }

        self.use_vllm = args.use_vllm
        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and use_vllm is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )
            self.vllm_mode = args.vllm_mode
            self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
            self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
            self.vllm_enable_sleep_mode = args.vllm_enable_sleep_mode
            if self.vllm_mode == "server":
                VLLMClient = try_import_trl_vllm_client()
                if VLLMClient is None:
                    raise RuntimeError(
                        "TRL's VLLMClient could not be imported (incompatible vLLM / missing symbols). "
                        "With older vLLM, use --vllm_mode colocate instead of server, or upgrade vLLM to match TRL."
                    )
                if self.accelerator.is_main_process:
                    self.vllm_client = VLLMClient(
                        host=args.vllm_server_host,
                        server_port=args.vllm_server_port,
                        connection_timeout=args.vllm_server_timeout,
                    )
                    self.vllm_client.init_communicator()
            elif self.vllm_mode == "colocate":
                student_model_name_or_path = self.model_name_or_path

                # Make sure tensor_parallel_size divides world size evenly
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    # Create subgroups of ranks for TP
                    self.vllm_tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(
                                range(
                                    i * self.vllm_tensor_parallel_size,
                                    (i + 1) * self.vllm_tensor_parallel_size,
                                )
                            )
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                # vLLM requires the environment variables to be set for distributed training.
                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                ensure_master_addr_port()

                _llm_kw = dict(
                    model=student_model_name_or_path,
                    revision=self.model_revision,
                    tensor_parallel_size=self.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size * self.group_size,
                    max_model_len=args.max_length,
                    enforce_eager=args.vllm_enforce_eager,
                    distributed_executor_backend="external_launcher",
                    seed=args.seed + self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    enable_sleep_mode=self.vllm_enable_sleep_mode,
                )
                self.vllm_engine = LLM(**filter_engine_kwargs(_llm_kw))

                if self.vllm_enable_sleep_mode:
                    safe_vllm_sleep(self.vllm_engine, level=2)

                # When using vLLM, the main process is responsible for loading the model weights. This can cause process
                # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
                # synchronize all processes after vLLM has been fully initialized.
                self.accelerator.wait_for_everyone()
            else:
                raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")
            self.vllm_guided_decoding_regex = args.vllm_guided_decoding_regex
            self.vllm_sync_frequency = args.vllm_sync_frequency
            self._last_vllm_sync_step = -1

            self.add_callback(GOLDVLLMSyncCallback(self))

        self._sync_tokenizer_with_model_for_generation()

    def _sync_tokenizer_with_model_for_generation(self) -> None:
        """Keep model.config / model.generation_config consistent with tokenizer; force use_cache for generate()."""
        tokenizer = self.processing_class
        model = self.model
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        bos_id = getattr(tokenizer, "bos_token_id", None)
        model.config.pad_token_id = pad_id
        model.config.eos_token_id = eos_id
        model.config.bos_token_id = bos_id
        mgc = getattr(model, "generation_config", None)
        if mgc is not None:
            mgc.pad_token_id = pad_id
            mgc.eos_token_id = eos_id
            mgc.bos_token_id = bos_id
            mgc.use_cache = True
        self.generation_config.pad_token_id = pad_id
        self.generation_config.eos_token_id = eos_id
        self.generation_config.bos_token_id = bos_id
        self.generation_config.use_cache = True
        self.reasoning_generation_config.pad_token_id = pad_id
        self.reasoning_generation_config.eos_token_id = eos_id
        self.reasoning_generation_config.bos_token_id = bos_id
        self.reasoning_generation_config.use_cache = True

    def _get_train_sampler(self, train_dataset=None):
        offset = self.args.train_sample_offset
        if not offset:
            return super()._get_train_sampler(train_dataset)
        # The first single-GPU run used Accelerate's seedable random sampler.
        # Continue its first permutation without restoring an exhausted schedule.
        dataset = self.train_dataset if train_dataset is None else train_dataset
        count = self.args.max_steps * self.args.train_batch_size * self.args.gradient_accumulation_steps
        if self.args.world_size != 1 or offset < 0 or count <= 0 or offset + count > len(dataset):
            raise ValueError("The continuation must fit in the remaining single-GPU data permutation.")
        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed
        order = torch.randperm(len(dataset), generator=torch.Generator(device="cpu").manual_seed(seed))
        return order[offset:offset + count].tolist()

    def _get_output_dir(self, trial):
        if self.args.checkpoint_root and trial is None:
            return self.args.checkpoint_root
        return super()._get_output_dir(trial)

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        required_columns = [
            "problem",
            "solution",
        ]
        if self._signature_columns is None:
            self._signature_columns = required_columns
        else:
            for column in required_columns:
                if column not in self._signature_columns:
                    self._signature_columns.append(column)

    @staticmethod
    def generalized_jsd_loss(
        student_logits,
        teacher_logits,
        labels=None,
        beta=0.5,
        temperature=1.0,
        reduction="batchmean",
        logits_are_probs=False,
        top_k=None,
        token_clip=None,
        use_pw_opsd=False,
        group_advantage=None,
        group_strength=0.5,
        metrics=None,
        response_weights=None,
    ):
        """
        Compute the generalized Jensen-Shannon Divergence loss for knowledge distillation using F.kl_div. See Eq. (1)
        of https://huggingface.co/papers/2306.13649 for the definition.

        Args:
            student_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            teacher_logits:
                Tensor of shape (batch_size, sequence_length, vocab_size)
            labels:
                Tensor of shape (batch_size, sequence_length) with -100 for padding tokens to ignore when computing
                loss
            beta:
                Interpolation coefficient between 0 and 1 (default: 0.5)
            temperature:
                Softmax temperature (default: 1.0)
            reduction:
                Specifies the reduction to apply to the output (default: 'batchmean')
            top_k:
                If set, restricts the loss to only the top-k tokens of the teacher distribution. Both student and
                teacher distributions are renormalized over these k tokens before computing JSD. This reduces memory
                and focuses distillation on the teacher's most probable tokens. (default: None = full vocabulary)
            token_clip:
                if set, clips per-token divergence values to this maximum before reduction. Prevents style tokens from dominating the gradient signal over math tokens.

        Returns:
            loss: Scalar tensor with the generalized JSD loss
        """

        if response_weights is not None and (
            beta != 0 or labels is None or logits_are_probs or top_k or reduction != "batchmean"
            or group_advantage is not None or response_weights.shape != labels.shape[:1]
        ):
            raise ValueError("Expected one difficulty weight per response and full forward KL.")
        if (beta == 0 and labels is not None and not logits_are_probs and not top_k
                and reduction == "batchmean" and (
                    student_logits.size(1) > 64 or group_advantage is not None or response_weights is not None
                )):
            # Recompute small chunks in backward instead of retaining several [B,T,V]
            # FP32 intermediates. Preserve clipping before the vocabulary reduction.
            from torch.utils.checkpoint import checkpoint

            def chunk_kl(student, teacher, token_ids):
                logp = F.log_softmax(student.float() / temperature, dim=-1)
                logq = F.log_softmax(teacher.float() / temperature, dim=-1)
                kl = F.kl_div(logp, logq, reduction="none", log_target=True)
                if group_advantage is not None:
                    ratio = correction_signal(logp, logq, kl, token_ids, token_clip)
                if token_clip is not None:
                    kl = kl.clamp(max=token_clip)
                if group_advantage is None:
                    return kl.sum(-1)
                return kl.sum(-1), ratio

            parts = [
                checkpoint(chunk_kl, s, t, ids, use_reentrant=False, preserve_rng_state=False)
                for s, t, ids in zip(student_logits.split(64, 1), teacher_logits.split(64, 1), labels.split(64, 1))
            ]
            if group_advantage is not None:
                losses, ratios = zip(*parts)
                weights = feedback_weights(labels, torch.cat(ratios, 1), group_advantage, group_strength)
                valid = labels.ne(-100)
                if metrics is not None:
                    delta = (weights - position_weights(labels)).abs()
                    metrics["mean_weight_shift"].append((delta.sum() / valid.sum().clamp_min(1)).item())
                per_token = torch.cat(losses, 1).masked_fill(~valid, 0)
                per_row = (weights * per_token).sum(1) / valid.sum(1).clamp_min(1)
                return per_row.sum() / valid.any(1).sum().clamp_min(1)
            per_token = torch.cat(parts, dim=1)
            if response_weights is not None:
                # The denominator is only known after the final microbatch.
                rows, valid = per_response_pw_loss(per_token, labels)
                return (rows * response_weights * valid).sum()
            if use_pw_opsd:
                return pw_opsd_loss(per_token, labels)
            valid = labels.ne(-100)
            return per_token[valid].sum() / valid.sum().clamp_min(1)
        if use_pw_opsd:
            student_logits = student_logits.float()
            teacher_logits = teacher_logits.float()
        if logits_are_probs:
            student_log_probs = torch.log(student_logits.clamp_min(1e-8))
            teacher_log_probs = torch.log(teacher_logits.clamp_min(1e-8))
        else:
            # Apply temperature scaling to logits before computing probabilities
            student_logits = student_logits / temperature
            teacher_logits = teacher_logits / temperature

            if top_k is not None and top_k > 0:
                # Restrict to top-k tokens of the teacher distribution and renormalize.
                # Shape: [batch, seq_len, top_k]
                _, top_k_indices = torch.topk(teacher_logits, k=top_k, dim=-1)
                student_logits = torch.gather(student_logits, dim=-1, index=top_k_indices)
                teacher_logits = torch.gather(teacher_logits, dim=-1, index=top_k_indices)

            # Compute log probabilities for student and probabilities for teacher
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

        if beta == 0:
            jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
        elif beta == 1:
            jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
        else:
            # Compute the log of the mixture distribution
            # log(a + b) = log(exp(log(a)) + exp(log(b))) -> for mixture
            beta = torch.tensor(beta, dtype=student_log_probs.dtype, device=student_log_probs.device)
            mixture_log_probs = torch.logsumexp(
                torch.stack([student_log_probs + torch.log1p(-beta), teacher_log_probs + torch.log(beta)]),
                dim=0,
            )

            # Compute KL divergences using F.kl_div
            # PyTorch differs from the standard mathematical definition, so the order of the probability distributions is swapped compared to that defined in the paper.
            kl_teacher = F.kl_div(mixture_log_probs, teacher_log_probs, reduction="none", log_target=True)
            kl_student = F.kl_div(mixture_log_probs, student_log_probs, reduction="none", log_target=True)

            # Compute the Generalized Jensen-Shannon Divergence
            jsd = beta * kl_teacher + (1 - beta) * kl_student

        # Per-token clipping: cap each token's divergence value
        if token_clip is not None:
            jsd = jsd.clamp(max=token_clip)

        if use_pw_opsd:
            return pw_opsd_loss(jsd.sum(-1), labels)

        # Masking
        if labels is not None:
            mask = labels != -100
            jsd = jsd[mask]

        # Apply reduction
        if reduction == "batchmean":
            return jsd.sum() / mask.sum() if labels is not None else jsd.sum() / jsd.size(0)
        elif reduction == "sum":
            return jsd.sum()
        elif reduction == "mean":
            return jsd.mean()
        else:
            return jsd

    def _update_ema(self):
        """Update EMA parameters after an optimizer step.

        On the very first call this lazily initializes the EMA state as an exact copy of the
        current (trainable) model parameters, then returns without applying a decay step.
        Subsequent calls apply: ema = decay * ema + (1 - decay) * student.

        Only trainable parameters are tracked (i.e. LoRA adapter weights for PEFT models,
        or all parameters for full fine-tuning).

        ZeRO-3 note: with ZeRO-3 each rank only holds a shard of every parameter.
        We use `deepspeed.zero.GatheredParameters` (read-only, modifier_rank=None) so that
        every rank sees the full parameter tensor when snapshotting / updating the EMA.
        The EMA tensors are therefore full-sized copies, which is also required by
        `_ema_teacher_context` when it swaps the gathered student weights with EMA values.
        """
        decay = self.ema_decay
        unwrapped = self.accelerator.unwrap_model(self.model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            trainable = [(name, param) for name, param in unwrapped.named_parameters() if param.requires_grad]
            params_list = [p for _, p in trainable]

            # modifier_rank=None → read-only gather; original partitions are restored on exit.
            with deepspeed.zero.GatheredParameters(params_list):
                if self._ema_params is None:
                    self._ema_params = {name: param.data.clone().detach() for name, param in trainable}
                    n_tensors = len(self._ema_params)
                    n_params = sum(p.numel() for p in self._ema_params.values())
                    print(
                        f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                        f"(decay={decay})"
                    )
                    return  # first call = initialization only, no decay update

                for name, param in trainable:
                    if name not in self._ema_params:
                        continue
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    ema.mul_(decay).add_(param.data, alpha=1.0 - decay)
        else:
            if self._ema_params is None:
                # Lazy init: snapshot the current weights as the initial EMA state.
                self._ema_params = {
                    name: param.data.clone().detach()
                    for name, param in unwrapped.named_parameters()
                    if param.requires_grad
                }
                n_tensors = len(self._ema_params)
                n_params = sum(p.numel() for p in self._ema_params.values())
                print(
                    f"\nEMA teacher initialized: {n_tensors} tensors, {n_params:,} parameters "
                    f"(decay={decay})"
                )
                return  # first call = initialization only, no decay update

            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                # Move EMA buffer to the same device as the live param (handles multi-GPU setups)
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                ema.mul_(decay).add_(param.data, alpha=1.0 - decay)

    @contextmanager
    def _ema_teacher_context(self, model):
        """Context manager that temporarily loads EMA weights for the teacher forward pass.

        Swaps `param.data` of every tracked (trainable) parameter with its EMA counterpart,
        runs the body (teacher forward), then restores the student weights unconditionally.
        Safe to use inside `torch.no_grad()`.  If EMA has not been initialized yet (step 0),
        this is a no-op and the current student weights are used instead.

        ZeRO-3 note: direct `param.data` assignment bypasses ZeRO-3's shard lifecycle and
        corrupts its internal state, causing size-mismatch errors during gradient-checkpoint
        recomputation.  When ZeRO-3 is active we therefore wrap the swap inside
        `deepspeed.zero.GatheredParameters` so the parameters are fully materialised on every
        rank before we touch them, and ZeRO-3 re-partitions cleanly when the context exits.
        """
        if self._ema_params is None:
            yield  # EMA not yet initialized; fall back to current weights
            return

        unwrapped = self.accelerator.unwrap_model(model)

        # Detect ZeRO-3 (same pattern used elsewhere in this file)
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3

        if zero_stage_3:
            import deepspeed

            name_to_param = {
                name: param
                for name, param in unwrapped.named_parameters()
                if param.requires_grad and name in self._ema_params
            }
            params_list = list(name_to_param.values())

            # modifier_rank=0 causes ZeRO-3 to re-partition from rank-0's param.data on exit,
            # which will be the restored student weights.
            with deepspeed.zero.GatheredParameters(params_list, modifier_rank=0):
                saved = {}
                for name, param in name_to_param.items():
                    ema = self._ema_params[name]
                    if ema.device != param.data.device:
                        ema = ema.to(param.data.device)
                        self._ema_params[name] = ema
                    saved[name] = param.data.clone()
                    param.data.copy_(ema)
                try:
                    yield
                finally:
                    for name, param in name_to_param.items():
                        if name in saved:
                            param.data.copy_(saved[name])
        else:
            saved = {}
            for name, param in unwrapped.named_parameters():
                if not param.requires_grad or name not in self._ema_params:
                    continue
                ema = self._ema_params[name]
                if ema.device != param.data.device:
                    ema = ema.to(param.data.device)
                    self._ema_params[name] = ema
                saved[name] = param.data
                param.data = ema
            try:
                yield
            finally:
                for name, param in unwrapped.named_parameters():
                    if name in saved:
                        param.data = saved[name]

    def _extract_final_answer(self, text: str) -> str:
        """Extract a final answer from solution text, preferring boxed answers."""
        if not isinstance(text, str):
            return ""

        from eval.evaluate_math import extract_boxed_answer

        boxed = extract_boxed_answer(text)
        if self._cr_opsd_use_math_verify or boxed is not None:
            # Never use an intermediate number from a truncated rollout.
            return boxed or ""

        numbers = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
        if numbers:
            return numbers[-1].strip()

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            return lines[-1]
        return text.strip()

    def _normalize_answer(self, ans: str) -> str:
        """Normalize answers for a lightweight equality check."""
        if not isinstance(ans, str):
            return ""
        ans = ans.strip()
        ans = ans.rstrip(".")
        ans = ans.replace(",", "")
        ans = re.sub(r"\s+", "", ans)
        return ans

    def _verified_outcome(self, a: str, b: str) -> bool | None:
        """Distinguish an incorrect answer from an ungradable rollout."""
        from math_verify import parse, verify
        from math_verify.errors import TimeoutException

        if not a or not b:
            return None
        try:
            pred = parse(f"${a}$", fallback_mode="no_fallback")
            gold = parse(f"${b}$", fallback_mode="no_fallback")
            if pred and gold:
                return bool(verify(gold, pred, timeout_seconds=2, raise_on_error=True))
        except (Exception, TimeoutException):
            return None
        return None

    def _answers_match(self, a: str, b: str) -> bool:
        """Check a candidate against the reference, preserving mathematical punctuation."""
        if not a or not b:
            return False
        if not self._cr_opsd_use_math_verify:
            return self._normalize_answer(a) == self._normalize_answer(b)

        return self._verified_outcome(a, b) is True

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the self-distillation loss with memory-efficient log-prob extraction.

        Memory optimization: Extract only needed log-probs immediately and free large tensors.
        """
        # Get batch-level prompt lengths
        student_prompt_len = inputs["student_prompt_length"]
        teacher_prompt_len = inputs["teacher_prompt_length"]
        sampled_token_ids = inputs["student_input_ids"][:, student_prompt_len:]
        shifted_labels = inputs["labels"][:, student_prompt_len:]
        # Only the completion and one preceding position are needed. Avoid computing
        # 20k x vocab logits for the privileged solution on Qwen3.
        tail = sampled_token_ids.shape[1] + 1
        keep = {"logits_to_keep": tail} if self.model.config.model_type == "qwen3" else {}

        # === STUDENT FORWARD - Extract log-probs immediately ===
        outputs_student = model(
            input_ids=inputs["student_input_ids"],
            attention_mask=inputs["student_attention_mask"],
            **keep,
        )

        # Extract only what we need and convert to log-probs immediately
        student_logits = outputs_student.logits[:, -tail:-1, :]

        if self.use_thinking_machines_loss:
            # For reverse KL, we only need log-probs of sampled tokens
            student_log_probs = F.log_softmax(student_logits / self.temperature, dim=-1)
            student_log_probs_sampled = torch.gather(
                student_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
            ).squeeze(-1)
            del student_logits, student_log_probs  # Free immediately!
        else:
            # For JSD, keep logits (temperature will be applied in generalized_jsd_loss)
            student_logits_for_loss = student_logits
            del student_logits

        # Free the full outputs (but keep reference for return_outputs if needed)
        if return_outputs:
            # Create a minimal output object to return (just the loss, no logits)
            class MinimalOutput:
                def __init__(self):
                    self.loss = None

            minimal_output = MinimalOutput()

        del outputs_student
        empty_cache()

        # === TEACHER FORWARD - Extract log-probs immediately ===
        # Choose teacher context based on mode:
        #   use_ema_teacher  → swap in EMA weights temporarily
        #   fixed_teacher    → disable LoRA adapters (base model = initial policy)
        #   default (dynamic)→ no-op, use current student weights
        if self.use_ema_teacher:
            adapter_context = self._ema_teacher_context(model)
        elif self.fixed_teacher and is_peft_model(model):
            adapter_context = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            adapter_context = nullcontext()

        with torch.no_grad(), adapter_context:
            outputs_teacher = model(
                input_ids=inputs["teacher_input_ids"],
                attention_mask=inputs["teacher_attention_mask"],
                **keep,
            )

            teacher_logits = outputs_teacher.logits[:, -tail:-1, :]

            if self.use_thinking_machines_loss:
                teacher_log_probs = F.log_softmax(teacher_logits / self.temperature, dim=-1)
                teacher_log_probs_sampled = torch.gather(
                    teacher_log_probs, dim=-1, index=sampled_token_ids.unsqueeze(-1)
                ).squeeze(-1)
                del teacher_logits, teacher_log_probs  # Free immediately!
            else:
                teacher_logits_for_loss = teacher_logits
                del teacher_logits

            del outputs_teacher
            empty_cache()

        # === COMPUTE LOSS with only small tensors ===
        if self.use_thinking_machines_loss:
            # Thinking Machines uses RL-style policy gradient:
            # Advantage = log π_teacher(x) - log π_student(x)
            # Loss = -E[Advantage * log π_student(x)]
            #
            # CRITICAL: advantage must be detached to prevent gradients flowing through it.
            # We want: ∇θ L = -E[A(x) * ∇θ log π_student(x)]
            # NOT: ∇θ L = -E[(T(x) - S(x)) * ∇θ S(x)] where both terms differentiate

            advantage = (teacher_log_probs_sampled - student_log_probs_sampled).detach()

            # Apply masking before computing loss
            if shifted_labels is not None:
                mask = shifted_labels != -100
                advantage = advantage[mask]
                student_log_probs_sampled_masked = student_log_probs_sampled[mask]
            else:
                student_log_probs_sampled_masked = student_log_probs_sampled

            # Policy gradient loss: -advantage * log π_student
            # Negative because we minimize loss (gradient descent), but want to maximize reward
            loss = -(advantage * student_log_probs_sampled_masked).mean()

            del (
                student_log_probs_sampled,
                teacher_log_probs_sampled,
                advantage,
                student_log_probs_sampled_masked,
            )
        else:
            # Temperature is applied inside generalized_jsd_loss
            loss = self.generalized_jsd_loss(
                student_logits=student_logits_for_loss,
                teacher_logits=teacher_logits_for_loss,
                labels=shifted_labels,
                beta=self.beta,
                temperature=self.temperature,  # Let the function handle temperature
                top_k=self.top_k_loss,
                token_clip=self.jsd_token_clip,
                use_pw_opsd=self.use_pw_opsd,
                group_advantage=inputs["group_advantage"] if self.use_heir_group else None,
                group_strength=self.group_feedback_strength,
                metrics=self._metrics["train"],
                response_weights=inputs.get("difficulty_weights"),
            )
            del student_logits_for_loss, teacher_logits_for_loss

        empty_cache()

        if return_outputs:
            minimal_output.loss = loss
            return (loss, minimal_output)
        else:
            return loss

    def generate_teacher_reasoning(
        self, model, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning about the solution."""
        if self.use_vllm:
            # Use vLLM for fast reasoning generation
            return self._generate_teacher_reasoning_vllm(teacher_reasoning_prompts)
        else:
            # Use transformers generation (slower)
            with torch.no_grad():
                # Temporarily enable KV cache
                original_use_cache = model.config.use_cache
                original_gen_use_cache = self.reasoning_generation_config.use_cache

                model.config.use_cache = True
                self.reasoning_generation_config.use_cache = True

                # If fixed_teacher=True, disable LoRA adapters
                adapter_context = (
                    self.accelerator.unwrap_model(model).disable_adapter()
                    if self.fixed_teacher and is_peft_model(model)
                    else nullcontext()
                )

                try:
                    with adapter_context:
                        reasoning_outputs = model.generate(
                            input_ids=teacher_reasoning_prompts,
                            attention_mask=teacher_reasoning_attention_mask,
                            generation_config=self.reasoning_generation_config,
                            return_dict_in_generate=True,
                            use_cache=True,
                        )
                        reasoning_ids = reasoning_outputs.sequences
                finally:
                    model.config.use_cache = original_use_cache
                    self.reasoning_generation_config.use_cache = original_gen_use_cache

                return reasoning_ids

    def generate_on_policy_outputs(self, model, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts only."""
        import time

        start_time = time.time()

        # Temporarily enable KV cache for generation if it was disabled for training
        original_use_cache = model.config.use_cache
        original_gen_use_cache = generation_config.use_cache

        model.config.use_cache = True
        generation_config.use_cache = True

        print(f"\n{'='*80}")
        print(f"GENERATION DEBUG INFO:")
        print(f"  Model dtype: {model.dtype}")
        print(f"  Model config use_cache: {model.config.use_cache}")
        print(f"  Attention implementation: {getattr(model.config, '_attn_implementation', 'unknown')}")
        print(f"  Generation config use_cache: {generation_config.use_cache}")
        print(f"  Batch size: {inputs['student_prompts'].shape[0]}")
        print(f"  Prompt length: {inputs['student_prompts'].shape[1]}")
        print(f"  Max new tokens: {generation_config.max_new_tokens}")
        print(f"{'='*80}\n")

        # Generate output with respect to the student prompt only
        try:
            generated_outputs = model.generate(
                input_ids=inputs["student_prompts"],
                attention_mask=inputs.get("student_prompt_attention_mask", None),
                generation_config=generation_config,
                return_dict_in_generate=True,
                use_cache=True,
            )
            # Get the generated token IDs
            generated_tokens = generated_outputs.sequences
        finally:
            # Restore original settings
            model.config.use_cache = original_use_cache
            generation_config.use_cache = original_gen_use_cache

        elapsed_time = time.time() - start_time
        num_prompts = generated_tokens.shape[0]
        total_completion_tokens = generated_tokens.shape[1] - inputs["student_prompts"].shape[1]
        num_tokens = total_completion_tokens * num_prompts
        avg_completion_length = total_completion_tokens
        tokens_per_sec = num_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {num_tokens}, avg length: {avg_completion_length}, speed: {tokens_per_sec:.1f} tok/s"
        )

        new_attention_mask = torch.ones_like(generated_tokens)
        new_labels = generated_tokens.clone()

        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100
            new_attention_mask[generated_tokens == pad_token_id] = 0

        return generated_tokens, new_attention_mask, new_labels

    @profiling_decorator
    def _generate_on_policy_outputs_vllm(self, inputs, generation_config, pad_token_id=None):
        """Generate on-policy outputs from student prompts using vLLM."""
        import time

        device = self.accelerator.device

        prompts_text_for_vllm = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )
        # Remove padding token text if it appears, as vLLM expects clean prompts
        if self.processing_class.pad_token:
            prompts_text_for_vllm = [
                p.replace(self.processing_class.pad_token, "") for p in prompts_text_for_vllm
            ]

        # Also decode prompts WITH special tokens for logging
        prompts_text_with_special = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )

        # system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."
        # target_system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        # prompts_text = [p.replace(target_system_prompt, system_prompt) for p in prompts_text]
        # Add system prompt to prompts

        max_completion_length = generation_config.max_new_tokens
        temperature = generation_config.temperature
        # vLLM uses top_k=-1 for no top_k, transformers uses 0 or None.
        top_k = generation_config.top_k if generation_config.top_k and generation_config.top_k > 0 else -1
        # top_p, repetition_penalty, min_p, presence_penalty are not directly in generation_config, get from trainer args
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0
        repetition_penalty = self.args.repetition_penalty if hasattr(self.args, "repetition_penalty") else 1.0
        min_p = self.args.min_p if hasattr(self.args, "min_p") else 0.0
        presence_penalty = self.args.presence_penalty if hasattr(self.args, "presence_penalty") else 0.0

        # Start timing for vLLM generation
        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text_for_vllm)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,  # In GKD, we generate 1 completion per prompt from student
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_completion_length,
                    presence_penalty=presence_penalty,
                    guided_decoding_regex=self.vllm_guided_decoding_regex,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text_for_vllm),
                (self.accelerator.process_index + 1) * len(prompts_text_for_vllm),
            )
            completion_ids = completion_ids[process_slice]
        elif self.vllm_mode == "colocate":
            guided_decoding = make_guided_decoding_params(self.vllm_guided_decoding_regex)
            sampling_params = build_sampling_params(
                SamplingParams,
                n=1,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_completion_length,
                presence_penalty=presence_penalty,
                guided_decoding=guided_decoding,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Gather prompts from all ranks in the TP group and flatten.
                # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                orig_size = len(prompts_text_for_vllm)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(
                    gathered_prompts, prompts_text_for_vllm, group=self.vllm_tp_group
                )
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text_for_vllm

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [
                completion_token_ids(output) for outputs in all_outputs for output in outputs.outputs
            ]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                # Slice completions for this rank within its TP group.
                # Each rank generates all outputs — we keep only our share.
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                safe_vllm_sleep(self.vllm_engine, level=2)
        else:
            raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")

        # Calculate and print vLLM generation statistics
        elapsed_time = time.time() - start_time
        total_completion_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        avg_completion_length = total_completion_tokens / num_prompts if num_prompts > 0 else 0
        tokens_per_sec = total_completion_tokens / elapsed_time if elapsed_time > 0 else 0
        print(
            f"vLLM generation done - elapsed time: {elapsed_time:.2f}s, prompts: {num_prompts}, total tokens: {total_completion_tokens}, avg length: {avg_completion_length:.1f}, speed: {tokens_per_sec:.1f} tok/s"
        )

        # We need to combine prompt and completion for new_input_ids
        # Tokenize prompts again to get prompt_ids on the correct device and format
        # Use prompts_text_for_vllm (without special tokens) for tokenization since vLLM expects clean text
        # Ensure add_special_tokens=False as vLLM typically handles prompts as raw text
        # Calculate max_length for prompts, ensuring it's positive
        prompt_max_length = (
            max(1, self.args.max_length - max_completion_length) if self.args.max_length else None
        )
        prompt_tokenized = self.processing_class(
            prompts_text_for_vllm,
            return_tensors="pt",
            padding="longest",
            truncation=True if prompt_max_length else False,
            max_length=prompt_max_length,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        # Manually pad/truncate completions to max_completion_length length before using pad function
        padded_completion_ids_list = []
        for completion_tensor in completion_ids_tensors:
            if len(completion_tensor) > max_completion_length:
                # Truncate if longer than max_completion_length
                padded_completion_ids_list.append(completion_tensor[:max_completion_length])
            elif len(completion_tensor) < max_completion_length:
                # Pad if shorter than max_completion_length
                padding_needed = max_completion_length - len(completion_tensor)
                padded_tensor = torch.cat(
                    [
                        completion_tensor,
                        torch.full(
                            (padding_needed,), pad_token_id, device=device, dtype=completion_tensor.dtype
                        ),
                    ]
                )
                padded_completion_ids_list.append(padded_tensor)
            else:
                # Already the right length
                padded_completion_ids_list.append(completion_tensor)

        # Now all tensors are the same length, so we can stack them
        padded_completion_ids = torch.stack(padded_completion_ids_list)

        # Ensure prompt_ids and padded_completion_ids are 2D
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if padded_completion_ids.ndim == 1:
            padded_completion_ids = padded_completion_ids.unsqueeze(0)

        new_input_ids = torch.cat([prompt_ids, padded_completion_ids], dim=1)

        new_attention_mask = torch.ones_like(new_input_ids, device=device)
        new_labels = new_input_ids.clone()

        if pad_token_id is not None:
            new_labels[new_labels == pad_token_id] = -100
            new_attention_mask[new_input_ids == pad_token_id] = 0

        # Extract completion texts from the generated completion IDs
        completion_texts = []
        for comp_ids in completion_ids:
            completion_text = self.processing_class.decode(comp_ids, skip_special_tokens=False)
            completion_texts.append(completion_text)

        return new_input_ids, new_attention_mask, new_labels, prompts_text_with_special, completion_texts

    def _generate_cr_opsd_grouped_vllm(self, inputs, generation_config, pad_token_id):
        """
        Sample `group_size` on-policy completions per prompt via vLLM (SamplingParams.n / server n),
        then build tensors aligned with `_generate_on_policy_outputs_vllm` (prompt tokenization + padded completions).
        """
        import time

        group_size = self.group_size
        device = self.accelerator.device
        max_completion_length = generation_config.max_new_tokens
        temperature = generation_config.temperature
        top_k = generation_config.top_k if generation_config.top_k and generation_config.top_k > 0 else -1
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0
        repetition_penalty = self.args.repetition_penalty if hasattr(self.args, "repetition_penalty") else 1.0
        min_p = self.args.min_p if hasattr(self.args, "min_p") else 0.0
        presence_penalty = self.args.presence_penalty if hasattr(self.args, "presence_penalty") else 0.0

        prompts_text_for_vllm = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )
        if self.processing_class.pad_token:
            prompts_text_for_vllm = [
                p.replace(self.processing_class.pad_token, "") for p in prompts_text_for_vllm
            ]

        prompts_text_with_special = self.processing_class.batch_decode(
            inputs["student_prompts"],
            skip_special_tokens=False,
        )

        local_batch = len(prompts_text_for_vllm)
        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text_for_vllm)
            total_prompts = len(all_prompts_text)
            if self.accelerator.is_main_process:
                resp = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=group_size,
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    max_tokens=max_completion_length,
                    presence_penalty=presence_penalty,
                    guided_decoding_regex=self.vllm_guided_decoding_regex,
                )
                if isinstance(resp, dict):
                    raw_completions = resp["completion_ids"]
                else:
                    raw_completions = resp
            else:
                raw_completions = None
            raw_completions = broadcast_object_list([raw_completions], from_process=0)[0]

            # Normalize to list of length total_prompts * group_size (each: list[int])
            flat: list = []
            if len(raw_completions) == total_prompts * group_size:
                flat = raw_completions
            else:
                flat = []
                for item in raw_completions:
                    if not item:
                        continue
                    if isinstance(item[0], int):
                        flat.append(item)
                    elif isinstance(item[0], list):
                        flat.extend(item)
                    else:
                        raise ValueError(f"Unexpected completion entry type: {type(item[0])}")
                if len(flat) != total_prompts * group_size:
                    raise ValueError(
                        f"Unexpected vLLM server completion_ids layout: flattened len={len(flat)}, "
                        f"expected {total_prompts * group_size}."
                    )

            start_idx = self.accelerator.process_index * local_batch * group_size
            end_idx = (self.accelerator.process_index + 1) * local_batch * group_size
            flat_local = flat[start_idx:end_idx]
            stopped = None
            assert len(flat_local) == local_batch * group_size, (
                f"CR-OPSD vLLM server slice mismatch: got {len(flat_local)}, need {local_batch * group_size}"
            )

        elif self.vllm_mode == "colocate":
            guided_decoding = make_guided_decoding_params(self.vllm_guided_decoding_regex)
            sampling_params = build_sampling_params(
                SamplingParams,
                n=group_size,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                max_tokens=max_completion_length,
                presence_penalty=presence_penalty,
                guided_decoding=guided_decoding,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                orig_size = len(prompts_text_for_vllm)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(
                    gathered_prompts, prompts_text_for_vllm, group=self.vllm_tp_group
                )
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text_for_vllm

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            flat_local = []
            stopped = []
            length_limited = []
            for req_out in all_outputs:
                for out in sorted(req_out.outputs, key=lambda item: item.index):
                    flat_local.append(completion_token_ids(out))
                    stopped.append(out.finish_reason == "stop")
                    length_limited.append(out.finish_reason == "length")

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(
                    local_rank_in_group * orig_size * group_size,
                    (local_rank_in_group + 1) * orig_size * group_size,
                )
                flat_local = flat_local[tp_slice]
                stopped = stopped[tp_slice]
                length_limited = length_limited[tp_slice]

            if self.vllm_enable_sleep_mode:
                safe_vllm_sleep(self.vllm_engine, level=2)

            assert len(flat_local) == local_batch * group_size, (
                f"CR-OPSD vLLM colocate: expected {local_batch * group_size} completions, got {len(flat_local)}"
            )
            if self.use_heir_group:
                # A missing or unparsable answer can also be ungraded. Count
                # actual length stops separately, before padding the rollouts.
                metrics = self._metrics["train"]
                metrics["rollout_length_limit_rate"].append(sum(length_limited) / len(length_limited))
                metrics["student_length_limit_rate"].append(sum(length_limited[::group_size]) / local_batch)
        else:
            raise ValueError(f"Unknown vllm_mode: {self.vllm_mode}")

        elapsed_time = time.time() - start_time
        total_tok = sum(len(ids) for ids in flat_local)
        print(
            f"vLLM CR-OPSD generation done - elapsed: {elapsed_time:.2f}s, local prompts: {local_batch}, "
            f"group_size: {group_size}, total completion tokens: {total_tok}, "
            f"speed: {total_tok / elapsed_time if elapsed_time > 0 else 0:.1f} tok/s"
        )

        prompt_max_length = (
            max(1, self.args.max_length - max_completion_length) if self.args.max_length else None
        )
        prompt_tokenized = self.processing_class(
            prompts_text_for_vllm,
            return_tensors="pt",
            padding="longest",
            truncation=True if prompt_max_length else False,
            max_length=prompt_max_length,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        def _pad_one_completion(comp_tensor: torch.Tensor) -> torch.Tensor:
            if len(comp_tensor) > max_completion_length:
                return comp_tensor[:max_completion_length]
            if len(comp_tensor) < max_completion_length:
                pad_len = max_completion_length - len(comp_tensor)
                return torch.cat(
                    [
                        comp_tensor,
                        torch.full(
                            (pad_len,), pad_token_id, device=device, dtype=comp_tensor.dtype
                        ),
                    ]
                )
            return comp_tensor

        padded_rows = []
        completion_texts_group: list[list[str]] = []
        for i in range(local_batch):
            row_texts = []
            row_tensors = []
            for j in range(group_size):
                idx = i * group_size + j
                ids = flat_local[idx]
                comp_tensor = torch.tensor(ids, device=device)
                row_tensors.append(_pad_one_completion(comp_tensor))
                row_texts.append(self.processing_class.decode(ids, skip_special_tokens=False))
            padded_rows.append(torch.stack(row_tensors, dim=0))
            completion_texts_group.append(row_texts)

        completions_all = torch.stack(padded_rows, dim=0)
        padded_primary = completions_all[:, 0, :]
        sequences_primary = torch.cat([prompt_ids, padded_primary], dim=1)

        completion_texts_primary = [completion_texts_group[i][0] for i in range(local_batch)]

        return {
            "stopped": stopped,
            "sequences_primary": sequences_primary,
            "completions_all": completions_all,
            "prompt_texts": prompts_text_with_special,
            "completion_texts_group": completion_texts_group,
            "completion_texts_primary": completion_texts_primary,
        }

    def _generate_teacher_reasoning_vllm(
        self, teacher_reasoning_prompts, teacher_reasoning_attention_mask=None
    ):
        """Generate teacher's reasoning using vLLM."""
        import time

        device = self.accelerator.device

        # Decode prompts for vLLM
        prompts_text = self.processing_class.batch_decode(
            teacher_reasoning_prompts,
            skip_special_tokens=True,
        )
        if self.processing_class.pad_token:
            prompts_text = [p.replace(self.processing_class.pad_token, "") for p in prompts_text]

        max_reasoning_length = self.reasoning_generation_config.max_new_tokens
        temperature = self.reasoning_generation_config.temperature
        top_k = (
            self.reasoning_generation_config.top_k
            if self.reasoning_generation_config.top_k and self.reasoning_generation_config.top_k > 0
            else -1
        )
        top_p = self.args.top_p if hasattr(self.args, "top_p") else 1.0

        start_time = time.time()

        if self.vllm_mode == "server":
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                completion_ids = self.vllm_client.generate(
                    prompts=all_prompts_text,
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    max_tokens=max_reasoning_length,
                )
            else:
                completion_ids = [None] * len(all_prompts_text)
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text),
                (self.accelerator.process_index + 1) * len(prompts_text),
            )
            completion_ids = completion_ids[process_slice]

        elif self.vllm_mode == "colocate":
            sampling_params = build_sampling_params(
                SamplingParams,
                n=1,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_reasoning_length,
            )

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                orig_size = len(prompts_text)
                gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.vllm_tp_group)
                all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
            else:
                all_prompts_text = prompts_text

            all_outputs = self.vllm_engine.generate(
                all_prompts_text, sampling_params=sampling_params, use_tqdm=False
            )
            completion_ids = [
                completion_token_ids(output) for outputs in all_outputs for output in outputs.outputs
            ]

            if hasattr(self, "vllm_tp_group") and self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.vllm_tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                completion_ids = completion_ids[tp_slice]

            if self.vllm_enable_sleep_mode:
                safe_vllm_sleep(self.vllm_engine, level=2)

        elapsed_time = time.time() - start_time
        total_tokens = sum(len(ids) for ids in completion_ids)
        num_prompts = len(completion_ids)
        print(
            f"vLLM teacher reasoning generation done - elapsed: {elapsed_time:.2f}s, prompts: {num_prompts}, tokens: {total_tokens}, speed: {total_tokens/elapsed_time:.1f} tok/s"
        )

        # Combine prompt + completion
        prompt_tokenized = self.processing_class(
            prompts_text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            add_special_tokens=False,
        ).to(device)
        prompt_ids = prompt_tokenized.input_ids

        completion_ids_tensors = [torch.tensor(ids, device=device) for ids in completion_ids]
        padded_completions = pad(
            completion_ids_tensors, padding_value=self.processing_class.pad_token_id, padding_side="right"
        )

        reasoning_ids = torch.cat([prompt_ids, padded_completions], dim=1)

        return reasoning_ids

    def _sync_fsdp_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with student vLLM."""
        if visited is None:
            visited = set()

        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            # recurse into the child
            self._sync_fsdp_params_to_vllm(child_module, prefix=child_prefix, visited=visited)

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = (
                            self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                        )
                        llm_model.load_weights([(full_name, param.data)])

    def _move_model_to_vllm(self):
        """Synchronize student model weights to vLLM engine."""
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            safe_vllm_wake_up(self.vllm_engine, tags=["weights"])

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    self._sync_fsdp_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = name.replace("modules_to_save.default.", "")

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                # use memory-efficient post-order traversal for FSDP
                self._sync_fsdp_params_to_vllm(self.model)
            else:
                # For DeepSpeed ZeRO-3, gather each parameter individually like GRPO trainer
                for name, param in self.model.named_parameters():
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = (
                                self.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
                            )
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            safe_reset_prefix_cache(self.vllm_engine)

    def _wake_vllm_if_needed(self):
        if self.vllm_mode == "colocate" and self.vllm_enable_sleep_mode:
            empty_cache()
            safe_vllm_wake_up(self.vllm_engine, tags=["kv_cache"])

    def _save_generation_outputs(self, step: int):
        """Save generation outputs to disk."""
        if not self.accelerator.is_main_process:
            return

        if len(self._generation_outputs_buffer) == 0:
            return

        import json
        from pathlib import Path

        # Create generations directory in output_dir
        generations_dir = Path(self.args.output_dir) / "generations"
        generations_dir.mkdir(parents=True, exist_ok=True)

        # Save to JSON file
        output_file = generations_dir / f"generations_step_{step}.json"

        output_data = {
            "step": step,
            "num_samples": len(self._generation_outputs_buffer),
            "generations": self._generation_outputs_buffer,
        }

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n{'='*80}")
        print(f"Saved {len(self._generation_outputs_buffer)} generation outputs to:")
        print(f"  {output_file}")
        print(f"{'='*80}\n")

        # Clear buffer after saving
        self._generation_outputs_buffer.clear()

    @torch.no_grad()
    def _normalize_difficulty_step(self, model, loss, inputs, ungraded):
        """Normalize once over every nonempty response in the optimizer update.

        Trainer divides each local sum by the accumulation count and DDP
        averages gradients across ranks. Undo both factors before clipping.
        """
        weights = inputs["difficulty_weights"]
        labels = inputs["labels"][:, inputs["student_prompt_length"]:]
        valid = labels.ne(-100).any(1)
        accumulation = self.current_gradient_accumulation_steps
        stats = torch.stack((
            loss.detach().float() * accumulation,
            (weights * valid).sum(), valid.sum(), ((weights > 1) & valid).sum(),
            weights.new_tensor(ungraded), weights.new_tensor(weights.numel()),
        ))
        if self._difficulty_totals is None:
            self._difficulty_totals = stats
        else:
            self._difficulty_totals += stats
        if not self.accelerator.sync_gradients:
            return loss.new_zeros(())

        totals = self.accelerator.reduce(self._difficulty_totals, reduction="sum")
        self._difficulty_totals = None
        numerator, denominator, count, upweighted, unknown, groups = totals
        scale = (self.accelerator.num_processes * accumulation) / denominator.clamp_min(1)
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)
        metrics = self._metrics["train"]
        metrics["mean_group_weight"].append((denominator / count.clamp_min(1)).item())
        metrics["upweighted_rate"].append((upweighted / count.clamp_min(1)).item())
        metrics["ungraded_rollout_rate"].append((unknown / (self.group_size * groups)).item())
        return numerator / denominator.clamp_min(1)

    @profiling_decorator
    def _training_step_cr_opsd(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        """
        CR-OPSD training step with grouped rollout sampling and dynamic teacher selection.

        Choose the shortest verified student trajectory when enabled. Only replace the
        reference in the teacher prompt if that trajectory also meets the length margin.
        """
        if self.reason_first:
            warnings.warn(
                "CR-OPSD currently does not support reason_first and falls back to the standard path.",
                UserWarning,
            )
            return super().training_step(model, inputs, num_items_in_batch)

        on_policy = True
        device = self.accelerator.device if hasattr(self.accelerator, "device") else next(model.parameters()).device

        if "teacher_prompts" not in inputs:
            raise ValueError("CR-OPSD requires 'teacher_prompts' in inputs from the data collator.")
        if "solution" not in inputs:
            raise ValueError("CR-OPSD requires raw 'solution' texts in inputs for correctness gating.")

        solutions = inputs["solution"]
        if not isinstance(solutions, (list, tuple)):
            raise ValueError(
                "CR-OPSD expects inputs['solution'] to be a list of strings. "
                "Please ensure the data collator keeps raw solution texts."
            )

        stopped = None

        student_prompts = inputs["student_prompts"]
        batch_size = student_prompts.size(0)
        prompt_len = student_prompts.size(1)
        pad_id = self.processing_class.pad_token_id

        if self.use_vllm:
            self._wake_vllm_if_needed()
            vllm_out = self._generate_cr_opsd_grouped_vllm(
                inputs, self.generation_config, pad_id
            )
            stopped = vllm_out["stopped"]
            sequences_primary = vllm_out["sequences_primary"]
            completions_all = vllm_out["completions_all"]
            prompt_texts = vllm_out["prompt_texts"]
            completion_texts_group = vllm_out["completion_texts_group"]
            completion_texts_primary = vllm_out["completion_texts_primary"]
            completions_primary = completions_all[:, 0, :]
        else:
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                gen_config = copy.deepcopy(self.generation_config)
                gen_config.num_return_sequences = self.group_size
                gen_config.do_sample = True

                original_use_cache = unwrapped_model.config.use_cache
                original_gen_use_cache = gen_config.use_cache
                unwrapped_model.config.use_cache = True
                gen_config.use_cache = True

                try:
                    gen_outputs = unwrapped_model.generate(
                        input_ids=student_prompts,
                        attention_mask=inputs.get("student_prompt_attention_mask"),
                        generation_config=gen_config,
                        return_dict_in_generate=True,
                        use_cache=True,
                    )
                    sequences = gen_outputs.sequences
                finally:
                    unwrapped_model.config.use_cache = original_use_cache
                    gen_config.use_cache = original_gen_use_cache

            if sequences.size(0) != batch_size * self.group_size:
                raise ValueError(
                    f"Unexpected number of CR-OPSD sequences: got {sequences.size(0)}, "
                    f"expected {batch_size * self.group_size}."
                )

            total_len = sequences.size(1)
            completion_len = total_len - prompt_len
            sequences_grouped = sequences.view(batch_size, self.group_size, total_len)
            completions_all = sequences_grouped[:, :, prompt_len:]
            sequences_primary = sequences_grouped[:, 0, :]
            completions_primary = sequences_primary[:, prompt_len:]

            prompt_texts = self.processing_class.batch_decode(student_prompts, skip_special_tokens=False)
            completions_all_flat = completions_all.reshape(batch_size * self.group_size, completion_len)
            completion_texts_all = self.processing_class.batch_decode(
                completions_all_flat,
                skip_special_tokens=False,
            )
            completion_texts_group = [
                completion_texts_all[i * self.group_size : (i + 1) * self.group_size] for i in range(batch_size)
            ]
            completion_texts_primary = [texts[0] for texts in completion_texts_group]
        batch_teacher_hint_texts: list[str] = []
        teacher_from_student_flags: list[float] = []
        dominated_flags: list[float] = []
        # CR-OPSD upgrade: remember the chosen rollout index for each sample so we can also use
        # the (shortest correct) winner as the student sequence for distillation. ``-1`` means no
        # correct rollout was found and we fall back to rollout 0.
        best_indices: list[int] = []
        any_correct_flags: list[float] = []

        length_margin = max(0.0, float(getattr(self, "_cr_opsd_length_margin", 0.0)))

        advantages = []
        difficulty_records = []
        ungraded = 0
        if self.use_heir_group or self.use_heir_difficulty:
            clean_texts = self.processing_class.batch_decode(
                completions_all.flatten(0, 1), skip_special_tokens=True
            )
            if stopped is None:
                eos = self.processing_class.eos_token_id
                stopped = completions_all.eq(eos).any(dim=-1).flatten().tolist()

        for i in range(batch_size):
            solution_text = solutions[i]
            if not isinstance(solution_text, str):
                raise ValueError(
                    "CR-OPSD expects each item in inputs['solution'] to be a string. "
                    f"Got {type(solution_text)} at index {i}."
                )

            y_star_answer = self._extract_final_answer(solution_text)
            y_star_len = len(self.processing_class(solution_text, add_special_tokens=False)["input_ids"])

            best_idx = -1
            best_len = None
            completion_ids_group = completions_all[i]
            completion_text_group = completion_texts_group[i]

            if self.use_heir_group or self.use_heir_difficulty:
                start = i * self.group_size
                texts = clean_texts[start:start + self.group_size]
                lengths = [len(ids) for ids in self.processing_class(texts, add_special_tokens=False)["input_ids"]]
                outcomes = [
                    self._verified_outcome(self._extract_final_answer(txt), y_star_answer)
                    if stopped[start + j] else None
                    for j, txt in enumerate(texts)
                ]
                ungraded += outcomes.count(None)
                any_correct_flags.append(float(True in outcomes))
                if self.use_heir_difficulty:
                    winner = choose_winner(outcomes, lengths, y_star_len, length_margin)
                    if True in outcomes:
                        best_idx = winner.student
                        best_len = lengths[best_idx]
                    difficulty_records.append(dict(
                        outcomes=outcomes, lengths=lengths, reference_length=y_star_len,
                        stopped=stopped[start:start + self.group_size],
                        student_index=winner.student, hint_index=winner.hint,
                        difficulty=winner.difficulty,
                        weight=1 + self.group_feedback_strength * winner.difficulty,
                    ))
                else:
                    choice = choose_peer(outcomes, texts, lengths, y_star_len, length_margin)
                    advantages.append(choice.advantage)
                    if choice.hint is not None:
                        best_idx = choice.hint
                        best_len = lengths[best_idx]
            else:
                for j in range(self.group_size):
                    candidate_text = completion_text_group[j]
                    candidate_answer = self._extract_final_answer(candidate_text)
                    if not self._answers_match(candidate_answer, y_star_answer):
                        continue

                    if pad_id is not None:
                        candidate_len = int((completion_ids_group[j] != pad_id).sum().item())
                    else:
                        candidate_len = int(completion_ids_group[j].size(0))

                    if best_len is None or candidate_len < best_len:
                        best_len = candidate_len
                        best_idx = j

                any_correct_flags.append(float(best_idx >= 0))

            teacher_from_student = False
            dominated = False
            teacher_hint_text = solution_text

            # Length-margin gate: only let the on-policy winner dethrone y* when it is at least
            # ``length_margin`` shorter (relative). With margin=0 this reduces to the strict
            # ``best_len < y_star_len`` from the original CR-OPSD design.
            length_threshold = float(y_star_len) * (1.0 - length_margin)
            use_hint = (winner.hint is not None if self.use_heir_difficulty else
                        best_idx >= 0 and best_len is not None and float(best_len) < length_threshold)
            if use_hint:
                teacher_from_student = True
                dominated = True
                teacher_hint_text = self.processing_class.decode(
                    completion_ids_group[best_idx], skip_special_tokens=True
                )

            batch_teacher_hint_texts.append(teacher_hint_text)
            teacher_from_student_flags.append(1.0 if teacher_from_student else 0.0)
            dominated_flags.append(1.0 if dominated else 0.0)
            best_indices.append(int(best_idx))

            self._y_star_len_total += float(y_star_len)
            if best_idx >= 0 and best_len is not None:
                self._best_correct_len_total += float(best_len)
                self._best_correct_count += 1.0

        if self.use_heir_difficulty:
            difficulty = torch.tensor([r["difficulty"] for r in difficulty_records], dtype=torch.float32, device=device)
            inputs["difficulty_weights"] = difficulty_weights(difficulty, self.group_feedback_strength)
        elif self.use_heir_group:
            inputs["group_advantage"] = torch.tensor(advantages, dtype=torch.float32, device=device)
            metrics = self._metrics["train"]
            metrics["feedback_positive_rate"].append(sum(a > 0 for a in advantages) / batch_size)
            metrics["feedback_negative_rate"].append(sum(a < 0 for a in advantages) / batch_size)
            metrics["ungraded_rollout_rate"].append(ungraded / (batch_size * self.group_size))

        self._teacher_from_student_total += float(sum(teacher_from_student_flags))
        self._teacher_total += float(batch_size)
        self._y_star_dominated_total += float(sum(dominated_flags))
        self._group_any_correct_total += float(sum(any_correct_flags))

        # ============================================================
        # CR-OPSD upgrade: use the winner rollout as the student sequence too.
        # Default is on. When disabled, behavior reduces to the original CR-OPSD
        # design where only rollout 0 is used for distillation. Using the winner
        # gives a free best-of-N self-distillation signal: when at least one of
        # the G rollouts is correct, we always learn from a correct trajectory
        # rather than a random (possibly wrong) one. The teacher prompt is built
        # from the same hint text in the loop above, keeping student and teacher
        # consistent.
        # ============================================================
        winner_used_count = 0
        if getattr(self, "_cr_opsd_use_winner_as_student", True):
            chosen_idx_list = [(idx if idx >= 0 else 0) for idx in best_indices]
            need_swap = any(idx >= 1 for idx in chosen_idx_list)
            if need_swap:
                completion_dim = completions_all.size(2)
                idx_tensor = torch.tensor(
                    chosen_idx_list, dtype=torch.long, device=completions_all.device
                )
                # gather along the group dim: [B, G, Lc] -> [B, 1, Lc] -> [B, Lc]
                gathered = completions_all.gather(
                    1,
                    idx_tensor.view(-1, 1, 1).expand(-1, 1, completion_dim),
                ).squeeze(1)
                completions_primary = gathered
                # sequences_primary has shape [B, prompt_portion + Lc]; only overwrite the tail.
                sequences_primary = sequences_primary.clone()
                sequences_primary[:, -completion_dim:] = gathered
                # Refresh textual logs to match the actually-distilled completion.
                completion_texts_primary = [
                    completion_texts_group[i][chosen_idx_list[i]] for i in range(batch_size)
                ]
                winner_used_count = sum(1 for idx in best_indices if idx >= 1)
        self._winner_as_student_total += float(winner_used_count)

        # Build the final prompt from raw fields. A hint belongs inside the user
        # message even when tokenization changes the original whitespace.
        new_teacher_texts = [
            self.data_collator.build_teacher_prompt(problem, hint)
            for problem, hint in zip(inputs["problem"], batch_teacher_hint_texts, strict=True)
        ]

        max_prompt_len = None
        if hasattr(self.args, "max_length") and hasattr(self.args, "max_completion_length"):
            max_prompt_len = self.args.max_length - self.args.max_completion_length
            if max_prompt_len <= 0:
                max_prompt_len = None

        teacher_enc = self.processing_class(
            new_teacher_texts,
            return_tensors="pt",
            padding="longest",
            truncation=True if max_prompt_len is not None else False,
            max_length=max_prompt_len,
        )
        teacher_prompt_ids = teacher_enc.input_ids.to(device)
        teacher_prompt_mask = teacher_enc.attention_mask.to(device)

        inputs["teacher_prompts"] = teacher_prompt_ids
        inputs["teacher_prompt_attention_mask"] = teacher_prompt_mask
        inputs["teacher_prompt_length"] = teacher_prompt_ids.shape[1]

        generated_ids = sequences_primary
        generated_attention_mask = torch.ones_like(generated_ids, device=device)
        if pad_id is not None:
            generated_attention_mask[generated_ids == pad_id] = 0

        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_attention_mask

        teacher_full_ids = torch.cat([teacher_prompt_ids, completions_primary], dim=1)
        teacher_attention_mask = torch.ones_like(teacher_full_ids, device=device)
        if pad_id is not None:
            teacher_attention_mask[teacher_full_ids == pad_id] = 0

        inputs["teacher_input_ids"] = teacher_full_ids
        inputs["teacher_attention_mask"] = teacher_attention_mask

        labels = generated_ids.clone()
        labels[:, :prompt_len] = -100

        if pad_id is not None:
            labels[labels == pad_id] = -100

        inputs["labels"] = labels

        self._textual_logs["prompt"].extend(gather_object(prompt_texts))
        self._textual_logs["completion"].extend(gather_object(completion_texts_primary))

        for i, (prompt, completion) in enumerate(zip(prompt_texts, completion_texts_primary)):
            record = {"step": self.state.global_step, "prompt": prompt, "completion": completion}
            if self.use_heir_difficulty:
                record["group"] = difficulty_records[i]
            self._generation_outputs_buffer.append(record)

        if random.random() < 0.01:
            print(f"\n{'='*80}")
            print(f"STUDENT GENERATION SAMPLE (CR-OPSD, Step {self.state.global_step}):")
            print(f"{'='*80}")
            sample_idx = random.randint(0, len(prompt_texts) - 1)
            print(f"\nPrompt:\n{prompt_texts[sample_idx]}")
            print(f"\nCompletion (primary):\n{completion_texts_primary[sample_idx]}")
            print(f"{'='*80}\n")

        if self.use_heir_difficulty:
            # Trainer divides the numerator by the current accumulation count.
            loss = super().training_step(model, inputs, None)
            loss = self._normalize_difficulty_step(model, loss, inputs, ungraded)
        else:
            loss = super().training_step(model, inputs, num_items_in_batch)

        if (
            self.state.global_step > 0
            and self.state.global_step % self._generation_save_frequency == 0
            and self.accelerator.sync_gradients
        ):
            self._save_generation_outputs(self.state.global_step)

        loss_scalar = float(loss.detach())
        ga = max(1, int(self.args.gradient_accumulation_steps))
        step_equiv = 1.0 / ga

        if on_policy:
            self._on_policy_loss_total += loss_scalar
            self._on_policy_step_equiv += step_equiv
        else:
            self._off_policy_loss_total += loss_scalar
            self._off_policy_step_equiv += step_equiv
        return loss

    @profiling_decorator
    def training_step(
        self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: int | None = None
    ) -> torch.Tensor:
        """
        Perform a training step with self-distillation.

        If CR-OPSD is enabled with grouped rollouts, route to the CR-OPSD branch.

        If reason_first=True:
        1. Generate teacher's reasoning about the solution
        2. Append reasoning to teacher prompt
        3. Generate completions from student prompts
        4. Compute JSD loss

        Otherwise:
        1. Generate completions from student prompts
        2. Construct full sequences for both student and teacher with the generation
        3. Compute JSD loss on the generation tokens
        """
        if self.use_cr_opsd and self.group_size > 1 and not self.reason_first:
            return self._training_step_cr_opsd(model, inputs, num_items_in_batch)

        on_policy = True

        # === REASONING PHASE (if enabled) ===
        if self.reason_first:
            print(f"\n{'='*80}")
            print("REASONING PHASE: Teacher analyzing solution...")
            print(f"{'='*80}\n")

            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                # Generate teacher's reasoning
                teacher_reasoning_ids = self.generate_teacher_reasoning(
                    unwrapped_model,
                    inputs["teacher_reasoning_prompts"],
                    inputs.get("teacher_reasoning_attention_mask"),
                )

                # Decode reasoning
                reasoning_prompt_len = inputs["teacher_reasoning_prompt_length"]
                reasoning_completions = teacher_reasoning_ids[:, reasoning_prompt_len:]
                reasoning_texts = self.processing_class.batch_decode(
                    reasoning_completions, skip_special_tokens=True
                )

                # Occasionally print reasoning
                if random.random() < 0.01:
                    print(f"\n{'='*80}")
                    print(f"TEACHER REASONING SAMPLE (Step {self.state.global_step}):")
                    print(f"{'='*80}")
                    sample_idx = random.randint(0, len(reasoning_texts) - 1)
                    print(f"\n{'='*80}")
                    # Decode the prompt from token IDs to text
                    sample_prompt = self.processing_class.decode(
                        inputs["teacher_reasoning_prompts"][sample_idx], skip_special_tokens=False
                    )
                    print(f"PROMPT:\n{sample_prompt}")
                    print(f"\nReasoning:\n{reasoning_texts[sample_idx]}")
                    print(f"{'='*80}\n")

                # Update teacher prompts with reasoning
                # Construct: [teacher_reasoning_prompt][reasoning][transition_to_teaching]
                teacher_prompts_with_reasoning = torch.cat(
                    [
                        inputs["teacher_reasoning_prompts"],
                        reasoning_completions,
                        inputs["teacher_transition_tokens"],
                    ],
                    dim=1,
                )

                # Update inputs with new teacher prompts
                inputs["teacher_prompts"] = teacher_prompts_with_reasoning
                teacher_attention_mask = torch.ones_like(teacher_prompts_with_reasoning)
                if self.processing_class.pad_token_id is not None:
                    teacher_attention_mask[
                        teacher_prompts_with_reasoning == self.processing_class.pad_token_id
                    ] = 0
                inputs["teacher_prompt_attention_mask"] = teacher_attention_mask
                inputs["teacher_prompt_length"] = teacher_prompts_with_reasoning.shape[1]

        # === GENERATION PHASE ===
        if self.use_vllm:
            self._wake_vllm_if_needed()
            result = self._generate_on_policy_outputs_vllm(
                inputs, self.generation_config, self.processing_class.pad_token_id
            )
            generated_ids, generated_attention_mask, _, prompt_texts, completion_texts = result
        else:
            with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                result = self.generate_on_policy_outputs(
                    unwrapped_model, inputs, self.generation_config, self.processing_class.pad_token_id
                )
                generated_ids, generated_attention_mask, _ = result
                # Decode for logging
                prompt_texts = self.processing_class.batch_decode(
                    inputs["student_prompts"], skip_special_tokens=False
                )
                student_prompt_len = inputs["student_prompt_length"]
                completion_ids = generated_ids[:, student_prompt_len:]
                completion_texts = self.processing_class.batch_decode(
                    completion_ids, skip_special_tokens=False
                )

        # Get batch-level student prompt length
        student_prompt_len = inputs["student_prompt_length"]

        # Extract generation part (same slice for all examples since prompts are padded)
        generation_ids = generated_ids[:, student_prompt_len:]

        # Construct student full sequence: [student_prompt][generation]
        inputs["student_input_ids"] = generated_ids
        inputs["student_attention_mask"] = generated_attention_mask

        # Construct teacher full sequence: [teacher_prompt][generation]
        teacher_prompts = inputs["teacher_prompts"]
        teacher_full_ids = torch.cat([teacher_prompts, generation_ids], dim=1)

        # Create attention mask for teacher
        teacher_attention_mask = torch.ones_like(teacher_full_ids)
        if self.processing_class.pad_token_id is not None:
            teacher_attention_mask[teacher_full_ids == self.processing_class.pad_token_id] = 0

        inputs["teacher_input_ids"] = teacher_full_ids
        inputs["teacher_attention_mask"] = teacher_attention_mask

        # Create labels for generation tokens
        # Mask prompt tokens (use per-example lengths for accurate masking)
        labels = generated_ids.clone()
        labels[:, :student_prompt_len] = -100

        if self.processing_class.pad_token_id is not None:
            labels[labels == self.processing_class.pad_token_id] = -100

        inputs["labels"] = labels

        # Log prompt and completion texts
        self._textual_logs["prompt"].extend(gather_object(prompt_texts))
        self._textual_logs["completion"].extend(gather_object(completion_texts))

        # Collect generation outputs for saving
        for prompt, completion in zip(prompt_texts, completion_texts):
            self._generation_outputs_buffer.append(
                {"step": self.state.global_step, "prompt": prompt, "completion": completion}
            )

        # Occasionally print student's generation with 1% probability
        if random.random() < 0.01:
            print(f"\n{'='*80}")
            print(f"STUDENT GENERATION SAMPLE (Step {self.state.global_step}):")
            print(f"{'='*80}")
            sample_idx = random.randint(0, len(prompt_texts) - 1)
            print(f"\nPrompt:\n{prompt_texts[sample_idx]}")
            print(f"\nCompletion:\n{completion_texts[sample_idx]}")
            print(f"{'='*80}\n")

        loss = super().training_step(model, inputs, num_items_in_batch)

        # Save generation outputs every N steps
        if (
            self.state.global_step > 0
            and self.state.global_step % self._generation_save_frequency == 0
            and self.accelerator.sync_gradients
        ):
            self._save_generation_outputs(self.state.global_step)

        loss_scalar = float(loss.detach())
        ga = max(1, int(self.args.gradient_accumulation_steps))
        step_equiv = 1.0 / ga

        if on_policy:
            self._on_policy_loss_total += loss_scalar
            self._on_policy_step_equiv += step_equiv
        else:
            self._off_policy_loss_total += loss_scalar
            self._off_policy_step_equiv += step_equiv
        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }  # average the metrics

        if mode == "train":
            device = self.accelerator.device if hasattr(self.accelerator, "device") else torch.device("cpu")
            # Track on/off-policy loss statistics
            vec = torch.tensor(
                [
                    self._on_policy_loss_total,
                    self._off_policy_loss_total,
                    self._on_policy_step_equiv,
                    self._off_policy_step_equiv,
                ],
                dtype=torch.float64,
                device=device,
            )

            # Sum across processes so we mirror Trainer's distributed reduction
            if (
                getattr(self.accelerator, "distributed_type", DistributedType.NO) != DistributedType.NO
                and dist.is_available()
                and dist.is_initialized()
            ):
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)

            (
                on_sum,
                off_sum,
                on_eq,
                off_eq,
            ) = vec.tolist()

            # Compute category averages over the *same window* as Trainer's logs
            # (avoid div-by-zero if, e.g., no on-policy steps in the window)
            if on_eq > 0:
                logs["on_policy_loss"] = round(on_sum / on_eq, 4)
            if off_eq > 0:
                logs["off_policy_loss"] = round(off_sum / off_eq, 4)

            # Reset window accumulators after logging (just like Trainer resets its window)
            self._on_policy_loss_total = self._off_policy_loss_total = 0.0
            self._on_policy_step_equiv = self._off_policy_step_equiv = 0.0

            if self.use_cr_opsd:
                vec2 = torch.tensor(
                    [
                        self._teacher_from_student_total,
                        self._teacher_total,
                        self._y_star_dominated_total,
                        self._y_star_len_total,
                        self._best_correct_len_total,
                        self._best_correct_count,
                        self._group_any_correct_total,
                        self._winner_as_student_total,
                    ],
                    dtype=torch.float64,
                    device=device,
                )
                if (
                    getattr(self.accelerator, "distributed_type", DistributedType.NO) != DistributedType.NO
                    and dist.is_available()
                    and dist.is_initialized()
                ):
                    dist.all_reduce(vec2, op=dist.ReduceOp.SUM)

                (
                    teacher_from_student_sum,
                    teacher_total,
                    y_star_dominated_sum,
                    y_star_len_sum,
                    best_correct_len_sum,
                    best_correct_count,
                    group_any_correct_sum,
                    winner_as_student_sum,
                ) = vec2.tolist()

                if teacher_total > 0:
                    logs["teacher_from_student_fraction"] = round(teacher_from_student_sum / teacher_total, 4)
                    logs["y_star_dominated_fraction"] = round(y_star_dominated_sum / teacher_total, 4)
                    logs["avg_y_star_len"] = y_star_len_sum / teacher_total
                    logs["group_any_correct_rate"] = round(group_any_correct_sum / teacher_total, 4)
                    logs["winner_as_student_rate"] = round(winner_as_student_sum / teacher_total, 4)
                if best_correct_count > 0:
                    logs["avg_best_correct_len"] = best_correct_len_sum / max(best_correct_count, 1e-9)

                self._teacher_from_student_total = 0.0
                self._teacher_total = 0.0
                self._y_star_dominated_total = 0.0
                self._y_star_len_total = 0.0
                self._best_correct_len_total = 0.0
                self._best_correct_count = 0.0
                self._group_any_correct_total = 0.0
                self._winner_as_student_total = 0.0

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if (
            self.accelerator.is_main_process
            and self.log_completions
            and ((self.state.global_step % self.log_completion_steps) == 0)
        ):

            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                if self.num_completions_to_print and len(df) > 0:
                    df = df.sample(n=self.num_completions_to_print, random_state=42)
                wandb.log({"completions": wandb.Table(dataframe=df)})
