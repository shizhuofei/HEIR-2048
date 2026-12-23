"""Per-process device selection and global continuation order for HEIR-2048."""
import os
import runpy
import sys
from pathlib import Path

import torch
from accelerate.utils import gather_object


def continuation_samples(args, size):
    # Same seeded permutation as the single-GPU continuation. Accelerate
    # shards this global list once, after forming the per-device batches.
    offset = args.train_sample_offset
    count = args.max_steps * args.train_batch_size * args.gradient_accumulation_steps * args.world_size
    if offset < 0 or count <= 0 or offset + count > size:
        raise ValueError("Continuation exceeds the first training permutation")
    seed = args.data_seed if args.data_seed is not None else args.seed
    order = torch.randperm(size, generator=torch.Generator(device="cpu").manual_seed(seed))
    return order[offset:offset + count].tolist()


def stage_source(stage, args):
    root = Path(__file__).resolve().parents[1]
    # The archived first-stage trainer predates winner difficulty weighting.
    if stage == "step100" and "--use_heir_difficulty" not in args:
        return root / "reference/step100"
    if stage not in ("step100", "final"):
        raise ValueError(f"Unknown training stage {stage}")
    return root


def main():
    stage = sys.argv.pop(1)
    source = stage_source(stage, sys.argv[1:])
    sys.path.insert(0, str(source))
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    import opsd_trainer

    class DistributedOPSDTrainer(opsd_trainer.OPSDTrainer):
        def __init__(self, *args, **kwargs):
            # TRL's default device_map="auto" can put all processes on the same GPU.
            kwargs["args"].model_init_kwargs["device_map"] = {"": rank}
            super().__init__(*args, **kwargs)

        def _get_train_sampler(self, train_dataset=None):
            if not getattr(self.args, "train_sample_offset", 0) or self.args.world_size == 1:
                return super()._get_train_sampler(train_dataset)
            data = self.train_dataset if train_dataset is None else train_dataset
            return continuation_samples(self.args, len(data))

        def training_step(self, model, inputs, num_items_in_batch=None):
            loss = super().training_step(model, inputs, num_items_in_batch)
            if self.use_pw_opsd or getattr(self, "use_heir_difficulty", False):
                # The trainer has already run backward. Count only positions
                # that were included in the original loss, once per microbatch.
                labels = inputs["labels"][:, inputs["student_prompt_length"]:]
                count = labels.ne(-100).sum().item()
                print(f"PW_COUNTS rank={rank} step={self.state.global_step} supervised={count}", flush=True)
            return loss

        def _save_generation_outputs(self, step):
            rows = gather_object(self._generation_outputs_buffer)
            self._generation_outputs_buffer = rows if self.accelerator.is_main_process else []
            super()._save_generation_outputs(step)

    # Limit the adapter to this worker. Execute the selected stage entrypoint.
    opsd_trainer.OPSDTrainer = DistributedOPSDTrainer
    runpy.run_path(str(source / "opsd_train.py"), run_name="__main__")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
