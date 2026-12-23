import io
import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from accelerate.data_loader import BatchSamplerShard, SeedableRandomSampler
from torch.utils.data import BatchSampler

from scripts import launch_8b as launcher
from scripts.ddp_8b import continuation_samples, stage_source
from scripts.launch_8b import DIFFICULTY_STAGES, ROOT, STAGES, build_command, run_stage


class DistributedLaunchTests(unittest.TestCase):
    def test_difficulty_two_stage_recipe(self):
        work = Path("/work/difficulty8b")
        model = Path("/models/Qwen3-8B")
        with self.assertRaises(ValueError):
            build_command(0, 4, model, work, pw=True, difficulty=True)
        for i, (stage, tag) in enumerate(DIFFICULTY_STAGES):
            cmd = build_command(i, 4, model, work, difficulty=True)
            self.assertEqual(stage_source(stage, cmd), ROOT)
            self.assertEqual(stage_source(stage, build_command(i, 4, model, work)),
                             ROOT if i else ROOT / "reference/step100")
            self.assertIn("--use_cr_opsd", cmd)
            self.assertIn("--use_heir_difficulty", cmd)
            self.assertNotIn("--use_pw_opsd", cmd)
            self.assertNotIn("--use_heir_group", cmd)
            for flag, expected in {
                "--run_config": tag,
                "--checkpoint_root": str(work / "checkpoints" / tag),
                "--max_steps": "50" if i else "100",
                "--max_completion_length": "2048" if i else "1024",
                "--group_size": "4",
                "--group_feedback_strength": "0.5",
                "--cr_opsd_use_winner_as_student": "true",
                "--cr_opsd_length_margin": "0.05",
            }.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], expected)
            if i:
                self.assertEqual(cmd[cmd.index("--initial_adapter_path") + 1],
                                 str(work / "runs" / DIFFICULTY_STAGES[0][1]))
                self.assertEqual(cmd[cmd.index("--train_sample_offset") + 1], "3200")
            else:
                self.assertNotIn("--initial_adapter_path", cmd)

    def test_difficulty_modes_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, WORK_ROOT=tmp, MODEL_ROOT="/models", CUDA_VISIBLE_DEVICES="3,4,5,6",
            EVAL_AFTER_TRAIN="1"
        ), patch.object(launcher, "verify"), patch.object(launcher, "adapter_ready", return_value=True), \
                patch.object(launcher, "wait_idle") as wait, patch.object(launcher, "evaluate_all") as evaluate, \
                patch.object(launcher, "run_stage") as train:
            work = Path(tmp) / "difficulty8b"
            runs = [work / "runs" / tag for _, tag in DIFFICULTY_STAGES]
            with patch("sys.stdout", new_callable=io.StringIO) as plan:
                launcher.main("difficulty-plan")
                lines = plan.getvalue().splitlines()
                self.assertEqual(len(lines), 5)
                self.assertTrue(all("--use_heir_difficulty" in line for line in lines[:2]))
                self.assertEqual([line.split()[0] for line in lines[2:]],
                                 ["CUDA_VISIBLE_DEVICES=" + g for g in "345"])
            train.assert_not_called()
            train.side_effect = lambda cmd, run, smoke, before: before(run.name)
            launcher.main("difficulty-queue")
            self.assertEqual([c.args[1] for c in train.call_args_list], runs)
            self.assertEqual([c.args[0] for c in wait.call_args_list], [list("3456")] * 2)
            evaluate.assert_called_once_with(work, Path("/models/Qwen3-8B"), runs[-1], list("345"))
            evaluate.reset_mock()
            os.environ["EVAL_AFTER_TRAIN"] = "0"
            launcher.main("difficulty-train")
            self.assertEqual(json.loads((work / "status.json").read_text())["state"], "trained")
            launcher.main("difficulty-smoke")
            self.assertEqual(train.call_args.args[1].parents[1], Path(tmp) / "difficulty8b-smoke")
            self.assertTrue(train.call_args.args[2])
            evaluate.assert_not_called()
            train.reset_mock()
            launcher.main("difficulty-eval")
            train.assert_not_called()
            evaluate.assert_called_once_with(work, Path("/models/Qwen3-8B"), runs[-1], list("345"))
            self.assertFalse((Path(tmp) / "train8b").exists())

    def test_four_gpu_recipe(self):
        work = Path("/work/train8b")
        for i, (stage, tag) in enumerate(STAGES):
            cmd = build_command(i, 4, Path("/models/Qwen3-8B"), work)
            expected = shlex.split((ROOT / "reference" / f"{stage}_command.txt").read_text())[3:]
            for key, value in {
                "--model_name_or_path": "/models/Qwen3-8B",
                "--train_file": str(ROOT / "bundled/datasets/train_clean.parquet"),
                "--output_dir": str(work / "runs"),
                "--run_config": tag,
                "--checkpoint_root": str(work / "checkpoints" / tag),
                "--vllm_gpu_memory_utilization": "0.33",
                "--jsd_token_clip": "0.06",
                "--per_device_train_batch_size": "2",
                "--gradient_accumulation_steps": "4",
                "--initial_adapter_path": str(work / "runs" / STAGES[0][1]),
            }.items():
                if key in expected:
                    expected[expected.index(key) + 1] = value
            self.assertEqual(cmd[cmd.index(stage) + 1:cmd.index("--ddp_find_unused_parameters")], expected)
            self.assertEqual(cmd[cmd.index("--nproc_per_node") + 1], "4")

    def test_effective_batch_and_offset(self):
        for n, smoke, total in [(1, False, 32), (2, False, 32), (4, False, 32), (3, True, 12)]:
            for i in (0, 1):
                cmd = build_command(i, n, Path("/models/Qwen3-8B"), Path("/work"), smoke)
                batch = int(cmd[cmd.index("--per_device_train_batch_size") + 1])
                accum = int(cmd[cmd.index("--gradient_accumulation_steps") + 1])
                self.assertEqual(n * batch * accum, total)
                if i:
                    self.assertEqual(int(cmd[cmd.index("--train_sample_offset") + 1]), 12 if smoke else 3200)
        with self.assertRaises(ValueError):
            build_command(0, 3, Path("/models/Qwen3-8B"), Path("/work"))

    def test_four_gpu_global_order(self):
        size = 29434
        args = SimpleNamespace(train_sample_offset=3200, max_steps=50, train_batch_size=2,
                               gradient_accumulation_steps=4, world_size=4, data_seed=42)
        first = SeedableRandomSampler(range(size), data_seed=42)
        second = continuation_samples(args, size)
        for micro, sampler, start, stop in [(2, first, 0, 3200), (2, second, 3200, 4800)]:
            workers = []
            for rank in range(4):
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(0)
                workers.append(list(BatchSamplerShard(BatchSampler(sampler, micro, False), 4, rank)))
            combined = [idx for group in zip(*workers) for batch in group for idx in batch]
            expected = torch.randperm(size, generator=torch.Generator().manual_seed(42))[start:stop]
            self.assertEqual(combined[:stop-start], expected.tolist())

    def test_checkpoint_selection_and_final_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            run = work / "runs" / STAGES[0][1]
            cmd = build_command(0, 4, Path("/models/Qwen3-8B"), work)

            def checkpoint(step, ranks):
                folder = work / "checkpoints" / run.name / f"checkpoint-{step}"
                folder.mkdir(parents=True)
                (folder / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                (folder / "adapter_config.json").write_text('{"base_model_name_or_path":"/models/Qwen3-8B"}')
                for name in ["adapter_model.safetensors", "optimizer.pt", "scheduler.pt"]:
                    (folder / name).write_text(str(step))
                for i in range(ranks):
                    (folder / f"rng_state_{i}.pth").write_text("rng")
                return folder

            good = checkpoint(50, 4)
            checkpoint(75, 3)
            with patch("subprocess.Popen", side_effect=InterruptedError) as start:
                with self.assertRaises(InterruptedError):
                    run_stage(cmd, run, False)
                self.assertEqual(start.call_args.args[0][-2:], ["--resume_from_checkpoint", str(good)])
            checkpoint(100, 4)
            with patch("subprocess.Popen") as start:
                run_stage(cmd, run, False)
                self.assertEqual((run / "adapter_model.safetensors").read_text(), "100")
                run_stage(cmd, run, False)
                start.assert_not_called()
                with self.assertRaises(ValueError):
                    run_stage(build_command(0, 2, Path("/models/Qwen3-8B"), work), run, False)
