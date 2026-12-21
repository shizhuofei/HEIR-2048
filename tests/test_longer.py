import os
from pathlib import Path
import subprocess
import tempfile
from collections import defaultdict
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from transformers import BatchEncoding

from opsd_trainer import GOLDVLLMSyncCallback, OPSDTrainer, load_initial_lora


class LongerTrainingTests(unittest.TestCase):
    def test_launch_separates_previous_checkpoint_and_preserves_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ, DATA=tmp, PYTHON="/bin/echo", XDG_RUNTIME_DIR=tmp,
                       CHECKPOINT_DIR=str(root / "saved"), CUDA_VISIBLE_DEVICES="3")
            for key in ("TRAIN_BATCH", "RESUME"):
                env.pop(key, None)
            def launch(name):
                result = subprocess.run(
                    ["bash", "scripts/train_local.sh", name, "4B", "main"],
                    cwd=Path(__file__).resolve().parents[1], env=env,
                    capture_output=True, text=True, check=True,
                )
                return result.stdout.split()

            old = launch("heir_group")
            self.assertEqual(old[old.index("--max_completion_length") + 1], "1024")
            old_ckpt = root / "saved/main_4B_heir_group/checkpoint-100"
            old_ckpt.mkdir()
            for file in ("trainer_state.json", "optimizer.pt"):
                (old_ckpt / file).write_text("old")
            with self.assertRaises(subprocess.CalledProcessError):
                launch("heir_group_2048")
            parent = root / "runs/main_4B_heir_group"
            for file in ("trainer_state.json", "adapter_model.safetensors", "adapter_config.json"):
                (parent / file).write_text("source")
            new = launch("heir_group_2048")
            self.assertNotIn("--resume_from_checkpoint", new)
            for key, value in {
                "--run_config": "main_4B_heir_group_2048",
                "--checkpoint_root": str(root / "saved/main_4B_heir_group_2048"),
                "--max_completion_length": "2048", "--max_length": "20000",
                "--per_device_train_batch_size": "2", "--gradient_accumulation_steps": "16",
                "--group_size": "4", "--max_steps": "50",
                "--initial_adapter_path": str(parent), "--learning_rate": "2e-6",
                "--train_sample_offset": "3200", "--lr_scheduler_type": "linear",
            }.items():
                self.assertEqual(new[new.index(key) + 1], value)
            env["RESUME"] = str(old_ckpt)
            with self.assertRaises(subprocess.CalledProcessError):
                launch("heir_group_2048")
            env.pop("RESUME")
            checkpoint = root / "saved/main_4B_heir_group_2048/checkpoint-25"
            checkpoint.mkdir()
            for file in ("trainer_state.json", "optimizer.pt"):
                (checkpoint / file).write_text("current")
            resumed = launch("heir_group_2048")
            self.assertEqual(resumed[resumed.index("--resume_from_checkpoint") + 1], str(checkpoint))

    def test_next_training_samples(self):
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.args = SimpleNamespace(train_sample_offset=3200, data_seed=42, max_steps=50,
                                       train_batch_size=2, gradient_accumulation_steps=16, world_size=1)
        trainer.train_dataset = range(29434)
        order = torch.randperm(29434, generator=torch.Generator().manual_seed(42)).tolist()
        self.assertEqual(trainer._get_train_sampler(), order[3200:4800])

    def test_initial_lora_and_first_vllm_sync(self):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM

        cfg = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
        model = get_peft_model(Qwen3ForCausalLM(cfg), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
        layer = model.base_model.model.model.layers[0].self_attn.q_proj
        with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
            layer.lora_B.default.weight.fill_(0.125)
            expected = layer.weight + layer.get_delta_weight("default")
            model.save_pretrained(tmp, save_embedding_layers=False)
            layer.lora_B.default.weight.zero_()
            load_initial_lora(model, tmp)
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.accelerator = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=None))
        trainer.model = model
        trainer.is_fsdp_enabled = False
        trainer.vllm_mode = "colocate"
        trainer.vllm_enable_sleep_mode = False
        trainer.vllm_engine = Mock()
        receiver = trainer.vllm_engine.llm_engine.model_executor.driver_worker.model_runner.model
        received = {}
        receiver.load_weights.side_effect = lambda pairs: received.update((k, v.clone()) for k, v in pairs)
        GOLDVLLMSyncCallback(trainer).on_train_begin(
            SimpleNamespace(initial_adapter_path=tmp), SimpleNamespace(global_step=0), None
        )
        torch.testing.assert_close(received["model.layers.0.self_attn.q_proj.weight"], expected)
        self.assertFalse(layer.merged)
        self.assertTrue(layer.lora_B.default.weight.requires_grad)
        self.assertEqual(trainer._last_vllm_sync_step, 0)

    def test_sampling_and_length_metrics(self):
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.args = SimpleNamespace(max_length=20000)
        trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
        trainer.group_size = 4
        trainer.use_heir_group = True
        trainer.vllm_mode = "colocate"
        trainer.vllm_enable_sleep_mode = False
        trainer.vllm_guided_decoding_regex = None
        trainer.vllm_tensor_parallel_size = 1
        trainer._metrics = {"train": defaultdict(list)}
        prompts = torch.tensor([[10], [11]])
        tokenizer = Mock(pad_token=None, return_value=BatchEncoding({"input_ids": prompts}))
        tokenizer.batch_decode.return_value = ["A", "B"]
        trainer.processing_class = tokenizer
        trainer.vllm_engine = Mock()

        def request(reasons):
            return SimpleNamespace(outputs=[
                SimpleNamespace(index=i, finish_reason=reason,
                                token_ids=[i + 1] * (2048 if reason == "length" else 1500))
                for i, reason in reversed(list(enumerate(reasons)))
            ])

        trainer.vllm_engine.generate.return_value = [
            request(["length", "stop", "stop", "length"]),
            request(["stop", "length", "stop", "stop"]),
        ]
        cfg = SimpleNamespace(max_new_tokens=2048, temperature=1.1, top_k=20)
        out = trainer._generate_cr_opsd_grouped_vllm({"student_prompts": prompts}, cfg, 0)
        params = trainer.vllm_engine.generate.call_args.kwargs["sampling_params"]
        self.assertEqual(params.max_tokens, 2048)
        self.assertEqual(out["completions_all"].shape, (2, 4, 2048))
        self.assertEqual(out["sequences_primary"][:, -1].tolist(), [1, 0])
        self.assertEqual(out["sequences_primary"][:, 1500].tolist(), [1, 1])
        self.assertEqual(trainer._metrics["train"]["rollout_length_limit_rate"], [3 / 8])
        self.assertEqual(trainer._metrics["train"]["student_length_limit_rate"], [.5])
