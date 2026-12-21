import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from scripts.summarize_results import read_result, summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name).resolve()
        self.run = self.runs / "main_4B_heir"

    def write(self, dataset, correct, *, target=False, **changes):
        rows = []
        for i in range(30):
            generations = [
                {"correct": i * 12 + j < correct, "finish_reason": "length" if j == 0 else "stop"}
                for j in range(12)
            ]
            rows.append({
                "problem": f"Question {i}", "val_n": 12, "generations": generations,
                "num_correct": sum(g["correct"] for g in generations),
            })
        result = {
            "dataset": dataset, "checkpoint_dir": str(self.run), "base_model": "/models/Qwen3-4B",
            "seed": 42, "enable_thinking": True, "temperature": 1, "top_p": 0.95 if target else 1, "top_k": -1,
            "min_p": 0, "presence_penalty": 0, "max_new_tokens": 38912, "lora_enabled": True,
            "num_problems": 30, "val_n": 12, "total_solutions": 360, "results": rows,
            "average_at_n": correct, "average_at_n_pct": correct / 360 * 100, **changes,
        }
        path = self.run / ("eval_target" if target else "eval") / f"{dataset}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result), encoding="utf-8")
        return path

    def test_missing_pilot_and_partial_results(self):
        self.write("aime24", 360)
        self.run.rename(self.runs / "pilot_4B_heir")
        self.assertNotIn("100.00", summarize(self.runs).read_text(encoding="utf-8"))
        self.write("aime24", 0)
        self.write("aime25", 360).write_text("{", encoding="utf-8")
        with redirect_stderr(io.StringIO()):
            table = summarize(self.runs).read_text(encoding="utf-8")
        self.assertIn("| Qwen3-4B | HEIR | 0.00 | 待测 | 待测 | 待测 | 待测 |", table)
        self.assertIn("| Qwen3-8B | PW-OPSD | 待测 |", table)

    def test_unrounded_macro(self):
        self.write("aime24", 190)
        self.write("aime25", 191)
        self.write("hmmt25", 191)
        table = summarize(self.runs).read_text(encoding="utf-8")
        self.assertIn("| Qwen3-4B | HEIR | 52.78 | 53.06 | 53.06 | 52.96 | 8.33% |", table)

    def test_target_isolated_and_differences_before_rounding(self):
        self.run = self.runs / "main_4B_heir_group"
        for ds in ("aime24", "aime25", "hmmt25"):
            self.write(ds, 191, target=True)
        self.run = self.runs / "main_4B_pw_opsd"
        self.write("aime24", 360)
        self.write("aime24", 190, target=True)
        self.write("aime25", 191, target=True)
        self.write("hmmt25", 191, target=True, top_p=1)
        main = summarize(self.runs)
        original = main.read_text(encoding="utf-8")
        self.assertNotIn("组内反馈", original)
        self.assertIn("100.00 | 待测", original)
        with redirect_stderr(io.StringIO()):
            report = summarize(self.runs, target=True)
        self.assertEqual(report.name, "target.md")
        table = report.read_text(encoding="utf-8")
        self.assertNotIn("8B", table)
        self.assertNotIn("100.00", table)
        self.assertIn("53.06 | 8.33% | -9.38 | 待测 |", table)
        self.assertIn("PW-OPSD | 52.78 | 53.06 | 待测 | 待测 |", table)
        self.write("hmmt25", 191, target=True)
        table = summarize(self.runs, target=True).read_text(encoding="utf-8")
        # 573/1080 - 572/1080 is 0.09 points, while 53.06 - 52.96 would give 0.10.
        self.assertIn("HEIR（组内反馈） | 53.06 | 53.06 | 53.06 | 53.06 | 8.33% | -9.38 | +0.09 |", table)
        self.assertEqual(main.read_text(encoding="utf-8"), original)

    def test_target_group_2048_isolated_and_checked(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "summarize_results.py"
        check = [sys.executable, str(script), "--runs", str(self.runs), "--target", "--check"]

        def check_code(method, size="4B"):
            return subprocess.run([*check, size, method, "aime24"], capture_output=True).returncode

        self.run = original = self.runs / "main_4B_heir_group"
        self.write("aime24", 180, target=True)
        self.assertEqual(check_code("heir_group"), 0)
        self.assertEqual(check_code("heir_group_2048"), 1)
        self.run = self.runs / "main_4B_heir_group_2048"
        self.write("aime24", 240, target=True, checkpoint_dir=str(original))
        self.assertEqual(check_code("heir_group_2048"), 1)
        self.write("aime24", 240, target=True, max_new_tokens=2048)
        self.assertEqual(check_code("heir_group_2048"), 1)
        self.write("aime24", 240, target=True)
        self.assertEqual(check_code("heir_group_2048"), 0)
        self.assertEqual(check_code("heir_group_2048", "8B"), 2)
        self.assertFalse((self.runs / "target.md").exists())
        table = summarize(self.runs, target=True).read_text(encoding="utf-8")
        self.assertEqual(table.count("2048 tokens"), 1)
        self.assertIn("HEIR（组内反馈，继承第 100 步 LoRA，生成上限 2048 tokens，续训 50 步） | 66.67 | 待测 |", table)
        self.assertIn("HEIR（组内反馈） | 50.00 | 待测 |", table)
        self.assertNotIn("组内反馈", summarize(self.runs).read_text(encoding="utf-8"))

    def test_target_launcher_rechecks_cached_files(self):
        self.runs = self.runs / "runs"
        self.run = self.runs / "main_4B_heir_group"
        self.run.mkdir(parents=True)
        for name in ("adapter_model.safetensors", "trainer_state.json"):
            (self.run / name).write_text("stub", encoding="utf-8")
        for ds in ("aime24", "aime25", "hmmt25"):
            self.write(ds, 120, target=True)
        # Only the report code may run in this CPU test. Trap all inference attempts.
        wrapper = self.runs / "python"
        wrapper.write_text(
            '#!/bin/bash\nif [[ $1 == -u ]]; then echo "$@"; exit 31; fi\n'
            'exec "$TEST_PYTHON" "$@"\n', encoding="utf-8"
        )
        wrapper.chmod(0o700)
        gpu = self.runs / "nvidia-smi"
        gpu.write_text("#!/bin/bash\necho 43000\n")
        gpu.chmod(0o700)
        sleep = self.runs / "sleep"
        sleep.write_text("#!/bin/bash\necho cooldown\n")
        sleep.chmod(0o700)
        env = dict(os.environ, DATA=str(self.runs.parent), PYTHON=str(wrapper),
                   PATH=str(self.runs) + os.pathsep + os.environ["PATH"],
                   TEST_PYTHON=sys.executable, XDG_RUNTIME_DIR=str(self.runs.parent), CUDA_VISIBLE_DEVICES="0")
        cmd = ["bash", "scripts/eval_local.sh", "heir_group", "4B", "target"]
        options = dict(env=env, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
        subprocess.run(cmd, check=True, **options)
        self.assertTrue((self.runs / "target.md").is_file())
        self.assertFalse((self.runs / "results.md").exists())
        path = self.write("aime25", 120, target=True, seed=7)
        # A GPU assigned HMMT must not touch an invalid AIME result.
        subprocess.run(cmd + ["hmmt25"], check=True, **options)
        self.assertEqual(subprocess.run(cmd + ["bad"], **options).returncode, 2)
        env["EVAL_GPU_MEMORY"] = "0.33"
        result = subprocess.run(cmd, **options)
        self.assertEqual(result.returncode, 31)
        self.assertIn("--gpu_memory_utilization 0.33", result.stdout)
        self.assertIn("--top_p 0.95", result.stdout)
        self.assertIn("--seed 42", result.stdout)
        self.assertIn(f"--output_file {path}", result.stdout)
        self.assertNotIn("cooldown", result.stdout)
        # Simulate one transient KV failure, then a different error. The old
        # message must not trigger retries on the second attempt.
        wrapper.write_text(
            '#!/bin/bash\nif [[ $1 == -u && ! -f "$DATA/attempt" ]]; then\n'
            'touch "$DATA/attempt"; echo "larger than the available KV cache memory"; exit 1\nfi\n'
            'if [[ $1 == -u ]]; then echo "$@"; exit 31; fi\n'
            'exec "$TEST_PYTHON" "$@"\n'
        )
        result = subprocess.run(cmd, **options)
        self.assertEqual(result.returncode, 31)
        self.assertEqual(result.stdout.count("cooldown\n"), 1)
        self.assertIn(f"--output_file {path}", result.stdout)

    def test_archived_run_suppresses_pending_evaluation_and_summary_row(self):
        self.runs = self.runs / "runs"
        self.run = self.runs / "main_4B_heir_group"
        saved = self.write("aime24", 267, target=True)
        (saved.parent / ".archived").touch()
        env = dict(os.environ, DATA=str(self.runs.parent), PYTHON="/bin/false",
                   XDG_RUNTIME_DIR=str(self.runs.parent), CUDA_VISIBLE_DEVICES="1")
        result = subprocess.run(
            ["bash", "scripts/eval_local.sh", "heir_group", "4B", "target", "hmmt25"],
            check=True, capture_output=True, text=True, env=env, cwd=Path(__file__).resolve().parents[1],
        )
        self.assertIn("Skipping archived evaluation", result.stdout)
        table = summarize(self.runs, target=True).read_text()
        self.assertNotIn("74.17", table)
        self.assertIn("2048 tokens", table)
        self.assertTrue(saved.is_file())

    def test_parallel_worker_revalidates_before_model_load(self):
        from unittest.mock import patch
        from eval import evaluate_math

        self.run = self.runs / "main_4B_heir_group_2048"
        path = self.write("aime25", 230, target=True)
        args = ["evaluate_math.py", "--checkpoint_dir", str(self.run), "--dataset", "aime25",
                "--val_n", "12", "--top_p", "0.95", "--temperature", "1", "--seed", "42",
                "--base_model", "/models/Qwen3-4B", "--output_file", str(path)]
        with patch.object(sys, "argv", args), patch.object(evaluate_math, "run_evaluation") as run:
            evaluate_math.main()
            run.assert_not_called()
            self.assertTrue(path.with_suffix(".lock").exists())
            path.unlink()
            evaluate_math.main()
            run.assert_called_once()

    def test_pilot_protocol(self):
        self.run = self.runs / "pilot_4B_heir"
        path = self.write("aime24", 6)
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(num_problems=1, total_solutions=12, results=data["results"][:1],
                    enable_thinking=False, max_new_tokens=2048, average_at_n_pct=50.0)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(read_result(self.run, "4B", "aime24", pilot=True), (50, 1))

    def test_invalid_protocol_and_inconsistent_counts(self):
        for key, value in (
            ("checkpoint_dir", "/pilot"), ("base_model", "Qwen3-8B"), ("lora_enabled", False),
            ("seed", 0), ("temperature", 1.1), ("top_p", 0.95), ("top_k", 20), ("enable_thinking", False),
            ("val_n", 1), ("max_new_tokens", 2048), ("num_problems", 1), ("total_solutions", 12),
            ("dataset_file", "/datasets/aime25.parquet"), ("run_parameters", {"max_model_len": 3072}),
            ("average_at_n_pct", 100), ("results", []),
        ):
            with self.subTest(key=key), redirect_stderr(io.StringIO()):
                self.write("aime24", 180, **{key: value})
                self.assertIsNone(read_result(self.run, "4B", "aime24"))
        path = self.write("aime24", 180)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["results"][0]["generations"].pop()
        path.write_text(json.dumps(data), encoding="utf-8")
        with redirect_stderr(io.StringIO()):
            self.assertIsNone(read_result(self.run, "4B", "aime24"))
