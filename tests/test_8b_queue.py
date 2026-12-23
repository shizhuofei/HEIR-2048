import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import launch_8b as launcher
from scripts import queue_8b as queue


class QueueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name) / "train8b"
        self.run = self.work / "runs" / launcher.STAGES[-1][1]
        self.run.mkdir(parents=True)
        environment = patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3",
                                 WORK_ROOT=temporary.name, MODEL_ROOT="/models")
        environment.start()
        self.addCleanup(environment.stop)

    def test_idle_requires_two_complete_consecutive_checks(self):
        cards = list("0123")
        rows = [[g, "uuid" + g, "40", "0"] for g in cards + ["4"]]
        with patch.object(queue, "query", side_effect=[rows, [["uuid4", "12"]]]):
            idle = queue.gpu_snapshot(cards)
        self.assertEqual(list(idle), cards)
        checks = []
        for change in ({"computing": True}, {"used_mib": 1025}, {"utilization": 11}):
            checks.extend([idle, {**idle, "3": {**idle["3"], **change}}])
        checks.extend([idle, {}, idle, ValueError("missing GPU reading"), idle, idle])
        with patch.object(queue, "gpu_snapshot", side_effect=checks), patch.object(queue.time, "sleep") as sleep:
            queue.wait_idle(cards, self.work, "test")
        self.assertEqual(sleep.call_count, len(checks) - 1)
        sleep.assert_called_with(30)
        self.assertEqual(json.loads((self.work / "status.json").read_text())["stable"], 2)

    def test_evaluation_requires_successful_final_stage(self):
        with patch.object(subprocess, "run"), patch.object(launcher, "evaluate_all") as evaluate:
            with patch.object(launcher, "run_stage", side_effect=[None, SystemExit(1)]):
                with self.assertRaises(SystemExit):
                    launcher.main("queue")
            with self.assertRaises(RuntimeError):
                launcher.main("eval")
            (self.run / "adapter_config.json").write_text('{"base_model_name_or_path":"/models/Qwen3-8B"}')
            (self.run / "adapter_model.safetensors").write_bytes(b"adapter")
            (self.run / "trainer_state.json").write_text('{"global_step":25}')
            with self.assertRaises(ValueError):
                launcher.main("eval")
            evaluate.assert_not_called()
            self.assertEqual(json.loads((self.work / "status.json").read_text())["state"], "failed")

    def test_train_then_evaluate_validate_retry_and_reuse(self):
        stages = []
        launches = {}

        def train(cmd, run, smoke, before_launch):
            self.assertFalse(smoke)
            before_launch(run.name)
            stages.append(run.name)
            run.mkdir(exist_ok=True)
            (run / "adapter_config.json").write_text('{"base_model_name_or_path":"/models/Qwen3-8B"}')
            (run / "adapter_model.safetensors").write_bytes(b"adapter")
            (run / "trainer_state.json").write_text(json.dumps({"global_step": int(cmd[cmd.index("--max_steps") + 1])}))

        def execute(cmd, **kwargs):
            if cmd[0] in ("bash", "sha256sum"):
                return subprocess.CompletedProcess(cmd, 0)
            self.assertEqual(stages, [tag for _, tag in launcher.STAGES])

            def arg(flag):
                return cmd[cmd.index(flag) + 1]

            ds = arg("--dataset")
            launches.setdefault(ds, []).append((kwargs["env"]["CUDA_VISIBLE_DEVICES"], arg("--max_num_seqs")))
            if ds == "aime25" and len(launches[ds]) == 1:
                return subprocess.CompletedProcess(cmd, 1)
            self.assertEqual(arg("--checkpoint_dir"), str(self.run))
            self.assertEqual(arg("--val_n"), "12")
            self.assertEqual(arg("--max_new_tokens"), "38912")
            self.assertEqual(arg("--max_model_len"), "40960")
            self.assertIn("--enable_thinking", cmd)
            correct = 6 * queue.DATASETS.index(ds)
            generations = [dict(correct=i < correct, finish_reason="stop") for i in range(12)]
            data = dict(queue.PROTOCOL, top_p=float(arg("--top_p")), base_model=arg("--base_model"),
                        checkpoint_dir=arg("--checkpoint_dir"), dataset=ds, average_at_n=30 * correct,
                        average_at_n_pct=correct / 12 * 100,
                        results=[dict(problem=str(i), val_n=12, num_correct=correct,
                                      generations=generations) for i in range(30)])
            Path(arg("--output_file")).write_text(json.dumps(data))
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(launcher, "run_stage", side_effect=train), patch.object(subprocess, "run", side_effect=execute), \
                patch.object(launcher, "wait_idle") as gate, patch.object(queue, "wait_idle"):
            launcher.main("queue")
            self.assertEqual(gate.call_count, 2)
            launcher.main("eval")
        self.assertEqual(launches, {"aime24": [("0", "16")], "aime25": [("1", "16"), ("1", "8")],
                                    "hmmt25": [("2", "16")]})
        self.assertIn("| Macro | 50.00% |", (self.run.parent / "target.md").read_text())
        self.assertEqual(json.loads((self.work / "status.json").read_text())["state"], "complete")

    def test_partial_results_have_no_macro(self):
        with patch.object(queue, "evaluate_one", side_effect=lambda model, run, ds, gpu:
                          (0, 0) if ds != "hmmt25" else self.fail("missing result")):
            with self.assertRaisesRegex(RuntimeError, "hmmt25"):
                queue.evaluate_all(self.work, Path("/models/Qwen3-8B"), self.run, list("0123"))
        report = (self.run.parent / "target.md").read_text()
        self.assertIn("HMMT25 | 待测", report)
        self.assertNotIn("| Macro |", report)
