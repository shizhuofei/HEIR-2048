import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from data_collator import SelfDistillationDataCollator
from opsd_trainer import OPSDTrainer, SFTTrainer


class DifficultyRolloutTests(unittest.TestCase):
    def test_student_and_teacher_see_same_selected_completion(self):
        right, wrong = r"\boxed{7}", r"\boxed{6}"
        tokens = ["[PAD]", "[UNK]", "given", "winner", "long", "unknown", right, wrong]
        backend = Tokenizer(WordLevel({word: i for i, word in enumerate(tokens)}, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
            chat_template="{{ messages[0].content }}\nassistant\n",
        )
        collator = SelfDistillationDataCollator(tokenizer, reason_first=False)
        refs = [f"given given {right}", f"given {right}", f"given {right}"]
        inputs = collator([{"problem": "3+4", "solution": ref} for ref in refs])
        groups = [
            [wrong, f"long winner {right}", f"winner {right}", right],
            [wrong, f"long winner {right}", wrong, "unknown"],
            [f"given {wrong}", wrong, wrong, wrong],
        ]
        # A length-limited completion that contains a correct box must not win.
        stopped = [True] * 12
        stopped[3] = False
        completions = torch.zeros(3, 4, 3, dtype=torch.long)
        for i, group in enumerate(groups):
            for j, text in enumerate(group):
                ids = tokenizer.encode(text)
                completions[i, j, :len(ids)] = torch.tensor(ids)

        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.processing_class = tokenizer
        trainer.data_collator = collator
        trainer.reason_first = trainer.use_heir_group = False
        trainer.use_vllm = trainer.use_heir_difficulty = True
        trainer._cr_opsd_use_winner_as_student = trainer._cr_opsd_use_math_verify = True
        trainer._cr_opsd_length_margin = .05
        trainer.group_size = 4
        trainer.group_feedback_strength = .5
        trainer.generation_config = None
        trainer._wake_vllm_if_needed = Mock()
        trainer._generate_cr_opsd_grouped_vllm = Mock(return_value={
            "stopped": stopped, "completions_all": completions,
            "sequences_primary": torch.cat([inputs["student_prompts"], completions[:, 0]], dim=1),
            "prompt_texts": inputs["problem"], "completion_texts_group": groups,
            "completion_texts_primary": [group[0] for group in groups],
        })
        trainer.args = SimpleNamespace(report_to=[], gradient_accumulation_steps=1)
        trainer.accelerator = SimpleNamespace(device="cpu", num_processes=1, sync_gradients=True,
                                              reduce=lambda x, reduction: x)
        trainer.state = SimpleNamespace(global_step=0)
        trainer.current_gradient_accumulation_steps = 1
        trainer._difficulty_totals = None
        trainer._metrics = {"train": defaultdict(list)}
        trainer._textual_logs = defaultdict(list)
        trainer._generation_outputs_buffer = []
        trainer._y_star_len_total = trainer._best_correct_len_total = trainer._best_correct_count = 0
        trainer._teacher_from_student_total = trainer._teacher_total = trainer._y_star_dominated_total = 0
        trainer._group_any_correct_total = trainer._winner_as_student_total = 0
        trainer._on_policy_loss_total = trainer._on_policy_step_equiv = 0

        model = torch.nn.Linear(1, 1)
        with patch.object(SFTTrainer, "training_step", return_value=torch.tensor(7.)) as step, \
                patch("opsd_trainer.gather_object", side_effect=lambda x: x), \
                patch("opsd_trainer.random.random", return_value=1.):
            loss = trainer._training_step_cr_opsd(model, inputs)
        step.assert_called_once_with(model, inputs, None)
        expected = completions[range(3), [2, 1, 0]]
        for key in ("student_input_ids", "teacher_input_ids"):
            torch.testing.assert_close(inputs[key][:, -3:], expected)
        torch.testing.assert_close(inputs["labels"][:, -3:], expected.masked_fill(expected == 0, -100))
        self.assertTrue(inputs["labels"][:, :-3].eq(-100).all())
        for i, hint in enumerate([groups[0][2], refs[1], refs[2]]):
            actual = inputs["teacher_prompts"][i][inputs["teacher_prompt_attention_mask"][i].bool()]
            self.assertEqual(actual.tolist(), tokenizer.encode(collator.build_teacher_prompt("3+4", hint)))

        weights = torch.tensor([7 / 6, 4 / 3, 1.])
        torch.testing.assert_close(inputs["difficulty_weights"], weights)
        torch.testing.assert_close(loss, torch.tensor(7.) / weights.sum())
        records = trainer._generation_outputs_buffer
        self.assertEqual([r["completion"] for r in records], [groups[0][2], groups[1][1], groups[2][0]])
        details = [r["group"] for r in records]
        self.assertEqual([g["student_index"] for g in details], [2, 1, 0])
        self.assertEqual([g["hint_index"] for g in details], [2, None, None])
        self.assertEqual(details[0]["outcomes"], [False, True, True, None])
        self.assertEqual(details[1]["outcomes"], [False, True, False, None])
        self.assertEqual(details[0]["stopped"], stopped[:4])
        torch.testing.assert_close(torch.tensor([g["weight"] for g in details]), weights)
        self.assertAlmostEqual(trainer._metrics["train"]["ungraded_rollout_rate"][0], 2 / 12)
