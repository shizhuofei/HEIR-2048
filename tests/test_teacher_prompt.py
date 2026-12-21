import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from data_collator import SelfDistillationDataCollator


class TeacherPromptTests(unittest.TestCase):
    def setUp(self):
        # Exercise real tokenization and left padding without model files or network access.
        backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "given": 2, "winner": 3}, unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
            chat_template=(
                "{{ messages[0].role }}\n{{ messages[0].content }}\n"
                "{% if add_generation_prompt %}assistant\n{% if enable_thinking %}<think>{% endif %}{% endif %}"
            ),
        )
        self.collator = SelfDistillationDataCollator(self.tokenizer, reason_first=False)

    def test_original_teacher_format(self):
        expected = (
            "user\nProblem: 1+1?\n\nHere is a reference solution to this problem:\n"
            "=== Reference Solution Begin ===\n1+1=2\n=== Reference Solution End ===\n"
            f"{self.collator.transition_prompt}\n"
            "Please reason step by step, and put your final answer within \\boxed{}.\nassistant\n<think>"
        )
        self.assertEqual(self.collator.build_teacher_prompt("1+1?", "1+1=2"), expected)

    def test_batch_and_replacement(self):
        features = [
            {"problem": "given", "solution": "given"},
            {"problem": "A longer question " * 20, "solution": "A longer reference " * 10},
        ]
        batch = self.collator(features)
        self.assertEqual(batch["teacher_prompt_attention_mask"][:, 0].tolist(), [0, 1])
        for i, feature in enumerate(features):
            ids = batch["teacher_prompts"][i][batch["teacher_prompt_attention_mask"][i].bool()]
            prompt = self.collator.build_teacher_prompt(**feature)
            self.assertEqual(ids.tolist(), self.tokenizer.encode(prompt))

        # The old solution also occurs in the problem. Only the reference slot should change.
        new_prompt = self.collator.build_teacher_prompt(features[0]["problem"], "winner")
        self.assertIn("Problem: given\n", new_prompt)
        self.assertIn("=== Reference Solution Begin ===\nwinner\n=== Reference Solution End ===", new_prompt)
        self.assertTrue(new_prompt.endswith("assistant\n<think>"))
        self.assertNotIn("[PAD]", new_prompt)
        self.assertEqual(new_prompt.count("winner"), 1)
