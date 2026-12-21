import unittest

import torch
from torch.nn import functional as F

from opsd_trainer import OPSDTrainer
from pw_opsd import pw_opsd_loss


class DistillationTests(unittest.TestCase):
    def test_verified_winners(self):
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer._cr_opsd_use_math_verify = True
        extract = trainer._extract_final_answer
        pred = extract(r"first \boxed{7}, then \boxed{\frac{1}{2}}")
        self.assertEqual(pred, r"\frac{1}{2}")
        self.assertFalse(trainer._answers_match(pred, r"\frac{1}{3}"))
        self.assertTrue(trainer._answers_match(pred, "0.5"))
        for incomplete in ["the last number was 7", r"\boxed{7", r"\boxed{7} then \boxed{"]:
            self.assertFalse(trainer._answers_match(extract(incomplete), "7"))

    def test_chunked_forward_kl(self):
        torch.manual_seed(42)
        labels = torch.ones(3, 135, dtype=torch.long)
        labels[1, 35:] = -100
        labels[1, 5] = -100
        labels[2] = -100
        student = torch.randn(3, 135, 128, requires_grad=True)
        teacher = torch.randn_like(student)
        for weighted in (False, True):
            kl = F.kl_div(
                F.log_softmax(student / 1.1, dim=-1),
                F.log_softmax(teacher / 1.1, dim=-1),
                log_target=True, reduction="none",
            ).clamp(max=0.05)
            expected = (pw_opsd_loss(kl.sum(-1), labels) if weighted
                        else kl[labels != -100].sum() / (labels != -100).sum())
            loss = OPSDTrainer.generalized_jsd_loss(
                student, teacher, labels, beta=0, temperature=1.1, token_clip=0.05,
                use_pw_opsd=weighted,
            )
            torch.testing.assert_close(expected, loss)
            torch.testing.assert_close(
                torch.autograd.grad(expected, student)[0], torch.autograd.grad(loss, student)[0]
            )
