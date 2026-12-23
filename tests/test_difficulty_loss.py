from collections import defaultdict
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F
from opsd_trainer import OPSDTrainer
from pw_opsd import pw_opsd_loss


class DifficultyLossTests(unittest.TestCase):
    def test_clipped_kl_numerator_and_backward(self):
        torch.manual_seed(1223)
        for length in (12, 137):
            student = torch.randn(3, length, 23, requires_grad=True)
            teacher = torch.randn_like(student)
            labels = torch.zeros(3, length, dtype=torch.long)
            labels[1, 7:] = labels[2, :] = -100
            weights = torch.tensor([1., 1.5, 1.])
            actual = OPSDTrainer.generalized_jsd_loss(
                student, teacher, labels, beta=0, temperature=1.1, token_clip=.06, response_weights=weights)
            kl = F.kl_div(F.log_softmax(student/1.1, -1), F.log_softmax(teacher/1.1, -1),
                          log_target=True, reduction="none").clamp(max=.06).sum(-1)
            expected = sum(w * pw_opsd_loss(k[None], y[None]) for k, y, w in zip(kl, labels, weights))
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, student)[0],
                                       torch.autograd.grad(expected, student)[0])

    def test_multirank_accumulation_matches_one_weighted_batch(self):
        # Two ranks and two microbatches with deliberately unequal weight sums.
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        trainer.current_gradient_accumulation_steps = 2
        trainer._difficulty_totals = None
        trainer.group_size = 4
        trainer._metrics = {"train": defaultdict(list)}
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(2.)
        other_rank = torch.tensor([35., 2.5, 2., 1., 0., 4.])
        trainer.accelerator = SimpleNamespace(
            num_processes=2, sync_gradients=False, reduce=lambda t, reduction: t + other_rank)
        for micro, (weights, values) in enumerate([([1., 1.], [1., 2.]), ([1.5, 1.], [3., 4.])]):
            w = torch.tensor(weights)
            labels = torch.tensor([[-100, 1], [-100, -100 if micro else 1]])
            activations = model(torch.tensor(values)[:, None]).flatten()
            loss = (activations * w * labels[:, 1].ne(-100)).sum() / 2
            loss.backward()
            if micro:
                trainer.accelerator.sync_gradients = True
                # Remote rank's nonempty terms are 5 * 1 + 8.333... * 1.5.
                model.weight.grad.add_(17.5 / 2).div_(2)
            result = trainer._normalize_difficulty_step(model, loss.detach(), dict(
                labels=labels, student_prompt_length=1, difficulty_weights=w), ungraded=2)
            if not micro:
                self.assertEqual(result.item(), 0.)
        self.assertAlmostEqual(result.item(), 50 / 6, places=5)
        self.assertAlmostEqual(model.weight.grad.item(), 25 / 6, places=5)
        self.assertAlmostEqual(trainer._metrics["train"]["mean_group_weight"][0], 6 / 5)
        self.assertIsNone(trainer._difficulty_totals)
