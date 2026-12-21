import unittest
from collections import defaultdict
from unittest.mock import patch

import torch
from torch.nn import functional as F

from heir_group import GroupChoice, choose_peer, correction_signal, feedback_weights
from opsd_trainer import OPSDTrainer
from pw_opsd import position_weights, pw_opsd_loss


class PeerTests(unittest.TestCase):
    def test_independent_hint(self):
        texts = ["1 + 1", " 1   + 1 ", "second", "third"]
        choice = choose_peer([True] * 4, texts, [1, 1, 80, 70], 100, .05)
        self.assertEqual(choice, GroupChoice(3, 0.))
        choice = choose_peer([True, True, True, False], texts, [1, 1, 95, 2], 100, .05)
        self.assertEqual(choice, GroupChoice(None, 1 / 3))

    def test_censored_rollout(self):
        def choose(answers):
            return choose_peer(answers, list("abcd"), [4, 5, 6, 7], 10, .05)

        self.assertEqual(choose([None, True, False, None]), GroupChoice(1, 0.))
        self.assertEqual(choose([False, None, True, True]), GroupChoice(2, -2 / 3))
        self.assertEqual(choose([True, None, None, None]), GroupChoice(None, 0.))
        self.assertEqual(choose([True, False, False, False]), GroupChoice(None, 1.))
        trainer = OPSDTrainer.__new__(OPSDTrainer)
        self.assertIsNone(trainer._verified_outcome("", "7"))
        self.assertIs(trainer._verified_outcome("6", "7"), False)
        from math_verify.errors import TimeoutException
        with patch("math_verify.verify", side_effect=TimeoutException()):
            self.assertIsNone(trainer._verified_outcome("6", "7"))

    def test_clipped_signal_uses_actual_update(self):
        student = torch.tensor([[[.1, .9], [.1, .9]]]).log().requires_grad_()
        logp = student.log_softmax(-1)
        logq = torch.tensor([[[.9, .1], [.9, .1]]]).log()
        terms = logq.exp() * (logq - logp)
        labels = torch.tensor([[0, 1]])
        signal = correction_signal(logp, logq, terms, labels, .05)
        step = -torch.autograd.grad(terms.clamp(max=.05).sum(), student)[0]
        self.assertLess(step[0, 0, 0].item(), 0)
        self.assertEqual(signal[0, 0].item(), 0.)
        self.assertGreater(step[0, 1, 1].item(), 0)
        self.assertGreater(signal[0, 1].item(), 0.)
        self.assertFalse(signal.requires_grad)

    def test_feedback_direction_and_mass(self):
        labels = torch.tensor([[1, 2, -100], [2, 3, -100], [-100] * 3])
        ratio = torch.tensor([[1., -1., float("nan")]] * 3, requires_grad=True)
        advantage = torch.tensor([1., -1., 0.])
        weights = feedback_weights(labels, ratio, advantage, .5)
        prior = position_weights(labels)
        self.assertFalse(weights.requires_grad)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue(weights[labels.eq(-100)].eq(0.).all())
        torch.testing.assert_close(weights.sum(1), prior.sum(1))
        self.assertGreater(weights[0, 0], prior[0, 0])
        self.assertLess(weights[1, 0], prior[1, 0])
        torch.testing.assert_close(feedback_weights(labels, ratio, advantage, 0.), prior)

    def test_chunked_feedback_matches_reference_and_gradient(self):
        torch.manual_seed(1234)
        student = torch.randn(4, 135, 67, requires_grad=True)
        teacher = torch.randn_like(student)
        labels = torch.randint(0, 67, student.shape[:2])
        labels[1, 34:] = labels[2, 3:8] = labels[3, :] = -100
        for advantage in (torch.tensor([-1., .333, 0., 1.]), torch.zeros(4)):
            metrics = defaultdict(list)
            actual = OPSDTrainer.generalized_jsd_loss(
                student, teacher, labels, beta=0, temperature=1.1, token_clip=.05,
                group_advantage=advantage, metrics=metrics,
            )
            logp, logq = [F.log_softmax(x / 1.1, dim=-1) for x in (student, teacher)]
            kl = ((logq - logp) * logq.exp()).clamp(max=.05).sum(-1)
            if advantage.any():
                q = logq.detach().exp()
                q[((logq - logp).detach() * q) > .05] = 0.
                normalized = q / q.sum(-1, keepdim=True)
                d = (normalized.log() - logp.detach()).gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
                d[~d.isfinite()] = 0.
                prior = position_weights(labels)
                raw = prior * (1 + .5 * advantage[:, None] * d.tanh())
                weights = raw * (prior.sum(1) / raw.sum(1).clamp_min(1e-8))[:, None]
                expected = ((kl * weights).sum(1)[:3] / labels.ne(-100).sum(1)[:3]).mean()
                self.assertGreater(metrics["mean_weight_shift"][0], 0.)
            else:
                expected = pw_opsd_loss(kl, labels)
                self.assertEqual(metrics["mean_weight_shift"][0], 0.)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, student)[0], torch.autograd.grad(expected, student)[0]
            )
