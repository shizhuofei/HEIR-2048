import unittest

import torch

from heir_difficulty import WinnerChoice, choose_winner, difficulty_weights, per_response_pw_loss
from pw_opsd import pw_opsd_loss


class WinnerTests(unittest.TestCase):
    def test_margin_gates_hint_only(self):
        outcomes = [False, True, True, False]
        lengths = [10, 1600, 1200, 20]
        self.assertEqual(choose_winner(outcomes, lengths, 1000, .05), WinnerChoice(2, None, 2 / 3))
        self.assertEqual(choose_winner(outcomes, lengths, 1500, .05), WinnerChoice(2, 2, 2 / 3))
        self.assertEqual(choose_winner([True, False], [95, 1], 100, .05), WinnerChoice(0, None, 1.))

    def test_ties_and_first_candidate(self):
        choice = choose_winner([True] * 4, [15, 15, 16, 100], 100, .05)
        self.assertEqual(choice, WinnerChoice(0, 0, 0.))

    def test_censored_candidates_and_fallback(self):
        def choose(answers):
            return choose_winner(answers, [10, 20, 30, 40], 100, .05)

        self.assertEqual(choose([None, False, True, None]), WinnerChoice(2, 2, 1 / 3))
        self.assertEqual(choose([None, None, None, True]), WinnerChoice(3, 3, 0.))
        for outcomes in ([False] * 4, [None] * 4, [None, False, False, None]):
            self.assertEqual(choose(outcomes), WinnerChoice(0, None, 0.))

    def test_difficulty_for_all_correct_counts(self):
        choices = [
            choose_winner([True] * n + [False] * (4 - n), [10] * 4, 100, .05)
            for n in range(5)
        ]
        difficulty = torch.tensor([c.difficulty for c in choices], requires_grad=True)
        weights = difficulty_weights(difficulty, .5)
        self.assertFalse(weights.requires_grad)
        torch.testing.assert_close(weights, torch.tensor([1., 1.5, 4 / 3, 7 / 6, 1.]))
        torch.testing.assert_close(difficulty_weights(difficulty, 0.), torch.ones_like(weights))

    def test_invalid_inputs(self):
        for answers, lengths, margin in [([True], [1], .05), ([True, True], [1], .05),
                                         ([True, True], [1, 2], 1.)]:
            with self.assertRaises(ValueError):
                choose_winner(answers, lengths, 10, margin)
        for strength in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                difficulty_weights(torch.tensor([.5]), strength)


class ResponseLossTests(unittest.TestCase):
    def test_masked_pw_matches_baseline_and_gradient(self):
        labels = torch.tensor([[1, -100, 2, 3], [1, -100, -100, -100], [-100] * 4])
        losses = torch.arange(12.).reshape(3, 4).masked_fill(labels.eq(-100), float("nan")).requires_grad_()
        rows, nonempty = per_response_pw_loss(losses, labels)
        self.assertEqual(rows.shape, (3,))
        torch.testing.assert_close(nonempty, torch.tensor([True, True, False]))
        expected = torch.stack([pw_opsd_loss(row[None], ls[None]) for row, ls in zip(losses, labels)])
        torch.testing.assert_close(rows, expected)
        weights = difficulty_weights(torch.tensor([1., 0., 1.]), .5) * nonempty
        actual = (rows * weights).sum() / weights.sum()
        reference = (1.5 * expected[0] + expected[1]) / 2.5
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(torch.autograd.grad(actual, losses)[0], torch.autograd.grad(reference, losses)[0])

    def test_empty_batch_keeps_gradient_path(self):
        losses = torch.ones(2, 3, requires_grad=True)
        rows, nonempty = per_response_pw_loss(losses, torch.full((2, 3), -100))
        self.assertFalse(nonempty.any())
        torch.testing.assert_close(rows, torch.zeros(2))
        rows.sum().backward()
        torch.testing.assert_close(losses.grad, torch.zeros_like(losses))
