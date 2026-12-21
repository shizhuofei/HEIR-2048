import math
import unittest

import torch

from pw_opsd import pw_opsd_loss


class PositionWeightedLossTest(unittest.TestCase):
    def test_midpoints_and_per_sequence_mean(self):
        def weight(fraction):
            return 0.25 + 0.75 / (1 + math.exp(-(fraction - 0.30) / 0.10))

        labels = torch.tensor([[3, -100, 2], [-100, 0, -100], [-100, -100, -100]])
        losses = torch.tensor(
            [[0.5, 999, 2.0], [999, 1.5, 999], [999, 999, 999]], requires_grad=True
        )
        loss = pw_opsd_loss(losses, labels)
        expected_grad = torch.tensor([
            [weight(0.25) / 4, 0, weight(0.75) / 4],
            [0, weight(0.50) / 2, 0],
            [0, 0, 0],
        ])
        torch.testing.assert_close(loss, (losses * expected_grad).sum())
        loss.backward()
        torch.testing.assert_close(losses.grad, expected_grad)

    def test_all_masked_batch(self):
        losses = torch.ones(2, 5, requires_grad=True)
        loss = pw_opsd_loss(losses, torch.full((2, 5), -100))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(losses.grad, torch.zeros_like(losses))

    def test_rejects_broadcast_labels(self):
        with self.assertRaises(ValueError):
            pw_opsd_loss(torch.ones(2, 4), torch.ones(1, 4))


if __name__ == "__main__":
    unittest.main()
