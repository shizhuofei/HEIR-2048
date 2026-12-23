"""Choose one verified HEIR trajectory and weight its PW loss by group difficulty."""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import torch

from pw_opsd import position_weights


@dataclass(frozen=True)
class WinnerChoice:
    student: int
    hint: int | None
    difficulty: float


def choose_winner(
    answers: Sequence[bool | None], lengths: Sequence[int], reference_length: int, margin: float,
) -> WinnerChoice:
    """Select the first shortest verified solution, keeping rollout zero as fallback.

    The length margin gates only the teacher hint. Unverified or truncated
    candidates (None) give no evidence of difficulty and never count as errors.
    """
    if len(answers) < 2 or len(answers) != len(lengths):
        raise ValueError("Expected at least two matching outcomes and lengths")
    if not 0 <= margin < 1:
        raise ValueError("margin must be in [0, 1)")

    verified = (i for i, answer in enumerate(answers) if answer is True)
    winner = min(verified, key=lengths.__getitem__, default=None)
    if winner is None:
        return WinnerChoice(0, None, 0.0)

    hint = winner if lengths[winner] < (1 - margin) * reference_length else None
    difficulty = sum(answer is False for answer in answers) / (len(answers) - 1)
    return WinnerChoice(winner, hint, difficulty)


def per_response_pw_loss(
    per_token_loss: torch.Tensor, labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return PW losses and a nonempty mask, both [batch], before batch reduction."""
    if per_token_loss.ndim != 2 or labels is None or labels.shape != per_token_loss.shape:
        raise ValueError("Expected matching [batch, time] token losses and labels")
    valid = labels.ne(-100)
    lengths = valid.sum(dim=1)
    weighted = per_token_loss.masked_fill(~valid, 0.0) * position_weights(labels)
    return weighted.sum(dim=1) / lengths.clamp_min(1), lengths.ne(0)


@torch.no_grad()
def difficulty_weights(difficulty: torch.Tensor, strength: float) -> torch.Tensor:
    """Return a multiplier for each response, applied after PW length normalization."""
    if not isfinite(strength) or strength < 0:
        raise ValueError("difficulty strength must be finite and nonnegative")
    return 1.0 + strength * difficulty
