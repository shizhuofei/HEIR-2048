"""HEIR variant using independent peer hints and outcome-aware token weights."""

from dataclasses import dataclass
from typing import Sequence

import torch

from pw_opsd import position_weights


@dataclass(frozen=True)
class GroupChoice:
    hint: int | None
    advantage: float


def choose_peer(
    answers: Sequence[bool | None], texts: Sequence[str], lengths: Sequence[int],
    reference_length: int, margin: float,
) -> GroupChoice:
    """Index 0 is the on-policy student, fixed before inspecting outcomes.

    None means censored (length limit, no final answer, or unverifiable).
    A censored comparison contributes zero, not a failure.
    """
    if len(answers) < 2 or len(answers) != len(texts) or len(texts) != len(lengths):
        raise ValueError("Expected a student and matching peer responses")
    if not 0 <= margin < 1:
        raise ValueError("margin must be in [0, 1)")
    student = " ".join(texts[0].split())
    candidates = [
        j for j in range(1, len(answers))
        if answers[j] is True and 0 < lengths[j] < (1 - margin) * reference_length
        and texts[j].strip() and " ".join(texts[j].split()) != student
    ]
    hint = min(candidates, key=lengths.__getitem__, default=None)
    advantage = sum(
        int(answers[0]) - int(peer) for peer in answers[1:]
        if answers[0] is not None and peer is not None
    ) / (len(answers) - 1)
    return GroupChoice(hint, advantage)


@torch.no_grad()
def correction_signal(logp, logq, terms, labels, clip):
    """Match the local logit update after clipping vocabulary-wise KL terms.

    A descending step on the clipped loss changes logit a in the direction
    q_a I_a - p_a M, where M=sum_j q_j I_j and I selects unclipped terms.
    Ignore clipped sampled actions, whose teacher term has no gradient.
    """
    idx = labels.clamp_min(0).unsqueeze(-1)
    ratio = logq.gather(-1, idx) - logp.gather(-1, idx)
    if clip is not None:
        active = terms.le(clip)
        mass = logq.exp().masked_fill_(~active, 0).sum(-1, keepdim=True)
        ratio = (ratio - mass.clamp_min(1e-30).log()).masked_fill(~active.gather(-1, idx), 0)
    return ratio.squeeze(-1).masked_fill(labels.eq(-100), 0)


@torch.no_grad()
def feedback_weights(
    labels: torch.Tensor, log_ratio: torch.Tensor, advantage: torch.Tensor, strength: float,
) -> torch.Tensor:
    """Increase supervision when the teacher's change agrees with the relative result.

    Keep each response's total weight identical to the position-only control.
    """
    if log_ratio.shape != labels.shape or advantage.shape != (labels.shape[0],):
        raise ValueError("Expected a log ratio per token and one advantage per response")
    if not 0 <= strength < 1:
        raise ValueError("feedback strength must be in [0, 1)")
    prior = position_weights(labels)
    agreement = advantage[:, None] * log_ratio.masked_fill(labels.eq(-100), 0).tanh()
    adjusted = prior * (1 + strength * agreement)
    return adjusted * (prior.sum(1, keepdim=True) / adjusted.sum(1, keepdim=True).clamp_min(1e-8))
