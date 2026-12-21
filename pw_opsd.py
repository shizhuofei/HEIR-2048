"""PW-OPSD's per-sequence reduction for clipped token divergences.

Adapted from https://github.com/SaFo-Lab/PW-OPSD/blob/ae9573a/code/ea_opsd_trainer.py
using the Qwen3-4B launcher defaults.

MIT License

Copyright (c) 2026 The PW-OPSD Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch


def pw_opsd_loss(
    per_token_loss: torch.Tensor,
    labels: torch.Tensor,
    *,
    w_min: float = 0.25,
    tau: float = 0.30,
    s: float = 0.10,
) -> torch.Tensor:
    """Weight [batch, time] token losses, excluding labels equal to -100.

    Apply vocabulary-wise clipping and sum over the vocabulary before calling.
    Each nonempty response contributes equally to the batch loss.
    """
    if per_token_loss.ndim != 2 or labels is None or labels.shape != per_token_loss.shape:
        raise ValueError("PW-OPSD needs matching [batch, time] token losses and labels")

    valid = labels.ne(-100)
    lengths = valid.sum(dim=1, keepdim=True)
    denominator = lengths.clamp_min(1)
    weight = position_weights(labels, w_min=w_min, tau=tau, s=s)
    weighted = per_token_loss.masked_fill(~valid, 0.0) * weight
    per_response = weighted.sum(dim=1, keepdim=True) / denominator
    # An entirely masked batch retains a zero gradient path to the student.
    return per_response.sum() / lengths.count_nonzero().clamp_min(1)


def position_weights(labels: torch.Tensor, *, w_min=0.25, tau=0.30, s=0.10) -> torch.Tensor:
    """Position prior shared by the PW baseline and HEIR's group variant."""
    valid = labels.ne(-100)
    lengths = valid.sum(dim=1, keepdim=True)
    denominator = lengths.clamp_min(1)
    # Measure token midpoints within each response, skipping any masked gaps.
    rank = valid.cumsum(dim=1, dtype=torch.float32)
    fraction = (rank - 0.5) / denominator
    weight = w_min + (1.0 - w_min) * torch.sigmoid((fraction - tau) / max(s, 1e-6))
    return weight.masked_fill(~valid, 0.0)
