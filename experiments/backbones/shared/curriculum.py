"""The mask-count curriculum shared by MDGR and causal-context training."""

from __future__ import annotations

import math

import torch


def mdgr_mask_count_distribution(
    n_positions: int,
    progress: float,
    gamma: float = 2.0,
    *,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """MDGR Eqs. (8)-(10), over counts 1..n_positions."""
    if n_positions < 1:
        raise ValueError("n_positions must be positive")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    tau = min(max(float(progress), 0.0), 1.0)
    delta = math.cos(math.pi * tau / 2.0) ** gamma
    counts = torch.arange(1, n_positions + 1, device=device, dtype=dtype)
    scores = (1.0 - delta) * counts + delta * (n_positions + 1 - counts)
    return scores / scores.sum()
