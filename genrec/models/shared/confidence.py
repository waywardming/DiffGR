from __future__ import annotations

import torch


def detached_confidence(logits: torch.Tensor, metric: str = "msp") -> torch.Tensor:
    """Return detached per-position confidence, where lower means harder."""
    probabilities = torch.softmax(logits.detach().float(), dim=-1)
    metric = str(metric).lower()
    if metric == "msp":
        return probabilities.max(dim=-1).values
    if metric == "entropy":
        return (
            probabilities * probabilities.clamp_min(1e-12).log()
        ).sum(dim=-1)
    raise ValueError("confidence metric must be 'msp' or 'entropy'")


def ocn_rank_schedule(
    n_positions: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Aggregate per-rank weights induced by equally averaged OCN views."""
    if n_positions < 1:
        raise ValueError("n_positions must be positive")
    inverse_counts = 1.0 / torch.arange(
        1, n_positions + 1, device=device, dtype=dtype
    )
    return torch.flip(
        torch.cumsum(torch.flip(inverse_counts, dims=[0]), dim=0), dims=[0]
    ) / float(n_positions)


def ocn_position_weights(
    confidence: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map low-to-high confidence ranks to OCN's aggregate loss weights."""
    if confidence.ndim != 2:
        raise ValueError("confidence must have shape [batch, positions]")
    if valid is None:
        valid = torch.ones_like(confidence, dtype=torch.bool)
    else:
        valid = valid.to(device=confidence.device, dtype=torch.bool)
    _, n_positions = confidence.shape
    dtype = torch.float32
    valid_counts = valid.sum(dim=1)
    safe_counts = valid_counts.clamp_min(1)
    order = torch.argsort(
        confidence.masked_fill(~valid, float("inf")),
        dim=1,
        stable=True,
    )

    inverse = 1.0 / torch.arange(
        1, n_positions + 1, device=confidence.device, dtype=dtype
    )
    harmonic = torch.cat(
        [torch.zeros(1, device=confidence.device, dtype=dtype), inverse.cumsum(0)]
    )
    ranks = torch.arange(n_positions, device=confidence.device)
    ordered_weights = (
        harmonic[valid_counts].unsqueeze(1) - harmonic[ranks].unsqueeze(0)
    ) / safe_counts.to(dtype).unsqueeze(1)
    ordered_weights = ordered_weights.masked_fill(
        ranks.unsqueeze(0) >= valid_counts.unsqueeze(1), 0.0
    )
    return torch.zeros_like(confidence, dtype=dtype).scatter(
        1, order, ordered_weights
    )
