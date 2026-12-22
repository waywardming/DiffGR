"""Coupled one-target diagnostic: fixed historical path versus random context."""
from __future__ import annotations

import torch


def sample_matched_contexts(frequencies, tie_order, mask_counts, generator=None):
    if frequencies.ndim != 2 or frequencies.shape[1] != 4:
        raise ValueError("frequencies must have shape [B,4]")
    if tie_order.shape != frequencies.shape or not torch.equal(
        tie_order.sort(dim=1).values,
        torch.arange(4, device=tie_order.device).expand_as(tie_order),
    ):
        raise ValueError("tie_order must contain permutations of four positions")
    if mask_counts.shape != (frequencies.shape[0],) or not bool(
        ((mask_counts >= 1) & (mask_counts <= 4)).all()
    ):
        raise ValueError("mask_counts must be [B] integers in1..4")
    ranked = frequencies.gather(1, tie_order).argsort(dim=1, stable=True)
    order = tie_order.gather(1, ranked)
    ranks = torch.arange(4, device=frequencies.device)[None, :]
    path = torch.zeros_like(frequencies, dtype=torch.bool).scatter(
        1, order, ranks < mask_counts[:, None]
    )
    query_rank = (
        torch.rand(mask_counts.shape, device=frequencies.device, generator=generator)
        * mask_counts
    ).long()
    query = order.gather(1, query_rank[:, None]).squeeze(1)
    # Both arms always draw the same random alternative, including K=1/4.
    scores = torch.rand(frequencies.shape, device=frequencies.device, generator=generator)
    scores.scatter_(1, query[:, None], float("inf"))
    others = scores.argsort(dim=1, stable=True)
    random_mask = torch.zeros_like(path).scatter(
        1, others, ranks < (mask_counts - 1)[:, None]
    )
    random_mask.scatter_(1, query[:, None], True)
    return dict(reference_order=order, restricted_mask=path,
                random_context_mask=random_mask, query=query,
                loss_weight=mask_counts.float())
