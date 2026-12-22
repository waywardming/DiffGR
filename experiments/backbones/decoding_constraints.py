"""Catalog compatibility for arbitrary committed SID positions.

These indexes contain catalog codes only; they never read evaluation labels or
add parameters/buffers to a checkpoint. Candidate scores keep the original
full-vocabulary normalization and are masked afterwards, like the old trie.
"""
import numpy as np

import torch


class SIDStateConstraint:
    def __init__(self, item2tokens, mask_token):
        # Four SID positions use separate token blocks 1..256, ..., 769..1024.
        # A key encodes (partial SID, next position). Precompute all 4 * 2^3
        # possibilities per item once, then search on-device for each beam.
        codes = np.asarray(list(item2tokens.values()), dtype=np.int64)
        offsets = 1 + 256 * np.arange(4)
        if (codes.ndim != 2 or codes.shape[1] != 4 or mask_token != 1026
                or np.any(codes < offsets) or np.any(codes >= offsets + 256)):
            raise ValueError("Expected four position-offset SID digits and MASK=1026")
        self.powers = torch.tensor([2048 ** i for i in range(4)], dtype=torch.long)
        keys, digits = [], []
        for subset in range(15):
            known = (subset & (1 << np.arange(4))) != 0
            state = np.where(known, codes, mask_token) @ self.powers.numpy()
            for pos in np.flatnonzero(~known):
                keys.append(4 * state + pos)
                digits.append(codes[:, pos] - offsets[pos])
        unique, rows = np.unique(np.concatenate(keys), return_inverse=True)
        table = np.zeros((len(unique), 256), dtype=bool)
        table[rows, np.concatenate(digits)] = True
        self.keys = torch.from_numpy(unique)
        self.table = torch.from_numpy(table)

    def allowed_mask(self, target_ids, positions, vocab_size):
        device = target_ids.device
        if self.keys.device != device:
            self.keys = self.keys.to(device)
            self.table = self.table.to(device)
            self.powers = self.powers.to(device)
        query = 4 * (target_ids * self.powers).sum(1) + positions
        rows = torch.searchsorted(self.keys, query).clamp_max(len(self.keys) - 1)
        matches = self.table[rows] & (self.keys[rows] == query)[:, None]
        allowed = torch.zeros((len(rows), vocab_size), device=device, dtype=torch.bool)
        indices = 1 + 256 * positions[:, None] + torch.arange(256, device=device)
        return allowed.scatter_(1, indices, matches)


def advance_beams(logits, input_ids, positions, scores, offsets, batch_size,
                  num_beams, allowed=None, first_step=False):
    """Expand one selected position, keeping invalid beam slots inert."""
    rows = torch.arange(len(input_ids), device=input_ids.device)
    token_scores = torch.log_softmax(logits[rows, positions], dim=-1)
    if allowed is not None:
        token_scores = token_scores.masked_fill(~allowed, -float('inf'))
    if first_step:
        scores = scores.reshape(batch_size, num_beams).clone()
        scores[:, 1:] = -float('inf')
        scores = scores.reshape(-1)
    combined = token_scores + scores[:, None]
    combined = combined.reshape(batch_size, -1)
    best_scores, choices = torch.topk(combined, num_beams, dim=-1, sorted=True)
    if not torch.isfinite(best_scores[:, 0]).all():
        raise ValueError('No finite beam can be extended.')
    # Narrow catalog branches can have fewer live candidates than beam width.
    # Fill the inert slots with a valid state and -inf score, so subsequent
    # compatibility lookups never inspect an arbitrary impossible SID.
    choices = torch.where(torch.isfinite(best_scores), choices, choices[:, :1])
    vocab_size = token_scores.shape[-1]
    parents = choices.div(vocab_size, rounding_mode='floor').reshape(-1) + offsets
    tokens = choices.remainder(vocab_size).reshape(-1)
    result = input_ids[parents].clone()
    result[rows, positions[parents]] = tokens
    return result, best_scores.reshape(-1)
