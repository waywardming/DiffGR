"""Catalog compatibility for arbitrary committed SID positions.

These indexes contain catalog codes only; they never read evaluation labels or
add parameters/buffers to a checkpoint. Candidate scores keep the original
full-vocabulary normalization and are masked afterwards, like the old trie.
"""
from collections import defaultdict

import torch


class SIDStateConstraint:
    def __init__(self, item2tokens, mask_token):
        self.catalog = tuple(sorted(set(tuple(map(int, sid)) for sid in item2tokens.values())))
        if not self.catalog or len({len(sid) for sid in self.catalog}) != 1:
            raise ValueError('Expected a nonempty catalog of equal-length SIDs.')
        self.n_digit = len(self.catalog[0])
        self.mask_token = mask_token
        self._position_indexes = {}

    def allowed_tokens(self, state, position):
        known = tuple(i for i, value in enumerate(state) if value != self.mask_token)
        if position in known:
            raise ValueError('The selected SID position has already been generated.')
        index_key = (known, position)
        if index_key not in self._position_indexes:
            groups = defaultdict(set)
            for sid in self.catalog:
                groups[tuple(sid[i] for i in known)].add(sid[position])
            self._position_indexes[index_key] = {
                key: tuple(sorted(tokens)) for key, tokens in groups.items()
            }
        return self._position_indexes[index_key].get(tuple(state[i] for i in known), ())

    def allowed_mask(self, target_ids, positions, vocab_size):
        allowed = torch.zeros((len(target_ids), vocab_size), device=target_ids.device, dtype=torch.bool)
        rows, tokens = [], []
        for row, (state, position) in enumerate(zip(target_ids.tolist(), positions.tolist())):
            candidates = self.allowed_tokens(state, position)
            if not candidates:
                raise ValueError(f'No catalog SID matches partial state {state} at position {position}.')
            rows.extend([row] * len(candidates))
            tokens.extend(candidates)
        allowed[rows, tokens] = True
        return allowed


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
