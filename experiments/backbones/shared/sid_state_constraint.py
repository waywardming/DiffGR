from __future__ import annotations

import torch


class SIDStateConstraint:
    """Catalog-compatible token masks for arbitrary committed SID positions."""

    def __init__(self, item2tokens, sid_offset: int, n_digit: int, codebook_size: int):
        catalog = set()
        for tokens in item2tokens.values():
            if len(tokens) != n_digit:
                continue
            codes = tuple(
                int(token) - int(sid_offset) - digit * int(codebook_size)
                for digit, token in enumerate(tokens)
            )
            if all(0 <= value < codebook_size for value in codes):
                catalog.add(codes)
        if not catalog:
            raise ValueError("SID state constraint requires a non-empty catalog")
        self.catalog = tuple(sorted(catalog))
        self.n_digit = int(n_digit)
        self.codebook_size = int(codebook_size)
        self._cache = {}

    def allowed_tokens(self, state: tuple[int, ...], position: int, mask_token: int):
        known = tuple(i for i, value in enumerate(state) if value != mask_token)
        key = (known, position, tuple(state[i] for i in known))
        if key not in self._cache:
            allowed = {
                sid[position]
                for sid in self.catalog
                if all(sid[index] == state[index] for index in known)
            }
            self._cache[key] = tuple(sorted(allowed))
        return self._cache[key]

    def allowed_mask(self, states: torch.Tensor, positions: torch.Tensor, mask_token: int):
        """Return [rows, n_digit, codebook] masks for the selected positions."""
        result = torch.zeros(
            states.size(0), self.n_digit, self.codebook_size,
            dtype=torch.bool, device=states.device,
        )
        for row, (state, selected) in enumerate(
            zip(states.detach().cpu().tolist(), positions.detach().cpu().tolist())
        ):
            for digit, flag in enumerate(selected):
                if not flag:
                    continue
                values = self.allowed_tokens(tuple(state), digit, mask_token)
                if values:
                    result[row, digit, list(values)] = True
        return result
