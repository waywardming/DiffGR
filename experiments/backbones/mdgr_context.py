"""Deterministic MDGR context keys shared by model and CPU diagnostics."""

from __future__ import annotations

import itertools
import hashlib
import numpy as np


FOUR_SID_PERMUTATIONS = tuple(itertools.permutations(range(4)))


def frozen_uniform_path_orders(history, history_mask, targets, seed=2026):
    """One uniform pseudorandom permutation per visible-history/target pair.

    The hash is an example-specific random seed, not a frequency ranking.
    Padding, visit order, epoch and curriculum K cannot change the result.
    """
    if history.shape[:2] != history_mask.shape or history.shape[0] != targets.shape[0]:
        raise ValueError("incompatible history/mask/target shapes")
    if history.shape[-1] != 4 or targets.shape[1] != 4:
        raise ValueError("frozen uniform paths require four SID positions")
    prefix=(int(seed) % (1 << 64)).to_bytes(8,'little')
    result=[]
    for row,valid,target in zip(history,history_mask,targets):
        visible=row[np.asarray(valid,dtype=bool)].astype('<i2',copy=False)
        payload=prefix+len(visible).to_bytes(4,'little')+visible.tobytes()+np.asarray(target,dtype='<i2').tobytes()
        key=int.from_bytes(hashlib.blake2b(payload,digest_size=16).digest(),'big')
        result.append(FOUR_SID_PERMUTATIONS[key % 24])
    return np.asarray(result,dtype=np.int64).reshape(-1,4)


def history_context_keys(flat_values, position_weights, seed: int):
    """Accept NumPy arrays or torch tensors of already padding-masked values."""
    modulus = 2_147_483_647
    keys = (flat_values * position_weights).sum(-1) % modulus
    return ((keys + int(seed) % modulus) * 48_271 + 1) % modulus
