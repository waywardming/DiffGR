"""Load audited, reindexed input arrays. Item 0 denotes padding only."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
MANIFEST = json.loads((INPUTS / "manifest.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def load_arrays(dataset):
    path = INPUTS / f"{dataset}.npz"
    ref = MANIFEST[dataset]
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["file_sha256"]:
        raise ValueError(f"{path}: data checksum mismatch")
    with np.load(path, allow_pickle=False) as source:
        data = dict(source)
    lengths, items = data["lengths"], data["items"]
    if (len(lengths) != ref["users"] or lengths.min() < 4
            or len(items) != lengths.sum() or len(items) != ref["interactions"]
            or items.min() < 1 or items.max() > ref["items"]):
        raise ValueError(f"{dataset}: invalid user histories")
    for key in ("parallel_vae", "opq"):
        codes = data[key]
        if (codes.shape != (ref["items"], 4) or codes.dtype != np.uint8
                or len(np.unique(codes, axis=0)) != ref["items"]):
            raise ValueError(f"{dataset}: invalid or colliding {key} SID")
    return data


@lru_cache(maxsize=2)
def windows(dataset, width, minimum, right_pad):
    """Every training target has one window. Never include validation or test targets."""
    data = load_arrays(dataset)
    sizes, items = data["lengths"], data["items"]
    ends = sizes.cumsum()
    starts = ends - sizes
    counts = sizes - minimum - 2
    owner = np.repeat(np.arange(len(sizes)), counts)
    offsets = np.arange(len(owner)) - np.repeat(counts.cumsum() - counts, counts)
    targets = starts[owner] + minimum + offsets
    assert np.all(targets < ends[owner] - 2)

    def build(user_starts, indices):
        n = len(indices)
        rows = np.zeros((n, width + 1), dtype=np.int32)
        rows[:, -1] = items[indices]
        for lo in range(0, n, 8192):
            region = slice(lo, lo + 8192)
            stop = indices[region, None]
            start = np.maximum(user_starts[region, None], stop - width)
            base = start if right_pad else stop - width
            ix = base + np.arange(width)
            valid = (ix >= start) & (ix < stop)
            rows[region, :-1] = np.where(valid, items[np.where(valid, ix, 0)], 0)
        return rows

    return {"train": build(starts[owner], targets),
            "val": build(starts, ends - 2), "test": build(starts, ends - 1)}


class Catalog:
    """Both backbones use the same raw 4 x 256 codes with their own vocabulary offsets."""
    n_digit = 4
    codebook_size = 256
    vocab_size = 1027
    ignored_label = -100
    padding_token = pad_token = 0
    bos_token = 1

    def __init__(self, codes, decoder):
        self.n_items = len(codes) + 1
        self.sid_offset = 3 if decoder else 1
        self.eos_token = 2 if decoder else 1025
        self.mask_token = -1 if decoder else 1026
        self.item2id = {i: i for i in range(1, self.n_items)}
        self.item2tokens = {}
        self.reverse = {}
        offsets = self.sid_offset + np.arange(4) * 256
        for i, raw in enumerate(codes, 1):
            self.item2tokens[i] = (raw + offsets).tolist()
            self.reverse[tuple(raw.tolist())] = i

    def codebooks_to_item_id(self, codes):
        return self.reverse.get(tuple(codes))
