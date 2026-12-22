"""Export integer-only model inputs from the audited four-dataset suite."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DATASETS = {
    "beauty": "AmazonReviews2014/Beauty",
    "sports": "AmazonReviews2014/Sports_and_Outdoors",
    "toys": "AmazonReviews2014/Toys_and_Games",
    "microlens50k": "MicroLens50K",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(source, output):
    audit = json.loads((source / "sid_audit.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, category in DATASETS.items():
        processed = source / "cache" / category / "processed"
        sequences = processed / "all_item_seqs.json"
        catalog = processed / "id_mapping.json"
        items = json.loads(catalog.read_text(encoding="utf-8"))["id2item"][1:]
        ids = {item: i for i, item in enumerate(items, 1)}
        users = json.loads(sequences.read_text(encoding="utf-8")).values()
        if len(ids) != len(items) or len(ids) > 65535 or min(map(len, users)) < 4:
            raise ValueError(f"Invalid catalog or sequences in {name}")
        arrays = {
            "lengths": np.asarray(list(map(len, users)), dtype=np.int32),
            "items": np.fromiter((ids[item] for seq in users for item in seq), dtype=np.uint16),
        }
        info = dict(users=len(users), items=len(items), interactions=len(arrays["items"]))
        for family in ("parallel_vae", "opq"):
            key = f"{name}/{family}"
            path = source / "sid_artifacts" / key / "zcr.json"
            ref = audit[key]
            for file in (sequences, catalog):
                if sha(file) != ref["processed_sha256"][file.name]:
                    raise ValueError(f"Cache mismatch: {file}")
            if sha(path) != ref["sha256"]:
                raise ValueError(f"Mapping mismatch: {path}")
            mapping = json.loads(path.read_text(encoding="utf-8"))
            codes = np.asarray([mapping[item] for item in items])
            if (set(mapping) != set(ids) or codes.shape != (len(items), 4)
                    or codes.dtype.kind not in "iu" or codes.min() < 0 or codes.max() > 255
                    or len(np.unique(codes, axis=0)) != len(items)):
                raise ValueError(f"Invalid ZCR mapping: {key}")
            arrays[family] = codes.astype(np.uint8)
            info[family + "_sha256"] = ref["sha256"]
        output_path = output / f"{name}.npz"
        np.savez_compressed(output_path, **arrays)
        info["file_sha256"] = sha(output_path)
        manifest[name] = info
        print(name, info["users"], info["items"], info["interactions"])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.source, args.output)
