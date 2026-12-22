"""Fast protocol checks, independent of full training or Slurm."""
import numpy as np
import torch

from backbones.decoding_constraints import SIDStateConstraint
from data import Catalog, load_arrays, windows
from engine import make_batch, metric_sums
from protocol import build_model, DATASETS, TASKS, settings


def check_windows():
    assert len(TASKS) == len({t.name for t in TASKS}) == 58
    for name in DATASETS:
        data = load_arrays(name)
        ends = data["lengths"].cumsum()
        tasks = [t for t in TASKS if t.dataset == name and t.sid == "opq"]
        assert len(tasks) == 8
        signatures = {(settings(t, 2026)["history"], settings(t, 2026)["min_history"])
                      for t in tasks}
        assert len(signatures) == 1
        width, minimum = signatures.pop()
        split = windows(name, width, minimum, True)
        offsets = np.cumsum(data["lengths"] - minimum - 2)
        for i in (0, 1, int(data["lengths"].argmax()), len(ends) - 1):
            seq = data["items"][ends[i] - data["lengths"][i]:ends[i]]
            rows = split["train"][offsets[i-1] if i else 0:offsets[i]]
            assert len(rows) == len(seq) - minimum - 2
            for j, row in enumerate([*rows, split["val"][i], split["test"][i]], minimum):
                history = seq[max(j - width, 0):j]
                assert np.array_equal(row[:len(history)], history)
                assert not row[len(history):-1].any() and row[-1] == seq[j]
        print(name, len(split["train"]), "sliding windows OK")


def check_catalog():
    catalog = Catalog(load_arrays("beauty")["parallel_vae"], False)
    lookup = SIDStateConstraint(catalog.item2tokens, catalog.mask_token)
    codes = np.asarray(list(catalog.item2tokens.values()))
    states, positions, expected = [], [], []
    for subset in range(15):
        known = (subset & (1 << np.arange(4))) != 0
        sid = codes[subset * 517]
        matches = codes[(codes[:, known] == sid[known]).all(axis=1)]
        for position in np.flatnonzero(~known):
            states.append(np.where(known, sid, catalog.mask_token))
            positions.append(position)
            expected.append(set(matches[:, position]))
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        allowed = lookup.allowed_mask(torch.as_tensor(np.array(states), device=device),
                                      torch.tensor(positions, device=device), catalog.vocab_size)
        assert [set(np.flatnonzero(row)) for row in allowed.cpu().numpy()] == expected
        print(device, "all 32 SID position patterns match a direct catalog scan")


def check_maskgr():
    catalog = Catalog(load_arrays("beauty")["parallel_vae"], False)
    rows = torch.as_tensor(windows("beauty", 20, 1, False)["train"][:8], dtype=torch.long)
    batch = make_batch(rows, None, False, True)
    for flag in (0, 1):
        task = TASKS[18 + flag]
        model = build_model(task, settings(task, 2026), catalog, torch.device("cpu"))
        sampler = model.sample_masked_sequence

        def force_mask(clean, eligible):
            noisy, mask, time = sampler(clean, eligible, torch.ones(len(clean)))
            assert torch.equal(mask[:, -4:], torch.ones_like(mask[:, -4:]))
            assert torch.equal(mask[:, :-4], clean[:, :-4].ne(0) & bool(flag))
            return noisy, mask, time

        model.sample_masked_sequence = force_mask
        with torch.no_grad():
            output = model(batch)
        assert torch.isfinite(output.loss) and (output.his_mask_loss.item() > 0) == bool(flag)
    print("MaskGR history masks and loss switch together")


def check_metrics():
    pred = torch.zeros(4, 10, 4, dtype=torch.long)
    pred[0, :2] = pred[1, 4] = pred[2, 9] = 1
    sums = metric_sums(pred, torch.ones(4, 4, dtype=torch.long))
    n5 = 1 + 1 / np.log2(6)
    assert np.allclose(sums.numpy(), [2, 3, n5, n5 + 1 / np.log2(11)])
    print("Recall and NDCG OK at 1, 5, 10, duplicate and miss")


if __name__ == "__main__":
    check_windows()
    check_catalog()
    check_maskgr()
    check_metrics()
