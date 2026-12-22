"""List, check, train and collect the fixed SID experiments."""
import argparse
import csv
import json
import os
from pathlib import Path

from data import load_arrays, windows
from protocol import TASKS, settings


def select(spec):
    if spec == "all":
        return list(range(len(TASKS)))
    ids = []
    for group in spec.split(","):
        bounds = group.split("-")
        if len(bounds) > 2 or not all(v.isdecimal() for v in bounds):
            raise argparse.ArgumentTypeError("Use all, 0, 0-17 or 0,5,8-12")
        first, last = int(bounds[0]), int(bounds[-1])
        if not 0 <= first <= last < len(TASKS):
            raise argparse.ArgumentTypeError(f"Expected an ordered range in 0..{len(TASKS)-1}")
        ids.extend(range(first, last + 1))
    return list(dict.fromkeys(ids))


def audit(task, cfg):
    data = load_arrays(task.dataset)
    splits = windows(task.dataset, cfg["history"], cfg["min_history"], task.sid == "opq")
    ends = data["lengths"].cumsum()
    if (len(splits["train"]) != len(data["items"]) - (cfg["min_history"] + 2) * len(ends)
            or not (splits["val"][:, -1] == data["items"][ends - 2]).all()
            or not (splits["test"][:, -1] == data["items"][ends - 1]).all()):
        raise ValueError(f"Leave-one-out verification failed for {task.name}")
    return "/".join(str(len(x)) for x in splits.values())


def summarize(args):
    base = args.output / "full" / f"seed{args.seed}"
    rows = []
    missing = []
    for i in args.tasks:
        task = TASKS[i]
        result = base / task.name / "result.json"
        if not result.is_file():
            missing.append(i)
            continue
        row = json.loads(result.read_text(encoding="utf-8"))
        if (row["smoke"] or row["epochs"] != 150 or not 20 <= row["best_epoch"] <= 150
                or row["method"] != task.method or row["dataset"] != task.dataset
                or row["history_weight"] != task.weight or row["seed"] != args.seed
                or row["input_sha256"] != settings(task, args.seed)["input_sha256"]):
            raise ValueError(f"Wrong protocol in {result}")
        fields = ("dataset", "method", "sid", "history_weight", "seed", "best_epoch",
                  "val_ws", "parameters", "optimizer_steps", "sid_sha256")
        rows.append(dict(task=i, **{k: row[k] for k in fields}, **row["test"]))
    print(f"Completed {len(rows)}/{len(args.tasks)}. Missing task IDs: {missing}")
    if rows:
        csv_path = base / ("summary.csv" if len(args.tasks) == len(TASKS) else "subset.csv")
        tmp = csv_path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(csv_path)
        print(csv_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "smoke", "train", "summary"])
    parser.add_argument("--tasks", type=select, default="all")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--micro-batch", type=int, default=64)
    parser.add_argument("--val-batch", type=int, default=16)
    parser.add_argument("--eval-batch", type=int, default=2)
    args = parser.parse_args()
    if min(args.micro_batch, args.val_batch, args.eval_batch) < 1:
        parser.error("Batch sizes must be positive.")
    if args.action == "summary":
        summarize(args)
        return
    if args.action == "plan":
        print("ID  experiment                           SID            train/val/test")
        for i in args.tasks:
            task = TASKS[i]
            counts = audit(task, settings(task, args.seed))
            print(f"{i:02d}  {task.name:36} {task.sid:14} {counts}")
        print(f"{len(args.tasks)} tasks. 150 epochs, validation every epoch from 20 to 150.")
        return
    from engine import train
    args.smoke = args.action == "smoke"
    for i in args.tasks:
        print(f"[task {i}] {TASKS[i].name}", flush=True)
        train(TASKS[i], args)


if __name__ == "__main__":
    main()
