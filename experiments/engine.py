"""Single-device training with validation-only checkpoint selection."""
import json
import math
from pathlib import Path

import torch
from filelock import FileLock
from transformers import get_cosine_schedule_with_warmup

from data import Catalog, load_arrays, windows
from protocol import build_model, settings


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_weights(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def make_batch(rows, codes, decoder, training):
    history, label = rows[:, :-1], rows[:, -1]
    if decoder:
        batch = {"history_sid": codes[history], "history_mask": history.ne(0)}
        if training:
            target = codes[label]
            batch.update(decoder_input_ids=target, decoder_labels=target)
    else:
        batch = {"input_ids": history}
        if training:
            batch["labels"] = label[:, None]
    return batch


def metric_sums(pred, gold):
    """Single target per query. Only the first exact match receives credit."""
    if pred.shape != (len(gold), 10, 4):
        raise ValueError(f"Expected [B,10,4], got {pred.shape}")
    hits = pred.eq(gold[:, None]).all(-1)
    rank = hits.long().argmax(1) + 1
    valid = hits.any(1)
    discount = torch.log2(rank.double() + 1).reciprocal()
    top5 = valid & rank.le(5)
    return torch.stack([top5.sum(), valid.sum(), (top5 * discount).sum(),
                        (valid * discount).sum()])


@torch.inference_mode()
def evaluate(model, rows, codes, decoder, split, batch_size):
    model.eval()
    model.config["current_split"] = split
    sums = torch.zeros(4, dtype=torch.float64, device=codes.device)
    for block in rows.split(batch_size):
        batch = make_batch(block, codes, decoder, training=False)
        batch["split"] = split
        pred = model.generate(batch, n_return_sequences=10)
        if not decoder:
            pred = pred - (1 + 256 * torch.arange(4, device=codes.device))
        sums += metric_sums(pred, codes[block[:, -1]])
    r5, r10, n5, n10 = (sums / len(rows)).tolist()
    return {"recall@5": r5, "recall@10": r10, "ndcg@5": n5, "ndcg@10": n10,
            "weighted_score": 0.8 * n10 + 0.2 * r10}


def training_epoch(model, rows, codes, decoder, cfg, optimizer, scheduler, step, total):
    model.train()
    model.config["current_split"] = "train"
    # Keep example order independent of masking, dropout and validation RNG.
    order = torch.Generator(device=rows.device).manual_seed(cfg["seed"] + step)
    perm = torch.randperm(len(rows), generator=order, device=rows.device)
    total_loss = torch.zeros((), device=codes.device)
    for ids in perm.split(cfg["effective_batch"]):
        optimizer.zero_grad(set_to_none=True)
        if hasattr(model, "set_train_progress"):
            model.set_train_progress(step, total)
        for part in ids.split(cfg["micro_batch"]):
            batch = make_batch(rows[part], codes, decoder, training=True)
            loss = model(batch).loss
            (loss * (len(part) / len(ids))).backward()
            total_loss += loss.detach() * len(part)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
    return step, (total_loss / len(rows)).item()


def train(task, args):
    cfg = settings(task, args.seed)
    if args.smoke:
        # Keep the actual network, SID catalog, decoding and checkpoint path.
        cfg.update(epochs=2, first_validation=1, effective_batch=8, warmup_steps=0)
    cfg.update(micro_batch=min(args.micro_batch, cfg["effective_batch"]),
               val_batch=args.val_batch, eval_batch=args.eval_batch, smoke=args.smoke)
    if cfg["effective_batch"] % cfg["micro_batch"]:
        raise ValueError("micro-batch must divide the effective batch")
    work = Path(args.output) / ("smoke" if args.smoke else "full") / f"seed{args.seed}" / task.name
    work.mkdir(parents=True, exist_ok=True)
    with FileLock(work / "train.lock", timeout=0):
        run_locked(task, args, cfg, work)


def run_locked(task, args, cfg, work):
    device = torch.device(args.device)
    decoder = task.sid == "opq"
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the PyTorch installation or select --device cpu.")
    torch.manual_seed(args.seed)
    raw = load_arrays(task.dataset)[task.sid]
    catalog = Catalog(raw, decoder)
    splits = windows(task.dataset, cfg["history"], cfg["min_history"], decoder)
    if args.smoke:
        splits = {s: a[:8 if s == "train" else 2] for s, a in splits.items()}
    rows = {s: torch.as_tensor(a, dtype=torch.long, device=device) for s, a in splits.items()}
    codes = torch.full((catalog.n_items, 4), -1, device=device, dtype=torch.long)
    codes[1:] = torch.as_tensor(raw, dtype=torch.long, device=device)
    cfg["samples"] = {s: len(a) for s, a in rows.items()}
    per_epoch = math.ceil(len(rows["train"]) / cfg["effective_batch"])
    total = per_epoch * cfg["epochs"]
    if cfg["warmup_steps"] is None:
        cfg["warmup_steps"] = int(total * cfg["warmup_fraction"])
    meta = work / "config.json"
    if not args.smoke and meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != cfg:
        raise RuntimeError(f"Configuration changed. Choose a separate --output directory: {work}")
    save_json(meta, cfg)
    if (work / "result.json").is_file() and not args.smoke:
        print(f"[complete] {task.name}", flush=True)
        return
    model = build_model(task, cfg, catalog, device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not decoder:
        # LLaDA uses both token and item positional embeddings.
        expected = 4749312 + 5 * 256 * (cfg["history"] - 20)
        if count != expected:
            raise ValueError(f"Unexpected trainable parameter count {count} vs {expected}")
    print(f"[start] {task.name} params={count} samples={cfg['samples']}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg["warmup_steps"], total)
    best, last = work / "best.pth", work / "last.pth"
    best_ws, best_epoch, start, step = -1., 0, 0, 0
    nested = getattr(model, "_random_nested_generator", None)
    if last.exists() and not args.smoke:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start, step = saved["epoch"], saved["step"]
        best_epoch, best_ws = saved["best_epoch"], saved["best_ws"]
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        if nested is not None:
            nested.set_state(saved["nested_rng"])
        del saved
        print(f"[resume] epoch={start} step={step}", flush=True)
    for epoch in range(start + 1, cfg["epochs"] + 1):
        step, loss = training_epoch(model, rows["train"], codes, decoder, cfg,
                                    optimizer, scheduler, step, total)
        log = {"epoch": epoch, "step": step, "train_loss": loss}
        if epoch >= cfg["first_validation"]:
            val = evaluate(model, rows["val"], codes, decoder, "val", cfg["val_batch"])
            log["val"] = val
            if val["weighted_score"] > best_ws:
                best_epoch, best_ws = epoch, val["weighted_score"]
                save_weights(best, {"model": model.state_dict(), "epoch": epoch, "val_ws": best_ws})
        log["best_epoch"] = best_epoch
        save_json(work / f"epoch_{epoch:03d}.json", log)
        print(json.dumps(log), flush=True)
        if not args.smoke:
            save_weights(last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scheduler=scheduler.state_dict(), epoch=epoch, step=step,
                                    best_epoch=best_epoch, best_ws=best_ws, rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                                    nested_rng=nested.get_state() if nested is not None else None))
    selected = torch.load(best, map_location="cpu", weights_only=True)
    if selected["epoch"] != best_epoch or selected["val_ws"] != best_ws or step != total:
        raise RuntimeError("Checkpoint selection or optimizer step count is inconsistent")
    model.load_state_dict(selected["model"])
    scores = evaluate(model, rows["test"], codes, decoder, "test", cfg["eval_batch"])
    result = dict(**cfg, parameters=count, best_epoch=best_epoch, val_ws=best_ws,
                  optimizer_steps=step, test=scores)
    save_json(work / "result.json", result)
    print(f"[{'smoke' if args.smoke else 'test'}] {task.name} epoch={best_epoch} {scores}",
          flush=True)
