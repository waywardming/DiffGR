from __future__ import annotations

import csv
import hashlib
import os
import random
from collections import OrderedDict, defaultdict
from logging import getLogger

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler

from genrec.models.shared.evaluator import FairItemEvaluator
from genrec.models.shared.optimizer import build_optimizer_param_groups
from genrec.utils import config_for_log, get_file_name, get_total_steps, log


class FairTrainer:
    """The shared optimizer, schedule, early-stop, and evaluation protocol."""

    def __init__(self, config: dict, model, tokenizer) -> None:
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.accelerator = config["accelerator"]
        self.evaluator = FairItemEvaluator(config, tokenizer)
        self.logger = getLogger()
        run_name = str(config.get("run_id", "fair_run"))
        seed = int(config.get("rand_seed", 0))
        self.saved_model_ckpt = os.path.join(
            config["ckpt_dir"],
            str(config["dataset"]),
            str(config["model"]),
            f"{run_name}_seed{seed}",
            "best.pth",
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)
        self.difficulty_diagnostics_path = os.path.join(
            os.path.dirname(self.saved_model_ckpt),
            "difficulty_diagnostics.csv",
        )
        self._difficulty_baseline = None
        self._difficulty_baseline_sha256 = None

    def fit(self, train_dataloader, val_dataloader):
        optimizer = AdamW(
            build_optimizer_param_groups(self.model, self.config),
            lr=float(self.config["lr"]),
            weight_decay=float(self.config["weight_decay"]),
        )
        accumulation = int(self.config.get("gradient_accumulation_steps", 1))
        if self.config.get("steps") is None:
            steps_per_epoch = int(np.ceil(len(train_dataloader) / accumulation))
            total_steps = steps_per_epoch * int(self.config["epochs"])
        else:
            total_steps = int(get_total_steps(self.config, train_dataloader))
        if total_steps <= 0:
            raise ValueError("training requires at least one optimizer step")
        scheduler = get_scheduler(
            name=str(self.config.get("scheduler", "cosine")),
            optimizer=optimizer,
            num_warmup_steps=int(self.config["warmup_steps"]),
            num_training_steps=total_steps,
        )
        (
            self.model,
            optimizer,
            train_dataloader,
            val_dataloader,
            scheduler,
        ) = self.accelerator.prepare(
            self.model,
            optimizer,
            train_dataloader,
            val_dataloader,
            scheduler,
        )
        self.accelerator.init_trackers(
            project_name=get_file_name(self.config, suffix=""),
            config=config_for_log(self.config),
        )

        model_name = str(self.config.get("model"))
        difficulty_diagnostics = (
            bool(self.config.get("diffgrm_difficulty_diagnostics", False))
            and model_name == "DIFF_GRM"
        ) or (
            bool(self.config.get("tiger_difficulty_diagnostics", False))
            and model_name == "TIGER"
        )
        difficulty_interval = max(
            1,
            int(
                self.config.get(
                    "tiger_difficulty_stats_interval"
                    if model_name == "TIGER"
                    else "diffgrm_difficulty_stats_interval",
                    1,
                )
            ),
        )
        if difficulty_diagnostics:
            # The diagnostic validation iterator can consume DataLoader/torch
            # RNG state. Restore every RNG stream so enabling diagnostics does
            # not change the subsequent shuffled training batches.
            rng_state = self._capture_rng_state()
            try:
                baseline_log, baseline_message, baseline_rows = (
                    self._initialize_fixed_difficulty(val_dataloader)
                )
            finally:
                self._restore_rng_state(rng_state)
            self.accelerator.log(baseline_log, step=0)
            self.log(
                f"[Epoch 0] {model_name} fixed-difficulty baseline "
                f"{baseline_message}"
            )
            self._write_difficulty_rows(0, baseline_rows, overwrite=True)

        configured_epochs = int(self.config["epochs"])
        optimizer_steps_per_epoch = int(
            np.ceil(len(train_dataloader) / accumulation)
        )
        epochs_for_steps = int(
            np.ceil(total_steps / max(optimizer_steps_per_epoch, 1))
        )
        n_epochs = min(configured_epochs, epochs_for_steps)
        eval_start = int(self.config.get("eval_start_epoch", 1))
        eval_interval = int(self.config.get("eval_interval", 1))
        patience_config = self.config.get("patience", 10)
        patience = None if patience_config is None else int(patience_config)
        if eval_start < 1:
            raise ValueError("eval_start_epoch must be at least 1")
        if eval_interval < 1:
            raise ValueError("eval_interval must be at least 1")
        if patience is not None and patience < 1:
            raise ValueError("patience must be at least 1 or None")
        min_delta = float(self.config.get("min_delta", 0.0))
        best_score = -float("inf")
        best_epoch = 0
        stale_evaluations = 0
        global_step = 0

        for epoch in range(n_epochs):
            self.model.train()
            epoch_confidence_stats = None
            epoch_ddm_random_stats = None
            epoch_msp_single_stats = None
            epoch_tiger_msp_stats = None
            epoch_tiger_empirical_msp_loss_stats = None
            epoch_model = self.accelerator.unwrap_model(self.model)
            epoch_hook = getattr(epoch_model, "on_train_epoch_start", None)
            if callable(epoch_hook):
                schedule_message = epoch_hook(epoch)
                if schedule_message:
                    self.log(schedule_message)
            total_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            progress = tqdm(
                train_dataloader,
                disable=not self.accelerator.is_local_main_process,
                desc=f"Train {self.config['model']} epoch {epoch + 1}",
            )
            for batch in progress:
                with self.accelerator.accumulate(self.model):
                    progress_model = self.accelerator.unwrap_model(self.model)
                    progress_hook = getattr(
                        progress_model, "set_train_progress", None
                    )
                    if callable(progress_hook):
                        progress_hook(global_step, total_steps)
                    output = self.model(batch)
                    batch_confidence_stats = getattr(
                        output, "training_confidence_stats", None
                    )
                    if batch_confidence_stats is not None:
                        if epoch_confidence_stats is None:
                            epoch_confidence_stats = {
                                key: value.detach().clone()
                                for key, value in batch_confidence_stats.items()
                            }
                        else:
                            for key, value in batch_confidence_stats.items():
                                epoch_confidence_stats[key].add_(value.detach())
                    batch_ddm_random_stats = getattr(
                        output, "ddm_random_stats", None
                    )
                    if batch_ddm_random_stats is not None:
                        if epoch_ddm_random_stats is None:
                            epoch_ddm_random_stats = {
                                key: value.detach().clone()
                                for key, value in batch_ddm_random_stats.items()
                            }
                        else:
                            for key, value in batch_ddm_random_stats.items():
                                epoch_ddm_random_stats[key].add_(value.detach())
                    batch_msp_single_stats = getattr(
                        output, "msp_single_stats", None
                    )
                    if batch_msp_single_stats is not None:
                        if epoch_msp_single_stats is None:
                            epoch_msp_single_stats = {
                                key: value.detach().clone()
                                for key, value in batch_msp_single_stats.items()
                            }
                        else:
                            for key, value in batch_msp_single_stats.items():
                                epoch_msp_single_stats[key].add_(value.detach())
                    batch_tiger_msp_stats = getattr(
                        output, "tiger_msp_stats", None
                    )
                    if batch_tiger_msp_stats is not None:
                        if epoch_tiger_msp_stats is None:
                            epoch_tiger_msp_stats = {
                                key: value.detach().clone()
                                for key, value in batch_tiger_msp_stats.items()
                            }
                        else:
                            for key, value in batch_tiger_msp_stats.items():
                                epoch_tiger_msp_stats[key].add_(value.detach())
                    batch_tiger_empirical_msp_loss_stats = getattr(
                        output, "tiger_empirical_msp_loss_stats", None
                    )
                    if batch_tiger_empirical_msp_loss_stats is not None:
                        if epoch_tiger_empirical_msp_loss_stats is None:
                            epoch_tiger_empirical_msp_loss_stats = {
                                key: value.detach().clone()
                                for key, value in batch_tiger_empirical_msp_loss_stats.items()
                            }
                        else:
                            for key, value in batch_tiger_empirical_msp_loss_stats.items():
                                epoch_tiger_empirical_msp_loss_stats[key].add_(
                                    value.detach()
                                )
                    self.accelerator.backward(output.loss)
                    if (
                        self.accelerator.sync_gradients
                        and self.config.get("max_grad_norm") is not None
                    ):
                        clip_grad_norm_(
                            self.model.parameters(), self.config["max_grad_norm"]
                        )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                total_loss += float(output.loss.detach())
                if self.accelerator.sync_gradients:
                    global_step += 1
                if global_step >= total_steps:
                    break

            mean_loss = total_loss / max(len(train_dataloader), 1)
            learning_rates = scheduler.get_last_lr()
            train_log = {"train/loss": mean_loss, "train/lr": learning_rates[0]}
            if len(learning_rates) > 1:
                train_log["train/encoder_lr"] = learning_rates[0]
                train_log["train/decoder_lr"] = learning_rates[1]
            tiger_weighting = str(
                self.config.get("tiger_loss_weighting", "none")
            ).lower()
            if tiger_weighting in {
                "diffgrm_transfer_ar",
                "diffgrm_transfer_ar_random",
                "mdgr_transfer_ar",
                "mdgr_transfer_ar_random",
            }:
                transfer_weight = float(
                    epoch_model.transfer_auxiliary_weight()
                )
                train_log["train/transfer_aux_weight"] = transfer_weight
                self.log(
                    f"[Epoch {epoch + 1}] TIGER AR-transfer "
                    f"mode={tiger_weighting}; auxiliary_weight="
                    f"{transfer_weight:.6f}"
                )
            tiger_msp_interval = max(
                1, int(self.config.get("tiger_msp_stats_interval", 1))
            )
            if (
                epoch_tiger_msp_stats is not None
                and (epoch + 1) % tiger_msp_interval == 0
            ):
                msp_log, msp_message = self._summarize_tiger_msp_stats(
                    epoch_tiger_msp_stats
                )
                train_log.update(msp_log)
                self.log(
                    f"[Epoch {epoch + 1}] TIGER training-confidence "
                    f"{msp_message}"
                )
            if epoch_tiger_empirical_msp_loss_stats is not None:
                empirical_log, empirical_message = (
                    self._summarize_tiger_empirical_msp_loss_stats(
                        epoch_tiger_empirical_msp_loss_stats
                    )
                )
                train_log.update(empirical_log)
                self.log(
                    f"[Epoch {epoch + 1}] TIGER empirical-MSP-loss "
                    f"{empirical_message}"
                )
            stats_interval = max(
                1, int(self.config.get("diffgrm_training_stats_interval", 1))
            )
            if (
                epoch_ddm_random_stats is not None
                and (epoch + 1) % stats_interval == 0
            ):
                sample_count = float(
                    epoch_ddm_random_stats["sample_count"].item()
                )
                total_masks = float(
                    epoch_ddm_random_stats["masked_count_sum"].item()
                )
                mean_tau = float(
                    epoch_ddm_random_stats["tau_sum"].item()
                ) / max(sample_count, 1.0)
                mean_masks = total_masks / max(sample_count, 1.0)
                position_shares = (
                    epoch_ddm_random_stats["position_mask_count"].float()
                    / max(total_masks, 1.0)
                )
                histogram = epoch_ddm_random_stats[
                    "mask_count_histogram"
                ].float()
                histogram = histogram / histogram.sum().clamp_min(1.0)
                share_text = "/".join(
                    f"{float(value):.4f}" for value in position_shares
                )
                histogram_text = "/".join(
                    f"{float(value):.4f}" for value in histogram
                )
                train_log["train/ddm_mean_tau"] = mean_tau
                train_log["train/ddm_mean_masked_positions"] = mean_masks
                self.log(
                    f"[Epoch {epoch + 1}] DIFF_GRM DDM-random "
                    f"mean_tau={mean_tau:.4f}; "
                    f"mean_masked_positions={mean_masks:.4f}; "
                    f"position_mask_share={share_text}; "
                    f"mask_count_distribution={histogram_text}"
                )
            if (
                epoch_msp_single_stats is not None
                and (epoch + 1) % stats_interval == 0
            ):
                sample_count = float(
                    epoch_msp_single_stats["sample_count"].item()
                )
                mean_tau = float(
                    epoch_msp_single_stats["tau_sum"].item()
                ) / max(sample_count, 1.0)
                mean_masks = float(
                    epoch_msp_single_stats["masked_count_sum"].item()
                ) / max(sample_count, 1.0)
                histogram = epoch_msp_single_stats[
                    "mask_count_histogram"
                ].float()
                histogram = histogram / histogram.sum().clamp_min(1.0)
                histogram_text = "/".join(
                    f"{float(value):.4f}" for value in histogram
                )
                self.log(
                    f"[Epoch {epoch + 1}] DIFF_GRM MSP-single "
                    f"mean_tau={mean_tau:.4f}; "
                    f"mean_masked_positions={mean_masks:.4f}; "
                    f"mask_count_distribution={histogram_text}"
                )
            if (
                epoch_confidence_stats is not None
                and (epoch + 1) % stats_interval == 0
            ):
                stats_log, stats_message = self._summarize_confidence_stats(
                    epoch_confidence_stats
                )
                train_log.update(stats_log)
                self.log(
                    f"[Epoch {epoch + 1}] DIFF_GRM training-confidence "
                    f"{stats_message}"
                )
            if (
                difficulty_diagnostics
                and (epoch + 1) % difficulty_interval == 0
            ):
                difficulty_log, difficulty_message, difficulty_rows = (
                    self._evaluate_fixed_difficulty(val_dataloader)
                )
                train_log.update(difficulty_log)
                self.log(
                    f"[Epoch {epoch + 1}] {model_name} fixed-difficulty "
                    f"{difficulty_message}"
                )
                self._write_difficulty_rows(epoch + 1, difficulty_rows)
            self.accelerator.log(train_log, step=epoch + 1)
            self.log(f"[Epoch {epoch + 1}] train_loss={mean_loss:.6f}")

            should_evaluate = (
                epoch + 1 >= eval_start
                and (epoch + 1 - eval_start) % eval_interval == 0
            )
            if should_evaluate:
                metrics = self.evaluate(val_dataloader, split="val")
                score = float(metrics[self.config["val_metric"]])
                self.log(f"[Epoch {epoch + 1}] val={dict(metrics)}")
                selection_model = self.accelerator.unwrap_model(self.model)
                eligibility_hook = getattr(
                    selection_model, "validation_checkpoint_eligible", None
                )
                checkpoint_eligible = (
                    bool(eligibility_hook()) if callable(eligibility_hook) else True
                )
                improved = checkpoint_eligible and score > best_score + min_delta
                if not checkpoint_eligible:
                    self.log(
                        f"[Epoch {epoch + 1}] validation is warmup-only; "
                        "checkpoint selection and early stopping are deferred"
                    )
                elif improved:
                    best_score = score
                    best_epoch = epoch + 1
                    stale_evaluations = 0
                    self.accelerator.wait_for_everyone()
                    if self.accelerator.is_main_process:
                        model = self.accelerator.unwrap_model(self.model)
                        torch.save(model.state_dict(), self.saved_model_ckpt)
                else:
                    stale_evaluations += 1
                if (
                    checkpoint_eligible
                    and patience is not None
                    and stale_evaluations >= patience
                ):
                    break
            if global_step >= total_steps:
                break

        self.accelerator.wait_for_everyone()
        if best_epoch == 0:
            raise RuntimeError("no checkpoint was selected; check eval_start_epoch")
        return best_epoch, best_score

    @staticmethod
    def _capture_rng_state() -> dict[str, object]:
        state: dict[str, object] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def _restore_rng_state(state: dict[str, object]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])

    @staticmethod
    def _fixed_difficulty_token_metrics(
        logits: torch.Tensor,
        labels: torch.Tensor,
        confidence: torch.Tensor,
        *,
        topk: int = 5,
    ) -> dict[str, torch.Tensor]:
        """Return target-aware token metrics without label smoothing."""
        if logits.ndim != 3:
            raise ValueError("difficulty logits must have shape [B, L, K]")
        if labels.shape != logits.shape[:2]:
            raise ValueError("difficulty labels must match logits [B, L]")
        if confidence.shape != labels.shape:
            raise ValueError("difficulty confidence must match labels [B, L]")
        if topk < 1:
            raise ValueError("difficulty topk must be positive")

        logits_fp32 = logits.detach().float()
        labels = labels.detach().long()
        target_logits = logits_fp32.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        target_log_probability = F.log_softmax(logits_fp32, dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        target_rank = 1 + (logits_fp32 > target_logits.unsqueeze(-1)).sum(dim=-1)
        effective_topk = min(int(topk), logits.size(-1))
        return {
            "labels": labels,
            "guide_confidence": confidence.detach().float(),
            "nll": -target_log_probability,
            "target_probability": target_log_probability.exp(),
            "target_rank": target_rank.float(),
            "top1": target_rank.eq(1).float(),
            "top5": target_rank.le(effective_topk).float(),
            "mrr": target_rank.float().reciprocal(),
        }

    @staticmethod
    def _initial_difficulty_rank(confidence: torch.Tensor) -> torch.Tensor:
        """Assign fixed rank 1 to the least-confident position per sample."""
        order = torch.argsort(confidence, dim=1, descending=False, stable=True)
        ranks = torch.empty_like(order)
        rank_values = (
            torch.arange(1, confidence.size(1) + 1, device=confidence.device)
            .view(1, -1)
            .expand_as(order)
        )
        ranks.scatter_(1, order, rank_values)
        return ranks

    @torch.inference_mode()
    def _collect_fixed_difficulty(
        self,
        dataloader,
        *,
        initialize: bool,
    ) -> dict[str, torch.Tensor]:
        model = self.accelerator.unwrap_model(self.model)
        model_name = str(self.config.get("model"))
        probe_name = (
            "teacher_forced_difficulty_probe"
            if model_name == "TIGER"
            else "all_mask_difficulty_probe"
        )
        probe_fn = getattr(model, probe_name, None)
        if not callable(probe_fn):
            raise TypeError(f"{model_name} must implement {probe_name}")

        model.eval()
        collected = defaultdict(list)
        progress = tqdm(
            dataloader,
            disable=not self.accelerator.is_local_main_process,
            desc=(
                f"Init {model_name} fixed difficulty"
                if initialize
                else f"Eval {model_name} fixed difficulty"
            ),
        )
        metric_keys = (
            "labels",
            "guide_confidence",
            "nll",
            "target_probability",
            "target_rank",
            "top1",
            "top5",
            "mrr",
        )
        topk = int(
            self.config.get(
                "tiger_difficulty_topk"
                if model_name == "TIGER"
                else "diffgrm_difficulty_topk",
                5,
            )
        )
        for batch in progress:
            probe = probe_fn(batch)
            metrics = self._fixed_difficulty_token_metrics(
                probe["logits"],
                probe["labels"],
                probe["confidence"],
                topk=topk,
            )
            if initialize:
                metrics["difficulty_rank"] = self._initial_difficulty_rank(
                    metrics["guide_confidence"]
                )
                batch_keys = metric_keys + ("difficulty_rank",)
            else:
                batch_keys = metric_keys
            gathered = self.accelerator.gather_for_metrics(
                tuple(metrics[key] for key in batch_keys)
            )
            for key, value in zip(batch_keys, gathered):
                collected[key].append(value.detach().cpu())

        model.train()
        if not collected:
            raise ValueError("fixed-difficulty validation loader is empty")
        return {key: torch.cat(values, dim=0) for key, values in collected.items()}

    @staticmethod
    def _difficulty_signature(baseline: dict[str, torch.Tensor]) -> str:
        digest = hashlib.sha256()
        for key in ("labels", "difficulty_rank", "guide_confidence"):
            value = baseline[key].detach().cpu().contiguous().numpy()
            digest.update(key.encode("ascii"))
            digest.update(value.tobytes())
        return digest.hexdigest()

    def _summarize_fixed_difficulty(
        self,
        current: dict[str, torch.Tensor],
    ) -> tuple[dict[str, float], str, list[dict[str, float | int]]]:
        baseline = self._difficulty_baseline
        if baseline is None:
            raise RuntimeError("fixed-difficulty baseline is not initialized")
        if current["labels"].shape != baseline["labels"].shape or not torch.equal(
            current["labels"], baseline["labels"]
        ):
            raise RuntimeError(
                "validation order changed after fixed difficulty was initialized"
            )

        ranks = baseline["difficulty_rank"]
        n_digit = ranks.size(1)
        metric_names = (
            "guide_confidence",
            "nll",
            "target_probability",
            "target_rank",
            "top1",
            "top5",
            "mrr",
        )
        higher_is_better = {
            "guide_confidence",
            "target_probability",
            "top1",
            "top5",
            "mrr",
        }
        hard_nll = current["nll"][ranks.eq(1)]
        easy_nll = current["nll"][ranks.eq(n_digit)]
        hard_is_max_nll = float(
            hard_nll.eq(current["nll"].max(dim=1).values).double().mean()
        )
        pair_concordant = 0
        pair_comparable = 0
        for left in range(n_digit):
            for right in range(left + 1, n_digit):
                confidence_difference = (
                    current["guide_confidence"][:, left]
                    - current["guide_confidence"][:, right]
                )
                nll_difference = (
                    current["nll"][:, left] - current["nll"][:, right]
                )
                comparable = confidence_difference.ne(0) & nll_difference.ne(0)
                pair_comparable += int(comparable.sum())
                pair_concordant += int(
                    (
                        confidence_difference[comparable]
                        * nll_difference[comparable]
                    ).lt(0).sum()
                )
        msp_nll_pair_concordance = (
            pair_concordant / pair_comparable
            if pair_comparable > 0
            else 0.0
        )
        hard_minus_easy_nll = float(
            (hard_nll - easy_nll).double().mean()
        )
        log_values = {
            "difficulty/sample_hard_is_max_nll": hard_is_max_nll,
            "difficulty/sample_msp_nll_pair_concordance": (
                msp_nll_pair_concordance
            ),
            "difficulty/sample_hard_minus_easy_nll": hard_minus_easy_nll,
        }
        rows = []
        for rank in range(1, n_digit + 1):
            mask = ranks.eq(rank)
            row: dict[str, float | int] = {
                "difficulty_rank": rank,
                "count": int(mask.sum()),
                "sample_hard_is_max_nll": hard_is_max_nll,
                "sample_msp_nll_pair_concordance": msp_nll_pair_concordance,
                "sample_hard_minus_easy_nll": hard_minus_easy_nll,
            }
            for metric in metric_names:
                current_mean = float(current[metric][mask].double().mean())
                baseline_mean = float(baseline[metric][mask].double().mean())
                if metric in higher_is_better:
                    gain = current_mean - baseline_mean
                else:
                    gain = baseline_mean - current_mean
                row[metric] = current_mean
                row[f"baseline_{metric}"] = baseline_mean
                row[f"{metric}_gain"] = gain
                log_values[f"difficulty/rank_{rank}/{metric}"] = current_mean
                log_values[f"difficulty/rank_{rank}/{metric}_gain"] = gain
            rows.append(row)

        hard = rows[0]
        easy = rows[-1]
        message = (
            f"fixed_initial_rank sha256={self._difficulty_baseline_sha256}; "
            f"hard-r1(nll={hard['nll']:.4f},gain={hard['nll_gain']:+.4f},"
            f"target_rank={hard['target_rank']:.2f},"
            f"rank_gain={hard['target_rank_gain']:+.2f},"
            f"top1={hard['top1']:.4f},top5={hard['top5']:.4f},"
            f"mrr={hard['mrr']:.4f}); "
            f"easy-r{n_digit}(nll={easy['nll']:.4f},"
            f"gain={easy['nll_gain']:+.4f},top1={easy['top1']:.4f})"
        )
        return log_values, message, rows

    def _initialize_fixed_difficulty(
        self, dataloader
    ) -> tuple[dict[str, float], str, list[dict[str, float | int]]]:
        baseline = self._collect_fixed_difficulty(dataloader, initialize=True)
        self._difficulty_baseline = baseline
        self._difficulty_baseline_sha256 = self._difficulty_signature(baseline)
        return self._summarize_fixed_difficulty(baseline)

    def _evaluate_fixed_difficulty(
        self, dataloader
    ) -> tuple[dict[str, float], str, list[dict[str, float | int]]]:
        current = self._collect_fixed_difficulty(dataloader, initialize=False)
        return self._summarize_fixed_difficulty(current)

    def _write_difficulty_rows(
        self,
        epoch: int,
        rows: list[dict[str, float | int]],
        *,
        overwrite: bool = False,
    ) -> None:
        if not self.accelerator.is_main_process:
            return
        fieldnames = [
            "epoch",
            "model",
            "masking_strategy",
            "training_objective",
            "seed",
            "baseline_sha256",
            "difficulty_rank",
            "count",
            "sample_hard_is_max_nll",
            "sample_msp_nll_pair_concordance",
            "sample_hard_minus_easy_nll",
            "guide_confidence",
            "baseline_guide_confidence",
            "guide_confidence_gain",
            "nll",
            "baseline_nll",
            "nll_gain",
            "target_probability",
            "baseline_target_probability",
            "target_probability_gain",
            "target_rank",
            "baseline_target_rank",
            "target_rank_gain",
            "top1",
            "baseline_top1",
            "top1_gain",
            "top5",
            "baseline_top5",
            "top5_gain",
            "mrr",
            "baseline_mrr",
            "mrr_gain",
        ]
        mode = "w" if overwrite else "a"
        with open(
            self.difficulty_diagnostics_path,
            mode,
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if overwrite:
                writer.writeheader()
            for row in rows:
                output = {
                    "epoch": epoch,
                    "model": self.config.get("model"),
                    "masking_strategy": self.config.get("masking_strategy"),
                    "training_objective": self.config.get(
                        "tiger_loss_weighting",
                        self.config.get("masking_strategy"),
                    ),
                    "seed": int(self.config.get("rand_seed", 0)),
                    "baseline_sha256": self._difficulty_baseline_sha256,
                    **row,
                }
                writer.writerow(output)

    def _summarize_tiger_msp_stats(
        self, stats: dict[str, torch.Tensor]
    ) -> tuple[dict[str, float], str]:
        reduced = {}
        reduce_fn = getattr(self.accelerator, "reduce", None)
        for key, value in stats.items():
            value = value.detach()
            if callable(reduce_fn):
                value = reduce_fn(value, reduction="sum")
            reduced[key] = value.cpu().to(torch.float64)

        counts = reduced["msp_count"]
        sums = reduced["msp_sum"]
        square_sums = reduced["msp_square_sum"]
        safe_counts = counts.clamp_min(1.0)
        means = sums / safe_counts
        variances = (square_sums / safe_counts - means.square()).clamp_min(0.0)
        stds = variances.sqrt()

        total_count = counts.sum().clamp_min(1.0)
        overall_mean = sums.sum() / total_count
        overall_variance = (
            square_sums.sum() / total_count - overall_mean.square()
        ).clamp_min(0.0)
        overall_std = overall_variance.sqrt()

        log_values = {
            "tiger_msp/all_mean": float(overall_mean),
            "tiger_msp/all_std": float(overall_std),
        }
        position_messages = []
        for index in range(counts.numel()):
            digit = index + 1
            log_values.update(
                {
                    f"tiger_msp/digit_{digit}_mean": float(means[index]),
                    f"tiger_msp/digit_{digit}_std": float(stds[index]),
                    f"tiger_msp/digit_{digit}_count": float(counts[index]),
                }
            )
            position_messages.append(
                f"d{digit}(mean={float(means[index]):.4f}, "
                f"std={float(stds[index]):.4f}, "
                f"count={float(counts[index]):.0f})"
            )
        message = (
            "metric=msp conditioning=teacher_forced; "
            + ", ".join(position_messages)
            + f"; all(mean={float(overall_mean):.4f}, "
            f"std={float(overall_std):.4f})"
        )
        return log_values, message

    def _summarize_tiger_empirical_msp_loss_stats(
        self, stats: dict[str, torch.Tensor]
    ) -> tuple[dict[str, float], str]:
        reduced = {}
        reduce_fn = getattr(self.accelerator, "reduce", None)
        for key, value in stats.items():
            value = value.detach()
            if callable(reduce_fn):
                value = reduce_fn(value, reduction="sum")
            reduced[key] = value.cpu().to(torch.float64)

        position_effective = reduced["position_effective_weight"]
        rank_effective = reduced["rank_effective_weight"]
        counts = reduced["valid_count"]
        position_shares = position_effective / position_effective.sum().clamp_min(1.0)
        rank_shares = rank_effective / rank_effective.sum().clamp_min(1.0)
        log_values = {}
        position_messages = []
        rank_messages = []
        for index in range(position_shares.numel()):
            digit = index + 1
            rank = index + 1
            log_values[f"tiger_empirical_msp_loss/digit_{digit}_share"] = float(
                position_shares[index]
            )
            log_values[f"tiger_empirical_msp_loss/rank_{rank}_share"] = float(
                rank_shares[index]
            )
            position_messages.append(
                f"d{digit}={float(position_shares[index]):.4f}"
            )
            rank_messages.append(
                f"r{rank}={float(rank_shares[index]):.4f}"
            )
        count_message = "/".join(str(int(value)) for value in counts)
        assignment = str(
            getattr(self, "config", {}).get(
                "tiger_diffgrm_rank_assignment", "hard"
            )
        ).lower()
        assignment_message = (
            "MSP_order=lowest_to_highest"
            if assignment in {"hard", "hard_msp"}
            else f"rank_assignment={assignment}"
        )
        return log_values, (
            assignment_message
            + "; rank_share("
            + ", ".join(rank_messages)
            + "); position_share("
            + ", ".join(position_messages)
            + f"); position_counts={count_message}"
        )

    def _summarize_confidence_stats(
        self, stats: dict[str, torch.Tensor]
    ) -> tuple[dict[str, float], str]:
        reduced = {}
        reduce_fn = getattr(self.accelerator, "reduce", None)
        for key, value in stats.items():
            value = value.detach()
            if callable(reduce_fn):
                value = reduce_fn(value, reduction="sum")
            reduced[key] = value.cpu().to(torch.float64)

        counts = reduced["supervision_count"]
        effective = reduced["effective_weight"]
        confidence = reduced["confidence_sum"] / reduced[
            "confidence_count"
        ].clamp_min(1.0)
        count_share = counts / counts.sum().clamp_min(1.0)
        effective_share = effective / effective.sum().clamp_min(1.0)

        n, sum_x, sum_y, sum_x2, sum_y2, sum_xy = reduced[
            "relation_moments"
        ]
        covariance = n * sum_xy - sum_x * sum_y
        variance_product = (
            (n * sum_x2 - sum_x.square()).clamp_min(0.0)
            * (n * sum_y2 - sum_y.square()).clamp_min(0.0)
        )
        denominator = variance_product.sqrt()
        pearson = (
            float(covariance / denominator)
            if float(denominator) > 0.0
            else 0.0
        )

        log_values = {
            "train_stats/confidence_effective_weight_pearson": pearson,
        }
        position_messages = []
        for index in range(counts.numel()):
            digit = index + 1
            log_values.update(
                {
                    f"train_stats/digit_{digit}_supervision_count": float(
                        counts[index]
                    ),
                    f"train_stats/digit_{digit}_supervision_share": float(
                        count_share[index]
                    ),
                    f"train_stats/digit_{digit}_effective_weight_share": float(
                        effective_share[index]
                    ),
                    f"train_stats/digit_{digit}_mean_confidence": float(
                        confidence[index]
                    ),
                }
            )
            position_messages.append(
                f"d{digit}(count={float(counts[index]):.0f}, "
                f"count_share={float(count_share[index]):.4f}, "
                f"effective_share={float(effective_share[index]):.4f}, "
                f"confidence={float(confidence[index]):.4f})"
            )
        metric = str(self.config.get("guided_conf_metric", "msp"))
        message = (
            f"metric={metric}; "
            + ", ".join(position_messages)
            + f"; pearson(confidence,effective_weight)={pearson:.4f}"
        )
        return log_values, message

    @torch.inference_mode()
    def evaluate(self, dataloader, split: str = "test") -> OrderedDict:
        self.config["current_split"] = split
        self._apply_eval_beam_override(split)
        model = self.accelerator.unwrap_model(self.model)
        model.eval()
        modes = self._resolve_eval_modes(model)
        if len(modes) > 1:
            self.log(
                f"Decode-order evaluation: split={split}, modes={len(modes)} "
                f"({', '.join(modes)})"
            )
        all_results = defaultdict(list)
        save_sample_metrics = bool(
            self.config.get("save_per_sample_eval", False)
        ) and split == "test"
        sample_rows = defaultdict(list)
        progress = tqdm(
            dataloader,
            disable=not self.accelerator.is_local_main_process,
            desc=f"Eval {self.config['model']} {split}",
        )
        for batch in progress:
            labels = batch["labels"]
            targets = batch.get("target_item_id")
            encoder_outputs = None
            if (
                self.config.get("model") in {"DIFF_GRM", "MDGR"}
                and len(modes) > 1
            ):
                encoder_outputs = model.forward(batch, return_loss=False)
            for mode in modes:
                if self.config.get("model") in {"DIFF_GRM", "MDGR"}:
                    preds = model.generate(
                        batch,
                        n_return_sequences=self.evaluator.maxk,
                        mode=mode,
                        encoder_outputs=encoder_outputs,
                    )
                else:
                    preds = model.generate(
                        batch, n_return_sequences=self.evaluator.maxk
                    )

                labels_for_metrics = labels.to(preds.device)
                if targets is not None:
                    targets_for_metrics = targets.to(preds.device)
                    preds_for_metrics, labels_for_metrics, targets_for_metrics = (
                        self.accelerator.gather_for_metrics(
                            (preds, labels_for_metrics, targets_for_metrics)
                        )
                    )
                else:
                    preds_for_metrics, labels_for_metrics = (
                        self.accelerator.gather_for_metrics(
                            (preds, labels_for_metrics)
                        )
                    )
                    targets_for_metrics = None

                suffix = "" if mode == "confidence" else f"_{mode}"
                metrics = self.evaluator.calculate_metrics(
                    preds_for_metrics,
                    labels_for_metrics,
                    targets_for_metrics,
                    suffix=suffix,
                )
                if save_sample_metrics and self.accelerator.is_main_process:
                    labels_cpu = labels_for_metrics.detach().cpu()
                    targets_cpu = (
                        targets_for_metrics.detach().cpu()
                        if targets_for_metrics is not None
                        else None
                    )
                    per_sample_metrics = {
                        key: values.detach().cpu()
                        for key, values in metrics.items()
                        if values.numel() == labels_cpu.size(0)
                    }
                    start = len(sample_rows[mode])
                    for index in range(labels_cpu.size(0)):
                        row = {
                            "sample_index": start + index,
                            "target_item_id": (
                                int(targets_cpu[index])
                                if targets_cpu is not None
                                else ""
                            ),
                        }
                        for digit in range(labels_cpu.size(1)):
                            row[f"target_d{digit + 1}"] = int(
                                labels_cpu[index, digit]
                            )
                        for key, values in per_sample_metrics.items():
                            row[key] = float(values[index])
                        sample_rows[mode].append(row)
                for key, values in metrics.items():
                    all_results[key].append(values)

        output = OrderedDict(
            (key, torch.cat(values).mean().item())
            for key, values in all_results.items()
        )
        self._report_decode_order_results(output, modes, split)
        if save_sample_metrics and self.accelerator.is_main_process:
            output_dir = os.path.dirname(self.saved_model_ckpt)
            for mode, rows in sample_rows.items():
                if not rows:
                    continue
                mode_suffix = "" if mode == "confidence" else f"_{mode}"
                path = os.path.join(
                    output_dir, f"test_sample_metrics{mode_suffix}.csv"
                )
                with open(path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                self.log(
                    f"Wrote {len(rows)} per-sample test metrics to {path}"
                )
        model.train()
        return output

    def _resolve_eval_modes(self, model) -> list[str]:
        configured = self.config.get("beam_search_modes", ["confidence"])
        if isinstance(configured, str):
            configured = [configured]
        configured = list(configured or [])
        if not configured:
            raise ValueError("beam_search_modes must contain at least one mode")
        model_name = self.config.get("model")
        if model_name not in {"DIFF_GRM", "MDGR"}:
            return ["confidence"]

        from genrec.models.DIFF_GRM.beam import (
            all_fixed_decode_order_modes,
            is_fixed_decode_order_mode,
            parse_fixed_decode_order,
        )

        modes = []
        for mode in configured:
            if mode == "all_fixed_orders":
                modes.extend(all_fixed_decode_order_modes(model.n_digit))
                continue
            if is_fixed_decode_order_mode(mode):
                parse_fixed_decode_order(mode, model.n_digit)
            elif model_name == "MDGR" and mode != "confidence":
                raise ValueError(
                    "MDGR beam_search_modes supports confidence, fixed_ltr, "
                    "fixed_rtl, fixed_<permutation>, or all_fixed_orders"
                )
            modes.append(mode)
        return list(dict.fromkeys(modes))

    def _decode_order_rows(
        self,
        output: OrderedDict,
        modes: list[str],
    ) -> list[dict]:
        from genrec.models.DIFF_GRM.beam import (
            is_fixed_decode_order_mode,
            parse_fixed_decode_order,
        )

        rows = []
        for mode in modes:
            suffix = "" if mode == "confidence" else f"_{mode}"
            if mode == "confidence":
                policy = "adaptive_confidence"
                order = "adaptive"
            elif mode == "confidence_lowest_sequential":
                policy = "dynamic_lowest_confidence_sequential"
                order = "dynamic_hard_first"
            elif mode == "confidence_highest_sequential":
                policy = "dynamic_highest_confidence_sequential"
                order = "dynamic_easy_first"
            elif mode == "random":
                policy = "random_order"
                order = "random"
            elif is_fixed_decode_order_mode(mode):
                policy = "fixed_order"
                parsed = parse_fixed_decode_order(mode, self.tokenizer.n_digit)
                order = "-".join(str(position + 1) for position in parsed)
            else:
                policy = mode
                order = ""

            row = {"mode": mode, "policy": policy, "order": order}
            for k in self.config["topk"]:
                k = int(k)
                row[f"recall@{k}"] = output[f"recall@{k}{suffix}"]
                row[f"ndcg@{k}"] = output[f"ndcg@{k}{suffix}"]
            for metric in ("legal_ratio", "duplicate_ratio", "dup@10"):
                row[metric] = output[f"{metric}{suffix}"]
            monitor_k = self.evaluator.weighted_score_k
            row["weighted_score"] = (
                0.8 * row[f"ndcg@{monitor_k}"]
                + 0.2 * row[f"recall@{monitor_k}"]
            )
            rows.append(row)
        return rows

    def _report_decode_order_results(
        self,
        output: OrderedDict,
        modes: list[str],
        split: str,
    ) -> None:
        if self.config.get("model") not in {"DIFF_GRM", "MDGR"}:
            return
        fixed_modes = [mode for mode in modes if mode.startswith("fixed_")]
        if not fixed_modes:
            return

        rows = self._decode_order_rows(output, modes)
        fixed_rows = [row for row in rows if row["policy"] == "fixed_order"]
        monitor_k = self.evaluator.weighted_score_k
        for metric in (
            f"recall@{monitor_k}",
            f"ndcg@{monitor_k}",
            "weighted_score",
        ):
            values = np.asarray([row[metric] for row in fixed_rows], dtype=float)
            best = max(fixed_rows, key=lambda row: row[metric])
            worst = min(fixed_rows, key=lambda row: row[metric])
            adaptive = next(
                (row for row in rows if row["mode"] == "confidence"),
                None,
            )
            ltr = next(
                (row for row in fixed_rows if row["order"] == "-".join(
                    str(position) for position in range(1, self.tokenizer.n_digit + 1)
                )),
                None,
            )
            ltr_text = ""
            if ltr is not None and adaptive is not None:
                ltr_text = (
                    f", ltr={ltr[metric]:.6f}, "
                    f"ltr-adaptive={ltr[metric] - adaptive[metric]:+.6f}"
                )
            elif ltr is not None:
                ltr_text = f", ltr={ltr[metric]:.6f}"
            adaptive_text = (
                f", adaptive={adaptive[metric]:.6f}"
                if adaptive is not None
                else ""
            )
            self.log(
                f"Fixed-order sweep {split} {metric}: n={len(fixed_rows)}, "
                f"mean={values.mean():.6f}, std={values.std():.6f}, "
                f"best={best['mode']}({best[metric]:.6f}), "
                f"worst={worst['mode']}({worst[metric]:.6f})"
                f"{adaptive_text}{ltr_text}"
            )

        csv_path = str(
            self.config.get("decode_order_sweep_csv")
            or self.config.get("diffgrm_order_sweep_csv", "")
            or ""
        ).strip()
        if csv_path and self.accelerator.is_main_process:
            parent = os.path.dirname(csv_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            fieldnames = ["mode", "policy", "order"]
            for k in self.config["topk"]:
                fieldnames.extend([f"recall@{int(k)}", f"ndcg@{int(k)}"])
            fieldnames.extend(
                [
                    "weighted_score",
                    "legal_ratio",
                    "duplicate_ratio",
                    "dup@10",
                ]
            )
            with open(csv_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            self.log(f"Wrote decode-order results to {csv_path}")

    def _apply_eval_beam_override(self, split: str) -> None:
        override = self.config.get("eval_beam_size")
        if override is None:
            return
        beam_size = int(override)
        if beam_size < self.evaluator.maxk:
            raise ValueError(
                f"eval_beam_size={beam_size} cannot report topk up to "
                f"{self.evaluator.maxk}; lower --topk or increase the beam"
            )

        beam_config = dict(
            self.config.get("vectorized_beam_search", {}) or {}
        )
        split_config = dict(beam_config.get(split, {}) or {})
        split_config.update(
            beam_act=beam_size,
            beam_max=beam_size,
            branch_size=beam_size,
        )
        beam_config[split] = split_config
        beam_config["top_k_final"] = self.evaluator.maxk
        self.config["vectorized_beam_search"] = beam_config
        self.log(
            f"Evaluation beam override: split={split}, beam={beam_size}, "
            f"topk={list(self.config['topk'])}"
        )

    def end(self) -> None:
        self.accelerator.end_training()

    def log(self, message, level: str = "info"):
        return log(message, self.accelerator, self.logger, level=level)
