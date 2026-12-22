from __future__ import annotations

from logging import getLogger

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbones.DIFF_GRM.model import DIFF_GRM, ModelOutput
from backbones.shared.curriculum import mdgr_mask_count_distribution
from backbones.mdgr_context import FOUR_SID_PERMUTATIONS, history_context_keys, frozen_uniform_path_orders
from backbones.mdgr_matched_context import sample_matched_contexts


class MDGR(DIFF_GRM):
    """Masked Diffusion Generative Recommendation (arXiv:2601.19501v2).

    The history encoder, bidirectional decoder, output embeddings, and OPQ/PQ
    SIDs are shared with the existing controlled TIGER/DiffGRM setup. This
    class implements only MDGR's method-specific training and decoding rules.
    """

    _CATALOG_HASH_MODULUS = 2_305_843_009_213_693

    def __init__(self, config: dict, dataset, tokenizer) -> None:
        # Reuse the tested DiffGRM architecture without constructing its
        # multi-view guided objective. MDGR overrides forward and generate.
        architecture_config = dict(config)
        architecture_config.update(
            masking_strategy="random",
            mask_prob_random=False,
            mask_probs=None,
            mask_prob=0.5,
            augment_factor=1,
            mask_schedule={"enabled": False},
            shared_mask_embedding=bool(
                config.get("mdgr_shared_mask_embedding", False)
            ),
        )
        super().__init__(architecture_config, dataset, tokenizer)
        self.config = config
        self.masking_strategy = "mdgr"
        self.mdgr_protocol = str(
            config.get("mdgr_protocol", "controlled_4sid")
        ).lower()
        if self.mdgr_protocol not in {"controlled_4sid", "paper_rules"}:
            raise ValueError(
                "mdgr_protocol must be controlled_4sid or paper_rules"
            )
        if self.mdgr_protocol == "paper_rules":
            if str(config.get("mdgr_loss_reduction", "sum")).lower() != "sum":
                raise ValueError("paper_rules requires Eq. (15) sum loss")
            if float(config.get("label_smoothing", 0.0)) != 0.0:
                raise ValueError("paper_rules requires label_smoothing=0 for Eq. (15)")
            if not bool(config.get("mdgr_shared_mask_embedding", True)):
                raise ValueError("paper_rules requires a shared [MASK] embedding")
        self.mdgr_shared_mask_embedding = bool(
            config.get(
                "mdgr_shared_mask_embedding",
                self.mdgr_protocol == "paper_rules",
            )
        )
        # The inherited decoder reads this internal flag from self.config.
        # Keep the original config object: FairTrainer updates current_split
        # and evaluation beam settings through that same object.
        self.config["shared_mask_embedding"] = self.mdgr_shared_mask_embedding
        if self.mdgr_shared_mask_embedding:
            # The paper defines one shared [MASK] placeholder. The controlled
            # TIGER/DiffGRM profile keeps the existing position-specific table.
            self.mask_emb_table = nn.Embedding(1, self.n_embd)
            nn.init.normal_(
                self.mask_emb_table.weight,
                mean=0.0,
                std=self.history_encoder.embedding_init_std,
            )

        self.curriculum_gamma = float(config.get("mdgr_gamma", 2.0))
        if self.curriculum_gamma <= 0:
            raise ValueError("mdgr_gamma must be positive")
        self.history_epsilon = float(
            config.get("mdgr_history_epsilon", 1.0e-6)
        )
        if self.history_epsilon <= 0:
            raise ValueError("mdgr_history_epsilon must be positive")

        self.mask_count_strategy = str(
            config.get("mdgr_mask_count_strategy", "curriculum")
        ).lower()
        if self.mask_count_strategy not in {"curriculum", "uniform", "fixed"}:
            raise ValueError(
                "mdgr_mask_count_strategy must be one of "
                "['curriculum', 'uniform', 'fixed']"
            )
        fixed_count = config.get("mdgr_fixed_mask_count", 2)
        self.fixed_mask_count = int(fixed_count)
        if self.mask_count_strategy == "fixed" and (
            float(fixed_count) != self.fixed_mask_count
            or not 1 <= self.fixed_mask_count <= self.n_digit
        ):
            raise ValueError("mdgr_fixed_mask_count must be an integer in [1, n_digit]")
        self.mask_position_strategy = str(
            config.get("mdgr_mask_position_strategy", "history_aware")
        ).lower()
        if self.mask_position_strategy not in {
            "history_aware", "uniform", "paired_uniform", "history_permuted", "frozen_uniform"
        }:
            raise ValueError(
                "mdgr_mask_position_strategy must be one of "
                "['history_aware', 'uniform', 'paired_uniform', 'history_permuted', 'frozen_uniform']"
            )
        if self.mask_position_strategy == "paired_uniform" and self.n_digit != 4:
            raise ValueError("paired_uniform requires four-digit SIDs")
        if self.mask_position_strategy == "history_permuted" and self.n_digit != 4:
            raise ValueError("history_permuted requires four-digit SIDs")
        if self.mask_position_strategy == "frozen_uniform" and self.n_digit != 4:
            raise ValueError("frozen_uniform requires four-digit SIDs")
        self.context_partition_seed = int(config.get("mdgr_context_partition_seed", 2026))
        self.history_permutation_seed = int(config.get("mdgr_history_permutation_seed", 2026))
        self.context_diagnostic = str(config.get("mdgr_context_diagnostic", "none"))
        if self.context_diagnostic not in {"none", "historical_path", "target_matched_random"}:
            raise ValueError("unknown mdgr_context_diagnostic")
        if self.context_diagnostic != "none" and (
            self.n_digit != 4 or self.mask_count_strategy != "curriculum"
            or self.mask_position_strategy != "history_aware"
            or str(config.get("mdgr_loss_reduction", "sum")) != "sum"
            or float(config.get("label_smoothing", 0.0)) != 0.0
        ):
            raise ValueError("matched-context diagnostics require four SIDs, curriculum, history_aware, sum and zero smoothing")
        self.matched_sampling_seed = int(config.get("mdgr_matched_sampling_seed", config.get("rand_seed", 2026)))
        self._matched_generators = {}
        # Deterministic, non-trainable and absent from checkpoints. Constructing
        # this table consumes no RNG and preserves the existing initialization.
        self.register_buffer(
            "_history_weight_permutations",
            torch.tensor(FOUR_SID_PERMUTATIONS, dtype=torch.long),
            persistent=False,
        )
        # Each partition contains two complementary pairs. Selecting either
        # with probability 1/2 keeps every position's masking probability 1/2.
        self.register_buffer(
            "_context_pair_partitions",
            torch.tensor(
                [
                    [[1, 1, 0, 0], [0, 0, 1, 1]],
                    [[1, 0, 1, 0], [0, 1, 0, 1]],
                    [[1, 0, 0, 1], [0, 1, 1, 0]],
                ], dtype=torch.bool,
            ),
            persistent=False,
        )

        warmup = config.get("mdgr_warmup_steps", 0)
        if warmup in (None, "auto"):
            warmup = max(1, self.n_digit // 2)
        self.mdgr_warmup_steps = int(warmup)
        if not 0 <= self.mdgr_warmup_steps < self.n_digit:
            raise ValueError(
                "mdgr_warmup_steps must be in [0, n_digit); use 'auto' to "
                "scale the paper's 4-of-8 setting"
            )
        self.mdgr_parallel_positions = int(
            config.get("mdgr_parallel_positions", 1)
        )
        if self.mdgr_parallel_positions < 1:
            raise ValueError(
                "mdgr_parallel_positions must be positive; 1 selects "
                "one-position-at-a-time decoding"
            )

        confidence_metric = str(
            config.get("mdgr_confidence_metric", "msp")
        ).lower()
        if confidence_metric != "msp":
            raise ValueError("the paper reproduction supports MSP confidence only")

        self.use_difficulty_embedding = bool(
            config.get("mdgr_use_difficulty_embedding", True)
        )
        if self.use_difficulty_embedding:
            self.difficulty_embedding = nn.Embedding(self.n_digit, self.n_embd)
            nn.init.normal_(
                self.difficulty_embedding.weight,
                mean=0.0,
                std=self.history_encoder.embedding_init_std,
            )
        else:
            self.difficulty_embedding = None

        self._train_progress = 0.0
        self._build_catalog_constraints(tokenizer)
        loss_reduction = config.get("mdgr_loss_reduction")
        if loss_reduction is None:
            loss_reduction = (
                "per_mask"
                if bool(config.get("mdgr_normalize_masked_loss", False))
                else "sum"
            )
        print(
            "[MDGR] "
            f"protocol={self.mdgr_protocol}, "
            f"gamma={self.curriculum_gamma}, "
            f"mask_count={self.mask_count_strategy}, "
            f"fixed_mask_count={self.fixed_mask_count if self.mask_count_strategy == 'fixed' else 'n/a'}, "
            f"mask_positions={self.mask_position_strategy}, "
            f"context_diagnostic={self.context_diagnostic}, "
            f"objective={'K_times_query_CE' if self.context_diagnostic != 'none' else 'original_masked_CE'}, "
            f"history_permutation_seed={self.history_permutation_seed if self.mask_position_strategy == 'history_permuted' else 'n/a'}, "
            f"loss_reduction={loss_reduction}, "
            f"difficulty_embedding={self.use_difficulty_embedding}, "
            f"shared_mask_embedding={self.mdgr_shared_mask_embedding}, "
            f"warmup_steps={self.mdgr_warmup_steps}, "
            f"parallel_positions={self.mdgr_parallel_positions}, "
            f"catalog_constraint={bool(config.get('mdgr_catalog_constraint', True))}"
        )

    def set_train_progress(self, optimizer_step: int, total_steps: int) -> None:
        """Set paper progress tau=n/N using optimizer steps, not micro-batches."""
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        current_step = min(max(int(optimizer_step) + 1, 0), int(total_steps))
        self._train_progress = current_step / float(total_steps)

    def curriculum_distribution(
        self,
        progress: float | None = None,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Equations (8)-(10): distribution over mask counts 1..L."""
        tau = self._train_progress if progress is None else float(progress)
        return mdgr_mask_count_distribution(
            self.n_digit, tau, self.curriculum_gamma, device=device, dtype=dtype
        )

    def _sample_mask_counts(
        self, batch_size: int, device: torch.device, generator=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mask_count_strategy == "fixed":
            probabilities = torch.zeros(self.n_digit, device=device, dtype=torch.float32)
            probabilities[self.fixed_mask_count - 1] = 1.0
        elif self.mask_count_strategy == "uniform":
            probabilities = torch.full(
                (self.n_digit,),
                1.0 / self.n_digit,
                device=device,
                dtype=torch.float32,
            )
        else:
            probabilities = self.curriculum_distribution(device=device)
        counts = torch.multinomial(
            probabilities.expand(batch_size, -1),
            num_samples=1,
            replacement=True,
            generator=generator,
        ).squeeze(1) + 1
        return counts, probabilities

    def _matched_generator(self, device):
        """A private RNG shared by the paired recipes, separate from dropout."""
        key = str(device)
        if key not in self._matched_generators:
            generator = torch.Generator(device=device)
            generator.manual_seed(self.matched_sampling_seed)
            self._matched_generators[key] = generator
        return self._matched_generators[key]

    def history_position_distribution(
        self,
        history_sid: torch.Tensor,
        history_mask: torch.Tensor,
        target_sid: torch.Tensor,
    ) -> torch.Tensor:
        """Equations (11)-(12): inverse same-position history frequency."""
        valid_history = history_mask.bool().unsqueeze(-1)
        frequencies = (
            history_sid.eq(target_sid.unsqueeze(1)) & valid_history
        ).sum(dim=1).float()
        weights = 1.0 / (frequencies + self.history_epsilon)
        return weights / weights.sum(dim=1, keepdim=True)

    def mask_position_distribution(
        self,
        history_sid: torch.Tensor,
        history_mask: torch.Tensor,
        target_sid: torch.Tensor,
    ) -> torch.Tensor:
        """Select a history prior, its fixed relabeling, or uniform positions."""
        if self.mask_position_strategy in {"uniform", "paired_uniform", "frozen_uniform"}:
            return torch.full(
                target_sid.shape,
                1.0 / self.n_digit,
                device=target_sid.device,
                dtype=torch.float32,
            )
        probabilities = self.history_position_distribution(
            history_sid, history_mask, target_sid
        )
        if self.mask_position_strategy == "history_permuted":
            permutation = self._history_weight_permutation(history_sid, history_mask)
            probabilities = probabilities.gather(1, permutation)
        return probabilities

    def _history_weight_permutation(
        self, history_sid: torch.Tensor, history_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Freeze a position relabeling by visible history, never by epoch/target.

        Permuting the weight vector preserves the complete subset-probability
        spectrum at every k, while removing systematic low-frequency alignment.
        Resampling this permutation every visit would break that control.
        """
        keys = self._history_context_keys(
            history_sid, history_mask, self.history_permutation_seed
        )
        return self._history_weight_permutations[keys.remainder(24)]

    def _sample_mask_positions(
        self, position_probabilities: torch.Tensor, mask_counts: torch.Tensor,
        *, history_sid: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        target_sid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Sampling a full weighted permutation lets each row use a different k
        # while still sampling without replacement.
        order = torch.multinomial(
            position_probabilities,
            num_samples=self.n_digit,
            replacement=False,
        )
        if self.mask_position_strategy == "frozen_uniform":
            if history_sid is None or history_mask is None or target_sid is None:
                raise ValueError("frozen_uniform requires history, history_mask and target_sid")
            # Consume the same ordinary position draw as the fresh control,
            # but use the example's frozen path. No extra global RNG draws.
            frozen = frozen_uniform_path_orders(
                history_sid.detach().cpu().numpy(), history_mask.detach().cpu().numpy(),
                target_sid.detach().cpu().numpy(), self.context_partition_seed,
            )
            order = torch.as_tensor(frozen, device=order.device)
        take = (
            torch.arange(self.n_digit, device=order.device).unsqueeze(0)
            < mask_counts.unsqueeze(1)
        )
        mask_positions = torch.zeros_like(order, dtype=torch.bool)
        mask_positions.scatter_(1, order, take)
        if self.mask_position_strategy == "paired_uniform":
            if history_sid is None or history_mask is None:
                raise ValueError("paired_uniform requires history_sid and history_mask")
            partition = self._context_partition_indices(history_sid, history_mask)
            pairs = self._context_pair_partitions[partition]
            # Reuse the SAME sampled full permutation as the unrestricted
            # control: its first position selects one of two equal-size pairs.
            # This adds no random draws and preserves the subsequent RNG state.
            first_in_pair_zero = pairs[:, 0].gather(1, order[:, :1]).squeeze(1)
            orientation = (~first_in_pair_zero).long()
            limited_pairs = pairs[torch.arange(order.size(0), device=order.device), orientation]
            mask_positions = torch.where(
                mask_counts.eq(2).unsqueeze(1), limited_pairs, mask_positions
            )
        return mask_positions

    def _context_partition_indices(
        self, history_sid: torch.Tensor, history_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Freeze a pair partition by visible history, never by target labels."""
        return self._history_context_keys(
            history_sid, history_mask, self.context_partition_seed
        ).remainder(3)

    def _history_context_keys(
        self, history_sid: torch.Tensor, history_mask: torch.Tensor, seed: int,
    ) -> torch.Tensor:
        valid = history_mask.bool().unsqueeze(-1)
        values = torch.where(valid, history_sid.long() + 2, 0).flatten(1)
        positions = torch.arange(1, values.size(1) + 1, device=values.device)
        weights = positions * 1_000_003 + 97
        return history_context_keys(values, weights, seed)

    def _reduce_masked_loss(
        self,
        masked_loss: torch.Tensor,
        mask_counts: torch.Tensor,
        curriculum_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce masked-token CE; ``sum`` is the paper's Eq. (15).

        ``expected_masks`` divides every sample at a training step by the same
        E[k]. It is a controlled optimizer-scale variant, not Eq. (15).
        """
        reduction = self.config.get("mdgr_loss_reduction")
        if reduction is None:
            reduction = (
                "per_mask"
                if bool(self.config.get("mdgr_normalize_masked_loss", False))
                else "sum"
            )
        reduction = str(reduction).lower()
        if reduction == "sum":
            return masked_loss
        if reduction == "per_mask":
            return masked_loss / mask_counts.float().clamp_min(1.0)
        if reduction == "expected_masks":
            possible_counts = torch.arange(
                1,
                self.n_digit + 1,
                device=curriculum_probabilities.device,
                dtype=curriculum_probabilities.dtype,
            )
            expected_masks = (
                curriculum_probabilities * possible_counts
            ).sum().clamp_min(1.0)
            return masked_loss / expected_masks
        raise ValueError(
            "mdgr_loss_reduction must be one of "
            "['sum', 'per_mask', 'expected_masks']"
        )

    def _encode_history(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        history_sid = batch["history_sid"].to(device)
        history_mask = batch.get("history_mask")
        if history_mask is None:
            history_mask = history_sid.ge(0).any(dim=-1)
        else:
            history_mask = history_mask.to(device).bool()
        return self.history_encoder(history_sid, history_mask)

    def forward(self, batch: dict, return_loss: bool = True) -> ModelOutput:
        device = next(self.parameters()).device
        history_sid = batch["history_sid"].to(device)
        history_mask = batch.get("history_mask")
        if history_mask is None:
            history_mask = history_sid.ge(0).any(dim=-1)
        else:
            history_mask = history_mask.to(device).bool()
        encoder_hidden, encoder_attention_mask = self.history_encoder(
            history_sid, history_mask
        )

        if not return_loss:
            output = ModelOutput()
            output.hidden_states = encoder_hidden
            output.attention_mask = encoder_attention_mask
            return output

        labels = batch["decoder_labels"].to(device).long()
        if labels.shape != (history_sid.size(0), self.n_digit):
            raise ValueError(
                "decoder_labels must have shape [batch, n_digit]; "
                "check that the SID cache matches the configured SID length"
            )
        if not bool(((labels >= 0) & (labels < self.codebook_size)).all()):
            raise ValueError(
                "decoder_labels must contain local codebook indices in "
                "[0, codebook_size); refusing to clamp invalid SID targets"
            )
        batch_size = labels.size(0)
        matched = None
        generator = self._matched_generator(device) if self.context_diagnostic != "none" else None
        if generator is None:
            mask_counts, curriculum_probabilities = self._sample_mask_counts(batch_size, device)
        else:
            mask_counts, curriculum_probabilities = self._sample_mask_counts(batch_size, device, generator=generator)
        if self.context_diagnostic != "none":
            frequencies = (history_sid.eq(labels[:, None, :]) & history_mask[:, :, None]).sum(dim=1)
            keys = self._history_context_keys(history_sid, history_mask, self.context_partition_seed)
            tie_order = self._history_weight_permutations[keys.remainder(24)]
            matched = sample_matched_contexts(frequencies, tie_order, mask_counts, generator)
            mask_positions = matched[
                "restricted_mask" if self.context_diagnostic == "historical_path" else "random_context_mask"
            ]
            supervision_weights = F.one_hot(matched["query"], self.n_digit).float() * mask_counts[:, None]
            position_probabilities = matched["restricted_mask"].float() / mask_counts[:, None]
        else:
            position_probabilities = self.mask_position_distribution(history_sid, history_mask, labels)
            position_kwargs = {"history_sid": history_sid, "history_mask": history_mask}
            if self.mask_position_strategy == "frozen_uniform":
                position_kwargs["target_sid"] = labels
            mask_positions = self._sample_mask_positions(
                position_probabilities, mask_counts,
                **position_kwargs,
            )
            supervision_weights = mask_positions.float()
        decoder_input_ids = labels.clone()
        decoder_input_ids.masked_fill_(mask_positions, 0)
        decoder_batch = {
            "decoder_input_ids": decoder_input_ids,
            "encoder_hidden": encoder_hidden,
            "encoder_attention_mask": encoder_attention_mask,
            "mask_positions": mask_positions,
        }
        if self.difficulty_embedding is not None:
            decoder_batch["decoder_additive_embedding"] = (
                self.difficulty_embedding(mask_counts - 1)
            )
        decoder_output = self.forward_decoder_only(
            decoder_batch,
            return_loss=False,
            digit=None,
            use_cache=False,
        )
        token_loss = F.cross_entropy(
            decoder_output.logits.reshape(-1, self.codebook_size),
            labels.reshape(-1),
            reduction="none",
            label_smoothing=float(self.config.get("label_smoothing", 0.0)),
        ).view(batch_size, self.n_digit)
        masked_loss = (token_loss * supervision_weights).sum(dim=1)
        masked_loss = self._reduce_masked_loss(
            masked_loss,
            mask_counts,
            curriculum_probabilities,
        )

        output = ModelOutput()
        output.loss = masked_loss.mean()
        output.logits = decoder_output.logits
        output.hidden_states = decoder_output.hidden_states
        output.mask_counts = mask_counts
        output.mask_positions = mask_positions
        output.curriculum_probabilities = curriculum_probabilities
        output.position_probabilities = position_probabilities
        output.supervision_weights = supervision_weights
        if matched is not None:
            output.query_positions = matched["query"]
            output.reference_order = matched["reference_order"]
        if bool(self.config.get("mdgr_context_trace", False)):
            output.context_audit = {
                "history_sid": history_sid.detach(), "history_mask": history_mask.detach(),
                "labels": labels.detach(), "mask": mask_positions.detach(),
                "weights": supervision_weights.detach(),
            }
        if bool(self.config.get("mdgr_position_training_stats", False)):
            active = mask_positions.detach()
            correct = decoder_output.logits.detach().argmax(dim=-1).eq(labels) & active
            grouped = active.unsqueeze(1) & mask_counts[:, None, None].eq(
                torch.arange(1, self.n_digit + 1, device=device)[None, :, None]
            )
            output.position_training_stats = {
                "count": active.sum(dim=0),
                "correct": correct.sum(dim=0),
                "ce_sum": (token_loss.detach() * active).sum(dim=0),
                "count_by_k": grouped.sum(dim=0),
                "correct_by_k": (correct.unsqueeze(1) & grouped).sum(dim=0),
                "ce_sum_by_k": (token_loss.detach().unsqueeze(1) * grouped).sum(dim=0),
                "supervised_count": supervision_weights.gt(0).sum(dim=0),
                "loss_weight_sum": supervision_weights.sum(dim=0),
            }
            bit_weights = 2 ** torch.arange(self.n_digit, device=device)
            patterns = (mask_positions.long() * bit_weights).sum(dim=1)
            task_index = patterns[:, None] * self.n_digit + torch.arange(self.n_digit, device=device)[None, :]
            n_patterns = 1 << self.n_digit
            tasks = torch.zeros(n_patterns * self.n_digit, device=device, dtype=torch.long)
            tasks.scatter_add_(0, task_index.flatten(), supervision_weights.gt(0).long().flatten())
            task_weights = torch.zeros(n_patterns * self.n_digit, device=device)
            task_weights.scatter_add_(0, task_index.flatten(), supervision_weights.flatten())
            codes = torch.zeros(self.n_digit, self.codebook_size, device=device, dtype=torch.long)
            codes.scatter_add_(1, labels.T, supervision_weights.gt(0).long().T)
            code_weights = torch.zeros(self.n_digit, self.codebook_size, device=device)
            code_weights.scatter_add_(1, labels.T, supervision_weights.T)
            output.position_training_stats.update(
                input_mask_histogram=torch.bincount(patterns, minlength=n_patterns),
                task_count=tasks.view(n_patterns, self.n_digit), task_weight=task_weights.view(n_patterns, self.n_digit),
                supervision_code_count=codes, supervision_code_weight=code_weights,
            )
        return output

    def _beam_width(self, n_return_sequences: int) -> int:
        override = self.config.get("mdgr_beam_size")
        if override not in (None, "shared"):
            width = int(override)
        else:
            split = str(self.config.get("current_split", "val"))
            beam_config = self.config.get("vectorized_beam_search", {}) or {}
            split_config = beam_config.get(split, {}) or {}
            width = int(
                split_config.get(
                    "beam_act", beam_config.get("beam_act", 50)
                )
            )
        return max(width, int(n_return_sequences))

    def _build_catalog_constraints(self, tokenizer) -> None:
        rows = []
        for tokens in getattr(tokenizer, "item2tokens", {}).values():
            if len(tokens) != self.n_digit:
                continue
            codebooks = [
                int(tokens[d]) - tokenizer.sid_offset - d * self.codebook_size
                for d in range(self.n_digit)
            ]
            if all(0 <= value < self.codebook_size for value in codebooks):
                rows.append(codebooks)
        if rows:
            catalog = torch.unique(torch.tensor(rows, dtype=torch.long), dim=0)
        else:
            catalog = torch.empty(0, self.n_digit, dtype=torch.long)
        self.register_buffer("catalog_codebooks", catalog, persistent=False)

        modulus = self._CATALOG_HASH_MODULUS
        hash_weights = []
        value = 1
        for _ in range(self.n_digit):
            hash_weights.append(value)
            value = (value * (self.codebook_size + 1)) % modulus
        weights = torch.tensor(hash_weights, dtype=torch.long)
        self.register_buffer("catalog_hash_weights", weights, persistent=False)

        partial_keys = []
        if catalog.numel() > 0:
            contributions = (catalog + 1) * weights.unsqueeze(0)
            for subset in range(1, 1 << self.n_digit):
                selected = [
                    digit
                    for digit in range(self.n_digit)
                    if subset & (1 << digit)
                ]
                keys = contributions[:, selected].sum(dim=1).remainder(modulus)
                partial_keys.append(keys)
        if partial_keys:
            keys = torch.unique(torch.cat(partial_keys)).sort().values
        else:
            keys = torch.empty(0, dtype=torch.long)
        self.register_buffer("catalog_partial_keys", keys, persistent=False)

    def _catalog_membership(self, candidate_keys: torch.Tensor) -> torch.Tensor:
        if (
            not bool(self.config.get("mdgr_catalog_constraint", True))
            or self.catalog_partial_keys.numel() == 0
        ):
            return torch.ones_like(candidate_keys, dtype=torch.bool)
        keys = self.catalog_partial_keys
        indices = torch.searchsorted(keys, candidate_keys)
        safe_indices = indices.clamp(max=keys.numel() - 1)
        return indices.lt(keys.numel()) & keys[safe_indices].eq(candidate_keys)

    def _expand_beams(
        self,
        sequences: torch.Tensor,
        scores: torch.Tensor,
        log_probabilities: torch.Tensor,
        selected_positions: torch.Tensor,
        beam_width: int,
        token_topk: int,
        _catalog_full_scan: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, current_width, _ = sequences.shape
        positions_per_step = selected_positions.size(2)
        token_topk = min(token_topk, self.codebook_size) if _catalog_full_scan else min(token_topk, beam_width, self.codebook_size)

        gather_index = selected_positions.unsqueeze(-1).expand(
            -1, -1, -1, self.codebook_size
        )
        selected_log_probabilities = log_probabilities.gather(
            2, gather_index
        )
        top_values, top_tokens = selected_log_probabilities.topk(
            token_topk, dim=-1
        )

        combinations_per_parent = token_topk ** positions_per_step
        candidate_count = current_width * combinations_per_parent
        max_candidates = int(
            self.config.get("mdgr_max_joint_candidates", 2_000_000)
        )
        if candidate_count > max_candidates:
            raise RuntimeError(
                "MDGR joint beam would create "
                f"{candidate_count:,} candidates per sample; reduce beam size, "
                "mdgr_token_topk, or mdgr_parallel_positions"
            )

        combination_scores = top_values[:, :, 0, :]
        weights = self.catalog_hash_weights.view(1, 1, 1, -1)
        selected_weights = weights.expand(
            batch_size, current_width, positions_per_step, -1
        ).gather(3, selected_positions.unsqueeze(-1)).squeeze(-1)
        token_contributions = (
            (top_tokens + 1) * selected_weights.unsqueeze(-1)
        ).remainder(self._CATALOG_HASH_MODULUS)
        combination_keys = token_contributions[:, :, 0, :]
        for index in range(1, positions_per_step):
            combination_scores = (
                combination_scores.unsqueeze(-1)
                + top_values[:, :, index, :].unsqueeze(-2)
            ).flatten(2)
            combination_keys = (
                combination_keys.unsqueeze(-1)
                + token_contributions[:, :, index, :].unsqueeze(-2)
            ).remainder(self._CATALOG_HASH_MODULUS).flatten(2)

        filled = sequences.ge(0)
        parent_keys = (
            torch.where(
                filled,
                (sequences + 1) * self.catalog_hash_weights.view(1, 1, -1),
                torch.zeros_like(sequences),
            )
            .sum(dim=2)
            .remainder(self._CATALOG_HASH_MODULUS)
        )
        candidate_keys = (
            parent_keys.unsqueeze(-1) + combination_keys
        ).remainder(self._CATALOG_HASH_MODULUS)
        candidate_scores = scores.unsqueeze(-1) + combination_scores
        candidate_scores = candidate_scores.masked_fill(
            ~self._catalog_membership(candidate_keys), float("-inf")
        )
        empty_samples = ~torch.isfinite(candidate_scores.flatten(1)).any(dim=1)
        fallback = None
        if empty_samples.any():
            if (bool(self.config.get("mdgr_catalog_backoff", False))
                    and positions_per_step == 1 and not _catalog_full_scan
                    and token_topk < self.codebook_size):
                # Retry only empty rows. Other samples keep exactly their old
                # candidates/scores regardless of which samples share a batch.
                # This changes no neural forward, target, or retained beam width.
                fallback = self._expand_beams(
                    sequences[empty_samples], scores[empty_samples],
                    log_probabilities[empty_samples], selected_positions[empty_samples],
                    beam_width, self.codebook_size, _catalog_full_scan=True,
                )
                count = int(empty_samples.sum().item())
                self.catalog_backoff_samples = getattr(self, "catalog_backoff_samples", 0) + count
                getLogger(__name__).info(
                    "[MDGR CATALOG] empty_samples=%s full_token_scan=%s retained_beam=%s cumulative=%s",
                    count, self.codebook_size, beam_width, self.catalog_backoff_samples,
                )
            else:
                raise RuntimeError(
                    "MDGR beam has no catalog-consistent continuation; increase "
                    "mdgr_token_topk, enable mdgr_catalog_backoff for sequential decoding, "
                    "or disable mdgr_catalog_constraint for the unconstrained ablation"
                )

        flat_scores = candidate_scores.flatten(1)
        next_width = min(beam_width, flat_scores.size(1))
        next_scores, flat_indices = flat_scores.topk(next_width, dim=1)
        parent_indices = flat_indices // combinations_per_parent
        combination_indices = flat_indices % combinations_per_parent

        next_sequences = sequences.gather(
            1,
            parent_indices.unsqueeze(-1).expand(-1, -1, self.n_digit),
        ).clone()
        parent_positions = selected_positions.gather(
            1,
            parent_indices.unsqueeze(-1).expand(
                -1, -1, positions_per_step
            ),
        )
        parent_top_tokens = top_tokens.gather(
            1,
            parent_indices.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, positions_per_step, token_topk
            ),
        )

        token_choices = [None] * positions_per_step
        remaining_indices = combination_indices
        for index in range(positions_per_step - 1, -1, -1):
            token_choices[index] = remaining_indices % token_topk
            remaining_indices = remaining_indices // token_topk
        chosen_tokens = torch.stack(
            [
                parent_top_tokens[:, :, index, :]
                .gather(2, token_choices[index].unsqueeze(-1))
                .squeeze(-1)
                for index in range(positions_per_step)
            ],
            dim=2,
        )
        next_sequences.scatter_(2, parent_positions, chosen_tokens)
        if fallback is not None:
            next_sequences[empty_samples] = fallback[0][:, :next_width]
            next_scores[empty_samples] = fallback[1][:, :next_width]
        return next_sequences, next_scores

    def _expand_final_catalog_beams(
        self,
        sequences: torch.Tensor,
        scores: torch.Tensor,
        log_probabilities: torch.Tensor,
        selected_positions: torch.Tensor,
        beam_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score every legal completion at the final parallel step.

        This is the catalog-constrained counterpart of the paper's joint
        multi-position expansion. It avoids admitting unscored fallback items
        when the per-position Top-B Cartesian product contains too few legal
        SIDs.
        """
        batch_size, current_width, _ = sequences.shape
        catalog_size = self.catalog_codebooks.size(0)
        if catalog_size == 0:
            raise RuntimeError("catalog-constrained MDGR requires catalog SIDs")

        flat_sequences = sequences.reshape(-1, self.n_digit)
        flat_log_probabilities = log_probabilities.reshape(
            -1, self.n_digit, self.codebook_size
        )
        flat_scores = scores.reshape(-1)
        flat_positions = selected_positions.reshape(
            -1, selected_positions.size(2)
        )
        bit_weights = (
            1
            << torch.arange(
                self.n_digit, device=sequences.device, dtype=torch.long
            )
        )
        filled_subsets = (
            flat_sequences.ge(0).long() * bit_weights.unsqueeze(0)
        ).sum(dim=1)

        catalog_scores = torch.full(
            (batch_size, catalog_size),
            float("-inf"),
            device=sequences.device,
            dtype=scores.dtype,
        )
        flattened_catalog_scores = catalog_scores.view(-1)
        for subset in torch.unique(filled_subsets).tolist():
            parent_indices = torch.nonzero(
                filled_subsets.eq(subset), as_tuple=False
            ).squeeze(1)
            filled_positions = [
                digit
                for digit in range(self.n_digit)
                if subset & (1 << digit)
            ]
            if filled_positions:
                parent_values = flat_sequences[
                    parent_indices[:, None],
                    torch.tensor(
                        filled_positions,
                        device=sequences.device,
                        dtype=torch.long,
                    )[None, :],
                ]
                catalog_values = self.catalog_codebooks[:, filled_positions]
                matches = parent_values[:, None, :].eq(
                    catalog_values[None, :, :]
                ).all(dim=2)
            else:
                matches = torch.ones(
                    parent_indices.numel(),
                    catalog_size,
                    dtype=torch.bool,
                    device=sequences.device,
                )
            local_parents, catalog_indices = torch.nonzero(
                matches, as_tuple=True
            )
            if local_parents.numel() == 0:
                continue
            candidate_parents = parent_indices[local_parents]
            candidate_positions = flat_positions[candidate_parents]
            candidate_tokens = self.catalog_codebooks[catalog_indices].gather(
                1, candidate_positions
            )
            candidate_rows = torch.arange(
                candidate_parents.numel(), device=sequences.device
            ).unsqueeze(1)
            selected_log_probabilities = flat_log_probabilities[
                candidate_parents
            ][candidate_rows, candidate_positions, candidate_tokens]
            candidate_scores = (
                flat_scores[candidate_parents]
                + selected_log_probabilities.sum(dim=1)
            )
            sample_indices = candidate_parents // current_width
            scatter_indices = sample_indices * catalog_size + catalog_indices
            flattened_catalog_scores.scatter_reduce_(
                0,
                scatter_indices,
                candidate_scores,
                reduce="amax",
                include_self=True,
            )

        if not torch.isfinite(catalog_scores).any(dim=1).all():
            raise RuntimeError("MDGR final step found no legal catalog completion")
        next_width = min(beam_width, catalog_size)
        next_scores, catalog_indices = catalog_scores.topk(next_width, dim=1)
        valid = torch.isfinite(next_scores)
        catalog_indices = torch.where(
            valid,
            catalog_indices,
            catalog_indices[:, :1].expand_as(catalog_indices),
        )
        next_scores = torch.where(
            valid, next_scores, next_scores[:, :1].expand_as(next_scores)
        )
        return self.catalog_codebooks[catalog_indices], next_scores

    def _finalize_sequences(
        self, sequences: torch.Tensor, n_return_sequences: int
    ) -> torch.Tensor:
        rows = []
        for sample in sequences.detach().cpu():
            unique_legal = []
            seen = set()
            for sequence in sample.tolist():
                key = tuple(int(value) for value in sequence)
                if key in seen:
                    continue
                if self.tokenizer.codebooks_to_item_id(sequence) is None:
                    continue
                seen.add(key)
                unique_legal.append(sequence)
                if len(unique_legal) == n_return_sequences:
                    break
            if not unique_legal:
                raise RuntimeError("MDGR generated no legal SID")
            while len(unique_legal) < n_return_sequences:
                unique_legal.append(list(unique_legal[-1]))
            rows.append(unique_legal[:n_return_sequences])
        return torch.tensor(rows, dtype=torch.long, device=sequences.device)

    @torch.inference_mode()
    def generate(
        self,
        batch: dict,
        n_return_sequences: int = 1,
        mode: str = "confidence",
        encoder_outputs=None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            from backbones.DIFF_GRM.beam import (
                is_fixed_decode_order_mode,
                parse_fixed_decode_order,
            )

            fixed_order_mode = is_fixed_decode_order_mode(mode)
            if mode not in {"confidence", "random"} and not fixed_order_mode:
                raise ValueError(
                    f"unsupported MDGR decode mode '{mode}'; expected "
                    "confidence, random, fixed_ltr, fixed_rtl, or fixed_<permutation>"
                )
            decode_order = (
                parse_fixed_decode_order(mode, self.n_digit)
                if fixed_order_mode
                else None
            )
            encoded = encoder_outputs
            if encoded is None:
                encoded = self.forward(batch, return_loss=False)
            encoder_hidden = encoded.hidden_states
            encoder_attention_mask = encoded.attention_mask
            batch_size = encoder_hidden.size(0)
            beam_width = self._beam_width(n_return_sequences)
            token_topk = int(
                self.config.get("mdgr_token_topk", beam_width) or beam_width
            )

            sequences = torch.full(
                (batch_size, 1, self.n_digit),
                -1,
                dtype=torch.long,
                device=encoder_hidden.device,
            )
            scores = torch.zeros(
                batch_size, 1, device=encoder_hidden.device
            )

            step = 0
            while sequences.lt(0).any():
                current_width = sequences.size(1)
                remaining = sequences.lt(0).sum(dim=2)
                flat_remaining = remaining.reshape(-1)
                expanded_hidden = (
                    encoder_hidden.unsqueeze(1)
                    .expand(-1, current_width, -1, -1)
                    .reshape(
                        batch_size * current_width,
                        encoder_hidden.size(1),
                        encoder_hidden.size(2),
                    )
                )
                expanded_attention_mask = (
                    encoder_attention_mask.unsqueeze(1)
                    .expand(-1, current_width, -1)
                    .reshape(batch_size * current_width, -1)
                )
                flat_sequences = sequences.reshape(-1, self.n_digit)
                flat_mask = flat_sequences.lt(0)
                decoder_batch = {
                    "decoder_input_ids": flat_sequences.clamp_min(0),
                    "encoder_hidden": expanded_hidden,
                    "encoder_attention_mask": expanded_attention_mask,
                    "mask_positions": flat_mask,
                }
                if self.difficulty_embedding is not None:
                    decoder_batch["decoder_additive_embedding"] = (
                        self.difficulty_embedding(
                            flat_remaining.clamp(1, self.n_digit) - 1
                        )
                    )
                output = self.forward_decoder_only(
                    decoder_batch,
                    return_loss=False,
                    digit=None,
                    use_cache=False,
                )
                logits = output.logits.view(
                    batch_size,
                    current_width,
                    self.n_digit,
                    self.codebook_size,
                )
                log_probabilities = F.log_softmax(logits, dim=-1)
                confidence = logits.softmax(dim=-1).amax(dim=-1)
                confidence = confidence.masked_fill(
                    ~sequences.lt(0), float("-inf")
                )

                if decode_order is not None:
                    positions_per_step = 1
                    selected_positions = torch.full(
                        (batch_size, current_width, 1),
                        decode_order[step],
                        dtype=torch.long,
                        device=sequences.device,
                    )
                else:
                    positions_per_step = (
                        1
                        if step < self.mdgr_warmup_steps
                        else self.mdgr_parallel_positions
                    )
                    positions_per_step = min(
                        positions_per_step, int(remaining.min().item())
                    )
                    position_scores = (
                        torch.rand(confidence.shape, device=confidence.device)
                        .masked_fill(~sequences.lt(0), float("-inf"))
                        if mode == "random"
                        else confidence
                    )
                    selected_positions = position_scores.topk(
                        positions_per_step, dim=2
                    ).indices
                fills_sequence = positions_per_step == int(
                    remaining.max().item()
                )
                if (
                    fills_sequence
                    and bool(self.config.get("mdgr_catalog_constraint", True))
                    and self.catalog_codebooks.numel() > 0
                ):
                    sequences, scores = self._expand_final_catalog_beams(
                        sequences,
                        scores,
                        log_probabilities,
                        selected_positions,
                        beam_width,
                    )
                else:
                    sequences, scores = self._expand_beams(
                        sequences,
                        scores,
                        log_probabilities,
                        selected_positions,
                        beam_width,
                        token_topk,
                    )
                step += 1

            return self._finalize_sequences(sequences, n_return_sequences)
        finally:
            if was_training:
                self.train()
