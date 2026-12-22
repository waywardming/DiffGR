from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F


from backbones.model import AbstractModel
from backbones.shared.confidence import (
    detached_confidence,
)
from backbones.shared.curriculum import mdgr_mask_count_distribution
from backbones.shared.decoder import (
    build_aligned_decoder,
    build_aligned_output_adapter,
)
from backbones.shared.t5_history import build_history_encoder


class TIGER(AbstractModel):
    """Strictly aligned causal decoder with catalog-constrained AR search."""

    _HYBRID_DIFFUSION_AR_MODES = {
        "msp_diffusion3_plus_ar_expanded",
        "random_diffusion3_plus_ar_expanded",
    }

    _CAUSAL_MASK_CONTEXT_MODES = {
        "random_causal_mask3_plus_ar_expanded",
        "random_causal_mask3_anchor_expanded",
    }

    _STAGED_EXPANDED_MULTIVIEW_MODES = {
        "msp_warmup_then_diffgrm_matched_ar_expanded",
        "random_warmup_then_diffgrm_matched_ar_expanded",
    }

    _SELF_CONDITIONED_AR_MODES = {
        "msp_self_conditioned3_plus_ar_expanded",
        "random_self_conditioned3_plus_ar_expanded",
    }

    _EXPANDED_MULTIVIEW_MODES = {
        "full_repeat_expanded",
        "full_repeat_anchor_expanded",
        "ar_multiview_expanded",
        "msp_multiview_expanded",
        "random_multiview_expanded",
        "msp_hard3_plus_ar_expanded",
        "random_hard3_plus_ar_expanded",
        "msp_prefix3_plus_ar_expanded",
        "random_prefix3_plus_ar_expanded",
        "msp_prefix3_anchor_expanded",
        "random_prefix3_anchor_expanded",
        "msp_adaptive_multiview_expanded",
        "random_adaptive_multiview_expanded",
        "msp_diffgrm_matched_ar_expanded",
        "random_diffgrm_matched_ar_expanded",
    }

    def __init__(
        self,
        config: dict,
        dataset,
        tokenizer,
    ) -> None:
        super().__init__(config, dataset, tokenizer)
        self.n_digit = int(config["n_digit"])
        self.codebook_size = int(config["codebook_size"])
        self.n_embd = int(config["n_embd"])
        self.config = config
        self.tokenizer = tokenizer
        self.msp_stats_enabled = bool(config.get("tiger_msp_stats", True))
        loss_weighting = str(config.get("tiger_loss_weighting", "none")).lower()
        self.causal_mask_strategy = str(config.get("tiger_causal_mask_strategy", "random"))
        if self.causal_mask_strategy not in {"random", "random_nested", "low_confidence", "high_confidence"}:
            raise ValueError("tiger_causal_mask_strategy must be random, random_nested, low_confidence or high_confidence")
        if self.causal_mask_strategy != "random" and loss_weighting not in self._CAUSAL_MASK_CONTEXT_MODES:
            raise ValueError("non-random causal mask strategies require a causal MASK-context objective")
        if loss_weighting == "mdgr_conditional_aux":
            if self.n_digit != 4:
                raise ValueError("mdgr_conditional_aux requires four-digit SIDs")
            alpha = float(config.get("tiger_conditional_aux_weight", 0.25))
            if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
                raise ValueError("tiger_conditional_aux_weight must be finite in (0,1)")
            if str(config.get("tiger_mdgr_position_strategy", "uniform")) not in {"uniform", "history_aware"}:
                raise ValueError("conditional auxiliary positions must be uniform or history_aware")
        if loss_weighting == "sampled_causal_context_ar":
            self.context_corruption_prob = float(
                config.get("tiger_context_corruption_prob", 1.0)
            )
            if not 0.0 <= self.context_corruption_prob <= 1.0:
                raise ValueError("tiger_context_corruption_prob must be in [0, 1]")
            self.context_count_strategy = str(
                config.get("tiger_context_count_strategy", "curriculum")
            ).lower()
            if self.context_count_strategy not in {"uniform", "curriculum"}:
                raise ValueError(
                    "tiger_context_count_strategy must be uniform or curriculum"
                )
            self.context_curriculum_gamma = float(
                config.get("tiger_context_curriculum_gamma", 2.0)
            )
            if (
                not math.isfinite(self.context_curriculum_gamma)
                or self.context_curriculum_gamma <= 0
            ):
                raise ValueError(
                    "tiger_context_curriculum_gamma must be finite and positive"
                )
        self.history_encoder = build_history_encoder(config, tokenizer)
        if loss_weighting in self._HYBRID_DIFFUSION_AR_MODES:
            # Match DiffGRM's position-specific MASK parameterization. Creating
            # and initializing it around the fork-seeded shared decoder keeps
            # the encoder/decoder initialization unchanged.
            self.mask_emb_table = torch.nn.Embedding(self.n_digit, self.n_embd)
        elif loss_weighting in self._CAUSAL_MASK_CONTEXT_MODES:
            # Keep the outer RNG stream identical across the two loss variants
            # and standard TIGER; these embeddings affect training only.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(config.get("rand_seed", 2024)) + 314159)
                self.causal_mask_emb_table = torch.nn.Embedding(
                    max(self.n_digit - 1, 1), self.n_embd
                )
                torch.nn.init.normal_(
                    self.causal_mask_emb_table.weight,
                    mean=0.0,
                    std=self.history_encoder.embedding_init_std,
                )
        self.decoder_blocks, self.ln_f, self.drop = build_aligned_decoder(config)
        self.output_adapter = build_aligned_output_adapter(config)
        if loss_weighting in self._HYBRID_DIFFUSION_AR_MODES:
            torch.nn.init.normal_(
                self.mask_emb_table.weight,
                mean=0.0,
                std=self.history_encoder.embedding_init_std,
            )
        self._train_progress = 0.0
        self._transfer_generators: dict[tuple[str, int | None], torch.Generator] = {}
        self._conditional_aux_visits = 0

        objective_message = f"[TIGER] training_objective={loss_weighting}"
        if loss_weighting == "mdgr_conditional_aux":
            objective_message += (
                ", encoder_views=1, decoder_views=2, probe=none, new_parameters=0, "
                "aux_mask_placeholder=existing_pad_embedding, "
                "main_attention=causal, auxiliary_attention=bidirectional, inference=causal_ar, "
                f"position_strategy={config.get('tiger_mdgr_position_strategy', 'uniform')}, "
                f"auxiliary_share={config.get('tiger_conditional_aux_weight', 0.25)}, "
                "auxiliary_reduction=per_mask_mean, curriculum_horizon=planned_total_optimizer_steps"
            )
        elif loss_weighting == "sampled_causal_context_ar":
            objective_message += (
                ", decoder_views=1, probe=none, new_parameters=0, "
                "context_placeholder=existing_pad_token, "
                f"corruption_prob={self.context_corruption_prob}, "
                f"count_strategy={self.context_count_strategy}, "
                "position_strategy=uniform, targets=all_valid_ar, "
                "attention=causal, inference=causal_ar"
            )
        elif loss_weighting == "mdgr_curriculum_ar":
            objective_message += (
                ", gamma="
                f"{config.get('tiger_mdgr_curriculum_gamma', config.get('mdgr_gamma', 2.0))}"
                ", history_epsilon="
                f"{config.get('tiger_mdgr_history_epsilon', config.get('mdgr_history_epsilon', 1.0e-6))}"
                ", auxiliary_weight="
                f"{config.get('tiger_mdgr_curriculum_aux_weight', 0.5)}"
            )
        elif loss_weighting in {
            "diffgrm_transfer_ar",
            "diffgrm_transfer_ar_random",
            "mdgr_transfer_ar",
            "mdgr_transfer_ar_random",
        }:
            objective_message += (
                ", transfer_aux_weight="
                f"{config.get('tiger_transfer_aux_weight', 0.25)}"
                ", warmup_ratio="
                f"{config.get('tiger_transfer_warmup_ratio', 0.1)}"
                ", ramp_ratio="
                f"{config.get('tiger_transfer_ramp_ratio', 0.2)}"
            )
        elif loss_weighting in {
            "diffgrm_adaptive_ar",
            "diffgrm_adaptive_ar_random",
        }:
            objective_message += (
                ", full_ar_coverage=true, harmonic_view_weights=true, "
                "strength=detached_msp_spread"
            )
        elif loss_weighting == "diffgrm_empirical_msp_share_ar":
            rank_shares = self._diffgrm_empirical_rank_share_values()
            rank_assignment = self._diffgrm_empirical_rank_assignment()
            objective_message += (
                f", rank_assignment={rank_assignment}, "
                "empirical_rank_loss_shares="
                + "/".join(f"{share:.4f}" for share in rank_shares)
                + ", inference=causal_ar"
            )
        elif loss_weighting == "diffgrm_absolute_position_share_ar":
            position_shares = self._diffgrm_absolute_position_share_values()
            objective_message += (
                ", fixed_physical_positions=d1_to_d4, position_loss_shares="
                + "/".join(f"{share:.4f}" for share in position_shares)
                + ", dynamic_msp_order=false, inference=causal_ar"
            )
        elif loss_weighting in self._CAUSAL_MASK_CONTEXT_MODES:
            anchored = loss_weighting.endswith("_anchor_expanded")
            auxiliary_weight = (
                float(config.get("tiger_causal_mask_aux_weight", 0.25))
                if anchored
                else (self.n_digit - 1) / float(self.n_digit)
            )
            objective_message += (
                f", explicit_views={self.n_digit}, causal_mask_context_views="
                f"{self.n_digit - 1}, full_ar_views=1, "
                "context_mask_counts=1_to_n_minus_1, "
                f"context_positions={self.causal_mask_strategy}, target_weights=uniform, "
                f"clean_context_control={bool(config.get('tiger_causal_mask_clean_control', False))}, "
                "priority_probe=detached_clean_causal_MSP_no_dropout, "
                f"auxiliary_weight={auxiliary_weight:.4f}, "
                f"clean_ar_weight={1.0 - auxiliary_weight:.4f}, "
                "attention=causal, inference=causal_ar"
            )
        elif loss_weighting in self._HYBRID_DIFFUSION_AR_MODES:
            objective_message += (
                f", explicit_views={self.n_digit}, diffusion_aux_views="
                f"{self.n_digit - 1}, full_ar_views=1, reduction=view_mean, "
                "diffusion_attention=noncausal, inference=causal_ar"
            )
        elif loss_weighting in self._SELF_CONDITIONED_AR_MODES:
            prefix_policy = (
                "detached_argmax_random_nested"
                if loss_weighting.startswith("random_")
                else "detached_argmax_low_msp"
            )
            objective_message += (
                f", explicit_views={self.n_digit}, self_conditioned_views="
                f"{self.n_digit - 1}, full_ar_views=1, auxiliary_weight="
                f"{config.get('tiger_self_conditioned_aux_weight', 0.25)}, "
                f"prefix_replacement={prefix_policy}, "
                "attention=causal, inference=causal_ar"
            )
        elif loss_weighting in self._STAGED_EXPANDED_MULTIVIEW_MODES:
            objective_message += (
                ", pure_ar_warmup_ratio="
                f"{config.get('tiger_multiview_warmup_ratio', 0.1)}"
                ", after_warmup=100%_diffgrm_matched_four_views, "
                "reduction=view_mean, full_shifted_ar_inputs=true"
            )
        elif loss_weighting in self._EXPANDED_MULTIVIEW_MODES:
            objective_message += (
                ", explicit_views="
                f"{self.n_digit}, matched_causal_probe=true, reduction="
                f"{config.get('tiger_expanded_multiview_reduction', 'view_mean')}"
            )
            if "prefix3_plus_ar" in loss_weighting:
                endpoint_policy = (
                    "msp_lowest" if loss_weighting.startswith("msp_")
                    else "random_without_replacement"
                )
                objective_message += (
                    f", prefix_views={self.n_digit - 1}, full_ar_views=1, "
                    "view_weights=equal, prefix_targets=a1_through_endpoint, "
                    f"endpoint_policy={endpoint_policy}"
                )
            elif "hard3_plus_ar" in loss_weighting:
                objective_message += (
                    ", hard_aux_weight="
                    f"{config.get('tiger_hard3_aux_weight', 0.25)}"
                )
            elif "prefix3_anchor" in loss_weighting:
                prefix_weight = float(
                    config.get("tiger_prefix3_aux_weight", 0.25)
                )
                objective_message += (
                    f", prefix_aux_weight={prefix_weight}, "
                    "three_prefix_views_total_weight=true, "
                    f"clean_ar_view_weight={1.0 - prefix_weight:.4f}"
                )
            elif loss_weighting == "full_repeat_anchor_expanded":
                objective_message += (
                    ", repeated_clean_views=true, clean_view_weight=0.75, "
                    "three_control_views_total_weight="
                    f"{config.get('tiger_self_conditioned_aux_weight', 0.25)}"
                )
            elif "adaptive_multiview" in loss_weighting:
                objective_message += (
                    ", adaptive_aux_share=relative_msp_spread/(1+spread), "
                    "full_ar_share_min=0.5"
                )
            elif "diffgrm_matched_ar" in loss_weighting:
                objective_message += (
                    ", full_shifted_ar_inputs=true, "
                    "diffgrm_view_mean_matched=true"
                )
        print(objective_message)

        self._catalog_prefixes = self._build_catalog_prefixes()
        self._build_catalog_prefix_buffers()
        self._build_position_constraint()

    @property
    def n_parameters(self) -> str:
        count = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return f"{count:,}"

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if any(key.startswith("decoder.block.") for key in state_dict):
            raise RuntimeError(
                "This checkpoint uses the retired T5Stack TIGER decoder. "
                "Retrain TIGER with decoder_backend=aligned_custom; legacy "
                "TIGER decoder weights cannot be converted exactly."
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _build_catalog_prefixes(self) -> list[set[tuple[int, ...]]]:
        prefixes = [set() for _ in range(self.n_digit + 1)]
        for tokens in self.tokenizer.item2tokens.values():
            codebooks = tuple(
                int(token) - self.tokenizer.sid_offset - digit * self.codebook_size
                for digit, token in enumerate(tokens)
            )
            for length in range(1, self.n_digit + 1):
                prefixes[length].add(codebooks[:length])
        return prefixes

    def _build_catalog_prefix_buffers(self) -> None:
        """Compile catalog prefix constraints for batched GPU beam search."""
        for depth in range(self.n_digit):
            if depth == 0:
                parent_prefixes = [tuple()]
            else:
                parent_prefixes = sorted(self._catalog_prefixes[depth])
            parent_to_row = {
                prefix: row for row, prefix in enumerate(parent_prefixes)
            }
            keys = []
            for prefix in parent_prefixes:
                key = 0
                for value in prefix:
                    key = key * self.codebook_size + value
                keys.append(key)
            transitions = torch.zeros(
                len(parent_prefixes),
                self.codebook_size,
                dtype=torch.bool,
            )
            for next_prefix in self._catalog_prefixes[depth + 1]:
                row = parent_to_row[next_prefix[:-1]]
                transitions[row, next_prefix[-1]] = True
            self.register_buffer(
                f"_catalog_prefix_keys_{depth}",
                torch.tensor(keys, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                f"_catalog_prefix_transitions_{depth}",
                transitions,
                persistent=False,
            )

    def _build_position_constraint(self) -> None:
        """Build position-only token vocabularies, without prefix coupling."""
        allowed = torch.zeros(
            self.n_digit, self.codebook_size, dtype=torch.bool
        )
        for tokens in self.tokenizer.item2tokens.values():
            if len(tokens) != self.n_digit:
                continue
            for digit, token in enumerate(tokens):
                code = int(token) - self.tokenizer.sid_offset - digit * self.codebook_size
                if 0 <= code < self.codebook_size:
                    allowed[digit, code] = True
        self.register_buffer("_catalog_position_tokens", allowed, persistent=False)

    def _position_token_mask(self, batch_size: int, beam_size: int, digit: int, device):
        return self._catalog_position_tokens[digit].to(device).view(
            1, 1, self.codebook_size
        ).expand(batch_size, beam_size, -1)

    def _catalog_transition_mask(
        self,
        sequences: torch.Tensor,
        digit: int,
    ) -> torch.Tensor:
        """Return [batch, beam, codebook] legal next-token masks on-device."""
        batch_size, beam_size = sequences.shape[:2]
        prefix_codes = torch.zeros(
            batch_size, beam_size, dtype=torch.long, device=sequences.device
        )
        for previous_digit in range(digit):
            prefix_codes = (
                prefix_codes * self.codebook_size
                + sequences[:, :, previous_digit]
            )
        keys = getattr(self, f"_catalog_prefix_keys_{digit}")
        transitions = getattr(self, f"_catalog_prefix_transitions_{digit}")
        flat_codes = prefix_codes.reshape(-1)
        rows = torch.searchsorted(keys, flat_codes).clamp_max(keys.numel() - 1)
        exact = keys[rows].eq(flat_codes).reshape(batch_size, beam_size)
        allowed = transitions[rows].reshape(
            batch_size, beam_size, self.codebook_size
        )
        return allowed & exact.unsqueeze(-1)

    def _position_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = (
            self.output_adapter(hidden)
            * self.history_encoder.output_embedding_scale
        )
        embedding = self.history_encoder.embedding.weight
        return torch.stack(
            [
                F.linear(
                    hidden[:, digit],
                    embedding[
                        self.tokenizer.sid_offset
                        + digit * self.codebook_size : self.tokenizer.sid_offset
                        + (digit + 1) * self.codebook_size
                    ],
                )
                for digit in range(self.n_digit)
            ],
            dim=1,
        )

    def _decoder_input_ids(self, target: torch.Tensor) -> torch.Tensor:
        decoder_ids = torch.full(
            target.shape,
            int(self.tokenizer.pad_token),
            dtype=torch.long,
            device=target.device,
        )
        if self.n_digit > 1:
            offsets = (
                self.tokenizer.sid_offset
                + torch.arange(self.n_digit - 1, device=target.device)
                * self.codebook_size
            )
            decoder_ids[:, 1:] = target[:, :-1] + offsets
        return decoder_ids

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.ones(
            1, 1, length, length, dtype=torch.bool, device=device
        ).tril()

    def _decode(
        self,
        decoder_ids: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run the shared decoder with TIGER's only structural switch: causality."""
        decoder_embeddings = self.history_encoder.embedding(decoder_ids)
        causal_mask = self._causal_mask(decoder_ids.size(1), decoder_ids.device)
        return self._decode_embeddings(
            decoder_embeddings,
            encoder_hidden,
            encoder_mask,
            attention_mask=causal_mask,
        )

    def _decode_embeddings(
        self,
        decoder_embeddings: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run shared decoder weights under a caller-selected attention condition."""
        decoder_hidden = self.drop(decoder_embeddings)
        cross_attention_mask = encoder_mask[:, None, None, :].bool()
        for block in self.decoder_blocks:
            projected = block.cross_attn.qkv(encoder_hidden)
            key = projected[..., self.n_embd : 2 * self.n_embd]
            value = projected[..., 2 * self.n_embd :]
            block_output = block(
                decoder_hidden,
                encoder_hidden=encoder_hidden,
                attention_mask=attention_mask,
                use_cache=False,
                cross_key_value=torch.cat([key, value], dim=-1),
                cross_attention_mask=cross_attention_mask,
            )
            decoder_hidden = block_output["hidden_states"]
        return self.ln_f(decoder_hidden)

    def _decode_diffusion(
        self,
        target: torch.Tensor,
        mask_positions: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Decode unshifted masked SID tokens with bidirectional self-attention."""
        if not hasattr(self, "mask_emb_table"):
            raise RuntimeError("hybrid diffusion views require mask_emb_table")
        if target.shape != mask_positions.shape:
            raise ValueError("target and mask_positions must have the same shape")
        offsets = (
            self.tokenizer.sid_offset
            + torch.arange(self.n_digit, device=target.device) * self.codebook_size
        )
        token_ids = target.clamp_min(0) + offsets.unsqueeze(0)
        token_embeddings = self.history_encoder.embedding(token_ids)
        mask_embeddings = self.mask_emb_table.weight.unsqueeze(0).expand_as(
            token_embeddings
        )
        decoder_embeddings = torch.where(
            mask_positions.unsqueeze(-1), mask_embeddings, token_embeddings
        )
        return self._decode_embeddings(
            decoder_embeddings,
            encoder_hidden,
            encoder_mask,
            attention_mask=None,
        )

    def _decode_conditional_aux(self, target, mask_positions, encoder_hidden, encoder_mask):
        """One unshifted bidirectional completion view using the existing PAD row.

        Reusing a reserved embedding preserves parameter counts and seeded
        encoder/decoder initialization. All four auxiliary positions remain
        attended; PAD is a learned shared MASK placeholder in this branch.
        """
        offsets = self.tokenizer.sid_offset + torch.arange(self.n_digit, device=target.device) * self.codebook_size
        ids = target + offsets[None, :]
        ids = ids.masked_fill(mask_positions, int(self.tokenizer.pad_token))
        embeddings = self.history_encoder.embedding(ids)
        return self._decode_embeddings(embeddings, encoder_hidden, encoder_mask, attention_mask=None)

    def _conditional_aux_forward(self, target, history_sid, history_mask, encoder_hidden, encoder_mask):
        if target.ndim != 2 or target.shape[1] != self.n_digit or not bool(
            ((target >= 0) & (target < self.codebook_size)).all()
        ):
            raise ValueError("conditional auxiliary training requires four valid raw SID targets")
        valid = torch.ones_like(target, dtype=torch.bool)
        mask, counts, count_probabilities, position_probabilities = self._sample_mdgr_ar_view(
            history_sid, history_mask, target, valid,
            position_strategy=str(self.config.get("tiger_mdgr_position_strategy", "uniform")),
            generator=self._transfer_generator(target.device),
        )
        main_hidden = self._decode(self._decoder_input_ids(target), encoder_hidden, encoder_mask)
        main_logits = self._position_logits(main_hidden)
        devices=[]
        if target.device.type=='cuda':
            devices=[target.device.index if target.device.index is not None else torch.cuda.current_device()]
        seed=(int(self.config.get('rand_seed',2026))+1299709+self._conditional_aux_visits) % (2**63-1)
        self._conditional_aux_visits+=1
        # Keep the clean AR/dropout/DataLoader stream matched to the baseline.
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            if devices:
                auxiliary_generator=torch.Generator(device=target.device).manual_seed(seed)
                torch.cuda.set_rng_state(auxiliary_generator.get_state(),device=target.device)
            auxiliary_hidden = self._decode_conditional_aux(target, mask, encoder_hidden, encoder_mask)
        auxiliary_logits = self._position_logits(auxiliary_hidden)
        smoothing = float(self.config.get("label_smoothing", 0.1))
        main_ce = F.cross_entropy(main_logits.reshape(-1, self.codebook_size), target.reshape(-1),
                                  reduction="none", label_smoothing=smoothing).view_as(target)
        auxiliary_ce = F.cross_entropy(auxiliary_logits.reshape(-1, self.codebook_size), target.reshape(-1),
                                       reduction="none", label_smoothing=smoothing).view_as(target)
        main_loss = main_ce.mean()
        auxiliary_loss = ((auxiliary_ce * mask).sum(dim=1) / counts.to(auxiliary_ce.dtype)).mean()
        alpha = float(self.config.get("tiger_conditional_aux_weight", 0.25))
        result = SimpleNamespace(
            loss=(1-alpha)*main_loss+alpha*auxiliary_loss, logits=main_logits, hidden_states=main_hidden,
            auxiliary_logits=auxiliary_logits, auxiliary_mask=mask, auxiliary_mask_counts=counts,
            auxiliary_count_probabilities=count_probabilities, auxiliary_position_probabilities=position_probabilities,
            main_loss=main_loss.detach(), auxiliary_loss=auxiliary_loss.detach(),
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(main_logits, target)
        if bool(self.config.get("tiger_conditional_aux_stats", True)):
            actual_history_mask = history_mask.bool() if history_mask is not None else history_sid.ge(0).any(dim=-1)
            frequency = (history_sid.eq(target[:, None, :]) & actual_history_mask[:, :, None]).sum(dim=1)
            result.conditional_aux_stats = {
                "samples": counts.new_tensor(target.shape[0]),
                "mask_count_histogram": torch.bincount(counts-1, minlength=self.n_digit),
                "expected_count_histogram": count_probabilities.detach()*target.shape[0],
                "position_count": mask.sum(dim=0),
                "position_correct": (auxiliary_logits.detach().argmax(-1).eq(target) & mask).sum(0),
                "position_ce_sum": (auxiliary_ce.detach()*mask).sum(0),
                "selected_frequency_sum": (frequency*mask).sum(0),
                "selected_zero_frequency_count": (frequency.eq(0)&mask).sum(0),
                "main_loss_sum": main_loss.detach()*target.shape[0],
                "auxiliary_loss_sum": auxiliary_loss.detach()*target.shape[0],
            }
        return result

    def set_train_progress(self, optimizer_step: int, total_steps: int) -> None:
        """Track optimizer-step progress for the MDGR-style AR curriculum."""
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        current_step = min(max(int(optimizer_step) + 1, 0), int(total_steps))
        self._train_progress = current_step / float(total_steps)

    def _staged_multiview_mode(self, weighting: str) -> str | None:
        if weighting == "msp_warmup_then_diffgrm_matched_ar_expanded":
            return "msp_diffgrm_matched_ar_expanded"
        if weighting == "random_warmup_then_diffgrm_matched_ar_expanded":
            return "random_diffgrm_matched_ar_expanded"
        return None

    def _staged_multiview_is_warmup(self) -> bool:
        warmup = float(self.config.get("tiger_multiview_warmup_ratio", 0.1))
        if not 0.0 <= warmup < 1.0:
            raise ValueError("tiger_multiview_warmup_ratio must be in [0, 1)")
        return self._train_progress <= warmup

    def on_train_epoch_start(self, epoch: int) -> str | None:
        weighting = str(self.config.get("tiger_loss_weighting", "none")).lower()
        staged_mode = self._staged_multiview_mode(weighting)
        if staged_mode is None:
            return None
        warmup = float(self.config.get("tiger_multiview_warmup_ratio", 0.1))
        configured_epochs = max(int(self.config.get("epochs", 1)), 1)
        phase = "pure_ar" if epoch / configured_epochs < warmup else "four_view"
        return (
            f"[TIGER] staged four-view epoch={epoch + 1}; phase={phase}; "
            f"switch_ratio={warmup}; after_warmup={staged_mode}"
        )

    def validation_checkpoint_eligible(self) -> bool:
        """Exclude pure-AR warmup checkpoints from staged-view selection."""
        weighting = str(self.config.get("tiger_loss_weighting", "none")).lower()
        if self._staged_multiview_mode(weighting) is None:
            return True
        return not self._staged_multiview_is_warmup()

    def mdgr_ar_curriculum_distribution(
        self,
        progress: float | None = None,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return the MDGR curriculum distribution over 1..L AR targets."""
        strategy = str(
            self.config.get("tiger_mdgr_mask_count_strategy", "curriculum")
        ).lower()
        if strategy == "uniform":
            return torch.full(
                (self.n_digit,),
                1.0 / self.n_digit,
                device=device,
                dtype=dtype,
            )
        if strategy != "curriculum":
            raise ValueError(
                "tiger_mdgr_mask_count_strategy must be one of "
                "['curriculum', 'uniform']"
            )

        gamma = float(
            self.config.get(
                "tiger_mdgr_curriculum_gamma",
                self.config.get("mdgr_gamma", 2.0),
            )
        )
        if gamma <= 0:
            raise ValueError("tiger_mdgr_curriculum_gamma must be positive")
        tau = self._train_progress if progress is None else float(progress)
        tau = min(max(tau, 0.0), 1.0)
        delta = math.cos(math.pi * tau / 2.0) ** gamma
        counts = torch.arange(1, self.n_digit + 1, device=device, dtype=dtype)
        easy_scores = self.n_digit + 1 - counts
        hard_scores = counts
        scores = (1.0 - delta) * hard_scores + delta * easy_scores
        return scores / scores.sum()

    @staticmethod
    def _nested_multiview_masks(
        order: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Build cumulative 1..L supervision views from a position order."""
        if order.shape != valid.shape or order.ndim != 2:
            raise ValueError("order and valid must both have shape [batch, positions]")
        batch_size, n_positions = order.shape
        ordered_valid = valid.gather(1, order)
        view_index = torch.arange(n_positions, device=order.device).view(1, -1, 1)
        rank_index = torch.arange(n_positions, device=order.device).view(1, 1, -1)
        ordered_masks = (rank_index <= view_index) & ordered_valid.unsqueeze(1)
        masks = torch.zeros(
            batch_size,
            n_positions,
            n_positions,
            dtype=torch.bool,
            device=order.device,
        )
        masks.scatter_(
            2,
            order.unsqueeze(1).expand(-1, n_positions, -1),
            ordered_masks,
        )
        return masks

    def _nested_multiview_loss(
        self,
        token_loss: torch.Tensor,
        valid: torch.Tensor,
        order: torch.Tensor,
    ) -> torch.Tensor:
        """Average within each cumulative view, then across valid views."""
        view_masks = self._nested_multiview_masks(order, valid)
        view_counts = view_masks.sum(dim=2)
        view_loss = (
            token_loss.unsqueeze(1) * view_masks.to(token_loss.dtype)
        ).sum(dim=2) / view_counts.clamp_min(1).to(token_loss.dtype)
        valid_views = view_counts.gt(0)
        per_sample = (view_loss * valid_views.to(token_loss.dtype)).sum(dim=1)
        per_sample = per_sample / valid_views.sum(dim=1).clamp_min(1).to(
            token_loss.dtype
        )
        return per_sample[valid.any(dim=1)].mean()

    def _expanded_multiview_masks(
        self,
        mode: str,
        probe_logits: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build matched explicit causal views and return their position order."""
        valid = target.ne(-100)
        if mode in {"full_repeat_expanded", "full_repeat_anchor_expanded"}:
            order = torch.arange(
                self.n_digit, device=target.device
            ).unsqueeze(0).expand_as(target)
            masks = valid.unsqueeze(1).expand(-1, self.n_digit, -1).clone()
            return masks, order
        if mode == "ar_multiview_expanded":
            order = torch.arange(
                self.n_digit, device=target.device
            ).unsqueeze(0).expand_as(target)
        elif mode in {
            "msp_multiview_expanded",
            "msp_hard3_plus_ar_expanded",
            "msp_prefix3_plus_ar_expanded",
            "msp_prefix3_anchor_expanded",
            "msp_adaptive_multiview_expanded",
            "msp_diffgrm_matched_ar_expanded",
        }:
            metric = str(self.config.get("tiger_confidence_metric", "msp")).lower()
            confidence = detached_confidence(probe_logits, metric)
            order = torch.argsort(
                confidence.masked_fill(~valid, float("inf")),
                dim=1,
                stable=True,
            )
        elif mode in {
            "random_multiview_expanded",
            "random_hard3_plus_ar_expanded",
            "random_prefix3_plus_ar_expanded",
            "random_prefix3_anchor_expanded",
            "random_adaptive_multiview_expanded",
            "random_diffgrm_matched_ar_expanded",
        }:
            order = self._random_position_order(valid)
        else:
            raise ValueError(f"unsupported expanded multi-view mode: {mode}")
        if "hard3_plus_ar" in mode:
            masks = torch.zeros(
                target.size(0),
                self.n_digit,
                self.n_digit,
                dtype=torch.bool,
                device=target.device,
            )
            hard_view_count = max(self.n_digit - 1, 0)
            if hard_view_count:
                singleton_positions = order[:, :hard_view_count]
                masks[:, :hard_view_count].scatter_(
                    2, singleton_positions.unsqueeze(-1), True
                )
                masks[:, :hard_view_count] &= valid.unsqueeze(1)
            masks[:, -1] = valid
            return masks, order
        if "prefix3_plus_ar" in mode or "prefix3_anchor" in mode:
            positions = torch.arange(
                self.n_digit, device=target.device
            ).view(1, 1, -1)
            selected_positions = order[:, : self.n_digit - 1].unsqueeze(-1)
            prefix_masks = positions <= selected_positions
            masks = torch.zeros(
                target.size(0),
                self.n_digit,
                self.n_digit,
                dtype=torch.bool,
                device=target.device,
            )
            masks[:, : self.n_digit - 1] = prefix_masks & valid.unsqueeze(1)
            masks[:, -1] = valid
            return masks, order
        return self._nested_multiview_masks(order, valid), order

    def _expanded_multiview_decoder_ids(
        self,
        decoder_ids: torch.Tensor,
        view_masks: torch.Tensor,
        *,
        keep_full_ar_input: bool = False,
    ) -> torch.Tensor:
        """Materialize one causal prefix input for every explicit view."""
        if view_masks.ndim != 3 or view_masks.shape[0] != decoder_ids.shape[0]:
            raise ValueError("view_masks must have shape [batch, views, positions]")
        expanded = decoder_ids.unsqueeze(1).expand(
            -1, view_masks.size(1), -1
        ).clone()
        if keep_full_ar_input:
            return expanded
        positions = torch.arange(
            self.n_digit, device=decoder_ids.device
        ).view(1, 1, -1)
        last_supervised = torch.where(
            view_masks,
            positions,
            torch.full_like(positions, -1),
        ).amax(dim=2, keepdim=True)
        active_prefix = positions <= last_supervised
        return expanded.masked_fill(
            ~active_prefix, int(self.tokenizer.pad_token)
        )

    def _expanded_multiview_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        view_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce physical-view CE using repository- or paper-style scaling."""
        if logits.ndim != 4:
            raise ValueError("expanded logits must have shape [batch, views, positions, vocab]")
        expanded_target = target.unsqueeze(1).expand(-1, logits.size(1), -1)
        token_loss = F.cross_entropy(
            logits.reshape(-1, self.codebook_size),
            expanded_target.reshape(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=float(self.config.get("label_smoothing", 0.1)),
        ).view_as(expanded_target)
        selected = view_masks & expanded_target.ne(-100)
        reduction = str(
            self.config.get(
                "tiger_expanded_multiview_reduction", "view_mean"
            )
        ).lower()
        if reduction == "token_global":
            return (
                token_loss * selected.to(token_loss.dtype)
            ).sum() / selected.sum().clamp_min(1).to(token_loss.dtype)
        if reduction != "view_mean":
            raise ValueError(
                "tiger_expanded_multiview_reduction must be one of "
                "['token_global', 'view_mean']"
            )
        counts = selected.sum(dim=2)
        view_loss = (
            token_loss * selected.to(token_loss.dtype)
        ).sum(dim=2) / counts.clamp_min(1).to(token_loss.dtype)
        valid_views = counts.gt(0)
        per_sample = (
            view_loss * valid_views.to(view_loss.dtype)
        ).sum(dim=1) / valid_views.sum(dim=1).clamp_min(1).to(view_loss.dtype)
        return per_sample[valid_views.any(dim=1)].mean()

    def _adaptive_expanded_multiview_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        view_masks: torch.Tensor,
        probe_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Mix three physical hard views with a confidence-gated AR anchor."""
        if logits.ndim != 4:
            raise ValueError("expanded logits must have shape [batch, views, positions, vocab]")
        expanded_target = target.unsqueeze(1).expand(-1, logits.size(1), -1)
        token_loss = F.cross_entropy(
            logits.reshape(-1, self.codebook_size),
            expanded_target.reshape(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=float(self.config.get("label_smoothing", 0.1)),
        ).view_as(expanded_target)
        selected = view_masks & expanded_target.ne(-100)
        counts = selected.sum(dim=2)
        view_loss = (
            token_loss * selected.to(token_loss.dtype)
        ).sum(dim=2) / counts.clamp_min(1).to(token_loss.dtype)

        full_valid = counts[:, -1].gt(0)
        full_ar_loss = view_loss[:, -1]
        if logits.size(1) == 1:
            return full_ar_loss[full_valid].mean()
        auxiliary_valid = counts[:, :-1].gt(0)
        auxiliary_loss = (
            view_loss[:, :-1] * auxiliary_valid.to(view_loss.dtype)
        ).sum(dim=1) / auxiliary_valid.sum(dim=1).clamp_min(1).to(
            view_loss.dtype
        )

        valid = target.ne(-100)
        confidence = detached_confidence(probe_logits, "msp")
        minimum = confidence.masked_fill(~valid, float("inf")).amin(dim=1)
        maximum = confidence.masked_fill(~valid, float("-inf")).amax(dim=1)
        reliability = (maximum - minimum) / maximum.clamp_min(
            torch.finfo(confidence.dtype).eps
        )
        reliability = reliability.clamp(0.0, 1.0)
        reliability = torch.where(
            valid.any(dim=1), reliability, torch.zeros_like(reliability)
        )
        auxiliary_share = reliability / (1.0 + reliability)
        auxiliary_share = auxiliary_share.to(view_loss.dtype)
        mixed = (
            (1.0 - auxiliary_share) * full_ar_loss
            + auxiliary_share * auxiliary_loss
        )
        valid_samples = full_valid & auxiliary_valid.any(dim=1)
        return mixed[valid_samples].mean()

    def _auxiliary_views_plus_ar_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        view_masks: torch.Tensor,
        *,
        auxiliary_weight_key: str,
    ) -> torch.Tensor:
        """Mix three normalized auxiliary views with one complete AR view."""
        expanded_target = target.unsqueeze(1).expand(-1, logits.size(1), -1)
        token_loss = F.cross_entropy(
            logits.reshape(-1, self.codebook_size),
            expanded_target.reshape(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=float(self.config.get("label_smoothing", 0.1)),
        ).view_as(expanded_target)
        selected = view_masks & expanded_target.ne(-100)
        counts = selected.sum(dim=2)
        view_loss = (
            token_loss * selected.to(token_loss.dtype)
        ).sum(dim=2) / counts.clamp_min(1).to(token_loss.dtype)

        auxiliary_valid = counts[:, :-1].gt(0)
        auxiliary_loss = (
            view_loss[:, :-1] * auxiliary_valid.to(view_loss.dtype)
        ).sum(dim=1) / auxiliary_valid.sum(dim=1).clamp_min(1).to(
            view_loss.dtype
        )
        full_valid = counts[:, -1].gt(0)
        full_ar_loss = view_loss[:, -1]
        alpha = float(self.config.get(auxiliary_weight_key, 0.25))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"{auxiliary_weight_key} must be in [0, 1]")
        valid_samples = full_valid & auxiliary_valid.any(dim=1)
        mixed = (1.0 - alpha) * full_ar_loss + alpha * auxiliary_loss
        return mixed[valid_samples].mean()

    def _hard_singletons_plus_ar_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        view_masks: torch.Tensor,
    ) -> torch.Tensor:
        return self._auxiliary_views_plus_ar_loss(
            logits,
            target,
            view_masks,
            auxiliary_weight_key="tiger_hard3_aux_weight",
        )

    def _causal_multiview_probe(
        self,
        decoder_ids: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score all AR positions without dropout or gradient for matched ordering."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                hidden = self._decode(decoder_ids, encoder_hidden, encoder_mask)
                return self._position_logits(hidden)
        finally:
            if was_training:
                self.train()

    def _diffusion_multiview_probe(
        self,
        target: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Score the all-MASK noncausal state once without gradient or dropout."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                all_masked = torch.ones_like(target, dtype=torch.bool)
                hidden = self._decode_diffusion(
                    target, all_masked, encoder_hidden, encoder_mask
                )
                return self._position_logits(hidden)
        finally:
            if was_training:
                self.train()

    def _hybrid_diffusion_ar_forward(
        self,
        mode: str,
        target: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> SimpleNamespace:
        """Train L-1 noncausal hard views plus one complete causal AR view."""
        reduction = str(
            self.config.get("tiger_expanded_multiview_reduction", "view_mean")
        ).lower()
        if reduction != "view_mean":
            raise ValueError(
                "hybrid diffusion+AR views require "
                "tiger_expanded_multiview_reduction=view_mean"
            )

        valid = target.ne(-100)
        probe_logits = self._diffusion_multiview_probe(
            target, encoder_hidden, encoder_mask
        )
        if mode == "msp_diffusion3_plus_ar_expanded":
            metric = str(self.config.get("tiger_confidence_metric", "msp")).lower()
            confidence = detached_confidence(probe_logits, metric)
            order = torch.argsort(
                confidence.masked_fill(~valid, float("inf")),
                dim=1,
                stable=True,
            )
        elif mode == "random_diffusion3_plus_ar_expanded":
            order = self._random_position_order(valid)
        else:
            raise ValueError(f"unsupported hybrid diffusion+AR mode: {mode}")

        nested_masks = self._nested_multiview_masks(order, valid)
        auxiliary_masks = nested_masks[:, : max(self.n_digit - 1, 0)]
        n_auxiliary = auxiliary_masks.size(1)
        if n_auxiliary:
            expanded_target = target.unsqueeze(1).expand(-1, n_auxiliary, -1)
            expanded_encoder = encoder_hidden.unsqueeze(1).expand(
                -1, n_auxiliary, -1, -1
            )
            expanded_encoder_mask = encoder_mask.unsqueeze(1).expand(
                -1, n_auxiliary, -1
            )
            flat_diffusion_hidden = self._decode_diffusion(
                expanded_target.reshape(-1, self.n_digit),
                auxiliary_masks.reshape(-1, self.n_digit),
                expanded_encoder.reshape(
                    -1, encoder_hidden.size(1), encoder_hidden.size(2)
                ),
                expanded_encoder_mask.reshape(-1, encoder_mask.size(1)),
            )
            diffusion_logits = self._position_logits(flat_diffusion_hidden).view(
                target.size(0),
                n_auxiliary,
                self.n_digit,
                self.codebook_size,
            )
        else:
            diffusion_logits = target.new_empty(
                target.size(0),
                0,
                self.n_digit,
                self.codebook_size,
                dtype=encoder_hidden.dtype,
            )

        ar_decoder_ids = self._decoder_input_ids(target.clamp_min(0))
        ar_hidden = self._decode(ar_decoder_ids, encoder_hidden, encoder_mask)
        ar_logits = self._position_logits(ar_hidden)
        all_logits = torch.cat([diffusion_logits, ar_logits.unsqueeze(1)], dim=1)
        all_masks = torch.cat([auxiliary_masks, valid.unsqueeze(1)], dim=1)
        loss = self._expanded_multiview_loss(all_logits, target, all_masks)

        result = SimpleNamespace(
            loss=loss,
            logits=ar_logits,
            hidden_states=ar_hidden,
            multiview_order=order,
            multiview_masks=all_masks,
            multiview_probe_logits=probe_logits,
            hybrid_view_types=("diffusion",) * n_auxiliary + ("autoregressive",),
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(
                ar_logits, target
            )
        return result

    def single_context_count_distribution(
        self, progress: float | None = None, *, device=None,
    ) -> torch.Tensor:
        """Distribution over 1..L-1 missing prefix tokens (not target digits)."""
        n_prefix = max(self.n_digit - 1, 0)
        counts = torch.arange(1, n_prefix + 1, dtype=torch.float32, device=device)
        if n_prefix == 0:
            return counts
        if self.context_count_strategy == "uniform":
            return torch.full_like(counts, 1.0 / n_prefix)
        tau = self._train_progress if progress is None else float(progress)
        return mdgr_mask_count_distribution(
            n_prefix, tau, self.context_curriculum_gamma, device=device
        )

    def _sample_single_context_mask(self, target: torch.Tensor) -> torch.Tensor:
        """Draw one prefix context per row without reading target token values."""
        masks = torch.zeros_like(target, dtype=torch.bool)
        n_prefix = max(self.n_digit - 1, 0)
        if n_prefix == 0 or self.context_corruption_prob == 0.0:
            return masks
        generator = self._transfer_generator(target.device)
        probabilities = self.single_context_count_distribution(device=target.device)
        counts = torch.multinomial(
            probabilities.expand(target.size(0), -1), 1,
            replacement=True, generator=generator,
        ).squeeze(1) + 1
        valid_prefix = target[:, :-1].ne(-100)
        counts = torch.minimum(counts, valid_prefix.sum(dim=1))
        corrupt = torch.rand(
            target.size(0), device=target.device, generator=generator,
        ).lt(self.context_corruption_prob)
        counts = counts * corrupt.long()
        scores = torch.rand(
            valid_prefix.shape, device=target.device, generator=generator,
        ).masked_fill(~valid_prefix, float("inf"))
        order = torch.argsort(scores, dim=1)
        selected = torch.arange(n_prefix, device=target.device)[None, :].lt(counts[:, None])
        prefix_masks = torch.zeros_like(valid_prefix).scatter(1, order, selected)
        # Decoder slot j+1 contains target j; BOS is never corrupted.
        masks[:, 1:] = prefix_masks & valid_prefix
        return masks

    def _single_context_forward(
        self, target: torch.Tensor, encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> SimpleNamespace:
        input_mask = self._sample_single_context_mask(target)
        decoder_ids = self._decoder_input_ids(target.clamp_min(0))
        # Reuse an existing token embedding instead of adding MASK parameters.
        # _decode uses a causal mask, so this placeholder is still attended.
        decoder_ids = decoder_ids.masked_fill(input_mask, int(self.tokenizer.pad_token))
        hidden = self._decode(decoder_ids, encoder_hidden, encoder_mask)
        logits = self._position_logits(hidden)
        result = SimpleNamespace(
            loss=self._training_loss(logits, target), logits=logits,
            hidden_states=hidden, single_context_input_mask=input_mask,
            context_mask_counts=input_mask.sum(dim=1),
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(logits, target)
        return result

    def _causal_mask_priority_order(self, target, confidence=None):
        """Rank source tokens, before shifting their selected slots by one."""
        valid = target[:, :-1].ne(-100)
        if self.causal_mask_strategy in {"low_confidence", "high_confidence"}:
            if confidence is None or confidence.shape != target.shape:
                raise ValueError("confidence must have shape [batch, n_digit]")
            if not bool(torch.isfinite(confidence).all()):
                raise ValueError("confidence must be finite")
            scores = confidence.detach()[:, :-1]
            if self.causal_mask_strategy == "high_confidence":
                scores = -scores
        else:
            scores = torch.rand(valid.shape, device=target.device,
                                generator=self._transfer_generator(target.device))
        return scores.masked_fill(~valid, float("inf")).argsort(dim=1, stable=True)

    def _causal_mask_context_input_masks(
        self,
        target: torch.Tensor,
        confidence: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample 1..L-1 distinct causal-prefix corruptions plus a clean view."""
        if target.ndim != 2 or target.size(1) != self.n_digit:
            raise ValueError("target must have shape [batch, n_digit]")
        batch_size = target.size(0)
        n_prefix_tokens = max(self.n_digit - 1, 0)
        masks = torch.zeros(
            batch_size,
            self.n_digit,
            self.n_digit,
            dtype=torch.bool,
            device=target.device,
        )
        if n_prefix_tokens == 0:
            return masks

        prefix_valid = target[:, :n_prefix_tokens].ne(-100)
        if self.causal_mask_strategy != "random":
            order = self._causal_mask_priority_order(target, confidence)
        for view_index, mask_count in enumerate(
            range(1, n_prefix_tokens + 1)
        ):
            if self.causal_mask_strategy == "random":
                order = self._causal_mask_priority_order(target)
            ordered_valid = prefix_valid.gather(1, order)
            selected_ranks = (
                torch.arange(n_prefix_tokens, device=target.device)
                .unsqueeze(0)
                .lt(mask_count)
            )
            selected = selected_ranks & ordered_valid
            source_mask = torch.zeros_like(prefix_valid)
            source_mask.scatter_(1, order, selected)
            # Decoder slot 0 is the BOS/PAD input. Slot j+1 contains target j.
            masks[:, view_index, 1:] = source_mask
        return masks

    def _causal_mask_context_forward(
        self,
        mode: str,
        target: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> SimpleNamespace:
        """Train on three corrupted causal contexts and one clean AR context."""
        reduction = str(
            self.config.get("tiger_expanded_multiview_reduction", "view_mean")
        ).lower()
        if reduction != "view_mean":
            raise ValueError(
                "causal MASK-context views require "
                "tiger_expanded_multiview_reduction=view_mean"
            )
        if not hasattr(self, "causal_mask_emb_table"):
            raise RuntimeError(
                "causal MASK-context views require causal_mask_emb_table"
            )

        decoder_ids = self._decoder_input_ids(target.clamp_min(0))
        probe_logits = self._causal_multiview_probe(
            decoder_ids, encoder_hidden, encoder_mask
        )
        confidence = None
        if self.causal_mask_strategy in {"low_confidence", "high_confidence"}:
            confidence = detached_confidence(probe_logits, "msp")
        input_masks = self._causal_mask_context_input_masks(target, confidence)
        if self.config.get("tiger_causal_mask_clean_control", False):
            # Keep sampling, model capacity and the decoder path matched to Aux-25.
            input_masks = torch.zeros_like(input_masks)
        batch_size, n_views, _ = input_masks.shape
        expanded_ids = decoder_ids.unsqueeze(1).expand(-1, n_views, -1)
        decoder_embeddings = self.history_encoder.embedding(
            expanded_ids.reshape(batch_size * n_views, self.n_digit)
        ).view(batch_size, n_views, self.n_digit, self.n_embd)

        mask_embeddings = torch.zeros_like(decoder_embeddings)
        if self.n_digit > 1:
            mask_embeddings[:, :, 1:, :] = self.causal_mask_emb_table.weight[
                : self.n_digit - 1
            ].view(1, 1, self.n_digit - 1, self.n_embd)
        decoder_embeddings = torch.where(
            input_masks.unsqueeze(-1), mask_embeddings, decoder_embeddings
        )

        expanded_encoder = encoder_hidden.unsqueeze(1).expand(
            -1, n_views, -1, -1
        ).reshape(batch_size * n_views, encoder_hidden.size(1), -1)
        expanded_encoder_mask = encoder_mask.unsqueeze(1).expand(
            -1, n_views, -1
        ).reshape(batch_size * n_views, -1)
        flat_hidden = self._decode_embeddings(
            decoder_embeddings.reshape(
                batch_size * n_views, self.n_digit, self.n_embd
            ),
            expanded_encoder,
            expanded_encoder_mask,
            attention_mask=self._causal_mask(self.n_digit, target.device),
        )
        expanded_hidden = flat_hidden.view(
            batch_size, n_views, self.n_digit, self.n_embd
        )
        expanded_logits = self._position_logits(flat_hidden).view(
            batch_size,
            n_views,
            self.n_digit,
            self.codebook_size,
        )

        valid = target.ne(-100)
        loss_masks = valid.unsqueeze(1).expand(-1, n_views, -1)
        if mode == "random_causal_mask3_anchor_expanded":
            loss = self._auxiliary_views_plus_ar_loss(
                expanded_logits,
                target,
                loss_masks,
                auxiliary_weight_key="tiger_causal_mask_aux_weight",
            )
        elif mode == "random_causal_mask3_plus_ar_expanded":
            loss = self._expanded_multiview_loss(
                expanded_logits, target, loss_masks
            )
        else:
            raise ValueError(f"unsupported causal MASK-context mode: {mode}")

        result = SimpleNamespace(
            loss=loss,
            logits=expanded_logits[:, -1],
            hidden_states=expanded_hidden[:, -1],
            multiview_masks=loss_masks,
            multiview_probe_logits=probe_logits,
            causal_context_input_masks=input_masks,
            hybrid_view_types=("causal_mask_context",) * (n_views - 1)
            + ("autoregressive",),
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(
                expanded_logits[:, -1], target
            )
        return result

    def _self_conditioned_multiview_inputs(
        self,
        target: torch.Tensor,
        decoder_ids: torch.Tensor,
        probe_logits: torch.Tensor,
        mode: str = "msp_self_conditioned3_plus_ar_expanded",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build three nested predicted-prefix views plus one clean AR view."""
        valid = target.ne(-100)
        prefix_candidates = valid.clone()
        prefix_candidates[:, -1] = False
        if mode == "msp_self_conditioned3_plus_ar_expanded":
            confidence = detached_confidence(probe_logits, "msp")
            order = torch.argsort(
                confidence.masked_fill(~prefix_candidates, float("inf")),
                dim=1,
                stable=True,
            )
        elif mode == "random_self_conditioned3_plus_ar_expanded":
            order = self._random_position_order(prefix_candidates)
        else:
            raise ValueError(f"unsupported self-conditioned mode: {mode}")
        predicted_codes = probe_logits.detach().argmax(dim=-1)
        views = []
        for count in range(1, self.n_digit):
            selected = order[:, :count]
            selected_valid = prefix_candidates.gather(1, selected)
            selected_codes = predicted_codes.gather(1, selected)
            selected_token_ids = (
                selected_codes
                + self.tokenizer.sid_offset
                + selected * self.codebook_size
            )
            input_positions = selected + 1
            view = decoder_ids.clone()
            current = view.gather(1, input_positions)
            view.scatter_(
                1,
                input_positions,
                torch.where(selected_valid, selected_token_ids, current),
            )
            views.append(view)
        views.append(decoder_ids)
        return torch.stack(views, dim=1), order

    def _self_conditioned_multiview_forward(
        self,
        mode: str,
        target: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> SimpleNamespace:
        """Train causal AR on nested model-predicted prefixes with an AR anchor."""
        decoder_ids = self._decoder_input_ids(target.clamp_min(0))
        probe_logits = self._causal_multiview_probe(
            decoder_ids, encoder_hidden, encoder_mask
        )
        expanded_ids, order = self._self_conditioned_multiview_inputs(
            target, decoder_ids, probe_logits, mode=mode
        )
        batch_size, n_views, _ = expanded_ids.shape
        expanded_encoder = encoder_hidden.unsqueeze(1).expand(
            -1, n_views, -1, -1
        ).reshape(batch_size * n_views, encoder_hidden.size(1), -1)
        expanded_encoder_mask = encoder_mask.unsqueeze(1).expand(
            -1, n_views, -1
        ).reshape(batch_size * n_views, -1)
        flat_hidden = self._decode(
            expanded_ids.reshape(batch_size * n_views, self.n_digit),
            expanded_encoder,
            expanded_encoder_mask,
        )
        expanded_hidden = flat_hidden.reshape(
            batch_size, n_views, self.n_digit, -1
        )
        expanded_logits = self._position_logits(flat_hidden).reshape(
            batch_size,
            n_views,
            self.n_digit,
            self.codebook_size,
        )
        valid = target.ne(-100)
        view_masks = valid.unsqueeze(1).expand(-1, n_views, -1)
        loss = self._auxiliary_views_plus_ar_loss(
            expanded_logits,
            target,
            view_masks,
            auxiliary_weight_key="tiger_self_conditioned_aux_weight",
        )
        result = SimpleNamespace(
            loss=loss,
            logits=expanded_logits[:, -1],
            hidden_states=expanded_hidden[:, -1],
            multiview_order=order,
            multiview_masks=view_masks,
            multiview_probe_logits=probe_logits,
            self_conditioned_decoder_ids=expanded_ids,
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(
                probe_logits, target
            )
        return result

    def _expanded_multiview_forward(
        self,
        mode: str,
        target: torch.Tensor,
        encoder_hidden: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> SimpleNamespace:
        """Train four physical views while keeping every prediction causal."""
        decoder_ids = self._decoder_input_ids(target.clamp_min(0))
        probe_logits = self._causal_multiview_probe(
            decoder_ids, encoder_hidden, encoder_mask
        )
        view_masks, order = self._expanded_multiview_masks(
            mode, probe_logits, target
        )
        diffgrm_matched_ar = "diffgrm_matched_ar" in mode
        if diffgrm_matched_ar:
            reduction = str(
                self.config.get(
                    "tiger_expanded_multiview_reduction", "view_mean"
                )
            ).lower()
            if reduction != "view_mean":
                raise ValueError(
                    "diffgrm-matched AR views require "
                    "tiger_expanded_multiview_reduction=view_mean"
                )
        expanded_ids = self._expanded_multiview_decoder_ids(
            decoder_ids,
            view_masks,
            keep_full_ar_input=diffgrm_matched_ar,
        )
        batch_size, n_views, _ = expanded_ids.shape
        expanded_encoder = encoder_hidden.unsqueeze(1).expand(
            -1, n_views, -1, -1
        ).reshape(batch_size * n_views, encoder_hidden.size(1), -1)
        expanded_encoder_mask = encoder_mask.unsqueeze(1).expand(
            -1, n_views, -1
        ).reshape(batch_size * n_views, -1)
        flat_hidden = self._decode(
            expanded_ids.reshape(batch_size * n_views, self.n_digit),
            expanded_encoder,
            expanded_encoder_mask,
        )
        expanded_hidden = flat_hidden.view(
            batch_size, n_views, self.n_digit, -1
        )
        expanded_logits = self._position_logits(flat_hidden).view(
            batch_size,
            n_views,
            self.n_digit,
            self.codebook_size,
        )
        if mode == "full_repeat_anchor_expanded":
            loss = self._auxiliary_views_plus_ar_loss(
                expanded_logits,
                target,
                view_masks,
                auxiliary_weight_key="tiger_self_conditioned_aux_weight",
            )
        elif "prefix3_anchor" in mode:
            loss = self._auxiliary_views_plus_ar_loss(
                expanded_logits,
                target,
                view_masks,
                auxiliary_weight_key="tiger_prefix3_aux_weight",
            )
        elif "hard3_plus_ar" in mode:
            loss = self._hard_singletons_plus_ar_loss(
                expanded_logits, target, view_masks
            )
        elif "adaptive_multiview" in mode:
            loss = self._adaptive_expanded_multiview_loss(
                expanded_logits,
                target,
                view_masks,
                probe_logits,
            )
        else:
            loss = self._expanded_multiview_loss(
                expanded_logits, target, view_masks
            )
        result = SimpleNamespace(
            loss=loss,
            logits=expanded_logits[:, -1],
            hidden_states=expanded_hidden[:, -1],
            multiview_order=order,
            multiview_masks=view_masks,
            multiview_probe_logits=probe_logits,
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(
                probe_logits, target
            )
        return result

    @staticmethod
    def _mean_ar_loss(
        token_loss: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        per_sample = (token_loss * valid.to(token_loss.dtype)).sum(dim=1)
        per_sample = per_sample / valid.sum(dim=1).clamp_min(1).to(
            token_loss.dtype
        )
        return per_sample[valid.any(dim=1)].mean()

    def transfer_auxiliary_weight(self, progress: float | None = None) -> float:
        """Warm up on plain AR, then ramp both transfer methods identically."""
        maximum = float(self.config.get("tiger_transfer_aux_weight", 0.25))
        warmup = float(self.config.get("tiger_transfer_warmup_ratio", 0.1))
        ramp = float(self.config.get("tiger_transfer_ramp_ratio", 0.2))
        if not 0.0 <= maximum <= 1.0:
            raise ValueError("tiger_transfer_aux_weight must be in [0, 1]")
        if not 0.0 <= warmup <= 1.0:
            raise ValueError("tiger_transfer_warmup_ratio must be in [0, 1]")
        if ramp < 0.0 or warmup + ramp > 1.0:
            raise ValueError(
                "tiger_transfer_ramp_ratio must be non-negative and "
                "warmup_ratio + ramp_ratio must not exceed 1"
            )
        tau = self._train_progress if progress is None else float(progress)
        tau = min(max(tau, 0.0), 1.0)
        if warmup == 0.0 and ramp == 0.0:
            return maximum
        if tau <= warmup:
            return 0.0
        if ramp == 0.0:
            return maximum
        return maximum * min((tau - warmup) / ramp, 1.0)

    def _transfer_generator(self, device: torch.device) -> torch.Generator:
        key = (device.type, device.index)
        generator = self._transfer_generators.get(key)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(self.config.get("rand_seed", 2024)) + 104729)
            self._transfer_generators[key] = generator
        return generator

    def _random_position_order(
        self,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.rand(
            valid.shape,
            device=valid.device,
            generator=self._transfer_generator(valid.device),
        )
        return torch.argsort(
            scores.masked_fill(~valid, float("inf")),
            dim=1,
            stable=True,
        )

    def _diffgrm_adaptive_harmonic_weights(
        self,
        logits: torch.Tensor,
        valid: torch.Tensor,
        *,
        random_order: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transfer DiffGRM view-mean weights without dropping AR targets."""
        confidence = detached_confidence(logits, "msp")
        if random_order:
            order = self._random_position_order(valid)
        else:
            order = torch.argsort(
                confidence.masked_fill(~valid, float("inf")),
                dim=1,
                stable=True,
            )

        counts = valid.sum(dim=1)
        has_valid = counts.gt(0)
        minimum = confidence.masked_fill(~valid, float("inf")).amin(dim=1)
        maximum = confidence.masked_fill(~valid, float("-inf")).amax(dim=1)
        spread_limit = max(
            1.0 - 1.0 / float(self.codebook_size),
            torch.finfo(confidence.dtype).eps,
        )
        reliability = ((maximum - minimum) / spread_limit).clamp(0.0, 1.0)
        reliability = torch.where(
            has_valid, reliability, torch.zeros_like(reliability)
        )

        n_positions = valid.size(1)
        ranks = torch.arange(
            n_positions, device=valid.device, dtype=torch.long
        ).view(1, n_positions, 1)
        view_sizes = torch.arange(
            1,
            n_positions + 1,
            device=valid.device,
            dtype=confidence.dtype,
        ).view(1, 1, n_positions)
        included = (view_sizes > ranks) & (
            view_sizes <= counts.view(-1, 1, 1)
        )
        ordered_harmonic = (
            included.to(confidence.dtype) / view_sizes
        ).sum(dim=2)
        harmonic = torch.zeros_like(confidence)
        harmonic.scatter_(1, order, ordered_harmonic)
        harmonic *= valid.to(harmonic.dtype)

        weights = valid.to(confidence.dtype) + reliability.unsqueeze(1) * (
            harmonic - valid.to(confidence.dtype)
        )
        normalizer = weights.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(weights.dtype).eps
        )
        weights = weights * counts.to(weights.dtype).unsqueeze(1) / normalizer
        weights *= valid.to(weights.dtype)
        return weights.detach(), reliability.detach(), order

    def _mdgr_ar_position_distribution(
        self,
        history_sid: torch.Tensor | None,
        history_mask: torch.Tensor | None,
        target: torch.Tensor,
        valid: torch.Tensor,
        strategy: str | None = None,
    ) -> torch.Tensor:
        if strategy is None:
            strategy = self.config.get(
                "tiger_mdgr_position_strategy", "history_aware"
            )
        strategy = str(strategy).lower()
        if strategy == "uniform":
            probabilities = valid.to(torch.float32)
            return probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(
                1.0
            )
        if strategy != "history_aware":
            raise ValueError(
                "tiger_mdgr_position_strategy must be one of "
                "['history_aware', 'uniform']"
            )
        probabilities, _ = self._mdgr_history_difficulty_weights(
            history_sid,
            history_mask,
            target,
            valid,
        )
        return probabilities

    def _sample_mdgr_ar_view(
        self,
        history_sid: torch.Tensor | None,
        history_mask: torch.Tensor | None,
        target: torch.Tensor,
        valid: torch.Tensor,
        *,
        position_strategy: str | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample one curriculum-sized, history-aware AR supervision view."""
        probabilities = self.mdgr_ar_curriculum_distribution(device=target.device)
        batch_size = target.size(0)
        mask_counts = torch.multinomial(
            probabilities.expand(batch_size, -1),
            num_samples=1,
            replacement=True,
            generator=generator,
        ).squeeze(1) + 1
        mask_counts = torch.minimum(mask_counts, valid.sum(dim=1).clamp_min(1))
        position_probabilities = self._mdgr_ar_position_distribution(
            history_sid,
            history_mask,
            target,
            valid,
            strategy=position_strategy,
        )
        # All production SIDs contain L valid digits. The tiny fallback mass
        # keeps multinomial well-defined for diagnostic batches with ignored labels.
        sampling_probabilities = position_probabilities
        if str(self.config.get("tiger_loss_weighting", "none")).lower() != "mdgr_conditional_aux":
            sampling_probabilities = sampling_probabilities + valid.to(
                position_probabilities.dtype
            ) * torch.finfo(position_probabilities.dtype).eps
        position_order = torch.multinomial(
            sampling_probabilities,
            num_samples=self.n_digit,
            replacement=False,
            generator=generator,
        )
        take = (
            torch.arange(self.n_digit, device=target.device).unsqueeze(0)
            < mask_counts.unsqueeze(1)
        )
        selected = torch.zeros_like(valid)
        selected.scatter_(1, position_order, take)
        selected &= valid
        return selected, mask_counts, probabilities, position_probabilities

    def _mdgr_curriculum_ar_loss(
        self,
        token_loss: torch.Tensor,
        valid: torch.Tensor,
        history_sid: torch.Tensor | None,
        history_mask: torch.Tensor | None,
        target: torch.Tensor,
        *,
        auxiliary_weight: float | None = None,
        position_strategy: str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if position_strategy is None and generator is None:
            selected, _, count_probabilities, _ = self._sample_mdgr_ar_view(
                history_sid,
                history_mask,
                target,
                valid,
            )
        else:
            selected, _, count_probabilities, _ = self._sample_mdgr_ar_view(
                history_sid,
                history_mask,
                target,
                valid,
                position_strategy=position_strategy,
                generator=generator,
            )
        possible_counts = torch.arange(
            1,
            self.n_digit + 1,
            device=token_loss.device,
            dtype=token_loss.dtype,
        )
        expected_count = (
            count_probabilities.to(token_loss.dtype) * possible_counts
        ).sum().clamp_min(1.0)
        curriculum_loss = (
            token_loss * selected.to(token_loss.dtype)
        ).sum(dim=1) / expected_count
        base_loss = self._mean_ar_loss(token_loss, valid)
        if auxiliary_weight is None:
            auxiliary_weight = float(
                self.config.get("tiger_mdgr_curriculum_aux_weight", 0.5)
            )
        if not 0.0 <= auxiliary_weight <= 1.0:
            raise ValueError(
                "tiger_mdgr_curriculum_aux_weight must be in the range [0, 1]"
            )
        curriculum_loss = curriculum_loss[valid.any(dim=1)].mean()
        return (
            (1.0 - auxiliary_weight) * base_loss
            + auxiliary_weight * curriculum_loss
        )

    def _training_loss(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        history_sid: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        token_loss = F.cross_entropy(
            logits.reshape(-1, self.codebook_size),
            target.reshape(-1),
            ignore_index=-100,
            reduction="none",
            label_smoothing=float(self.config.get("label_smoothing", 0.1)),
        ).view_as(target)
        valid = target.ne(-100)
        weighting = str(
            self.config.get("tiger_loss_weighting", "none")
        ).lower()
        if (
            weighting in {"none", "sampled_causal_context_ar"}
            or weighting in self._STAGED_EXPANDED_MULTIVIEW_MODES
        ):
            # Staged modes reach this path only during their pure-AR warmup.
            # After the switch, forward() dispatches them to the explicit
            # four-view objective before _training_loss() is called.
            return token_loss[valid].mean()
        if weighting not in {
            "low_confidence",
            "diffgrm_ocn",
            "ar_multiview",
            "msp_multiview",
            "confidence_rank_4321",
            "loss_rank_4321",
            "mdgr_history_aware",
            "mdgr_history_aux",
            "mdgr_curriculum_ar",
            "diffgrm_transfer_ar",
            "diffgrm_transfer_ar_random",
            "mdgr_transfer_ar",
            "mdgr_transfer_ar_random",
            "diffgrm_adaptive_ar",
            "diffgrm_adaptive_ar_random",
            "diffgrm_empirical_msp_share_ar",
            "diffgrm_absolute_position_share_ar",
            "diffgrm_uniform_share_ar",
        }:
            raise ValueError(
                "tiger_loss_weighting must be one of "
                "['none', 'low_confidence', 'diffgrm_ocn', "
                "'ar_multiview', 'msp_multiview', "
                "'confidence_rank_4321', 'loss_rank_4321', "
                "'mdgr_history_aware', 'mdgr_history_aux', "
                "'mdgr_curriculum_ar', 'diffgrm_transfer_ar', "
                "'diffgrm_transfer_ar_random', 'mdgr_transfer_ar', "
                "'mdgr_transfer_ar_random', 'diffgrm_adaptive_ar', "
                "'diffgrm_adaptive_ar_random', "
                "'diffgrm_empirical_msp_share_ar', "
                "'diffgrm_absolute_position_share_ar', "
                "'diffgrm_uniform_share_ar']"
            )

        if weighting == "diffgrm_empirical_msp_share_ar":
            weights, _, _ = self._diffgrm_empirical_msp_loss_weights(
                logits,
                valid,
                dtype=token_loss.dtype,
                target=target,
            )
            per_sample = (token_loss * weights).sum(dim=1)
            return per_sample[valid.any(dim=1)].mean()

        if weighting == "diffgrm_absolute_position_share_ar":
            weights = self._diffgrm_absolute_position_loss_weights(
                valid,
                dtype=token_loss.dtype,
            )
            per_sample = (token_loss * weights).sum(dim=1)
            return per_sample[valid.any(dim=1)].mean()

        if weighting == "diffgrm_uniform_share_ar":
            # 使用平均权重（每个位置 0.25），不进行置信度分析
            weights = self._diffgrm_uniform_loss_weights(
                valid,
                dtype=token_loss.dtype,
            )
            per_sample = (token_loss * weights).sum(dim=1)
            return per_sample[valid.any(dim=1)].mean()

        if weighting in {
            "diffgrm_adaptive_ar",
            "diffgrm_adaptive_ar_random",
        }:
            weights, _, _ = self._diffgrm_adaptive_harmonic_weights(
                logits,
                valid,
                random_order=weighting.endswith("_random"),
            )
            per_sample = (token_loss * weights.to(token_loss.dtype)).sum(dim=1)
            per_sample = per_sample / valid.sum(dim=1).clamp_min(1).to(
                token_loss.dtype
            )
            return per_sample[valid.any(dim=1)].mean()

        transfer_modes = {
            "diffgrm_transfer_ar",
            "diffgrm_transfer_ar_random",
            "mdgr_transfer_ar",
            "mdgr_transfer_ar_random",
        }
        if weighting in transfer_modes:
            base_loss = self._mean_ar_loss(token_loss, valid)
            auxiliary_weight = self.transfer_auxiliary_weight()
            if auxiliary_weight == 0.0:
                return base_loss
            if weighting.startswith("diffgrm_transfer"):
                if weighting.endswith("_random"):
                    order = self._random_position_order(valid)
                else:
                    metric = str(
                        self.config.get("tiger_confidence_metric", "msp")
                    ).lower()
                    confidence = detached_confidence(logits, metric)
                    order = torch.argsort(
                        confidence.masked_fill(~valid, float("inf")),
                        dim=1,
                        stable=True,
                    )
                auxiliary_loss = self._nested_multiview_loss(
                    token_loss,
                    valid,
                    order,
                )
                return (
                    (1.0 - auxiliary_weight) * base_loss
                    + auxiliary_weight * auxiliary_loss
                )

            position_strategy = (
                "uniform" if weighting.endswith("_random") else "history_aware"
            )
            return self._mdgr_curriculum_ar_loss(
                token_loss,
                valid,
                history_sid,
                history_mask,
                target,
                auxiliary_weight=auxiliary_weight,
                position_strategy=position_strategy,
                generator=self._transfer_generator(token_loss.device),
            )

        if weighting == "ar_multiview":
            order = torch.arange(
                token_loss.size(1), device=token_loss.device
            ).unsqueeze(0).expand_as(target)
            return self._nested_multiview_loss(token_loss, valid, order)

        if weighting == "mdgr_curriculum_ar":
            return self._mdgr_curriculum_ar_loss(
                token_loss,
                valid,
                history_sid,
                history_mask,
                target,
            )

        if weighting in {"mdgr_history_aware", "mdgr_history_aux"}:
            weights, _ = self._mdgr_history_difficulty_weights(
                history_sid,
                history_mask,
                target,
                valid,
            )
            weights = weights.to(token_loss.dtype)
            hard_loss = (token_loss * weights).sum(dim=1)
            if weighting == "mdgr_history_aware":
                per_sample = hard_loss
            else:
                auxiliary_weight = float(
                    self.config.get("tiger_mdgr_aux_weight", 0.25)
                )
                if not 0.0 <= auxiliary_weight <= 1.0:
                    raise ValueError(
                        "tiger_mdgr_aux_weight must be in the range [0, 1]"
                    )
                base_loss = (token_loss * valid.to(token_loss.dtype)).sum(
                    dim=1
                ) / valid.sum(dim=1).clamp_min(1).to(token_loss.dtype)
                per_sample = (
                    (1.0 - auxiliary_weight) * base_loss
                    + auxiliary_weight * hard_loss
                )
            return per_sample[valid.any(dim=1)].mean()

        if weighting == "loss_rank_4321":
            if token_loss.size(1) != 4:
                raise ValueError(
                    "loss_rank_4321 requires exactly four SID positions"
                )
            # Rank each sample's current token losses without differentiating
            # through the discrete ordering. The weighted losses still carry
            # their normal gradients.
            ranked_positions = torch.argsort(
                token_loss.detach().masked_fill(~valid, float("inf")),
                dim=1,
                descending=False,
                stable=True,
            )
            rank_weights = token_loss.new_tensor([4.0, 3.0, 2.0, 1.0])
            weights = torch.zeros_like(token_loss).scatter(
                1,
                ranked_positions,
                rank_weights.unsqueeze(0).expand_as(token_loss),
            )
            weights = weights * valid.to(token_loss.dtype)
            return (token_loss * weights).sum() / weights.sum().clamp_min(1.0)

        metric = str(self.config.get("tiger_confidence_metric", "msp")).lower()
        confidence = detached_confidence(logits, metric)

        if weighting == "confidence_rank_4321":
            if token_loss.size(1) != 4:
                raise ValueError(
                    "confidence_rank_4321 requires exactly four SID positions"
                )
            ranked_positions = torch.argsort(
                confidence.masked_fill(~valid, float("inf")),
                dim=1,
                descending=False,
                stable=True,
            )
            rank_weights = token_loss.new_tensor([4.0, 3.0, 2.0, 1.0])
            weights = torch.zeros_like(token_loss).scatter(
                1,
                ranked_positions,
                rank_weights.unsqueeze(0).expand_as(token_loss),
            )
            weights = weights * valid.to(token_loss.dtype)
            return (token_loss * weights).sum() / weights.sum().clamp_min(1.0)

        if weighting in {"diffgrm_ocn", "msp_multiview"}:
            order = torch.argsort(
                confidence.masked_fill(~valid, float("inf")),
                dim=1,
                stable=True,
            )
            return self._nested_multiview_loss(token_loss, valid, order)

        low_confidence_weight = float(
            self.config.get("tiger_low_confidence_weight", 2.0)
        )
        if low_confidence_weight <= 0:
            raise ValueError("tiger_low_confidence_weight must be positive")
        confidence = confidence.masked_fill(~valid, float("inf"))
        lowest_confidence_position = confidence.argmin(dim=1, keepdim=True)
        selected = torch.zeros_like(valid)
        selected.scatter_(1, lowest_confidence_position, True)
        selected &= valid
        weights = valid.to(token_loss.dtype)
        weights = weights + selected.to(token_loss.dtype) * (
            low_confidence_weight - 1.0
        )
        return (token_loss * weights).sum() / weights.sum().clamp_min(1.0)

    def _mdgr_history_difficulty_weights(
        self,
        history_sid: torch.Tensor | None,
        history_mask: torch.Tensor | None,
        target: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfer MDGR's inverse-history-frequency difficulty to AR loss."""
        if history_sid is None:
            raise ValueError(
                "mdgr_history_aware requires history_sid for difficulty weights"
            )
        if history_mask is None:
            history_mask = history_sid.ge(0).any(dim=-1)
        history_mask = history_mask.to(device=history_sid.device, dtype=torch.bool)
        if valid is None:
            valid = target.ne(-100)
        epsilon = float(
            self.config.get(
                "tiger_mdgr_history_epsilon",
                self.config.get("mdgr_history_epsilon", 1.0e-6),
            )
        )
        if epsilon <= 0:
            raise ValueError("tiger_mdgr_history_epsilon must be positive")

        frequencies = (
            history_sid.eq(target.unsqueeze(1))
            & history_mask.unsqueeze(-1)
            & valid.unsqueeze(1)
        ).sum(dim=1).to(dtype=torch.float32)
        inverse_frequency = 1.0 / (frequencies + epsilon)
        inverse_frequency = inverse_frequency * valid.to(inverse_frequency.dtype)
        weights = inverse_frequency / inverse_frequency.sum(
            dim=1, keepdim=True
        ).clamp_min(torch.finfo(inverse_frequency.dtype).eps)
        return weights, frequencies

    @staticmethod
    def _build_training_msp_stats(
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return additive teacher-forced MSP moments for epoch aggregation."""
        valid = target.ne(-100)
        confidence = detached_confidence(logits, "msp")
        masked_confidence = confidence.masked_fill(~valid, 0.0)
        return {
            "msp_sum": masked_confidence.sum(dim=0, dtype=torch.float64),
            "msp_square_sum": masked_confidence.square().sum(
                dim=0, dtype=torch.float64
            ),
            "msp_count": valid.sum(dim=0).to(torch.float64),
        }

    @torch.inference_mode()
    def teacher_forced_difficulty_probe(
        self, batch: dict
    ) -> dict[str, torch.Tensor]:
        """Score all SID targets under TIGER's standard teacher-forced AR state."""
        device = next(self.parameters()).device
        history_sid = batch["history_sid"].to(device)
        history_mask = batch.get("history_mask")
        if history_mask is not None:
            history_mask = history_mask.to(device)
        labels = batch.get("labels")
        if labels is None:
            labels = batch.get("decoder_labels")
        if labels is None:
            raise KeyError("difficulty probe requires labels or decoder_labels")
        labels = labels.to(device).long().clamp(0, self.codebook_size - 1)
        if labels.shape != (history_sid.size(0), self.n_digit):
            raise ValueError(
                "difficulty probe labels must have shape "
                f"[B, {self.n_digit}], got {tuple(labels.shape)}"
            )

        encoder_hidden, encoder_mask = self.history_encoder(
            history_sid, history_mask
        )
        decoder_ids = self._decoder_input_ids(labels)
        decoder_hidden = self._decode(
            decoder_ids, encoder_hidden, encoder_mask
        )
        logits = self._position_logits(decoder_hidden)
        return {
            "logits": logits,
            "labels": labels,
            "confidence": detached_confidence(logits, "msp"),
        }

    def _diffgrm_empirical_rank_share_values(self) -> list[float]:
        raw_shares = self.config.get(
            "tiger_diffgrm_empirical_rank_shares",
            [0.3755, 0.2121, 0.2085, 0.2039],
        )
        if not isinstance(raw_shares, (list, tuple)):
            raise ValueError(
                "tiger_diffgrm_empirical_rank_shares must be a list"
            )
        shares = [float(value) for value in raw_shares]
        if len(shares) != self.n_digit:
            raise ValueError(
                "tiger_diffgrm_empirical_rank_shares must contain exactly "
                f"{self.n_digit} values"
            )
        if any(not math.isfinite(value) or value < 0.0 for value in shares):
            raise ValueError(
                "tiger_diffgrm_empirical_rank_shares must contain finite, "
                "non-negative values"
            )
        total = sum(shares)
        if total <= 0.0:
            raise ValueError(
                "tiger_diffgrm_empirical_rank_shares must sum to > 0"
            )
        return [value / total for value in shares]

    def _diffgrm_empirical_rank_assignment(self) -> str:
        assignment = str(
            self.config.get("tiger_diffgrm_rank_assignment", "hard")
        ).lower()
        aliases = {
            "hard_msp": "hard",
            "easy_msp": "easy",
            "shuffle": "target_hash_shuffle",
            "random": "target_hash_shuffle",
        }
        assignment = aliases.get(assignment, assignment)
        allowed = {"hard", "easy", "target_hash_shuffle"}
        if assignment not in allowed:
            raise ValueError(
                "tiger_diffgrm_rank_assignment must be one of "
                f"{sorted(allowed)}, got {assignment!r}"
            )
        return assignment

    def _diffgrm_empirical_msp_loss_weights(
        self,
        logits: torch.Tensor,
        valid: torch.Tensor,
        *,
        dtype: torch.dtype,
        target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map the same share multiset onto a controlled per-sample order."""
        assignment = self._diffgrm_empirical_rank_assignment()
        if assignment in {"hard", "easy"}:
            confidence = detached_confidence(logits, "msp")
            order = torch.argsort(
                confidence.masked_fill(~valid, float("inf")),
                dim=1,
                stable=True,
            )
        else:
            if target is None:
                raise ValueError(
                    "target_hash_shuffle rank assignment requires target labels"
                )
            # A deterministic target-derived permutation avoids consuming the
            # dropout/data-loader RNG while remaining independent of MSP.
            position = torch.arange(
                self.n_digit, device=valid.device, dtype=torch.int64
            )
            safe_target = target.masked_fill(~valid, 0).to(torch.int64)
            primes = (position + 1) * 1_000_003 + 97
            base_hash = (
                safe_target * primes.unsqueeze(0)
            ).sum(dim=1) + int(
                self.config.get(
                    "tiger_diffgrm_rank_assignment_seed",
                    self.config.get("rand_seed", 0),
                )
            )
            scores = torch.remainder(
                base_hash.unsqueeze(1) * (2 * position + 3)
                + (position + 1) * 2_654_435_761,
                2_147_483_647,
            )
            scores = scores.masked_fill(~valid, torch.iinfo(scores.dtype).max)
            order = torch.argsort(scores, dim=1, stable=True)
        rank_shares = torch.tensor(
            self._diffgrm_empirical_rank_share_values(),
            device=valid.device,
            dtype=dtype,
        )
        if assignment == "easy":
            rank_shares = rank_shares.flip(0)
        ordered_valid = valid.gather(1, order)
        ordered_weights = ordered_valid.to(dtype) * rank_shares.unsqueeze(0)
        ordered_weights = ordered_weights / ordered_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(
            torch.finfo(dtype).eps
        )
        weights = torch.zeros_like(ordered_weights).scatter(
            1, order, ordered_weights
        )
        return weights, order, ordered_weights

    def _diffgrm_absolute_position_share_values(self) -> list[float]:
        raw_shares = self.config.get(
            "tiger_diffgrm_absolute_position_shares",
            [0.2280, 0.2133, 0.2210, 0.3377],
        )
        if not isinstance(raw_shares, (list, tuple)):
            raise ValueError(
                "tiger_diffgrm_absolute_position_shares must be a list"
            )
        shares = [float(value) for value in raw_shares]
        if len(shares) != self.n_digit:
            raise ValueError(
                "tiger_diffgrm_absolute_position_shares must contain exactly "
                f"{self.n_digit} values"
            )
        if any(not math.isfinite(value) or value < 0.0 for value in shares):
            raise ValueError(
                "tiger_diffgrm_absolute_position_shares must contain finite, "
                "non-negative values"
            )
        total = sum(shares)
        if total <= 0.0:
            raise ValueError(
                "tiger_diffgrm_absolute_position_shares must sum to > 0"
            )
        return [value / total for value in shares]

    def _diffgrm_absolute_position_loss_weights(
        self,
        valid: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply fixed empirical DiffGRM shares to physical positions d1..dL."""
        position_shares = torch.tensor(
            self._diffgrm_absolute_position_share_values(),
            device=valid.device,
            dtype=dtype,
        )
        weights = valid.to(dtype) * position_shares.unsqueeze(0)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(dtype).eps
        )

    def _diffgrm_uniform_loss_weights(
        self,
        valid: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply uniform weights (0.25 each) to all valid positions, no confidence analysis."""
        # 每个位置的权重相同：1 / n_digit
        uniform_weight = 1.0 / float(self.n_digit)
        weights = valid.to(dtype) * uniform_weight
        # 归一化以确保每个样本的权重和为 1
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(
            torch.finfo(dtype).eps
        )
        return weights

    def _build_empirical_msp_loss_stats(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        *,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        valid = target.ne(-100)
        weights, _, rank_weights = self._diffgrm_empirical_msp_loss_weights(
            logits,
            valid,
            dtype=dtype,
            target=target,
        )
        return {
            "position_effective_weight": weights.sum(
                dim=0, dtype=torch.float64
            ),
            "rank_effective_weight": rank_weights.sum(
                dim=0, dtype=torch.float64
            ),
            "valid_count": valid.sum(dim=0).to(torch.float64),
        }

    def forward(self, batch: dict, return_loss: bool = True):
        device = next(self.parameters()).device
        history_sid = batch["history_sid"].to(device)
        history_mask = batch.get("history_mask")
        if history_mask is not None:
            history_mask = history_mask.to(device)
        encoder_hidden, encoder_mask = self.history_encoder(history_sid, history_mask)
        if not return_loss:
            return SimpleNamespace(
                hidden_states=encoder_hidden,
                attention_mask=encoder_mask,
            )

        target = batch["decoder_labels"].to(device)
        weighting = str(
            self.config.get("tiger_loss_weighting", "none")
        ).lower()
        if weighting == "mdgr_conditional_aux":
            return self._conditional_aux_forward(target, history_sid, history_mask, encoder_hidden, encoder_mask)
        if weighting == "sampled_causal_context_ar":
            return self._single_context_forward(target, encoder_hidden, encoder_mask)
        if weighting in self._HYBRID_DIFFUSION_AR_MODES:
            return self._hybrid_diffusion_ar_forward(
                weighting,
                target,
                encoder_hidden,
                encoder_mask,
            )
        if weighting in self._CAUSAL_MASK_CONTEXT_MODES:
            return self._causal_mask_context_forward(
                weighting,
                target,
                encoder_hidden,
                encoder_mask,
            )
        if weighting in self._SELF_CONDITIONED_AR_MODES:
            return self._self_conditioned_multiview_forward(
                weighting,
                target,
                encoder_hidden,
                encoder_mask,
            )
        staged_mode = self._staged_multiview_mode(weighting)
        if staged_mode is not None and not self._staged_multiview_is_warmup():
            return self._expanded_multiview_forward(
                staged_mode,
                target,
                encoder_hidden,
                encoder_mask,
            )
        if weighting in self._EXPANDED_MULTIVIEW_MODES:
            return self._expanded_multiview_forward(
                weighting,
                target,
                encoder_hidden,
                encoder_mask,
            )
        decoder_ids = self._decoder_input_ids(target.clamp_min(0))
        decoder_hidden = self._decode(decoder_ids, encoder_hidden, encoder_mask)
        logits = self._position_logits(decoder_hidden)
        loss = self._training_loss(
            logits,
            target,
            history_sid=history_sid,
            history_mask=history_mask,
        )
        result = SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=decoder_hidden,
        )
        if self.msp_stats_enabled:
            result.tiger_msp_stats = self._build_training_msp_stats(logits, target)
        if weighting == "diffgrm_empirical_msp_share_ar":
            result.tiger_empirical_msp_loss_stats = (
                self._build_empirical_msp_loss_stats(
                    logits,
                    target,
                    dtype=logits.dtype,
                )
            )
        return result

    def _beam_budget(self) -> tuple[int, int]:
        split = str(self.config.get("current_split", "val"))
        beam_config = self.config.get("vectorized_beam_search", {})
        split_config = beam_config.get(split, beam_config.get("val", {}))
        beam_size = int(split_config.get("beam_act", self.config.get("beam_size", 32)))
        branch_size = int(split_config.get("branch_size", beam_size))
        return beam_size, branch_size

    @torch.inference_mode()
    def generate(self, batch: dict, n_return_sequences: int = 10):
        """Run catalog-constrained beam search fully batched on the device."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        history_sid = batch["history_sid"].to(device)
        history_mask = batch.get("history_mask")
        if history_mask is not None:
            history_mask = history_mask.to(device)
        encoder_hidden, encoder_mask = self.history_encoder(history_sid, history_mask)
        beam_size, _ = self._beam_budget()
        batch_size = history_sid.size(0)
        beam_sequences = torch.zeros(
            batch_size, 1, self.n_digit, dtype=torch.long, device=device
        )
        beam_scores = torch.zeros(batch_size, 1, dtype=torch.float32, device=device)

        for digit in range(self.n_digit):
            current_beam = beam_sequences.size(1)
            flat_sequences = beam_sequences.reshape(
                batch_size * current_beam, self.n_digit
            )
            decoder_ids = self._decoder_input_ids(flat_sequences)
            expanded_hidden = encoder_hidden.unsqueeze(1).expand(
                batch_size, current_beam, encoder_hidden.size(1), encoder_hidden.size(2)
            ).reshape(batch_size * current_beam, encoder_hidden.size(1), -1)
            expanded_mask = encoder_mask.unsqueeze(1).expand(
                batch_size, current_beam, encoder_mask.size(1)
            ).reshape(batch_size * current_beam, encoder_mask.size(1))
            decoder_hidden = self._decode(
                decoder_ids[:, : digit + 1],
                expanded_hidden,
                expanded_mask,
            )

            embedding = self.history_encoder.embedding.weight
            start = self.tokenizer.sid_offset + digit * self.codebook_size
            hidden = (
                self.output_adapter(decoder_hidden[:, -1])
                * self.history_encoder.output_embedding_scale
            )
            log_probs = F.log_softmax(
                F.linear(hidden, embedding[start : start + self.codebook_size]),
                dim=-1,
            ).reshape(batch_size, current_beam, self.codebook_size)
            constraint = str(
                self.config.get("tiger_catalog_constraint", True)
            ).lower()
            if constraint in {"position", "position_only", "position-only"}:
                legal_tokens = self._position_token_mask(
                    batch_size, current_beam, digit, device
                )
            elif constraint not in {"false", "0", "none", "unconstrained"}:
                legal_tokens = self._catalog_transition_mask(beam_sequences, digit)
            else:
                legal_tokens = torch.ones(
                    batch_size, current_beam, self.codebook_size,
                    dtype=torch.bool, device=device,
                )
            candidate_scores = beam_scores.unsqueeze(-1) + log_probs
            candidate_scores = candidate_scores.masked_fill(~legal_tokens, -1e9)

            next_beam = min(beam_size, current_beam * self.codebook_size)
            top_scores, top_indices = torch.topk(
                candidate_scores.reshape(batch_size, -1), next_beam, dim=-1
            )
            parent_indices = top_indices // self.codebook_size
            token_indices = top_indices % self.codebook_size
            batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
            beam_sequences = beam_sequences[batch_indices, parent_indices].clone()
            beam_sequences[:, :, digit] = token_indices
            beam_scores = top_scores

        take = min(n_return_sequences, beam_sequences.size(1))
        results = beam_sequences[:, :take]
        if take < n_return_sequences:
            results = torch.cat(
                [
                    results,
                    results[:, -1:].expand(-1, n_return_sequences - take, -1),
                ],
                dim=1,
            )
        self.train(was_training)
        return results
