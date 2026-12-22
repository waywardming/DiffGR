"""MaskGR joint masking on the unchanged LLaDARec backbone and decoder.

The corruption and inverse-time weighted masked CE follow ../maskgr_dd.py.
SID assignment, model parameters and confidence beam search are shared with
LLaDARec, so only the training objective changes in a controlled comparison.
"""

import math

import torch
from torch.nn import functional as F

from backbones.LLaDARec.model import LLaDARec, LLaDARecOutPut
from backbones._recommendation_training import (add_recommendation_loss,
                                                   init_recommendation_training)


MaskGROutput = LLaDARecOutPut


class MaskGR(LLaDARec):
    """One joint noisy training pass; inherited LLaDARec model and generation."""

    def __init__(self, config, dataset, tokenizer):
        self.min_mask_prob = float(config.get('maskgr_min_mask_prob', 1e-5))
        if not 0 < self.min_mask_prob < 1:
            raise ValueError('maskgr_min_mask_prob must be in (0, 1).')
        self.item_mask_prob = float(config.get('maskgr_item_mask_prob', 0.0))
        if not 0 <= self.item_mask_prob <= 1:
            raise ValueError('maskgr_item_mask_prob must be in [0, 1].')
        temperature = float(config['temperature'])
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be finite and positive.')
        if not 1 <= int(config['gen_steps']) <= tokenizer.n_digit:
            raise ValueError('gen_steps must be between 1 and the SID length.')
        if min(int(config['val_num_beams']), int(config['num_beams'])) < 1:
            raise ValueError('Beam widths must be positive.')
        if config.get('decode_order', 'confidence') not in {'confidence', 'margin'}:
            raise ValueError('MaskGR decode_order must be confidence or margin.')
        if (min(int(config['d_model']), int(config['n_heads']), int(config['n_layers'])) < 1
                or int(config['d_model']) % int(config['n_heads'])):
            raise ValueError('Model dimensions must be positive and d_model '
                             'divisible by n_heads.')

        super().__init__(config, dataset, tokenizer)
        # These lookups add no parameters or checkpoint keys. Registering them
        # as nonpersistent buffers lets .to(device) move them with the backbone.
        item_tokens, position_tokens = self.item_id2tokens, self.posValidTokens
        del self.item_id2tokens, self.posValidTokens
        self.register_buffer('item_id2tokens', item_tokens, persistent=False)
        self.register_buffer('posValidTokens', position_tokens, persistent=False)
        init_recommendation_training(self, config)
        self.log('MaskGR: unchanged LLaDARec backbone and confidence beam search; '
                 'one joint history/target masked reconstruction loss. '
                 'history corruption and supervision follow the binary history switch.')
        if self.item_mask_prob:
            self.log(f'MaskGR whole-item corruption mixture: beta={self.item_mask_prob}')

    def sample_masked_sequence(self, clean, attention_mask, timestep=None):
        """One time per example, independent Bernoulli masks, padding untouched.

        Empty masks are allowed; forcing a token would change the corruption law.
        The small lower bound makes inverse-time weighting numerically safe.
        """
        if timestep is None:
            timestep = torch.rand((clean.shape[0], 1), device=clean.device)
        timestep = torch.as_tensor(timestep, device=clean.device, dtype=torch.float32)
        timestep = timestep.reshape(clean.shape[0], 1).clamp(self.min_mask_prob, 1.0)
        masked = torch.rand(clean.shape, device=clean.device) < timestep
        if self.item_mask_prob:
            digits = self.tokenizer.n_digit
            use_item_mask = torch.rand_like(timestep) < self.item_mask_prob
            item_mask = torch.rand_like(masked[:, ::digits], dtype=timestep.dtype) < timestep
            masked = torch.where(use_item_mask, item_mask.repeat_interleave(digits, dim=1), masked)
        masked &= attention_mask.bool()
        return clean.masked_fill(masked, self.mask_token_id), masked, timestep

    def forward(self, batch):
        history = self.item_id2tokens[batch['input_ids']].flatten(1)
        targets = self.item_id2tokens[batch['labels'].reshape(-1)]
        clean = torch.cat((history, targets), dim=1)
        attention = clean.ne(self.tokenizer.padding_token)
        # With history supervision off, retain all observed history as context.
        corruptible = attention.clone()
        if not self.his_mask_w:
            corruptible[:, :history.shape[1]] = False
        noisy, masked, timestep = self.sample_masked_sequence(clean, corruptible)
        logits = self.llada_forward(noisy, attention.long()).logits / self.temperature
        # Match maskgr_dd.py: normalize by inverse-t weights at masked positions.
        # All-empty masks yield a differentiable zero without an extra forward.
        token_loss = F.cross_entropy(logits.float().transpose(1, 2), clean,
                                     reduction='none')
        weights = masked.float() / timestep
        weighted = token_loss * weights
        history_length = history.shape[1]
        loss = weighted.sum() / weights.sum().clamp_min(1)
        history_loss = (weighted[:, :history_length].sum()
                        / weights[:, :history_length].sum().clamp_min(1))
        target_loss = (weighted[:, history_length:].sum()
                       / weights[:, history_length:].sum().clamp_min(1))
        native = MaskGROutput(loss=loss, his_mask_loss=history_loss,
                              target_mask_loss=target_loss)
        return add_recommendation_loss(self, batch, native)
