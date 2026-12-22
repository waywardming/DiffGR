"""Optional clean-history next-item supervision for the diffusion adaptations."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from backbones.LLaDARec.model import LLaDARecOutPut


@dataclass
class RecommendationOutput(LLaDARecOutPut):
    rec_loss: torch.Tensor
    rec_token_accuracy: torch.Tensor


def init_recommendation_training(model, config):
    model.rec_loss_weight = float(config.get('rec_loss_weight', 0.0))
    model.rec_native_weight = float(config.get('rec_native_weight', 1.0))
    model.rec_full_mask_prob = float(config.get('rec_full_mask_prob', 0.5))
    weights = (model.rec_loss_weight, model.rec_native_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) == 0:
        raise ValueError('rec_loss_weight and rec_native_weight must be finite, '
                         'nonnegative, and not both zero.')
    if not 0 <= model.rec_full_mask_prob <= 1:
        raise ValueError('rec_full_mask_prob must be in [0, 1].')
    if model.rec_loss_weight > 0:
        model.log('Clean-history next-item supervision enabled: '
                  f'loss={model.rec_native_weight}*native + '
                  f'{model.rec_loss_weight}*next_item; '
                  f'full target mask probability={model.rec_full_mask_prob}.')


def sample_target_mask(targets, full_mask_probability):
    """Mix all-mask inference starts with uniformly sampled partial target states."""
    batch_size, digits = targets.shape
    if digits == 1:
        return torch.ones_like(targets, dtype=torch.bool)
    count = torch.randint(1, digits, (batch_size, 1), device=targets.device)
    full = torch.rand((batch_size, 1), device=targets.device) < full_mask_probability
    count = torch.where(full, digits, count)
    order = torch.rand(targets.shape, device=targets.device).argsort(dim=1).argsort(dim=1)
    return order < count


def add_recommendation_loss(model, batch, native):
    if model.rec_loss_weight == 0:
        # Preserve the original number of neural passes and RNG draws exactly.
        if model.rec_native_weight == 1:
            return native
        return LLaDARecOutPut(loss=model.rec_native_weight * native.loss,
                              his_mask_loss=native.his_mask_loss,
                              target_mask_loss=native.target_mask_loss)
    history = model.item_id2tokens[batch['input_ids']].flatten(1)
    targets = model.item_id2tokens[batch['labels'].reshape(-1)]
    mask = sample_target_mask(targets, model.rec_full_mask_prob)
    noisy = torch.cat((history, targets.masked_fill(mask, model.mask_token_id)), dim=1)
    attention = torch.cat((history.ne(model.tokenizer.padding_token),
                           torch.ones_like(targets, dtype=torch.bool)), dim=1)
    # DLMRec can supply its inference-time initial prior. MaskGR uses the shared
    # raw mask embeddings, exactly as in its confidence decoder's initial state.
    forward = getattr(model, 'recommendation_forward', None)
    outputs = (forward(noisy, attention.long(), mask) if forward is not None else
               model.llada_forward(noisy, attention.long()))
    logits = outputs.logits[:, -targets.shape[1]:].float() / model.temperature
    token_loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none')
    # Normalize per sample, so four-mask examples do not outweigh one-mask ones.
    rec_loss = ((token_loss * mask).sum(1) / mask.sum(1)).mean()
    with torch.no_grad():
        accuracy = ((logits.argmax(-1).eq(targets) & mask).sum().float() / mask.sum())
    return RecommendationOutput(
        loss=model.rec_native_weight * native.loss + model.rec_loss_weight * rec_loss,
        his_mask_loss=native.his_mask_loss, target_mask_loss=native.target_mask_loss,
        rec_loss=rec_loss, rec_token_accuracy=accuracy)
