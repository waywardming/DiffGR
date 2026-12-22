"""TIGER with encoder-side masked-history reconstruction and target context."""

import torch

from backbones.LLaDARec.model import LLaDARecOutPut
from backbones._t5_common import TIGERT5


class TIGERT5EncoderHistory(TIGERT5):
    """TIGER whose history auxiliary uses encoder states directly.

    The clean target SID is appended to the masked history as context. Only
    masked history positions are supervised by the auxiliary loss.
    """

    def __init__(self, config, dataset, tokenizer):
        super().__init__(config, dataset, tokenizer)
        # The auxiliary target is always appended after the last history slot.
        # Keep learned item positions for history only to match the LLaDA
        # parameter count. T5 relative attention still covers the target.
        positions = self.item_pos_emb.weight.detach()[:-1].clone()
        self.item_pos_emb = torch.nn.Embedding.from_pretrained(positions, freeze=False)
        if config.get('history_aux_mode', 'encoder') != 'encoder':
            raise ValueError('TIGERT5EncoderHistory requires history_aux_mode=encoder.')
        if not config.get('history_aux_include_target', True):
            raise ValueError('TIGERT5EncoderHistory requires target context.')
        denominator = config.get('history_aux_loss_denominator', 'full_input')
        if denominator not in {'full_input', 'history'}:
            raise ValueError('history_aux_loss_denominator must be full_input or history.')
        self.history_aux_loss_denominator = denominator
        self.history_aux_inverse_p = bool(config.get('history_aux_inverse_p', True))
        self.log('[HISTORY_AUX] encoder masked-history reconstruction; '
                 'target SID concatenated as context; target auxiliary loss=0; '
                 f'denominator={denominator}; inverse_p={self.history_aux_inverse_p}')

    def _target_ar_loss(self, history, history_mask, target):
        embeds = self._encoder_inputs(history)
        decoder_ids = self.llada._shift_right(target)
        decoder_mask = torch.ones_like(decoder_ids)
        out = self.llada(
            inputs_embeds=embeds,
            attention_mask=history_mask,
            decoder_input_ids=decoder_ids,
            decoder_attention_mask=decoder_mask,
            use_cache=False,
            return_dict=True,
        )
        return self.loss_fct(
            out.logits.reshape(-1, out.logits.shape[-1]),
            target.reshape(-1),
        ).mean()

    def _encoder_history_loss(self, history, history_mask, target):
        masked_history, masked_indices, p_mask = self.get_masked_seqs_his(
            history, history_mask)
        if not masked_indices.any():
            return history.new_zeros((), dtype=torch.float32)

        # The clean target is context only; it is never an auxiliary label.
        target_mask = torch.ones_like(target, dtype=history_mask.dtype)
        aux_embeddings = torch.cat([
            self._encoder_inputs(masked_history),
            self.llada.get_input_embeddings()(target),
        ], dim=1)
        aux_attention = torch.cat([history_mask, target_mask], dim=1)
        encoded = self.llada.encoder(
            inputs_embeds=aux_embeddings,
            attention_mask=aux_attention,
            return_dict=True,
        ).last_hidden_state
        history_hidden = encoded[:, :history.shape[1], :]
        logits = self.llada.lm_head(
            history_hidden * (self.llada.config.d_model ** -0.5))
        labels = history.masked_fill(
            ~history_mask, self.tokenizer.ignored_label)
        token_loss = self.loss_fct(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
        ).reshape_as(history)
        selected = token_loss[masked_indices]
        if self.history_aux_inverse_p:
            selected = selected / p_mask[masked_indices]
        denominator_len = (history.shape[1] + target.shape[1]
                          if self.history_aux_loss_denominator == 'full_input'
                          else history.shape[1])
        return selected.sum() / (history.shape[0] * denominator_len)

    def forward(self, batch: dict):
        history = self.item_id2tokens[batch['input_ids']].reshape(
            batch['input_ids'].shape[0], -1)
        history_mask = history != 0
        target = self.item_id2tokens[batch['labels'].squeeze(1)].reshape(
            batch['labels'].shape[0], -1)
        target_loss = self._target_ar_loss(history, history_mask, target)
        if self.his_mask_w > 0:
            his_loss = self._encoder_history_loss(history, history_mask, target)
        else:
            his_loss = target_loss.new_zeros(())
        return LLaDARecOutPut(
            loss=target_loss + self.his_mask_w * his_loss,
            his_mask_loss=his_loss,
            target_mask_loss=target_loss,
        )


__all__ = ['TIGERT5EncoderHistory']
