import torch

from backbones.LLaDA.modeling_llada import causal_attention_bias
from backbones.LLaDARec.model import LLaDARec


class TIGERLLaDAEncoderOnly(LLaDARec):
    """Train all target SID digits with AR teacher forcing in one LLaDA stack."""

    def __init__(self, config, dataset, tokenizer):
        if config['gen_steps'] != tokenizer.n_digit:
            raise ValueError('Use one AR generation step per SID digit.')
        super().__init__(config, dataset, tokenizer)
        self.bos_token_id = tokenizer.mask_token - 1
        if self.bos_token_id <= 0 or any(
                self.bos_token_id in code for code in tokenizer.item2tokens.values()):
            raise ValueError('The tokenizer must reserve a BOS token outside the item SIDs.')

    def _ar_forward(self, history_and_target, attention_mask):
        history_len = history_and_target.shape[1] - self.tokenizer.n_digit
        bos = history_and_target.new_full((len(history_and_target), 1), self.bos_token_id)
        shifted = torch.cat((history_and_target[:, :history_len], bos,
                             history_and_target[:, history_len:-1]), dim=1)
        bias = causal_attention_bias(shifted.shape[1], shifted.device)
        # History is bidirectional and cannot attend to the target. Target
        # queries can see the history, BOS, and strictly earlier SID digits.
        bias[:, :, :history_len, :history_len] = 0
        return self.llada_forward(shifted, attention_mask.long(), attention_bias=bias)

    def target_mask_loss(self, input_tokens, input_attention_mask,
                         label_tokens, label_attention_mask):
        ids = torch.cat((input_tokens, label_tokens), dim=1)
        attention_mask = torch.cat((input_attention_mask, label_attention_mask), dim=1)
        output = self._ar_forward(ids, attention_mask)
        logits = output.logits[:, -self.tokenizer.n_digit:] / self.temperature
        labels = label_tokens.masked_fill(~label_attention_mask, self.tokenizer.ignored_label)
        output.loss = self.loss_fct(logits.flatten(0, 1), labels.flatten()).mean()
        return output

    @torch.no_grad()
    def beam_search(self, batch, num_return_sequences=1, num_beams=1):
        if not 1 <= num_return_sequences <= num_beams:
            raise ValueError('Use num_beams >= num_return_sequences >= 1.')
        history = self.item_id2tokens[batch['input_ids']].flatten(1)
        batch_size, history_len = history.shape
        ids, attention_mask, scores, offsets = self.prepare_beam_search_inputs(
            history, history.ne(0), batch_size, num_beams)
        for position in range(self.tokenizer.n_digit):
            self._generation_step = position  # shared catalog beam bookkeeping
            logits = self._ar_forward(ids, attention_mask).logits / self.temperature
            transfer_index = ids.new_full((len(ids),), history_len + position)
            ids, scores = self.beam_search_step(
                logits, ids, transfer_index, scores, offsets, batch_size, num_beams)
        return ids[:, history_len:].reshape(batch_size, num_beams, -1)[:, :num_return_sequences]
