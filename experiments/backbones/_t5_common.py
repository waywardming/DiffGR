"""T5 encoder-decoder for the parameter-matched MicroLens comparison."""
from typing import Optional

import torch
import torch.nn as nn
from transformers import T5Config, T5ForConditionalGeneration

from backbones.LLaDA.modeling_llada import CausalLMOutputWithPast
from backbones.LLaDARec.model import LLaDARec


def _t5_config(config, tokenizer, decoder_layers: int) -> T5Config:
    t5_d_model = config.get('t5_d_model', config['d_model'])
    t5_num_heads = config.get('t5_num_heads', config['n_heads'])
    t5_d_kv = config.get('t5_d_kv', t5_d_model // t5_num_heads)
    return T5Config(
        vocab_size=tokenizer.vocab_size,
        d_model=t5_d_model,
        d_ff=config['t5_d_ff'],
        d_kv=t5_d_kv,
        num_layers=config['t5_num_layers'],
        num_decoder_layers=decoder_layers,
        num_heads=t5_num_heads,
        dropout_rate=config['dropout_rate'],
        feed_forward_proj='relu',
        relative_attention_num_buckets=32,
        pad_token_id=tokenizer.padding_token,
        decoder_start_token_id=tokenizer.padding_token,
        eos_token_id=tokenizer.eos_token,
        tie_word_embeddings=True,
    )


class _T5Common(LLaDARec):
    """Keep LLaDARec's SID loss/evaluator while replacing its backbone."""

    def _replace_backbone(self, backbone: nn.Module):
        self._reference_param_count = sum(
            p.numel() for p in self.parameters() if p.requires_grad)
        del self.llada
        self.llada = backbone

    def _check_parameter_match(self):
        current = sum(p.numel() for p in self.parameters() if p.requires_grad)
        target = int(self.config.get('parameter_target', self._reference_param_count))
        ratio = abs(current - target) / target
        self.log(f'[PARAM_MATCH] target_reference={target} '
                 f'backbone={current} relative_difference={ratio:.6f}')
        max_ratio = float(self.config.get('t5_max_param_ratio', 0.01))
        if ratio > max_ratio:
            raise ValueError(
                f'T5 backbone parameter mismatch is {ratio:.2%}; '
                f'expected <= {max_ratio:.2%}.')

    def _encoder_inputs(self, input_ids: torch.Tensor) -> torch.Tensor:
        n_items = input_ids.shape[1] // self.tokenizer.n_digit
        item_pos = torch.arange(n_items, device=input_ids.device)
        item_pos = item_pos.repeat_interleave(self.tokenizer.n_digit)
        item_pos = self.item_pos_emb(item_pos).unsqueeze(0)
        item_pos = item_pos.expand(input_ids.shape[0], -1, -1)
        return self.llada.get_input_embeddings()(input_ids) + item_pos

    def _output(self, logits: torch.Tensor) -> CausalLMOutputWithPast:
        return CausalLMOutputWithPast(logits=logits)

    @property
    def n_parameters(self) -> str:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        embedding = sum(p.numel() for p in self.llada.get_input_embeddings().parameters()
                        if p.requires_grad)
        return (f'#Embedding parameters: {embedding}\n'
                f'#Non-embedding parameters: {total - embedding}\n'
                f'#Total trainable parameters: {total}\n')


class TIGERT5(_T5Common):
    """T5 encoder-decoder AR baseline over the same four-token SID target."""

    def __init__(self, config, dataset, tokenizer):
        # Keep the auxiliary LLaDA shell internally valid while using the
        # independently specified standard-T5 dimensions below.  In
        # particular, d_model=128 and six 64-wide T5 heads are not divisible
        # in the LLaDA block, so the shell uses its valid 4-head setting.
        model_config = dict(config)
        model_config.update({
            'd_model': config.get('shell_d_model', config.get('d_model', 128)),
            'n_heads': config.get('shell_n_heads', config.get('n_heads', 4)),
            'n_kv_heads': config.get('shell_n_kv_heads', config.get('n_kv_heads', 4)),
            'n_layers': config.get('shell_n_layers', config.get('n_layers', 4)),
        })
        super().__init__(model_config, dataset, tokenizer)
        t5cfg = _t5_config(config, tokenizer,
                           decoder_layers=config['t5_num_decoder_layers'])
        self._replace_backbone(T5ForConditionalGeneration(t5cfg))
        self._check_parameter_match()
        if self.gen_steps != tokenizer.n_digit:
            raise ValueError('TIGERT5 needs one AR step per SID token: gen_steps=n_digit.')
        # With left-to-right positions, the common catalog mask is a prefix trie.
        self.decode_constraint = "global"

    def get_transfer_index(self, input_ids, logits, num_transfer_tokens):
        # AR must commit the leftmost unfilled token before proceeding.
        # Diffusion's confidence-based position ordering is not valid here.
        if num_transfer_tokens != 1:
            raise ValueError('TIGERT5 generates one token per forward pass.')
        if self.decode_constraint == 'none':
            # MASK/PAD/EOS can themselves be generated in the unconstrained
            # condition. The fixed four steps cannot depend on token content.
            position = input_ids.shape[1] - self.tokenizer.n_digit + self._generation_step
            return torch.full((len(input_ids), 1), position,
                              device=input_ids.device, dtype=torch.long)
        target = input_ids[:, -self.tokenizer.n_digit:]
        first_mask = (target == self.mask_token_id).long().argmax(dim=1)
        return (first_mask + input_ids.shape[1] - self.tokenizer.n_digit).unsqueeze(1)

    def llada_forward(self, input_ids, attention_mask,
                      inputs_embeds: Optional[torch.Tensor] = None,
                      attention_bias=None):
        # During generation the parent beam routine appends four mask slots to
        # the history.  Keep those slots out of the encoder so the AR model
        # cannot use future target positions as encoder context.
        history_len = input_ids.shape[1] - self.tokenizer.n_digit
        history_ids = input_ids[:, :history_len]
        target_ids = input_ids[:, history_len:]
        history_mask = attention_mask[:, :history_len]
        encoder_args = {'inputs_embeds': self._encoder_inputs(history_ids)}
        decoder_ids = self.llada._shift_right(target_ids)
        decoder_mask = torch.ones_like(decoder_ids, dtype=attention_mask.dtype)
        out = self.llada(**encoder_args,
                         attention_mask=history_mask,
                         decoder_input_ids=decoder_ids,
                         decoder_attention_mask=decoder_mask,
                         use_cache=False,
                         return_dict=True)
        prefix = out.logits.new_zeros(
            (out.logits.shape[0], history_len, out.logits.shape[-1]))
        return self._output(torch.cat([prefix, out.logits], dim=1))
