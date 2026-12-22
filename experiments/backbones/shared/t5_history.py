from __future__ import annotations

import hashlib

import torch
from torch import nn
from transformers import T5Config, T5EncoderModel


def build_t5_config(config: dict, tokenizer, num_layers: int) -> T5Config:
    d_model = int(config["n_embd"])
    n_head = int(config["n_head"])
    return T5Config(
        vocab_size=int(tokenizer.vocab_size),
        d_model=d_model,
        d_ff=int(config["n_inner"]),
        d_kv=int(config.get("t5_d_kv", d_model // n_head)),
        num_heads=n_head,
        num_layers=int(num_layers),
        dropout_rate=float(config["dropout"]),
        feed_forward_proj=str(config.get("feed_forward_proj", "relu")),
        initializer_factor=float(config.get("initializer_factor", 0.02)),
        layer_norm_epsilon=float(config.get("t5_layer_norm_epsilon", 1e-8)),
        pad_token_id=int(tokenizer.pad_token),
        eos_token_id=int(tokenizer.eos_token),
    )


class T5HistoryEncoder(nn.Module):
    """The single history-encoder definition shared by TIGER and DiffGRM."""

    def __init__(self, config: dict, tokenizer) -> None:
        super().__init__()
        self.n_digit = int(config["n_digit"])
        self.codebook_size = int(config["codebook_size"])
        self.sid_offset = int(tokenizer.sid_offset)
        self.pad_token_id = int(tokenizer.pad_token)
        self.d_model = int(config["n_embd"])
        self.embedding_init_std = float(config.get("initializer_factor", 0.02))
        self.output_embedding_scale = self.d_model**-0.5
        self.encoder = T5EncoderModel(
            build_t5_config(config, tokenizer, int(config["encoder_n_layer"]))
        )
        if bool(config.get("gradient_checkpointing", True)):
            self.encoder.gradient_checkpointing_enable()

    @property
    def embedding(self) -> nn.Embedding:
        return self.encoder.get_input_embeddings()

    def forward(
        self,
        history_sid: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if history_sid.ndim != 3 or history_sid.size(-1) != self.n_digit:
            raise ValueError("history_sid must have shape [batch, items, n_digit]")
        valid_codes = (history_sid == -1) | (
            (history_sid >= 0) & (history_sid < self.codebook_size)
        )
        if not bool(valid_codes.all()):
            raise ValueError("history_sid contains a code outside the configured codebooks")

        if history_mask is None:
            history_mask = history_sid.ne(-1).any(dim=-1)
        history_mask = history_mask.to(device=history_sid.device, dtype=torch.bool)
        offsets = (
            self.sid_offset
            + torch.arange(self.n_digit, device=history_sid.device) * self.codebook_size
        )
        token_ids = history_sid.clamp_min(0) + offsets.view(1, 1, -1)
        token_mask = history_mask.unsqueeze(-1).expand_as(history_sid).reshape(
            history_sid.size(0), -1
        )
        token_ids = token_ids.reshape(history_sid.size(0), -1)
        token_ids = token_ids.masked_fill(~token_mask, self.pad_token_id)

        output = self.encoder(
            input_ids=token_ids,
            attention_mask=token_mask.long(),
            return_dict=True,
        )
        hidden = output.last_hidden_state.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return hidden, token_mask


class ItemSelfAttention(nn.Module):
    """Self-attention matching the released DiffGRM history encoder."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.d_model = int(config["n_embd"])
        self.n_head = int(config["n_head"])
        if self.d_model % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.head_dim = self.d_model // self.n_head
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.attention_dropout = nn.Dropout(
            float(config.get("attn_pdrop", config["dropout"]))
        )
        self.residual_dropout = nn.Dropout(
            float(config.get("resid_pdrop", config["dropout"]))
        )

    def forward(self, hidden: torch.Tensor, item_mask: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        query = query.view(
            batch_size, sequence_length, self.n_head, self.head_dim
        ).transpose(1, 2)
        key = key.view(
            batch_size, sequence_length, self.n_head, self.head_dim
        ).transpose(1, 2)
        value = value.view(
            batch_size, sequence_length, self.n_head, self.head_dim
        ).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.head_dim**-0.5
        scores = scores.masked_fill(
            ~item_mask[:, None, None, :], torch.finfo(scores.dtype).min
        )
        probabilities = self.attention_dropout(torch.softmax(scores, dim=-1))
        attended = torch.matmul(probabilities, value)
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.d_model
        )
        return self.residual_dropout(self.proj(attended))


class ItemHistoryBlock(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        d_model = int(config["n_embd"])
        dropout = float(config["dropout"])
        eps = float(config.get("item_layer_norm_epsilon", 1e-5))
        self.norm_1 = nn.LayerNorm(d_model, eps=eps)
        self.attention = ItemSelfAttention(config)
        self.norm_2 = nn.LayerNorm(d_model, eps=eps)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(config["n_inner"])),
            nn.GELU(),
            nn.Linear(int(config["n_inner"]), d_model),
            nn.Dropout(float(config.get("resid_pdrop", dropout))),
        )

    def forward(self, hidden: torch.Tensor, item_mask: torch.Tensor) -> torch.Tensor:
        normalized = self.norm_1(hidden)
        hidden = hidden + self.attention(normalized, item_mask)
        return hidden + self.mlp(self.norm_2(hidden))


class ItemTransformerHistoryEncoder(nn.Module):
    """Paper-style item MLP followed by a shared Transformer encoder."""

    def __init__(self, config: dict, tokenizer) -> None:
        super().__init__()
        self.n_digit = int(config["n_digit"])
        self.codebook_size = int(config["codebook_size"])
        self.sid_offset = int(tokenizer.sid_offset)
        self.pad_token_id = int(tokenizer.pad_token)
        self.d_model = int(config["n_embd"])
        self.max_history_len = int(config.get("max_history_len", 50))
        self.embedding_init_std = float(config.get("item_initializer_std", 0.02))
        self.output_embedding_scale = 1.0
        self._embedding = nn.Embedding(int(tokenizer.vocab_size), self.d_model)
        self.item_mlp = nn.Sequential(
            nn.Linear(self.n_digit * self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.position_embedding = nn.Embedding(self.max_history_len, self.d_model)
        self.input_dropout = nn.Dropout(float(config["dropout"]))
        self.blocks = nn.ModuleList(
            [ItemHistoryBlock(config) for _ in range(int(config["encoder_n_layer"]))]
        )
        self.final_norm = nn.LayerNorm(
            self.d_model, eps=float(config.get("item_layer_norm_epsilon", 1e-5))
        )
        self.apply(self._initialize)

    @property
    def embedding(self) -> nn.Embedding:
        return self._embedding

    def _initialize(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.embedding_init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        history_sid: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if history_sid.ndim != 3 or history_sid.size(-1) != self.n_digit:
            raise ValueError("history_sid must have shape [batch, items, n_digit]")
        if history_sid.size(1) > self.max_history_len:
            raise ValueError("history sequence exceeds max_history_len")
        valid_codes = (history_sid == -1) | (
            (history_sid >= 0) & (history_sid < self.codebook_size)
        )
        if not bool(valid_codes.all()):
            raise ValueError("history_sid contains a code outside the configured codebooks")

        if history_mask is None:
            history_mask = history_sid.ne(-1).any(dim=-1)
        item_mask = history_mask.to(device=history_sid.device, dtype=torch.bool)
        offsets = self.sid_offset + (
            torch.arange(self.n_digit, device=history_sid.device) * self.codebook_size
        )
        token_ids = history_sid.clamp_min(0) + offsets.view(1, 1, -1)
        token_ids = token_ids.masked_fill(
            ~item_mask.unsqueeze(-1), self.pad_token_id
        )
        token_embeddings = self.embedding(token_ids)
        batch_size, sequence_length = history_sid.shape[:2]
        item_embeddings = self.item_mlp(
            token_embeddings.reshape(
                batch_size, sequence_length, self.n_digit * self.d_model
            )
        )
        positions = torch.arange(sequence_length, device=history_sid.device)
        hidden = self.input_dropout(
            item_embeddings + self.position_embedding(positions).unsqueeze(0)
        )
        for block in self.blocks:
            hidden = block(hidden, item_mask)
        hidden = self.final_norm(hidden)
        hidden = hidden.masked_fill(~item_mask.unsqueeze(-1), 0.0)
        return hidden, item_mask


def build_history_encoder(config: dict, tokenizer) -> nn.Module:
    encoder_type = str(config.get("history_encoder_type", "t5_tokens")).lower()
    if encoder_type == "t5_tokens":
        return T5HistoryEncoder(config, tokenizer)
    if encoder_type == "item_transformer":
        return ItemTransformerHistoryEncoder(config, tokenizer)
    raise ValueError(
        "history_encoder_type must be 't5_tokens' or 'item_transformer'"
    )


def encoder_state_sha256(encoder: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(encoder.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
