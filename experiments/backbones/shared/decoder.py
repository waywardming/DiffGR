from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F
from torch import nn


def make_norm(norm_type: str, dim: int, eps: float) -> nn.Module:
    if (norm_type or "layernorm").lower() == "rmsnorm":
        return nn.RMSNorm(dim, eps=eps)
    return nn.LayerNorm(dim, eps=eps)


class SharedMultiHeadAttention(nn.Module):
    """Attention implementation shared by the AR and diffusion decoders."""

    def __init__(
        self,
        emb_dim: int,
        n_head: int,
        attn_drop: float = 0.1,
        resid_drop: float = 0.1,
    ) -> None:
        super().__init__()
        if emb_dim % n_head != 0:
            raise ValueError("emb_dim must be divisible by n_head")
        self.n_head = n_head
        self.emb_dim = emb_dim
        self.head_dim = emb_dim // n_head
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim, bias=False)
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.attn_dropout = nn.Dropout(attn_drop)
        self.resid_dropout = nn.Dropout(resid_drop)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        key_value: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        is_decoder_self_attn: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        batch_size, sequence_length, channels = x.size()
        if key_value is not None:
            query = self.qkv(x)[:, :, : self.emb_dim]
            key, value = key_value.chunk(2, dim=-1)
            key_length = key.size(1)
        else:
            query, key, value = self.qkv(x).chunk(3, dim=-1)
            key_length = sequence_length

        if past_key_value is not None and use_cache and is_decoder_self_attn:
            past_key, past_value = past_key_value
            key = torch.cat([past_key, key], dim=1)
            value = torch.cat([past_value, value], dim=1)
            key_length = key.size(1)

        key_for_cache = key
        value_for_cache = value
        query = query.view(
            batch_size, sequence_length, self.n_head, self.head_dim
        ).transpose(1, 2)
        key = key.view(
            batch_size, key_length, self.n_head, self.head_dim
        ).transpose(1, 2)
        value = value.view(
            batch_size, key_length, self.n_head, self.head_dim
        ).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.head_dim**-0.5
        if attention_mask is not None:
            if attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)
            scores = scores.masked_fill(
                ~attention_mask.to(device=scores.device, dtype=torch.bool),
                torch.finfo(scores.dtype).min,
            )
        probabilities = self.attn_dropout(torch.softmax(scores, dim=-1))
        attended = torch.matmul(probabilities, value)
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, channels
        )
        output = self.resid_dropout(self.proj(attended))
        present = (key_for_cache, value_for_cache) if use_cache else None
        return output, present


class SharedFeedForward(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        n_inner: int,
        resid_drop: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if activation not in {"gelu", "relu"}:
            raise ValueError("decoder activation must be 'gelu' or 'relu'")
        self.c_fc = nn.Linear(emb_dim, n_inner)
        self.c_proj = nn.Linear(n_inner, emb_dim)
        self.dropout = nn.Dropout(resid_drop)
        self.activation = activation

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = self.c_fc(hidden)
        hidden = F.gelu(hidden) if self.activation == "gelu" else F.relu(hidden)
        return self.dropout(self.c_proj(hidden))


class SharedDecoderBlock(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        n_head: int,
        n_inner: int,
        attn_drop: float = 0.1,
        resid_drop: float = 0.1,
        activation: str = "gelu",
        norm_type: str = "layernorm",
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.ln_1 = make_norm(norm_type, emb_dim, norm_eps)
        self.self_attn = SharedMultiHeadAttention(
            emb_dim, n_head, attn_drop, resid_drop
        )
        self.ln_2 = make_norm(norm_type, emb_dim, norm_eps)
        self.cross_attn = SharedMultiHeadAttention(
            emb_dim, n_head, attn_drop, resid_drop
        )
        self.ln_3 = make_norm(norm_type, emb_dim, norm_eps)
        self.mlp = SharedFeedForward(
            emb_dim, n_inner, resid_drop, activation=activation
        )

    def forward(
        self,
        hidden: torch.Tensor,
        encoder_hidden: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_value=None,
        use_cache: bool = False,
        cross_key_value: torch.Tensor | None = None,
        cross_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | tuple]:
        self_past = None
        cross_past = None
        if past_key_value is not None:
            if len(past_key_value) >= 1:
                self_past = past_key_value[0]
            if len(past_key_value) >= 2:
                cross_past = past_key_value[1]

        attended, present = self.self_attn(
            self.ln_1(hidden),
            attention_mask=attention_mask,
            past_key_value=self_past,
            use_cache=use_cache,
            is_decoder_self_attn=True,
        )
        hidden = hidden + attended

        if encoder_hidden is not None:
            if cross_key_value is None:
                projected = self.cross_attn.qkv(encoder_hidden)
                key = projected[..., self.cross_attn.emb_dim : 2 * self.cross_attn.emb_dim]
                value = projected[..., 2 * self.cross_attn.emb_dim :]
                cross_key_value = torch.cat([key, value], dim=-1)
            cross_attended, cross_present = self.cross_attn(
                self.ln_2(hidden),
                key_value=cross_key_value,
                past_key_value=cross_past,
                use_cache=use_cache,
                attention_mask=cross_attention_mask,
            )
            hidden = hidden + cross_attended
            if use_cache:
                present = (present, cross_present)

        hidden = hidden + self.mlp(self.ln_3(hidden))
        output = {"hidden_states": hidden}
        if use_cache:
            output["present_key_value"] = present
        return output


def initialize_decoder_module(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
        if getattr(module, "weight", None) is not None:
            nn.init.ones_(module.weight)


def _decoder_seed(config: dict) -> int:
    return int(
        config.get(
            "decoder_init_seed",
            config.get("model_seed", config.get("rand_seed", 0)),
        )
    )


def build_aligned_decoder(
    config: dict,
) -> tuple[nn.ModuleList, nn.Module, nn.Dropout]:
    """Build an identically initialized decoder stack for every model family."""
    backend = str(config.get("decoder_backend", "aligned_custom")).lower()
    if backend != "aligned_custom":
        raise ValueError("decoder_backend must be 'aligned_custom'")
    norm_type = str(config.get("norm_type", "layernorm") or "layernorm").lower()
    norm_eps = float(
        config.get("norm_eps", 1e-6 if norm_type == "rmsnorm" else 1e-5)
    )
    seed = _decoder_seed(config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        blocks = nn.ModuleList(
            [
                SharedDecoderBlock(
                    int(config["n_embd"]),
                    int(config["n_head"]),
                    int(config["n_inner"]),
                    float(config.get("attn_pdrop", config["dropout"])),
                    float(config.get("resid_pdrop", config["dropout"])),
                    activation=str(config.get("decoder_activation", "gelu")),
                    norm_type=norm_type,
                    norm_eps=norm_eps,
                )
                for _ in range(int(config["decoder_n_layer"]))
            ]
        )
        final_norm = make_norm(norm_type, int(config["n_embd"]), norm_eps)
        blocks.apply(initialize_decoder_module)
        final_norm.apply(initialize_decoder_module)
    return blocks, final_norm, nn.Dropout(float(config["dropout"]))


def build_aligned_output_adapter(config: dict) -> nn.Module:
    if bool(config.get("share_decoder_output_embedding", True)):
        return nn.Identity()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_decoder_seed(config) + 1)
        adapter = nn.Linear(int(config["n_embd"]), int(config["n_embd"]), bias=False)
        adapter.apply(initialize_decoder_module)
    return adapter


def decoder_state_sha256(
    blocks: nn.ModuleList,
    final_norm: nn.Module,
    output_adapter: nn.Module,
) -> str:
    digest = hashlib.sha256()
    for prefix, module in (
        ("blocks", blocks),
        ("final_norm", final_norm),
        ("output_adapter", output_adapter),
    ):
        for name, tensor in sorted(module.state_dict().items()):
            digest.update(f"{prefix}.{name}".encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
