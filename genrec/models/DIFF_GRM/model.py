# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from genrec.model import AbstractModel
from genrec.dataset import AbstractDataset
from genrec.tokenizer import AbstractTokenizer
from genrec.models.shared.confidence import detached_confidence, ocn_rank_schedule
from genrec.models.shared.decoder import (
    build_aligned_decoder,
    build_aligned_output_adapter,
)
from genrec.models.shared.history_encoder import build_history_encoder
from .ablate_decode import decode_ablate_confidence


def make_norm(norm_type: str, dim: int, eps: float):
    if (norm_type or "layernorm").lower() == "rmsnorm":
        return nn.RMSNorm(dim, eps=eps)
    return nn.LayerNorm(dim, eps=eps)


class MultiHeadAttention(nn.Module):

    def __init__(self, emb_dim, n_head, attn_drop=0.1, resid_drop=0.1):
        super().__init__()
        assert emb_dim % n_head == 0
        self.n_head = n_head
        self.emb_dim = emb_dim
        self.head_dim = emb_dim // n_head

        # Combined QKV projection for efficiency
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim, bias=False)
        self.proj = nn.Linear(emb_dim, emb_dim)

        self.attn_dropout = nn.Dropout(attn_drop)
        self.resid_dropout = nn.Dropout(resid_drop)

        # Initialize weights
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x, attention_mask=None, key_value=None, past_key_value=None, use_cache=False, is_decoder_self_attn=False):
        B, T, C = x.size()

        if key_value is not None:
            # Cross attention: Q from x, K,V from key_value
            q = self.qkv(x)[:, :, :self.emb_dim]  # Only take Q part
            k, v = key_value.chunk(2, dim=-1)  # key_value should be [B, T_enc, 2*emb_dim]
            T_kv = k.size(1)
        else:
            # Self attention
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            T_kv = T

        # Handle past key-value cache for incremental decoding
        if past_key_value is not None and use_cache and is_decoder_self_attn:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=1)
            v = torch.cat([past_v, v], dim=1)
            T_kv = k.size(1)

        # 保存拼接后的完整k和v用于cache（在reshape之前）
        k_for_cache = k
        v_for_cache = v

        # Reshape for multi-head attention
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = k.view(B, T_kv, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T_kv, head_dim)
        v = v.view(B, T_kv, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T_kv, head_dim)

        # Scaled dot-product attention
        scale = 1.0 / (self.head_dim ** 0.5)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, n_head, T, T_kv)

        # Apply attention mask if provided
        if attention_mask is not None:
            # attention_mask: (B, T, T_kv) or (B, 1, T, T_kv)
            if attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)  # Add head dimension
            att = att.masked_fill(attention_mask == 0, float('-inf'))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Apply attention to values
        y = torch.matmul(att, v)  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, emb_dim)

        # Output projection
        y = self.resid_dropout(self.proj(y))

        # Prepare cache for next iteration - 保存原始的3维k和v
        present_key_value = (k_for_cache, v_for_cache) if use_cache else None

        return y, present_key_value


class FeedForward(nn.Module):

    def __init__(self, emb_dim, n_inner, resid_drop=0.1, act='gelu'):
        super().__init__()
        self.c_fc = nn.Linear(emb_dim, n_inner)
        self.c_proj = nn.Linear(n_inner, emb_dim)
        self.dropout = nn.Dropout(resid_drop)
        self.act = F.gelu if act == 'gelu' else F.relu

    def forward(self, x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        return self.dropout(x)


class EncoderBlock(nn.Module):

    def __init__(self, emb_dim, n_head, n_inner, attn_drop=0.1, resid_drop=0.1, 
                 act='gelu', norm_type='layernorm', norm_eps=1e-6):
        super().__init__()
        self.ln_1 = make_norm(norm_type, emb_dim, norm_eps)
        self.attn = MultiHeadAttention(emb_dim, n_head, attn_drop, resid_drop)
        self.ln_2 = make_norm(norm_type, emb_dim, norm_eps)
        self.mlp = FeedForward(emb_dim, n_inner, resid_drop, act)

    def forward(self, x, attention_mask=None):
        # 自注意力 + 残差连接（非decoder自注意力）
        attn_output, _ = self.attn(self.ln_1(x), attention_mask=attention_mask, is_decoder_self_attn=False)
        x = x + attn_output
        
        # 前馈网络 + 残差连接
        x = x + self.mlp(self.ln_2(x))
        return x


class DecoderBlock(nn.Module):

    def __init__(self, emb_dim, n_head, n_inner, attn_drop=0.1, resid_drop=0.1, 
                 act='gelu', norm_type='layernorm', norm_eps=1e-6):
        super().__init__()
        self.ln_1 = make_norm(norm_type, emb_dim, norm_eps)
        self.self_attn = MultiHeadAttention(emb_dim, n_head, attn_drop, resid_drop)
        self.ln_2 = make_norm(norm_type, emb_dim, norm_eps)
        self.cross_attn = MultiHeadAttention(emb_dim, n_head, attn_drop, resid_drop)
        self.ln_3 = make_norm(norm_type, emb_dim, norm_eps)
        self.mlp = FeedForward(emb_dim, n_inner, resid_drop, act)

    def forward(self, x, encoder_hidden=None, attention_mask=None, 
                past_key_value=None, use_cache=False, cross_key_value=None,
                cross_attention_mask=None):
        # 修改：去除因果掩码，因为diffusion模型不需要严格的序列顺序
        # 自注意力（不使用因果掩码）
        self_past_kv = None
        cross_past_kv = None
        if past_key_value is not None:
            if len(past_key_value) >= 1:
                self_past_kv = past_key_value[0]
            if len(past_key_value) >= 2:
                cross_past_kv = past_key_value[1]
        
        attn_output, present_key_value = self.self_attn(
            self.ln_1(x), 
            attention_mask=None,  # 不使用因果掩码
            past_key_value=self_past_kv,
            use_cache=use_cache,
            is_decoder_self_attn=True
        )
        x = x + attn_output

        # 交叉注意力
        if encoder_hidden is not None:
            if cross_key_value is not None:
                # 🚀 使用预计算的KV，避免重复计算
                encoder_kv = cross_key_value
            else:
                # 兼容旧逻辑：重新计算（仅用于非优化路径）
                encoder_kv = torch.cat([encoder_hidden, encoder_hidden], dim=-1)  # Concat K and V
            
            cross_attn_output, cross_present = self.cross_attn(
                self.ln_2(x),
                key_value=encoder_kv,
                past_key_value=cross_past_kv,
                use_cache=use_cache,
                attention_mask=cross_attention_mask,
            )
            x = x + cross_attn_output
            
            if use_cache:
                present_key_value = (present_key_value, cross_present)
        
        # 前馈网络
        x = x + self.mlp(self.ln_3(x))
        
        return_dict = {}
        return_dict['hidden_states'] = x
        if use_cache:
            return_dict['present_key_value'] = present_key_value
        
        return return_dict


class ModelOutput:

    def __init__(self):
        self.loss = None
        self.logits = None
        self.hidden_states = None
        self.past_key_values = None


class DIFF_GRM(AbstractModel):

    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer
    ):
        super().__init__(config, dataset, tokenizer)
        
        self.config = config
        self.tokenizer = tokenizer
        self.n_digit = config['n_digit']
        self.codebook_size = config['codebook_size']
        self.vocab_size = tokenizer.vocab_size
        
        # Model dimensions
        self.n_embd = config['n_embd']
        self.n_head = config['n_head']
        self.n_inner = config['n_inner']
        self.dropout = config['dropout']
        
        # Encoder layers
        self.encoder_n_layer = config['encoder_n_layer']
        self.decoder_n_layer = config['decoder_n_layer']
        self._active_mask_schedule_stage = None
        self.training_confidence_stats = bool(
            config.get('diffgrm_training_confidence_stats', False)
        )
        
        # Normalization configuration
        self.norm_type = (config.get('norm_type', 'layernorm') or 'layernorm').lower()
        self.norm_eps  = float(config.get('norm_eps', 1e-6 if self.norm_type=='rmsnorm' else 1e-5))
        
        # ==== 读取新策略 ====
        self.masking_strategy = config.get('masking_strategy', 'random')
        self.guided_position_weighting = str(
            config.get('diffgrm_guided_position_weighting', 'nested')
        ).lower()
        if self.guided_position_weighting not in ('nested', 'equal_rank'):
            raise ValueError(
                "diffgrm_guided_position_weighting must be one of "
                "['nested', 'equal_rank'], got "
                f"{self.guided_position_weighting}"
            )
        
        if self.masking_strategy == 'sequential':
            # 连贯多视图
            seq_cfg = config.get('sequential_steps', 'auto')
            self.seq_steps = self.n_digit if seq_cfg in (None, 'auto') else int(seq_cfg)
            assert 1 <= self.seq_steps <= self.n_digit, \
                f"sequential_steps must be 1~{self.n_digit}, got {self.seq_steps}"
            
            # 新增：多路径支持
            self.sequential_paths = config.get('sequential_paths', 1)
            assert self.sequential_paths >= 1, \
                f"sequential_paths must be >= 1, got {self.sequential_paths}"
            
            self.augment_factor = self.seq_steps * self.sequential_paths  # 更新计算方式
            print(f"[MODEL] SEQUENTIAL views: steps={self.seq_steps}, "
                  f"paths={self.sequential_paths}, augment_factor={self.augment_factor}")
            # 移除不必要的mask_probs设置，节省内存
            self.mask_probs = None
        elif self.masking_strategy == 'guided':
            # 置信度引导的连贯多视图（每个batch由模型决定揭示顺序）
            guided_cfg = config.get('guided_steps', 'auto')
            self.guided_steps = self.n_digit if guided_cfg in (None, 'auto') else int(guided_cfg)
            # 限制最多 4 步（你现在 n_digit=4，因此刚好 4）
            self.guided_steps = min(self.guided_steps, self.n_digit, 4)
            self.guided_conf_metric = config.get('guided_conf_metric', 'msp')
            assert self.guided_conf_metric in ('msp', 'entropy'), \
                f"guided_conf_metric must be one of ['msp','entropy'], got {self.guided_conf_metric}"
            # 新增：选择揭示“最有把握(most)”或“最不把握(least)”的位置
            self.guided_select = config.get('guided_select', 'most')
            assert self.guided_select in ('most', 'least'), \
                f"guided_select must be one of ['most','least'], got {self.guided_select}"
            self.augment_factor = self.guided_steps
            print(f"[MODEL] GUIDED: steps={self.guided_steps}, metric={self.guided_conf_metric}, "
                  f"select={self.guided_select}, "
                  f"position_weighting={self.guided_position_weighting}, "
                  f"augment_factor={self.augment_factor}")
            self.mask_probs = None
        elif self.masking_strategy == 'msp_single':
            self.guided_conf_metric = config.get('guided_conf_metric', 'msp')
            if self.guided_conf_metric not in ('msp', 'entropy'):
                raise ValueError(
                    "guided_conf_metric must be one of ['msp', 'entropy']"
                )
            self.ddm_mask_ratio_min = float(
                config.get('ddm_mask_ratio_min', 0.0)
            )
            self.ddm_mask_ratio_max = float(
                config.get('ddm_mask_ratio_max', 1.0)
            )
            if not (
                0.0 <= self.ddm_mask_ratio_min
                < self.ddm_mask_ratio_max <= 1.0
            ):
                raise ValueError(
                    "ddm_mask_ratio_min/max must satisfy "
                    "0 <= min < max <= 1"
                )
            self.augment_factor = 1
            self.mask_probs = None
            print(
                "[MODEL] MSP_SINGLE: one gradient view, DDM-matched mask "
                "count, lowest-MSP positions, masked-position mean loss"
            )
        elif self.masking_strategy in (
            'ddm_random',
            'ddm_random_repeated',
            'ddm_fixed_count',
        ):
            # DDM/LLaDA-style corruption: sample an independent mask ratio for
            # every sample, then mask each SID position with that probability.
            self.ddm_mask_ratio_min = float(
                config.get('ddm_mask_ratio_min', 0.0)
            )
            self.ddm_mask_ratio_max = float(
                config.get('ddm_mask_ratio_max', 1.0)
            )
            self.ddm_random_views = int(config.get('ddm_random_views', 1))
            if not (
                0.0 <= self.ddm_mask_ratio_min
                < self.ddm_mask_ratio_max <= 1.0
            ):
                raise ValueError(
                    "ddm_mask_ratio_min/max must satisfy "
                    "0 <= min < max <= 1, got "
                    f"min={self.ddm_mask_ratio_min}, "
                    f"max={self.ddm_mask_ratio_max}"
                )
            if self.ddm_random_views < 1:
                raise ValueError("ddm_random_views must be at least 1")
            if self.masking_strategy == 'ddm_fixed_count':
                configured_counts = config.get(
                    'ddm_fixed_counts', list(range(1, self.n_digit + 1))
                )
                if isinstance(configured_counts, str):
                    configured_counts = [
                        int(value.strip())
                        for value in configured_counts.split(',')
                        if value.strip()
                    ]
                self.ddm_fixed_counts = [int(value) for value in configured_counts]
                if not self.ddm_fixed_counts:
                    raise ValueError("ddm_fixed_counts must not be empty")
                if any(
                    count < 1 or count > self.n_digit
                    for count in self.ddm_fixed_counts
                ):
                    raise ValueError(
                        "ddm_fixed_counts values must be in "
                        f"[1, {self.n_digit}]"
                    )
                self.ddm_random_views = len(self.ddm_fixed_counts)
            self.augment_factor = self.ddm_random_views
            self.mask_probs = None
            if self.masking_strategy == 'ddm_random_repeated':
                description = "one sampled mask repeated across views"
            elif self.masking_strategy == 'ddm_fixed_count':
                description = f"independent exact counts={self.ddm_fixed_counts}"
            else:
                description = "independent position masking"
            print(
                f"[MODEL] {self.masking_strategy.upper()}: "
                f"views={self.ddm_random_views}, {description}, "
                "masked-position mean loss"
            )
        elif self.masking_strategy == 'random_nested':
            # Exact order ablation for static Guided: sample one random position
            # permutation per sample, then build the same nested 1..L views.
            nested_cfg = config.get('random_nested_steps', 'auto')
            self.random_nested_steps = (
                self.n_digit if nested_cfg in (None, 'auto') else int(nested_cfg)
            )
            self.random_nested_steps = min(
                self.random_nested_steps, self.n_digit, 4
            )
            assert 1 <= self.random_nested_steps <= self.n_digit, \
                f"random_nested_steps must be 1~{self.n_digit}, got {self.random_nested_steps}"
            self.random_nested_seed = int(
                config.get('random_nested_seed', config.get('rand_seed', 0))
            )
            self._random_nested_generator = torch.Generator(device='cpu')
            self._random_nested_generator.manual_seed(self.random_nested_seed)
            self.augment_factor = self.random_nested_steps
            self.mask_probs = None
            print(
                "[MODEL] RANDOM_NESTED: exact nested mask counts=1.."
                f"{self.random_nested_steps}, random position order, "
                f"seed={self.random_nested_seed}, "
                f"position_weighting={self.guided_position_weighting}, "
                f"augment_factor={self.augment_factor}"
            )
        elif self.masking_strategy == 'confidence_only':
            # One deterministic on-policy path, with no random path/noise.
            self.guided_conf_metric = config.get('guided_conf_metric', 'msp')
            if self.guided_conf_metric not in ('msp', 'entropy'):
                raise ValueError(
                    "guided_conf_metric must be one of ['msp', 'entropy']"
                )
            self.augment_factor = self.n_digit
            self.mask_probs = None
            print(
                "[MODEL] CONFIDENCE_ONLY: one static low-to-high confidence path, "
                f"steps={self.n_digit}"
            )
        elif self.masking_strategy == 'random':
            # 旧的随机掩码分支（保持原逻辑）
            # Diffusion specific parameters - 多概率掩码配置
            # 新增：支持按区间随机采样单一掩码概率，并可通过augment_factor重复该概率
            self.mask_prob_random = bool(config.get('mask_prob_random', False))
            if self.mask_prob_random:
                low = float(config.get('mask_prob_random_min', 0.0))
                high = float(config.get('mask_prob_random_max', 1.0))
                if not (0.0 <= low <= high <= 1.0):
                    raise ValueError(
                        f"mask_prob_random_min/max must satisfy 0.0 <= min <= max <= 1.0, got min={low}, max={high}"
                    )
                sampled_prob = float(np.random.uniform(low, high))
                # 按需求：开启随机掩码概率时不做多视图扩增
                self.augment_factor = 1
                self.mask_probs = [sampled_prob]
                self.sampled_mask_prob = sampled_prob
                print(
                    f"[MODEL] Using RANDOMLY-SAMPLED masking prob: {sampled_prob:.4f} (range [{low}, {high}]); disable multi-view (augment_factor=1)"
                )
            elif 'mask_probs' in config and config['mask_probs'] is not None:
                # 新方式：直接指定多个掩码概率
                mask_probs_raw = config['mask_probs']
                
                if isinstance(mask_probs_raw, str):
                    # 字符串格式："1.0,0.75,0.5,0.25"
                    self.mask_probs = [float(p.strip()) for p in mask_probs_raw.split(',')]
                elif isinstance(mask_probs_raw, (list, tuple)):
                    # 列表或元组格式：[1.0, 0.75, 0.5, 0.25]
                    self.mask_probs = [float(p) for p in mask_probs_raw]
                elif isinstance(mask_probs_raw, (int, float)):
                    # 单个数值，转换为单元素列表
                    self.mask_probs = [float(mask_probs_raw)]
                else:
                    # 其他类型，尝试转换为字符串再解析
                    try:
                        mask_probs_str = str(mask_probs_raw)
                        self.mask_probs = [float(p.strip()) for p in mask_probs_str.split(',')]
                    except (ValueError, AttributeError):
                        raise ValueError(f"Cannot parse mask_probs: {mask_probs_raw} (type: {type(mask_probs_raw)}). "
                                       "Expected string like '1.0,0.75,0.5,0.25' or list like [1.0, 0.75, 0.5, 0.25]")
                
                self.augment_factor = len(self.mask_probs)  # 自动设置增强倍数
                print(f"[MODEL] Using multi-probability masking: {self.mask_probs}")
            else:
                # 旧方式：单一掩码概率 + 增强倍数
                mask_prob = config.get('mask_prob', 0.5)
                self.augment_factor = config.get('augment_factor', 4)
                self.mask_probs = [float(mask_prob)] * self.augment_factor  # 重复相同概率
                print(f"[MODEL] Using single-probability masking: {mask_prob} x {self.augment_factor}")
        else:
            raise ValueError(
                "masking_strategy must be one of "
                "['guided', 'msp_single', 'ddm_random', 'ddm_random_repeated', "
                "'ddm_fixed_count', 'random_nested', 'sequential', 'random', "
                "'confidence_only']"
            )
        
        # 验证掩码概率的有效性（仅对random策略有效）
        if self.masking_strategy == 'random' and self.mask_probs is not None:
            for i, prob in enumerate(self.mask_probs):
                if not (0.0 <= prob <= 1.0):
                    raise ValueError(f"mask_probs[{i}] = {prob} is not in valid range [0.0, 1.0]")
        
        # TIGER and DiffGRM construct the exact same configured history encoder.
        self.history_encoder = build_history_encoder(config, tokenizer)
        self.embedding = self.history_encoder.embedding
        self.tied_output_scale = self.history_encoder.output_embedding_scale
        
        # 新增：掩码嵌入表，用于表示被掩码的位置
        self.mask_emb_table = nn.Embedding(self.n_digit, self.n_embd)
        
        # All model families instantiate this exact decoder stack and seeded
        # initialization. TIGER alone supplies a causal self-attention mask.
        self.decoder_blocks, self.ln_f, self.drop = build_aligned_decoder(config)
        
        # -- 1.1 删除旧的独立 heads，改为共享 embedding dot-product --
        share_out = self.config.get('share_decoder_output_embedding', True)
        self.output_adapter = build_aligned_output_adapter(config)
        if share_out:
            print(f"[DIFF_GRM] Using shared embedding dot-product output layer")
        else:
            print(f"[DIFF_GRM] Using independent Linear output adapter")
        # -------------------------------------------------------------

        # Never overwrite the shared history encoder or aligned decoder here.
        torch.nn.init.normal_(
            self.mask_emb_table.weight,
            mean=0.0,
            std=self.history_encoder.embedding_init_std,
        )

        # 当启用 ablation 时，自动注入 confidence_s1/s2/s3 模式以确保评估阶段会跑三种
        ab_cfg = self.config.get('ablate_decode', {}) or {}
        if bool(ab_cfg.get('enabled', False)):
            modes = list(self.config.get('beam_search_modes', []) or [])
            to_add = ['confidence_s1', 'confidence_s2', 'confidence_s3']
            if 'confidence' in modes:
                base = modes.index('confidence')
                for i, m in enumerate(to_add, 1):
                    if m not in modes:
                        modes.insert(base + i, m)
            else:
                for m in reversed(to_add):
                    if m not in modes:
                        modes.insert(0, m)
            self.config['beam_search_modes'] = modes

    def resample_mask_prob_if_needed(self):
        """
        当采用 random + mask_prob_random=true 时，在训练的每个 epoch 开始调用，
        重新从设定区间采样一次掩码概率，并更新当前 epoch 使用的掩码率与loss缩放。
        """
        if self.masking_strategy == 'random' and getattr(self, 'mask_prob_random', False):
            low = float(getattr(self, 'mask_prob_random_min', 0.0)) if hasattr(self, 'mask_prob_random_min') else float(self.config.get('mask_prob_random_min', 0.0))
            high = float(getattr(self, 'mask_prob_random_max', 1.0)) if hasattr(self, 'mask_prob_random_max') else float(self.config.get('mask_prob_random_max', 1.0))
            if not (0.0 <= low <= high <= 1.0):
                raise ValueError(
                    f"mask_prob_random_min/max must satisfy 0.0 <= min <= max <= 1.0, got min={low}, max={high}"
                )
            sampled_prob = float(np.random.uniform(low, high))
            self.mask_probs = [sampled_prob]  # 单视图
            self.sampled_mask_prob = sampled_prob
            print(f"[MODEL] [Epoch-Resample] RANDOM masking prob resampled to {sampled_prob:.4f} (range [{low}, {high}]); augment_factor=1")

    def set_masking_mode(self, strategy: str, **kw):
        """
        训练过程中的热切换：
        - strategy: 'guided' | 'msp_single' | 'ddm_random' | 'random_nested' | 'sequential' | 'random' | 'confidence_only'
        - kw: 对应策略需要的超参（见下）
        """
        self.masking_strategy = strategy

        if strategy == 'sequential':
            # steps
            seq_cfg = kw.get('sequential_steps', self.config.get('sequential_steps', 'auto'))
            self.seq_steps = self.n_digit if seq_cfg in (None, 'auto') else int(seq_cfg)
            self.sequential_paths = int(kw.get('sequential_paths', self.config.get('sequential_paths', 1)))
            self.augment_factor = self.seq_steps * self.sequential_paths
            self.mask_probs = None
            print(f"[SCHEDULE] SEQUENTIAL: steps={self.seq_steps}, paths={self.sequential_paths}, augment_factor={self.augment_factor}")

        elif strategy == 'guided':
            guided_cfg = kw.get('guided_steps', self.config.get('guided_steps', 'auto'))
            self.guided_steps = self.n_digit if guided_cfg in (None, 'auto') else int(guided_cfg)
            self.guided_steps = min(self.guided_steps, self.n_digit, 4)
            self.guided_conf_metric = kw.get('guided_conf_metric', self.config.get('guided_conf_metric', 'msp'))
            self.guided_select = kw.get('guided_select', self.config.get('guided_select', 'least'))
            self.guided_position_weighting = str(kw.get(
                'diffgrm_guided_position_weighting',
                self.config.get('diffgrm_guided_position_weighting', 'nested'),
            )).lower()
            if self.guided_position_weighting not in ('nested', 'equal_rank'):
                raise ValueError(
                    "diffgrm_guided_position_weighting must be one of "
                    "['nested', 'equal_rank'], got "
                    f"{self.guided_position_weighting}"
                )
            self.config['diffgrm_guided_position_weighting'] = (
                self.guided_position_weighting
            )
            # 注意：forward 里读 self.config['guided_refresh_each_step']，所以要同步回 config
            self.config['guided_refresh_each_step'] = bool(kw.get(
                'guided_refresh_each_step',
                self.config.get('guided_refresh_each_step', False)
            ))
            self.augment_factor = self.guided_steps
            self.mask_probs = None
            print(f"[SCHEDULE] GUIDED({self.guided_select}): steps={self.guided_steps}, metric={self.guided_conf_metric}, refresh={self.config['guided_refresh_each_step']}, position_weighting={self.guided_position_weighting}, augment_factor={self.augment_factor}")

        elif strategy == 'msp_single':
            self.guided_conf_metric = kw.get(
                'guided_conf_metric', self.config.get('guided_conf_metric', 'msp')
            )
            if self.guided_conf_metric not in ('msp', 'entropy'):
                raise ValueError(
                    "guided_conf_metric must be one of ['msp', 'entropy']"
                )
            self.ddm_mask_ratio_min = float(kw.get(
                'ddm_mask_ratio_min',
                self.config.get('ddm_mask_ratio_min', 0.0),
            ))
            self.ddm_mask_ratio_max = float(kw.get(
                'ddm_mask_ratio_max',
                self.config.get('ddm_mask_ratio_max', 1.0),
            ))
            if not (
                0.0 <= self.ddm_mask_ratio_min
                < self.ddm_mask_ratio_max <= 1.0
            ):
                raise ValueError(
                    "ddm_mask_ratio_min/max must satisfy "
                    "0 <= min < max <= 1"
                )
            self.augment_factor = 1
            self.mask_probs = None
            print(
                "[SCHEDULE] MSP_SINGLE: DDM-matched mask count, "
                "lowest-MSP positions"
            )

        elif strategy in (
            'ddm_random',
            'ddm_random_repeated',
            'ddm_fixed_count',
        ):
            self.ddm_mask_ratio_min = float(kw.get(
                'ddm_mask_ratio_min',
                self.config.get('ddm_mask_ratio_min', 0.0),
            ))
            self.ddm_mask_ratio_max = float(kw.get(
                'ddm_mask_ratio_max',
                self.config.get('ddm_mask_ratio_max', 1.0),
            ))
            self.ddm_random_views = int(kw.get(
                'ddm_random_views',
                self.config.get('ddm_random_views', 1),
            ))
            if not (
                0.0 <= self.ddm_mask_ratio_min
                < self.ddm_mask_ratio_max <= 1.0
            ):
                raise ValueError(
                    "ddm_mask_ratio_min/max must satisfy "
                    "0 <= min < max <= 1, got "
                    f"min={self.ddm_mask_ratio_min}, "
                    f"max={self.ddm_mask_ratio_max}"
                )
            if self.ddm_random_views < 1:
                raise ValueError("ddm_random_views must be at least 1")
            if strategy == 'ddm_fixed_count':
                configured_counts = kw.get(
                    'ddm_fixed_counts',
                    self.config.get(
                        'ddm_fixed_counts', list(range(1, self.n_digit + 1))
                    ),
                )
                if isinstance(configured_counts, str):
                    configured_counts = [
                        int(value.strip())
                        for value in configured_counts.split(',')
                        if value.strip()
                    ]
                self.ddm_fixed_counts = [int(value) for value in configured_counts]
                if not self.ddm_fixed_counts or any(
                    count < 1 or count > self.n_digit
                    for count in self.ddm_fixed_counts
                ):
                    raise ValueError(
                        f"ddm_fixed_counts must contain values in [1, {self.n_digit}]"
                    )
                self.ddm_random_views = len(self.ddm_fixed_counts)
            self.augment_factor = self.ddm_random_views
            self.mask_probs = None
            print(
                f"[SCHEDULE] {strategy.upper()}: views={self.ddm_random_views}, "
                f"fixed_counts={getattr(self, 'ddm_fixed_counts', None)}"
            )

        elif strategy == 'random_nested':
            nested_cfg = kw.get(
                'random_nested_steps',
                self.config.get('random_nested_steps', 'auto'),
            )
            self.random_nested_steps = (
                self.n_digit if nested_cfg in (None, 'auto') else int(nested_cfg)
            )
            self.random_nested_steps = min(
                self.random_nested_steps, self.n_digit, 4
            )
            if not 1 <= self.random_nested_steps <= self.n_digit:
                raise ValueError(
                    "random_nested_steps must be between 1 and "
                    f"{self.n_digit}, got {self.random_nested_steps}"
                )
            self.random_nested_seed = int(kw.get(
                'random_nested_seed',
                self.config.get('random_nested_seed', self.config.get('rand_seed', 0)),
            ))
            self._random_nested_generator = torch.Generator(device='cpu')
            self._random_nested_generator.manual_seed(self.random_nested_seed)
            self.augment_factor = self.random_nested_steps
            self.mask_probs = None
            print(
                "[SCHEDULE] RANDOM_NESTED: exact nested mask counts=1.."
                f"{self.random_nested_steps}, random position order, "
                f"seed={self.random_nested_seed}, "
                f"position_weighting={self.guided_position_weighting}, "
                f"augment_factor={self.augment_factor}"
            )

        elif strategy == 'confidence_only':
            self.guided_conf_metric = kw.get(
                'guided_conf_metric', self.config.get('guided_conf_metric', 'msp')
            )
            self.augment_factor = self.n_digit
            self.mask_probs = None
            print(
                "[SCHEDULE] CONFIDENCE_ONLY: one static low-to-high confidence path, "
                f"steps={self.n_digit}"
            )

        elif strategy == 'random':
            # 保留旧逻辑，按需覆盖
            self.mask_prob_random = bool(kw.get('mask_prob_random', self.config.get('mask_prob_random', False)))
            if self.mask_prob_random:
                self.mask_probs = [float(np.random.uniform(
                    float(kw.get('mask_prob_random_min', self.config.get('mask_prob_random_min', 0.0))),
                    float(kw.get('mask_prob_random_max', self.config.get('mask_prob_random_max', 1.0)))
                ))]
                self.augment_factor = 1
            else:
                if 'mask_probs' in kw and kw['mask_probs'] is not None:
                    self.mask_probs = [float(p) for p in (kw['mask_probs'] if isinstance(kw['mask_probs'], (list, tuple)) else str(kw['mask_probs']).split(','))]
                    self.augment_factor = len(self.mask_probs)
                else:
                    mp = float(kw.get('mask_prob', self.config.get('mask_prob', 0.5)))
                    af = int(kw.get('augment_factor', self.config.get('augment_factor', 4)))
                    self.mask_probs = [mp] * af
                    self.augment_factor = af
            print(f"[SCHEDULE] RANDOM: mask_probs={self.mask_probs}, augment_factor={self.augment_factor}")
        else:
            raise ValueError(f"Unknown masking strategy: {strategy}")

    def on_train_epoch_start(self, epoch: int):
        schedule = self.config.get('mask_schedule', {}) or {}
        if not bool(schedule.get('enabled', False)):
            return None

        pipeline = list(schedule.get('pipeline', []) or [])
        if not pipeline:
            raise ValueError("mask_schedule.enabled requires a non-empty pipeline")

        elapsed = 0
        selected_idx = len(pipeline) - 1
        for stage_idx, stage in enumerate(pipeline):
            duration = int(stage.get('epochs', -1))
            if duration < 0 or epoch < elapsed + duration:
                selected_idx = stage_idx
                break
            elapsed += duration

        if selected_idx == self._active_mask_schedule_stage:
            return None

        stage = dict(pipeline[selected_idx])
        strategy = stage.pop('strategy')
        stage.pop('epochs', None)
        self.set_masking_mode(strategy, **stage)
        self._active_mask_schedule_stage = selected_idx
        return f"[MASK_SCHEDULE] epoch={epoch + 1} stage={selected_idx + 1} strategy={strategy}"

    def _compute_digit_logits(self, hidden_last, digit):
        """
        使用共享embedding的dot-product计算logits
        
        Args:
            hidden_last: (B, d_model) - decoder输出的隐藏状态
            digit: 0..n_digit-1 - 要预测的digit位置
            
        Returns:
            logits: (B, codebook_size) - 预测logits
        """
        if digit is None:
            raise ValueError("digit参数不能为None，必须指定要计算的codebook位置")
        
        if digit >= self.n_digit:
            raise ValueError(f"digit={digit} 超出范围，应该在 [0, {self.n_digit-1}]")
        
        # 2.1 取出 embedding matrix 的相应切片
        # token ID 布局 = [PAD, BOS, EOS, digit0 256 个, digit1 256 个, ...]
        start = self.tokenizer.sid_offset + digit * self.codebook_size
        end = start + self.codebook_size  # 不含 end
        # shape: (codebook_size, d_model)
        E_sub = self.embedding.weight[start:end]
        
        # 2.2 optional adapter
        h = self.output_adapter(hidden_last) * self.tied_output_scale  # (B, d_model)
        
        # 2.3 dot-product 得 logits
        # (B, d_model) @ (d_model, codebook_size).T → (B, codebook_size)
        logits = torch.matmul(h, E_sub.t())
        
        return logits

    def _sample_ddm_mask_positions(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one non-empty DDM-style corruption mask per sample."""
        tau = torch.empty(batch_size, 1, device=device).uniform_(
            self.ddm_mask_ratio_min,
            self.ddm_mask_ratio_max,
        )
        mask_positions = torch.rand(
            batch_size, self.n_digit, device=device
        ) < tau

        # Equation (2) averages over the masked set, so an empty set is not a
        # valid training example. Use a uniform fallback to preserve position
        # symmetry instead of systematically over-training d1.
        empty_rows = torch.nonzero(
            ~mask_positions.any(dim=1), as_tuple=False
        ).squeeze(1)
        if empty_rows.numel() > 0:
            fallback_positions = torch.randint(
                0,
                self.n_digit,
                (empty_rows.numel(),),
                device=device,
            )
            mask_positions[empty_rows, fallback_positions] = True
        return mask_positions, tau.squeeze(1)

    def _sample_fixed_count_mask_positions(
        self,
        batch_size: int,
        count: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample exactly ``count`` independent positions for each example."""
        if not 1 <= int(count) <= self.n_digit:
            raise ValueError(
                f"fixed mask count must be in [1, {self.n_digit}], got {count}"
            )
        random_scores = torch.rand(batch_size, self.n_digit, device=device)
        selected = random_scores.topk(int(count), dim=1, largest=False).indices
        mask_positions = torch.zeros(
            batch_size, self.n_digit, dtype=torch.bool, device=device
        )
        return mask_positions.scatter_(1, selected, True)

    def _compute_view_averaged_loss(
        self,
        decoder_hidden: torch.Tensor,
        decoder_labels: torch.Tensor,
        mask_positions: torch.Tensor,
        view_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        per_view_loss = torch.zeros(decoder_hidden.size(0), device=decoder_hidden.device)
        per_view_weight = torch.zeros_like(per_view_loss)
        for digit in range(self.n_digit):
            logits = self._compute_digit_logits(decoder_hidden[:, digit], digit=digit)
            token_loss = F.cross_entropy(
                logits,
                decoder_labels[:, digit],
                reduction='none',
                label_smoothing=float(self.config.get('label_smoothing', 0.1)),
            )
            digit_mask = mask_positions[:, digit].float()
            per_view_loss += token_loss * digit_mask
            per_view_weight += digit_mask

        valid_views = per_view_weight > 0
        if not bool(valid_views.any()):
            return torch.zeros((), device=decoder_hidden.device, requires_grad=True)
        reduction = str(
            self.config.get("diffgrm_multiview_reduction", "view_mean")
        ).lower()
        if reduction == "token_global":
            valid_loss = per_view_loss[valid_views]
            valid_count = per_view_weight[valid_views]
            if view_weights is None:
                valid_weights = torch.ones_like(valid_loss)
            else:
                valid_weights = view_weights.to(valid_loss.dtype)[valid_views]
            return (valid_loss * valid_weights).sum() / (
                valid_count * valid_weights
            ).sum().clamp_min(1e-12)
        if reduction != "view_mean":
            raise ValueError(
                "diffgrm_multiview_reduction must be one of "
                "['token_global', 'view_mean']"
            )
        normalized_loss = per_view_loss[valid_views] / per_view_weight[valid_views]
        if view_weights is None:
            return normalized_loss.mean()
        valid_weights = view_weights.to(normalized_loss.dtype)[valid_views]
        return (normalized_loss * valid_weights).sum() / valid_weights.sum().clamp_min(
            1e-12
        )

    def _compute_ddm_random_loss(
        self,
        decoder_hidden: torch.Tensor,
        decoder_labels: torch.Tensor,
        mask_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Equation (2): masked-token mean per sample, then batch mean."""
        per_sample_loss = torch.zeros(
            decoder_hidden.size(0), device=decoder_hidden.device
        )
        masked_count = mask_positions.float().sum(dim=1).clamp_min(1.0)
        for digit in range(self.n_digit):
            logits = self._compute_digit_logits(
                decoder_hidden[:, digit, :], digit=digit
            )
            token_loss = F.cross_entropy(
                logits,
                decoder_labels[:, digit],
                reduction='none',
                label_smoothing=float(
                    self.config.get('label_smoothing', 0.1)
                ),
            )
            per_sample_loss += token_loss * mask_positions[:, digit].float()
        return (per_sample_loss / masked_count).mean()

    def _compute_guided_equal_rank_loss(
        self,
        decoder_hidden: torch.Tensor,
        decoder_labels: torch.Tensor,
        mask_positions: torch.Tensor,
        *,
        batch_size: int,
    ) -> torch.Tensor:
        """Average each MSP difficulty rank across its views, then ranks."""
        n_views = decoder_hidden.size(0) // int(batch_size)
        if n_views != self.n_digit:
            raise ValueError(
                "equal_rank weighting requires one nested Guided view per "
                f"digit, got {n_views} views for {self.n_digit} digits"
            )
        masks = mask_positions.float().reshape(
            n_views, batch_size, self.n_digit
        )
        occurrence_count = masks.sum(dim=0)
        if not bool((occurrence_count > 0).all()):
            raise ValueError(
                "equal_rank weighting requires every digit to be supervised"
            )

        token_losses = []
        for digit in range(self.n_digit):
            logits = self._compute_digit_logits(
                decoder_hidden[:, digit, :], digit=digit
            )
            token_losses.append(
                F.cross_entropy(
                    logits,
                    decoder_labels[:, digit],
                    reduction='none',
                    label_smoothing=float(
                        self.config.get('label_smoothing', 0.1)
                    ),
                )
            )
        losses = torch.stack(token_losses, dim=1).reshape(
            n_views, batch_size, self.n_digit
        )

        # A rank that occurs c times receives 1/c on each occurrence. After
        # averaging the n_digit ranks, every rank contributes exactly 1/n.
        occurrence_weights = masks / occurrence_count.unsqueeze(0)
        return (
            (losses * occurrence_weights).sum(dim=(0, 2)) / self.n_digit
        ).mean()

    @property
    def n_parameters(self) -> str:
        """
        Return the number of parameters in the model.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return f"{n_params:,}"

    def forward(self, batch: dict, return_loss=True) -> ModelOutput:
        """
        Diffusion训练：处理掩码数据，预测被掩码的位置
        
        Args:
            batch: 包含以下字段的字典：
                - history_sid: 历史SID序列 [B, seq_len, n_digit]
                - decoder_input_ids: decoder输入 [B, n_digit] 
                - decoder_labels: 真实标签 [B, n_digit]
        """
        device = next(self.parameters()).device
        
        # 添加调试信息
        if hasattr(self, '_debug_printed'):
            pass
        else:
            encoder_type = self.config.get("history_encoder_type", "item_transformer")
            print(f"[DIFF_GRM] Using shared {encoder_type} history encoder")
            print(f"[DIFF_GRM] vocab_size: {self.vocab_size}, codebook_size: {self.codebook_size}")
            print(f"[DIFF_GRM] masking_strategy: {self.masking_strategy}")
            print(
                "[DIFF_GRM] training-confidence stats: "
                f"{self.training_confidence_stats}"
            )
            if self.masking_strategy == 'random' and self.mask_probs is not None:
                print(f"[DIFF_GRM] mask_probs: {self.mask_probs}")
            self._debug_printed = True
        
        history_sid = batch['history_sid'].to(device)
        history_mask = batch.get('history_mask')
        if history_mask is not None:
            history_mask = history_mask.to(device)
        encoder_hidden, encoder_attention_mask = self.history_encoder(
            history_sid, history_mask
        )
        B = history_sid.size(0)
        
        if not return_loss:
            # 推理模式，直接返回encoder输出
            output = ModelOutput()
            output.hidden_states = encoder_hidden
            output.attention_mask = encoder_attention_mask
            return output
        
        # --- 多概率掩码扩展 ---
        decoder_input_ids = batch['decoder_input_ids'].to(device)  # [B, n_digit]
        decoder_labels = batch['decoder_labels'].to(device)  # [B, n_digit]
        
        # 确保decoder输入在有效范围内
        decoder_input_ids = torch.clamp(decoder_input_ids, 0, self.codebook_size - 1)
        decoder_labels = torch.clamp(decoder_labels, 0, self.codebook_size - 1)
        
        # ---------- 构造训练视图 ----------
        all_masked_input_ids = []
        all_labels = []
        all_mask_positions = []
        all_encoder_hidden = []
        confidence_loss_positions = None
        confidence_view_weights = None
        training_confidence = None
        ddm_mask_ratios = None
        msp_single_stats = None
        
        if self.masking_strategy == 'confidence_only':
            # Probe the all-MASK state once, freeze the low-to-high confidence
            # order, then train one deterministic teacher-forced path without
            # refreshing confidence at later steps.
            current_mask = torch.ones(
                B, self.n_digit, dtype=torch.bool, device=device
            )
            current_input = decoder_input_ids.new_zeros(B, self.n_digit)
            confidence_loss_positions = []
            confidence_view_weights = []
            rank_schedule = ocn_rank_schedule(
                self.n_digit, device=device, dtype=torch.float32
            )

            was_training = self.training
            self.eval()
            with torch.no_grad():
                initial_logits = self.forward_decoder_only(
                    {
                        'decoder_input_ids': current_input,
                        'encoder_hidden': encoder_hidden,
                        'encoder_attention_mask': encoder_attention_mask,
                        'mask_positions': current_mask.float(),
                    },
                    return_loss=False,
                    digit=None,
                    use_cache=False,
                ).logits
            if was_training:
                self.train()
            training_confidence = detached_confidence(
                initial_logits, self.guided_conf_metric
            )
            confidence_order = torch.argsort(
                training_confidence,
                dim=1,
                descending=False,
                stable=True,
            )

            for step in range(self.n_digit):
                selected_position = confidence_order[:, step : step + 1]
                selected_loss = torch.zeros_like(current_mask)
                selected_loss.scatter_(1, selected_position, True)

                all_masked_input_ids.append(current_input.clone())
                all_labels.append(decoder_labels)
                all_mask_positions.append(current_mask.float().clone())
                all_encoder_hidden.append(encoder_hidden)
                confidence_loss_positions.append(selected_loss.float())
                confidence_view_weights.append(
                    rank_schedule[step].expand(B).clone()
                )

                selected_target = decoder_labels.gather(1, selected_position)
                current_input.scatter_(1, selected_position, selected_target)
                current_mask.scatter_(1, selected_position, False)

        elif self.masking_strategy == 'msp_single':
            full_mask = torch.ones(
                B, self.n_digit, dtype=torch.bool, device=device
            )
            all_mask_input = decoder_input_ids.new_zeros(B, self.n_digit)
            was_training = self.training
            self.eval()
            with torch.no_grad():
                probe_logits = self.forward_decoder_only(
                    {
                        'decoder_input_ids': all_mask_input,
                        'encoder_hidden': encoder_hidden,
                        'encoder_attention_mask': encoder_attention_mask,
                        'mask_positions': full_mask.float(),
                    },
                    return_loss=False,
                    digit=None,
                    use_cache=False,
                ).logits
            if was_training:
                self.train()
            training_confidence = detached_confidence(
                probe_logits, self.guided_conf_metric
            )

            random_mask, sampled_tau = self._sample_ddm_mask_positions(
                B, device
            )
            mask_counts = random_mask.sum(dim=1)
            hard_to_easy = torch.argsort(
                training_confidence, dim=1, descending=False, stable=True
            )
            selected_ranks = torch.arange(
                self.n_digit, device=device
            ).unsqueeze(0) < mask_counts.unsqueeze(1)
            mask_positions = torch.zeros_like(full_mask)
            mask_positions.scatter_(1, hard_to_easy, selected_ranks)
            masked_input_ids = decoder_input_ids.new_zeros(B, self.n_digit)
            masked_input_ids[~mask_positions] = decoder_labels[~mask_positions]
            all_masked_input_ids.append(masked_input_ids)
            all_labels.append(decoder_labels)
            all_mask_positions.append(mask_positions.float())
            all_encoder_hidden.append(encoder_hidden)
            msp_single_stats = {
                'sample_count': torch.tensor(B, device=device),
                'tau_sum': sampled_tau.detach().sum(),
                'masked_count_sum': mask_counts.detach().sum(),
                'mask_count_histogram': torch.bincount(
                    mask_counts, minlength=self.n_digit + 1
                )[1:].to(torch.float32),
            }

        elif self.masking_strategy in (
            'ddm_random',
            'ddm_random_repeated',
            'ddm_fixed_count',
        ):
            sampled_ratios = []
            if self.masking_strategy == 'ddm_random_repeated':
                base_mask, base_ratio = self._sample_ddm_mask_positions(B, device)
                sampled_masks = [base_mask.clone() for _ in range(self.ddm_random_views)]
                sampled_ratios = [base_ratio.clone() for _ in range(self.ddm_random_views)]
            elif self.masking_strategy == 'ddm_fixed_count':
                sampled_masks = []
                for count in self.ddm_fixed_counts:
                    sampled_masks.append(
                        self._sample_fixed_count_mask_positions(B, count, device)
                    )
                sampled_ratios = [
                    torch.full(
                        (B,), float(count) / float(self.n_digit), device=device
                    )
                    for count in self.ddm_fixed_counts
                ]
            else:
                sampled_masks = []
                for _ in range(self.ddm_random_views):
                    mask_positions, ratios = self._sample_ddm_mask_positions(
                        B, device
                    )
                    sampled_masks.append(mask_positions)
                    sampled_ratios.append(ratios)
            for mask_positions, ratios in zip(sampled_masks, sampled_ratios):
                masked_input_ids = decoder_input_ids.clone()
                masked_input_ids[mask_positions] = 0
                all_masked_input_ids.append(masked_input_ids)
                all_labels.append(decoder_labels)
                all_mask_positions.append(mask_positions.float())
                all_encoder_hidden.append(encoder_hidden)
            ddm_mask_ratios = torch.cat(sampled_ratios, dim=0)

        elif self.masking_strategy == 'sequential':
            # 连贯多视图：支持多路径并行
            for p in range(self.sequential_paths):  # 先生成多条路径
                # ① 本条路径各个样本的随机顺序
                orders = torch.argsort(torch.rand(B, self.n_digit, device=device), dim=1)

                # ② step-0: 全 MASK
                full_mask = torch.ones(B, self.n_digit, dtype=torch.bool, device=device)
                inp0 = decoder_input_ids.new_zeros(B, self.n_digit)        # 全 0 → MASK
                all_masked_input_ids.append(inp0)
                all_labels.append(decoder_labels)
                all_mask_positions.append(full_mask.float())
                all_encoder_hidden.append(encoder_hidden)

                # ③ step-1 … step-(seq_steps-1) ：按随机顺序逐步揭开
                for reveal in range(1, self.seq_steps):        # 1 .. seq_steps-1
                    mask_pos = torch.ones_like(full_mask)      # 先全部 MASK

                    # orders[:, :reveal] 形状 (B, reveal)
                    reveal_idx = orders[:, :reveal]            # 每条样本本次需要揭开的列
                    mask_pos.scatter_(1, reveal_idx, 0)        # 置 0 表示「不掩码」

                    inp = decoder_input_ids.clone()
                    inp[mask_pos] = 0                          # 掩码位写 0

                    all_masked_input_ids.append(inp)
                    all_labels.append(decoder_labels)
                    all_mask_positions.append(mask_pos.float())
                    all_encoder_hidden.append(encoder_hidden)
        elif self.masking_strategy == 'random_nested':
            # Strict order ablation: the view structure is identical to static
            # Guided, but the position order is a random permutation.
            # Keep mask-order randomness separate from the global RNG so this
            # ablation does not shift the decoder's dropout sequence.
            random_order = torch.argsort(
                torch.rand(
                    B,
                    self.n_digit,
                    generator=self._random_nested_generator,
                    device='cpu',
                ),
                dim=1,
            ).to(device)
            full_mask = torch.ones(
                B, self.n_digit, dtype=torch.bool, device=device
            )
            for mask_count in range(1, self.random_nested_steps + 1):
                cur_mask = torch.zeros_like(full_mask)
                cur_mask.scatter_(
                    1, random_order[:, :mask_count], True
                )
                cur_inp = decoder_input_ids.new_zeros(B, self.n_digit)
                cur_inp[~cur_mask] = decoder_labels[~cur_mask]
                all_masked_input_ids.append(cur_inp)
                all_labels.append(decoder_labels)
                all_mask_positions.append(cur_mask.float())
                all_encoder_hidden.append(encoder_hidden)
        elif self.masking_strategy == 'guided':
            B = decoder_labels.size(0)
            device = decoder_labels.device

            def score_with_mask(cur_mask: torch.Tensor):
                # cur_mask: [B, n_digit], True=被掩盖（需要预测）
                cur_inp = decoder_input_ids.new_zeros(B, self.n_digit)
                cur_inp[~cur_mask] = decoder_labels[~cur_mask]  # 未掩盖的位置放"真标签"

                _was_training = self.training
                self.eval()
                with torch.no_grad():
                    if B == 1:  # 只在单样本时打印，避免多worker刷屏
                        print(f"[GUIDED] scoring: self.training={self.training}")  # 这里应为 False
                    logits = self.forward_decoder_only(
                        {
                            'decoder_input_ids': cur_inp,
                            'encoder_hidden': encoder_hidden,
                            'encoder_attention_mask': encoder_attention_mask,
                            'mask_positions': cur_mask.float()
                        },
                        return_loss=False, digit=None, use_cache=False
                    ).logits  # [B, n_digit, K]
                if _was_training:
                    self.train()

                # 计算置信度（与推理一致）
                probs = F.softmax(logits, dim=-1)
                if self.guided_conf_metric == 'entropy':
                    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                    conf = -ent
                else:  # 'msp'
                    conf = probs.max(dim=-1).values  # ★ 这里用 max(...).values

                return conf  # [B, n_digit]

            refresh = str(self.config.get('guided_refresh_each_step', False)).lower() in ('1','true','yes','y')
            all_masked_input_ids, all_labels, all_mask_positions, all_encoder_hidden = [], [], [], []

            full_mask = torch.ones(B, self.n_digit, dtype=torch.bool, device=device)
            if not refresh:
                # Paper OCN (L-S): probe the all-MASK state once, rank digits from
                # hard to easy, and construct nested light-to-heavy mask views.
                confidence = score_with_mask(full_mask)
                training_confidence = confidence
                hard_to_easy = torch.argsort(
                    confidence,
                    dim=1,
                    descending=self.guided_select == 'most',
                    stable=True,
                )
                for mask_count in range(1, self.guided_steps + 1):
                    cur_mask = torch.zeros_like(full_mask)
                    cur_mask.scatter_(1, hard_to_easy[:, :mask_count], True)
                    cur_inp = decoder_input_ids.new_zeros(B, self.n_digit)
                    cur_inp[~cur_mask] = decoder_labels[~cur_mask]
                    all_masked_input_ids.append(cur_inp)
                    all_labels.append(decoder_labels)
                    all_mask_positions.append(cur_mask.float())
                    all_encoder_hidden.append(encoder_hidden)
            else:
                # Optional paper ablation (L-R/M-R): refresh confidence after each
                # reveal while following the reverse denoising direction.
                cur_mask = full_mask
                for step in range(self.guided_steps):
                    cur_inp = decoder_input_ids.new_zeros(B, self.n_digit)
                    cur_inp[~cur_mask] = decoder_labels[~cur_mask]
                    all_masked_input_ids.append(cur_inp)
                    all_labels.append(decoder_labels)
                    all_mask_positions.append(cur_mask.float())
                    all_encoder_hidden.append(encoder_hidden)
                    if step + 1 == self.guided_steps:
                        break

                    confidence = score_with_mask(cur_mask)
                    if training_confidence is None:
                        training_confidence = confidence
                    if self.guided_select == 'least':
                        reveal_cols = torch.argmax(
                            confidence.masked_fill(~cur_mask, -1e9), dim=1, keepdim=True
                        )
                    else:
                        reveal_cols = torch.argmin(
                            confidence.masked_fill(~cur_mask, 1e9), dim=1, keepdim=True
                        )
                    cur_mask = cur_mask.clone()
                    cur_mask.scatter_(1, reveal_cols, False)
        
        else:
            # 旧的随机掩码分支（保持原逻辑）
            # LLaDA风格：若启用mask_prob_random，则每个batch独立采样一次掩码率
            batch_mask_prob = None
            if getattr(self, 'mask_prob_random', False):
                low = float(self.config.get('mask_prob_random_min', 0.0))
                high = float(self.config.get('mask_prob_random_max', 1.0))
                # 使用torch采样以便与全局随机种子一致
                batch_mask_prob = float(torch.empty(1).uniform_(low, high).item())
            for view_idx, mask_prob in enumerate(self.mask_probs):
                if batch_mask_prob is not None:
                    mask_prob = batch_mask_prob
                # 为当前掩码概率生成掩码
                mask_positions = torch.rand(B, self.n_digit, device=device) < mask_prob  # [B, n_digit]
                
                # 确保每个样本至少有一个位置被掩码
                no_mask_samples = ~mask_positions.any(dim=1)  # [B]
                if no_mask_samples.any():
                    # 对于没有掩码的样本，强制掩码第一个位置
                    mask_positions[no_mask_samples, 0] = True
                
                # 应用掩码：被掩码的位置设为0
                masked_input_ids = decoder_input_ids.clone()  # [B, n_digit]
                masked_input_ids[mask_positions] = 0
                
                # 存储当前视图的数据
                all_masked_input_ids.append(masked_input_ids)
                all_labels.append(decoder_labels)  # 标签保持不变
                all_mask_positions.append(mask_positions.float())
                all_encoder_hidden.append(encoder_hidden)  # 每个视图使用相同的encoder输出
        
        # 合并所有视图：[B*n_views, ...]
        decoder_input_ids = torch.cat(all_masked_input_ids, dim=0)  # [B*n_views, n_digit]
        decoder_labels = torch.cat(all_labels, dim=0)  # [B*n_views, n_digit]
        mask_positions = torch.cat(all_mask_positions, dim=0)  # [B*n_views, n_digit]
        encoder_hidden = torch.cat(all_encoder_hidden, dim=0)  # [B*n_views, seq_len*n_digit, emb_dim]
        encoder_attention_mask = encoder_attention_mask.repeat(self.augment_factor, 1)
        loss_positions = mask_positions
        view_weights = None
        if confidence_loss_positions is not None:
            loss_positions = torch.cat(confidence_loss_positions, dim=0)
            view_weights = torch.cat(confidence_view_weights, dim=0)
        
        # 更新batch大小并验证形状
        B_expanded = B * self.augment_factor
        
        # 形状验证
        assert decoder_input_ids.shape[0] == B_expanded, f"decoder_input_ids shape mismatch: {decoder_input_ids.shape[0]} vs {B_expanded}"
        assert decoder_labels.shape[0] == B_expanded, f"decoder_labels shape mismatch: {decoder_labels.shape[0]} vs {B_expanded}"
        assert mask_positions.shape[0] == B_expanded, f"mask_positions shape mismatch: {mask_positions.shape[0]} vs {B_expanded}"
        assert encoder_hidden.shape[0] == B_expanded, f"encoder_hidden shape mismatch: {encoder_hidden.shape[0]} vs {B_expanded}"
        
        # Static Guided and Random Nested must differ only in position order:
        # both use exact nested views with 1, 2, ..., L masked positions.
        if self.masking_strategy == 'guided' and refresh:
            m = mask_positions.view(
                self.augment_factor, B, self.n_digit
            ).sum(-1)
            assert torch.all(m[1:] <= m[:-1]), \
                "refreshed guided views must reduce masks"
        elif self.masking_strategy in ('guided', 'random_nested'):
            nested_masks = mask_positions.view(
                self.augment_factor, B, self.n_digit
            ).bool()
            mask_counts = nested_masks.sum(dim=-1)
            expected_counts = torch.arange(
                1,
                self.augment_factor + 1,
                device=device,
                dtype=mask_counts.dtype,
            ).unsqueeze(1).expand_as(mask_counts)
            assert torch.equal(mask_counts, expected_counts), \
                "static nested views must have exact mask counts 1..L"
            assert torch.all(nested_masks[:-1] <= nested_masks[1:]), \
                "static nested views must add positions without removing earlier masks"
        
        # --- Decoder (训练模式) ---
        # 🚀 训练阶段也使用与推理一致的cross-attention投影
        encoder_kv_list = []
        for blk in self.decoder_blocks:
            # 执行 W_k/W_v 投影，与推理保持完全一致
            kv_proj = blk.cross_attn.qkv(encoder_hidden)  # [B_expanded, seq_len, 3*emb_dim]
            # 提取K和V部分（跳过Q部分）
            k = kv_proj[..., self.n_embd:2*self.n_embd]  # [B_expanded, seq_len, emb_dim]
            v = kv_proj[..., 2*self.n_embd:]              # [B_expanded, seq_len, emb_dim]
            # 拼接K和V
            layer_kv = torch.cat([k, v], dim=-1)  # [B_expanded, seq_len, 2*emb_dim]
            encoder_kv_list.append(layer_kv)
        
        # 构建decoder输入嵌入
        decoder_emb = torch.zeros(B_expanded, self.n_digit, self.n_embd, device=device)
        
        for d in range(self.n_digit):
            # 获取当前digit的codebook IDs
            codebook_ids = decoder_input_ids[:, d]  # [B_expanded]
            
            # 转换为token IDs，添加安全检查
            token_ids = codebook_ids + self.tokenizer.sid_offset + d * self.codebook_size
            token_ids = torch.clamp(token_ids, 0, self.vocab_size - 1)
            
            # 安全的embedding查找
            token_emb = self.embedding(token_ids)  # [B_expanded, emb_dim]
            
            # 获取当前digit的mask embedding
            mask_emb = self.mask_emb_table.weight[d]  # [emb_dim] - 无额外张量创建
            mask_emb = mask_emb.unsqueeze(0).expand(B_expanded, -1)  # [B_expanded, emb_dim]
            
            # 根据mask_positions决定使用哪种embedding
            is_masked = mask_positions[:, d].unsqueeze(-1)  # [B_expanded, 1]
            decoder_emb[:, d, :] = torch.where(is_masked.bool(), mask_emb, token_emb)
        
        # 移除位置编码：decoder只使用掩码，不需要位置编码
        decoder_emb = self.drop(decoder_emb)
        
        # Pass through decoder blocks with consistent cross-attention
        decoder_hidden = decoder_emb
        for i, block in enumerate(self.decoder_blocks):
            block_output = block(
                decoder_hidden, 
                encoder_hidden=encoder_hidden,     # 仍传递H，方便fallback
                past_key_value=None,               # 训练时不使用KV cache
                use_cache=False,                   # 训练时不使用KV cache
                cross_key_value=encoder_kv_list[i], # 🚀 使用预计算的KV，与推理一致
                cross_attention_mask=encoder_attention_mask[:, None, None, :],
            )
            decoder_hidden = block_output['hidden_states']
        
        decoder_hidden = self.ln_f(decoder_hidden)  # [B_expanded, n_digit, emb_dim]
        
        # 计算损失
        if (
            self.masking_strategy in ('guided', 'random_nested')
            and self.guided_position_weighting == 'equal_rank'
        ):
            refresh = str(
                self.config.get('guided_refresh_each_step', False)
            ).lower() in ('1', 'true', 'yes', 'y')
            if refresh:
                raise ValueError(
                    "equal_rank weighting requires static nested ordering"
                )
            total_loss = self._compute_guided_equal_rank_loss(
                decoder_hidden,
                decoder_labels,
                loss_positions,
                batch_size=B,
            )
        elif self.masking_strategy in (
            'ddm_random',
            'ddm_random_repeated',
            'ddm_fixed_count',
            'msp_single',
        ):
            total_loss = self._compute_ddm_random_loss(
                decoder_hidden, decoder_labels, loss_positions
            )
        elif self.masking_strategy == 'random' and getattr(self, 'mask_prob_random', False):
            # LLaDA 风格：对每个样本先按掩码位汇总，再乘以 1/t，有效抑制不同掩码率带来的尺度差异
            # 这里的 t 使用“实际掩码率”而非采样参数，避免极小 t 被强制掩一个位时产生过大权重
            per_sample_loss = torch.zeros(B_expanded, device=device)
            for d in range(self.n_digit):
                logits_d = self._compute_digit_logits(decoder_hidden[:, d, :], digit=d)
                labels_d = decoder_labels[:, d]
                mask_d = mask_positions[:, d].float()
                loss_d = F.cross_entropy(
                    logits_d, labels_d, reduction='none',
                    label_smoothing=self.config.get('label_smoothing', 0.1)
                )
                per_sample_loss += loss_d * mask_d  # 只计掩码位
            # 实际掩码率 t_i：每个样本被掩的比例
            t_actual = mask_positions.float().mean(dim=1)  # [B_expanded]
            t_actual = torch.clamp(t_actual, min=1e-6)
            total_loss = (per_sample_loss / t_actual).mean()  # 按batch求平均
        else:
            # Paper view_mean follows Equations (3)/(7); token_global matches
            # the local original repository's shared masked-token denominator.
            total_loss = self._compute_view_averaged_loss(
                decoder_hidden,
                decoder_labels,
                loss_positions,
                view_weights=view_weights,
            )
        
        output = ModelOutput()
        output.loss = total_loss
        output.hidden_states = decoder_hidden
        output.logits = None  # 不返回所有logits，节省内存
        if ddm_mask_ratios is not None:
            output.ddm_random_stats = {
                'sample_count': torch.tensor(B_expanded, device=device),
                'tau_sum': ddm_mask_ratios.detach().sum(),
                'masked_count_sum': loss_positions.detach().sum(),
                'position_mask_count': loss_positions.detach().sum(dim=0),
                'mask_count_histogram': torch.bincount(
                    loss_positions.detach().sum(dim=1).to(torch.long),
                    minlength=self.n_digit + 1,
                )[1:].to(torch.float32),
            }
        if msp_single_stats is not None:
            output.msp_single_stats = msp_single_stats
        if self.training_confidence_stats and training_confidence is not None:
            output.training_confidence_stats = (
                self._build_training_confidence_stats(
                    loss_positions,
                    training_confidence,
                    batch_size=B,
                    view_weights=view_weights,
                )
            )
        
        return output

    def _build_training_confidence_stats(
        self,
        loss_positions: torch.Tensor,
        confidence: torch.Tensor,
        *,
        batch_size: int,
        view_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Summarize how confidence ranking allocates masked-token training."""
        n_views = loss_positions.size(0) // int(batch_size)
        masks = loss_positions.detach().reshape(
            n_views, batch_size, self.n_digit
        ).to(torch.float64)
        per_view_masks = masks.sum(dim=-1, keepdim=True).clamp_min(1.0)
        if (
            self.masking_strategy in ('guided', 'random_nested')
            and self.guided_position_weighting == 'equal_rank'
        ):
            occurrence_count = masks.sum(dim=0, keepdim=True).clamp_min(1.0)
            normalized_weights = masks / occurrence_count / self.n_digit
        else:
            normalized_weights = masks / per_view_masks
        if view_weights is not None:
            normalized_weights = normalized_weights * view_weights.detach().reshape(
                n_views, batch_size, 1
            ).to(torch.float64)

        supervision_per_sample = masks.sum(dim=0)
        effective_per_sample = normalized_weights.sum(dim=0)
        confidence = confidence.detach().to(torch.float64)
        if confidence.shape != (batch_size, self.n_digit):
            raise ValueError(
                "training confidence must have shape "
                f"[{batch_size}, {self.n_digit}], got {tuple(confidence.shape)}"
            )

        x = confidence.reshape(-1)
        y = effective_per_sample.reshape(-1)
        moments = torch.stack(
            (
                x.new_tensor(float(x.numel())),
                x.sum(),
                y.sum(),
                x.square().sum(),
                y.square().sum(),
                (x * y).sum(),
            )
        )
        return {
            "supervision_count": supervision_per_sample.sum(dim=0),
            "effective_weight": effective_per_sample.sum(dim=0),
            "confidence_sum": confidence.sum(dim=0),
            "confidence_count": torch.full(
                (self.n_digit,),
                float(batch_size),
                dtype=torch.float64,
                device=confidence.device,
            ),
            "relation_moments": moments,
        }

    @torch.inference_mode()
    def all_mask_difficulty_probe(self, batch: dict) -> dict[str, torch.Tensor]:
        """Score every target SID token from the same all-MASK state."""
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

        encoder_hidden, encoder_attention_mask = self.history_encoder(
            history_sid, history_mask
        )
        all_mask = torch.ones_like(labels, dtype=torch.bool)
        decoder_output = self.forward_decoder_only(
            {
                "decoder_input_ids": torch.zeros_like(labels),
                "encoder_hidden": encoder_hidden,
                "encoder_attention_mask": encoder_attention_mask,
                "mask_positions": all_mask,
            },
            return_loss=False,
            digit=None,
            use_cache=False,
        )
        logits = decoder_output.logits
        return {
            "logits": logits,
            "labels": labels,
            "confidence": detached_confidence(
                logits, str(self.config.get("guided_conf_metric", "msp"))
            ),
        }

    def forward_decoder_only(self, batch: dict, return_loss=False, digit=None, 
                            past_key_values=None, use_cache=False) -> ModelOutput:
        """
        仅运行decoder部分，用于推理时的迭代预测
        
        Args:
            batch: 包含以下字段的字典：
                - decoder_input_ids: decoder输入 [B, n_digit]
                - encoder_hidden: encoder输出 [B, seq_len, emb_dim]
                - mask_positions: 掩码位置 [B, n_digit] (可选)
            digit: 要预测的digit位置
            past_key_values: 缓存的key-value对，用于加速推理
            use_cache: 是否使用KV缓存
        """
        device = next(self.parameters()).device
        
        decoder_input_ids = batch['decoder_input_ids'].to(device)  # [B, n_digit]
        encoder_hidden = batch['encoder_hidden'].to(device)  # [B, seq_len, emb_dim]
        encoder_attention_mask = batch.get('encoder_attention_mask')
        if encoder_attention_mask is not None:
            encoder_attention_mask = encoder_attention_mask.to(device)
        B, n_digit = decoder_input_ids.shape
        
        # 获取掩码位置，如果没有提供则假设所有位置都不被掩码
        if 'mask_positions' in batch:
            mask_positions = batch['mask_positions'].to(device)  # [B, n_digit]
        else:
            mask_positions = torch.zeros(B, n_digit, device=device)
        
        # 🚀 Cross-KV Cache优化：第一步计算，后续步从past_key_values复用
        encoder_kv_list = None
        
        if past_key_values is None and use_cache:
            # 第一步：为每层预计算cross-attention的KV
            encoder_kv_list = []
            for blk in self.decoder_blocks:
                with torch.no_grad():
                    kv_proj = blk.cross_attn.qkv(encoder_hidden)  # [B, seq_len, 3*emb_dim]
                    k = kv_proj[..., self.n_embd:2*self.n_embd]  # [B, seq_len, emb_dim]
                    v = kv_proj[..., 2*self.n_embd:]              # [B, seq_len, emb_dim]
                    layer_kv = torch.cat([k, v], dim=-1)  # [B, seq_len, 2*emb_dim]
                encoder_kv_list.append(layer_kv)
        elif past_key_values is not None:
            # 后续步：从past_key_values中提取cross-KV，实现真正的cache复用
            encoder_kv_list = []
            for layer_cache in past_key_values:
                if layer_cache is not None and len(layer_cache) >= 2:
                    _, cross_kv = layer_cache
                    if cross_kv is not None:
                        cross_key, cross_value = cross_kv
                        layer_kv = torch.cat([cross_key, cross_value], dim=-1)
                        encoder_kv_list.append(layer_kv)
                    else:
                        encoder_kv_list.append(None)
                else:
                    encoder_kv_list.append(None)
        
        # 构建decoder输入嵌入
        decoder_emb = torch.zeros(B, n_digit, self.n_embd, device=device)
        
        for d in range(n_digit):
            # 获取当前digit的token IDs，添加安全检查
            token_ids = decoder_input_ids[:, d] + self.tokenizer.sid_offset + d * self.codebook_size
            token_ids = torch.clamp(token_ids, 0, self.vocab_size - 1)
            token_emb = self.embedding(token_ids)  # [B, emb_dim]
            
            # 获取当前digit的mask embedding
            mask_emb = self.mask_emb_table.weight[d]  # [emb_dim] - 无额外张量创建
            mask_emb = mask_emb.unsqueeze(0).expand(B, -1)  # [B, emb_dim]
            
            # 根据mask_positions决定使用哪种embedding
            is_masked = mask_positions[:, d].unsqueeze(-1)  # [B, 1]
            decoder_emb[:, d, :] = torch.where(is_masked.bool(), mask_emb, token_emb)

        # MDGR adds its mask-count difficulty vector to every decoder token.
        # DiffGRM never passes this field, so its decoder remains unchanged.
        additive_embedding = batch.get('decoder_additive_embedding')
        if additive_embedding is not None:
            additive_embedding = additive_embedding.to(
                device=device, dtype=decoder_emb.dtype
            )
            if additive_embedding.dim() == 2:
                additive_embedding = additive_embedding.unsqueeze(1)
            valid_shapes = {
                tuple(decoder_emb.shape),
                (B, 1, self.n_embd),
            }
            if tuple(additive_embedding.shape) not in valid_shapes:
                raise ValueError(
                    'decoder_additive_embedding must have shape '
                    f'[B, n_embd] or [B, n_digit, n_embd], got '
                    f'{tuple(additive_embedding.shape)}'
                )
            decoder_emb = decoder_emb + additive_embedding
        
        # 移除位置编码：decoder只使用掩码，不需要位置编码
        decoder_emb = self.drop(decoder_emb)
        
        # Pass through decoder blocks with KV cache support
        decoder_hidden = decoder_emb
        present_key_values = []
        
        for i, block in enumerate(self.decoder_blocks):
            # 获取当前层的past_key_value
            layer_past = past_key_values[i] if past_key_values is not None else None
            
            # 🚀 传入预计算的cross-KV，实现cache复用
            current_cross_kv = encoder_kv_list[i] if encoder_kv_list is not None else None
            
            block_output = block(
                decoder_hidden, 
                encoder_hidden=encoder_hidden,     # 仍传递H，方便fallback
                past_key_value=layer_past,
                use_cache=use_cache,
                cross_key_value=current_cross_kv,  # 只在第一次调用时传入
                cross_attention_mask=(
                    None
                    if encoder_attention_mask is None
                    else encoder_attention_mask[:, None, None, :]
                ),
            )
            decoder_hidden = block_output['hidden_states']
            
            # 收集新的key-value cache
            if use_cache:
                layer_present = block_output.get('present_key_value')
                if layer_present is not None and len(layer_present) >= 2:
                    self_present, cross_present = layer_present
                    # 确保cross_present保存分离的K和V用于下次缓存
                    if cross_present is not None:
                        # cross_present应该是(K, V)格式
                        layer_kv = encoder_kv_list[i] if encoder_kv_list is not None else None
                        if layer_kv is not None:
                            k, v = layer_kv.chunk(2, dim=-1)  # 分离K和V
                            cross_present = (k, v)  # 保存分离格式
                    present_key_values.append((self_present, cross_present))
                else:
                    present_key_values.append(layer_present)
        
        # 如果不使用cache，设为None
        if not use_cache:
            present_key_values = None
        
        decoder_hidden = self.ln_f(decoder_hidden)  # [B, n_digit, emb_dim]
        
        # 计算指定digit的logits
        if digit is not None:
            logits = self._compute_digit_logits(decoder_hidden[:, digit, :], digit=digit)
        else:
            # 如果没有指定digit，计算所有位置的logits
            logits = []
            for d in range(n_digit):
                logits_d = self._compute_digit_logits(decoder_hidden[:, d, :], digit=d)
                logits.append(logits_d)
            logits = torch.stack(logits, dim=1)  # [B, n_digit, codebook_size]
        
        output = ModelOutput()
        output.hidden_states = decoder_hidden
        output.logits = logits
        output.past_key_values = present_key_values
        
        return output

    def generate(
        self,
        batch,
        n_return_sequences=1,
        mode="confidence",
        encoder_outputs=None,
    ):
        """
        使用向量化迭代式掩码填充进行推理生成
        
        Args:
            batch: 包含encoder输入的批次数据
            n_return_sequences: 返回序列数量
            mode: "confidence" 或 "random"
        
        Returns:
            generated_sequences: [B, top_k_final, n_digit]
        """
        from .beam import fast_beam_search_for_eval, is_fixed_decode_order_mode
        
        # 🚀 确保推理时使用eval模式，关闭dropout
        was_training = self.training
        self.eval()
        
        try:
            # 获取encoder输出
            with torch.no_grad():
                if encoder_outputs is None:
                    encoder_outputs = self.forward(batch, return_loss=False)
                encoder_hidden = encoder_outputs.hidden_states
                encoder_attention_mask = encoder_outputs.attention_mask

                # 路由：原生4步 / 随机
                if mode in (
                    "confidence",
                    "confidence_lowest_sequential",
                    "confidence_highest_sequential",
                    "random",
                ) or is_fixed_decode_order_mode(mode):
                    generated_sequences = fast_beam_search_for_eval(
                        model=self,
                        encoder_hidden=encoder_hidden,
                        encoder_attention_mask=encoder_attention_mask,
                        beam_size=n_return_sequences,
                        max_len=self.n_digit,
                        tokenizer=self.tokenizer,
                        mode=mode,
                        rand_cfg=self.config.get("random_beam", {})
                    )
                    return generated_sequences

                # 路由：消融式 1/2/3 步（仅置信度）
                if mode.startswith("confidence_s") and bool(self.config.get('ablate_decode', {}).get('enabled', False)):
                    try:
                        steps = int(mode.split("confidence_s")[-1])
                    except Exception:
                        steps = int(self.config.get('ablate_decode', {}).get('steps_default', 3))
                    if steps >= 4:
                        # 回退到原4步
                        generated_sequences = fast_beam_search_for_eval(
                            model=self,
                            encoder_hidden=encoder_hidden,
                            encoder_attention_mask=encoder_attention_mask,
                            beam_size=n_return_sequences,
                            max_len=self.n_digit,
                            tokenizer=self.tokenizer,
                            mode="confidence",
                            rand_cfg=self.config.get("random_beam", {})
                        )
                    else:
                        generated_sequences = decode_ablate_confidence(
                            model=self,
                            encoder_hidden=encoder_hidden,
                            tokenizer=self.tokenizer,
                            steps=steps,
                            n_return_sequences=n_return_sequences,
                        )
                    return generated_sequences

                # 兜底：未知模式，走原4步
                raise ValueError(
                    f"unsupported DiffGRM decode mode '{mode}'; expected "
                    "confidence, confidence_lowest_sequential, "
                    "confidence_highest_sequential, random, "
                    "fixed_ltr, fixed_rtl, "
                    "fixed_<permutation>, or an enabled confidence_s* ablation"
                )
            
        finally:
            # 恢复原始训练状态，避免影响后续训练
            if was_training:
                self.train()

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            # LN: 有 bias；RMSNorm: 只有 weight（无 bias）
            if hasattr(module, "bias") and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
            if hasattr(module, "weight") and module.weight is not None:
                torch.nn.init.ones_(module.weight)
        # 注意：output_adapter如果是Identity()，不需要初始化 
