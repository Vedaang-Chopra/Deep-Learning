"""Reusable self-attention layers built on the shared attention contract."""

from typing import TypeAlias

import torch
from torch import nn
from torch.nn import functional as F

from model_training.framework.model.components.other.normalization.rms_norm import RMSNorm
from model_training.framework.model.components.other.rope import RotaryPositionEmbedding
from model_training.framework.model.load_model.configs.components.attention import AttentionConfig


KVCache: TypeAlias = tuple[torch.Tensor, torch.Tensor]


class CausalMultiHeadAttention(nn.Module):
    """Causal MHA/GQA with optional QK normalization, RoPE, and KV caching."""

    def __init__(self, config: AttentionConfig, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        config.validate()
        if not config.causal:
            raise ValueError("CausalMultiHeadAttention requires config.causal=True")

        self.config = config
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        factory_kwargs = {} if dtype is None else {"dtype": dtype}
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim,
            bias=config.qkv_bias, **factory_kwargs,
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim,
            bias=config.qkv_bias, **factory_kwargs,
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim,
            bias=config.qkv_bias, **factory_kwargs,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size,
            bias=config.output_bias, **factory_kwargs,
        )
        self.q_norm = RMSNorm(self.head_dim) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim) if config.qk_norm else None
        self.rope = RotaryPositionEmbedding(config.rope_config) if config.use_rope else None
        self.dropout = nn.Dropout(config.attention_dropout)
        self.attn: torch.Tensor | None = None

    def _validate_cache(self, cache: KVCache, batch_size: int) -> None:
        keys, values = cache
        expected_prefix = (batch_size, self.num_key_value_heads)
        if keys.shape[:2] != expected_prefix or values.shape[:2] != expected_prefix:
            raise ValueError("KV cache has incompatible batch size or number of KV heads")
        if keys.shape != values.shape or keys.shape[-1] != self.head_dim:
            raise ValueError("KV cache keys and values must have matching head dimensions")

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        if x.ndim != 3:
            raise ValueError("attention input must have shape (batch, sequence, hidden_size)")
        batch_size, sequence_length, hidden_size = x.shape
        if hidden_size != self.config.hidden_size:
            raise ValueError("attention input hidden size does not match its config")

        past_length = 0
        if cache is not None:
            self._validate_cache(cache, batch_size)
            past_length = cache[0].shape[2]
        total_length = past_length + sequence_length
        if total_length > self.config.max_position_embeddings:
            raise ValueError("sequence plus cache exceeds max_position_embeddings")

        query = self.q_proj(x).view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.k_proj(x).view(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value = self.v_proj(x).view(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)
        if self.rope is not None:
            query = self.rope(query, position_offset=past_length)
            key = self.rope(key, position_offset=past_length)

        if cache is not None:
            key = torch.cat((cache[0], key), dim=2)
            value = torch.cat((cache[1], value), dim=2)

        key_for_attention = key.repeat_interleave(self.num_key_value_groups, dim=1)
        value_for_attention = value.repeat_interleave(self.num_key_value_groups, dim=1)
        scores = (query @ key_for_attention.transpose(-2, -1)) * (self.head_dim ** -0.5)

        query_positions = torch.arange(past_length, total_length, device=x.device)
        key_positions = torch.arange(total_length, device=x.device)
        causal_mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = scores.masked_fill(~causal_mask.view(1, 1, sequence_length, total_length), float("-inf"))
        attention = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        self.attn = attention
        attention = self.dropout(attention)

        output = attention @ value_for_attention
        output = output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, self.num_heads * self.head_dim
        )
        output = self.o_proj(output)
        return output, (key, value) if use_cache else None


class MultiHeadAttention(nn.Module):
    """Non-causal self-attention for encoder models such as ViT."""

    def __init__(self, config: AttentionConfig) -> None:
        super().__init__()
        config.validate()
        if config.causal:
            raise ValueError("MultiHeadAttention requires config.causal=False")
        if config.num_key_value_heads != config.num_attention_heads:
            raise ValueError("encoder attention does not support grouped-query heads")

        self.config = config
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        projection_size = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, projection_size, bias=config.qkv_bias)
        self.k_proj = nn.Linear(config.hidden_size, projection_size, bias=config.qkv_bias)
        self.v_proj = nn.Linear(config.hidden_size, projection_size, bias=config.qkv_bias)
        self.o_proj = nn.Linear(projection_size, config.hidden_size, bias=config.output_bias)
        self.dropout = nn.Dropout(config.attention_dropout)
        self.attn: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("attention input must have shape (batch, sequence, hidden_size)")
        batch_size, sequence_length, hidden_size = x.shape
        if hidden_size != self.config.hidden_size:
            raise ValueError("attention input hidden size does not match its config")
        if sequence_length > self.config.max_position_embeddings:
            raise ValueError("sequence exceeds max_position_embeddings")

        def split_heads(projection: nn.Linear) -> torch.Tensor:
            return projection(x).view(
                batch_size, sequence_length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        query, key, value = split_heads(self.q_proj), split_heads(self.k_proj), split_heads(self.v_proj)
        scores = (query @ key.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attention = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        self.attn = attention
        output = self.dropout(attention) @ value
        output = output.transpose(1, 2).contiguous().view(batch_size, sequence_length, hidden_size)
        return self.o_proj(output)
