"""Canonical Qwen3 architecture configuration."""

from dataclasses import dataclass

import torch

from .components.attention import AttentionConfig, RotaryEmbeddingConfig
from .components.embedding import TokenEmbeddingConfig


@dataclass
class Qwen3ModelConfig:
    vocab_size: int = 151_936
    context_len: int = 40_960
    emb_dim: int = 1_024
    n_heads: int = 16
    n_layers: int = 28
    hidden_dim: int = 3_072
    n_kv_group: int = 8
    head_dim: int | None = None
    qk_norm: bool = True
    use_rope: bool = True
    rope_theta: float = 1_000_000.0
    dtype: torch.dtype = torch.bfloat16
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_heads <= 0:
            raise ValueError("n_heads must be positive")
        if self.head_dim is None:
            if self.emb_dim % self.n_heads != 0:
                raise ValueError("emb_dim must be divisible by n_heads")
            self.head_dim = self.emb_dim // self.n_heads
        elif self.head_dim * self.n_heads != self.emb_dim:
            raise ValueError("head_dim * n_heads must equal emb_dim")
        self.validate()

    @property
    def n_kv_heads(self) -> int:
        return self.n_kv_group

    @property
    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(
            hidden_size=self.emb_dim,
            num_attention_heads=self.n_heads,
            num_key_value_heads=self.n_kv_heads,
            max_position_embeddings=self.context_len,
            attention_dropout=self.dropout,
            causal=True,
            use_rope=self.use_rope,
            rope_theta=self.rope_theta,
            qk_norm=self.qk_norm,
        )

    @property
    def rope_config(self) -> RotaryEmbeddingConfig:
        return self.attention_config.rope_config

    @property
    def embedding_config(self) -> TokenEmbeddingConfig:
        return TokenEmbeddingConfig(vocab_size=self.vocab_size, hidden_size=self.emb_dim)

    def validate(self) -> None:
        if min(self.vocab_size, self.context_len, self.emb_dim, self.n_heads,
               self.n_layers, self.hidden_dim, self.n_kv_heads, self.head_dim or 0) <= 0:
            raise ValueError("Qwen3 dimensions must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_group")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        _ = self.attention_config
