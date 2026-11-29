"""Reusable decoder configuration for Llama-style components and notebooks."""

from dataclasses import dataclass

from .attention import AttentionConfig, RotaryEmbeddingConfig
from .embedding import TokenEmbeddingConfig


@dataclass(frozen=True)
class DecoderConfig:
    vocab_size: int = 8_192
    max_seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1_536
    rope_theta: float = 10_000.0
    rms_eps: float = 1e-6
    dropout: float = 0.0
    use_rope: bool = True

    def __post_init__(self) -> None:
        if min(
            self.vocab_size, self.max_seq_len, self.d_model, self.n_layers,
            self.n_heads, self.n_kv_heads, self.d_ff,
        ) <= 0:
            raise ValueError("decoder dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.rms_eps <= 0:
            raise ValueError("rms_eps must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        _ = self.attention_config

    @property
    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(
            hidden_size=self.d_model,
            num_attention_heads=self.n_heads,
            num_key_value_heads=self.n_kv_heads,
            max_position_embeddings=self.max_seq_len,
            attention_dropout=self.dropout,
            causal=True,
            use_rope=self.use_rope,
            rope_theta=self.rope_theta,
        )

    @property
    def rope_config(self) -> RotaryEmbeddingConfig:
        return self.attention_config.rope_config

    @property
    def embedding_config(self) -> TokenEmbeddingConfig:
        return TokenEmbeddingConfig(vocab_size=self.vocab_size, hidden_size=self.d_model)


# Compatibility name used by older Llama notebooks.
TransformerConfig = DecoderConfig
