"""Configuration shared by all self-attention components."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RotaryEmbeddingConfig:
    """Parameters needed by a rotary position-embedding component."""

    head_dim: int
    context_len: int
    theta: float = 10_000.0


@dataclass(frozen=True)
class AttentionConfig:
    """A standalone self-attention configuration.

    This is the direct notebook contract for ``MultiHeadAttention`` and
    ``CausalMultiHeadAttention``. Model configs compose it rather than making
    components depend on model-specific names such as ``n_head`` or
    ``n_kv_group``.
    """

    hidden_size: int
    num_attention_heads: int
    max_position_embeddings: int
    num_key_value_heads: int | None = None
    attention_dropout: float = 0.0
    qkv_bias: bool = False
    output_bias: bool = False
    causal: bool = False
    use_rope: bool = False
    rope_theta: float = 10_000.0
    qk_norm: bool = False

    def __post_init__(self) -> None:
        if self.num_key_value_heads is None:
            object.__setattr__(self, "num_key_value_heads", self.num_attention_heads)
        self.validate()

    @property
    def embd_dim(self) -> int:
        """Compatibility alias used by the existing embedding component."""
        return self.hidden_size
    
    @property
    def context_len(self) -> int:
        """Compatibility alias used by the existing embedding component."""
        return self.max_position_embeddings
    
    @property
    def n_head(self) -> int:
        """Compatibility alias used by the existing embedding component."""
        return self.num_attention_heads
    
    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def rope_config(self) -> RotaryEmbeddingConfig:
        return RotaryEmbeddingConfig(
            head_dim=self.head_dim,
            context_len=self.max_position_embeddings,
            theta=self.rope_theta,
        )

    def validate(self) -> None:
        if min(
            self.hidden_size,
            self.num_attention_heads,
            self.num_key_value_heads or 0,
            self.max_position_embeddings,
        ) <= 0:
            raise ValueError("attention dimensions must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.use_rope and self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even when RoPE is enabled")
        if self.use_rope and self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive when RoPE is enabled")
        if not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in the range [0, 1)")
