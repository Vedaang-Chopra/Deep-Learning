"""Canonical configuration for the SigLIP-style vision encoder."""

from dataclasses import dataclass

from .components.attention import AttentionConfig
from .components.embedding import VisionEmbeddingConfig
from .components.encoder import TransformerEncoderConfig
from .components.ffn import FFNConfig


@dataclass(frozen=True)
class SiglipVisionConfig:
    hidden_size: int = 768
    intermediate_size: int = 3_072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 16
    layer_norm_eps: float = 1e-6
    dropout: float = 0.0
    attention_dropout: float = 0.0

    def __post_init__(self) -> None:
        if min(
            self.hidden_size, self.intermediate_size, self.num_hidden_layers,
            self.num_attention_heads, self.num_channels, self.image_size, self.patch_size,
        ) <= 0:
            raise ValueError("SigLIP dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in the range [0, 1)")

    @property
    def num_image_tokens(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def embedding_config(self) -> VisionEmbeddingConfig:
        return VisionEmbeddingConfig(
            image_size=self.image_size,
            patch_size=self.patch_size,
            num_channels=self.num_channels,
            hidden_size=self.hidden_size,
        )

    @property
    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(
            hidden_size=self.hidden_size,
            num_attention_heads=self.num_attention_heads,
            max_position_embeddings=self.num_image_tokens,
            attention_dropout=self.attention_dropout,
            qkv_bias=True,
        )

    @property
    def ffn_config(self) -> FFNConfig:
        return FFNConfig(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            dropout=self.dropout,
        )

    @property
    def encoder_config(self) -> TransformerEncoderConfig:
        return TransformerEncoderConfig(
            num_hidden_layers=self.num_hidden_layers,
            layer_norm_eps=self.layer_norm_eps,
        )
