"""Canonical configuration objects for the Vision Transformer."""

from dataclasses import dataclass, field

from .components.attention import AttentionConfig
from .components.embedding import VisionEmbeddingConfig
from .components.encoder import TransformerEncoderConfig
from .components.ffn import FFNConfig


@dataclass(frozen=True)
class VisionTransformerConfig:
    model_type: str = "custom_vit"
    embedding: VisionEmbeddingConfig = field(default_factory=VisionEmbeddingConfig)
    attention: AttentionConfig = field(
        default_factory=lambda: AttentionConfig(
            hidden_size=768,
            num_attention_heads=12,
            max_position_embeddings=196,
            qkv_bias=True,
        )
    )
    ffn: FFNConfig = field(default_factory=FFNConfig)
    transformer: TransformerEncoderConfig = field(default_factory=TransformerEncoderConfig)

    def __post_init__(self) -> None:
        if self.attention.hidden_size != self.embedding.hidden_size:
            raise ValueError("attention.hidden_size must match embedding.hidden_size")
        if self.ffn.hidden_size != self.embedding.hidden_size:
            raise ValueError("ffn.hidden_size must match embedding.hidden_size")
        if self.attention.max_position_embeddings < self.embedding.num_positions:
            raise ValueError("attention max_position_embeddings is shorter than the image token sequence")
        if self.attention.causal:
            raise ValueError("VisionTransformer requires non-causal attention")

    @property
    def hidden_size(self) -> int:
        return self.embedding.hidden_size

    @property
    def num_image_tokens(self) -> int:
        return self.embedding.num_positions
