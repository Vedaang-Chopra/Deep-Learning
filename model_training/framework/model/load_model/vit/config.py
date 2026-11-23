"""Compatibility imports for Vision Transformer configuration.

Use :mod:`model_training.framework.model.load_model.configs` in new code.
"""

from model_training.framework.model.load_model.configs.embedding import VisionEmbeddingConfig
from model_training.framework.model.load_model.configs.encoder import TransformerEncoderConfig
from model_training.framework.model.load_model.configs.ffn import FFNConfig
from model_training.framework.model.load_model.configs.vit import VisionTransformerConfig

__all__ = [
    "FFNConfig", "TransformerEncoderConfig", "VisionEmbeddingConfig",
    "VisionTransformerConfig",
]
