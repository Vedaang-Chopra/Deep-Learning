"""Compatibility imports for Vision Transformer configuration.

Use :mod:`model_training.framework.model.load_model.configs` in new code.
"""

from model_training.framework.model.load_model.configs.components.embedding import VisionEmbeddingConfig
from model_training.framework.model.load_model.configs.components.encoder import TransformerEncoderConfig
from model_training.framework.model.load_model.configs.components.ffn import FFNConfig
from model_training.framework.model.load_model.configs.vit import VisionTransformerConfig

__all__ = [
    "FFNConfig", "TransformerEncoderConfig", "VisionEmbeddingConfig",
    "VisionTransformerConfig",
]
