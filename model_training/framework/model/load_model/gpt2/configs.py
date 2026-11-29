"""Compatibility imports for GPT-2 configuration.

Use :mod:`model_training.framework.model.load_model.configs` in new code.
"""

from model_training.framework.model.load_model.configs.gpt2 import (
    BASE_CONFIG,
    DEFAULT_MODEL_TYPE,
    MODEL_CONFIGS,
    GPT2Config,
    load_model_config,
    model_configs,
)
from model_training.framework.model.load_model.configs.components.decoder import TransformerConfig

__all__ = [
    "BASE_CONFIG", "DEFAULT_MODEL_TYPE", "MODEL_CONFIGS", "GPT2Config",
    "load_model_config", "model_configs", "TransformerConfig",
]
