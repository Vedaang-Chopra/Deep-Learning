"""Grouped-query attention component for standalone decoder notebooks."""

from model_training.framework.model.components.attention.mha import CausalMultiHeadAttention
from model_training.framework.model.load_model.configs.components.decoder import DecoderConfig


class GroupedQueryAttention(CausalMultiHeadAttention):
    """Causal GQA using a :class:`DecoderConfig` supplied by the caller."""

    def __init__(self, config: DecoderConfig) -> None:
        if config.n_kv_heads >= config.n_heads:
            raise ValueError("GroupedQueryAttention requires fewer KV heads than query heads")
        super().__init__(config.attention_config)
