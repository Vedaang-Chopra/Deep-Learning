"""Multi-query attention component for standalone decoder notebooks."""

from model_training.framework.model.components.attention.mha import CausalMultiHeadAttention
from model_training.framework.model.load_model.configs.components.decoder import DecoderConfig


class MultiHeadQueryAttention(CausalMultiHeadAttention):
    """Causal MQA, which is GQA with exactly one key/value head."""

    def __init__(self, config: DecoderConfig) -> None:
        if config.n_kv_heads != 1:
            raise ValueError("MultiHeadQueryAttention requires n_kv_heads=1")
        super().__init__(config.attention_config)
