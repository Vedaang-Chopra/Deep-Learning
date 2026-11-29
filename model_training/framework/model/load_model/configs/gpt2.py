"""Canonical GPT-2 configuration and preset definitions."""

from dataclasses import dataclass

from .components.attention import AttentionConfig
from .components.embedding import TokenEmbeddingConfig
from .components.ffn import FFNConfig


DEFAULT_MODEL_TYPE = "gpt2-small"

BASE_CONFIG = {
    "vocab_size": 50_257,
    "context_length": 1_024,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

MODEL_CONFIGS = {
    "gpt2-small": dict(n_layer=12, n_head=12, emb_dim=768),
    "gpt2-medium": dict(n_layer=24, n_head=16, emb_dim=1024),
    "gpt2-large": dict(n_layer=36, n_head=20, emb_dim=1280),
    "gpt2-xl": dict(n_layer=48, n_head=25, emb_dim=1600),
}
# Kept for notebooks that imported the previous lowercase name.
model_configs = MODEL_CONFIGS


@dataclass
class GPT2Config:
    vocab_size: int = 50_257
    context_len: int = 1_024
    n_layer: int = 12
    n_head: int = 12
    emb_dim: int = 768
    dropout: float = 0.0
    qkv_bias: bool = True

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.context_len, self.n_layer, self.n_head, self.emb_dim) <= 0:
            raise ValueError("GPT-2 dimensions must be positive")
        if self.emb_dim % self.n_head != 0:
            raise ValueError("emb_dim must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

    @property
    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(
            hidden_size=self.emb_dim,
            num_attention_heads=self.n_head,
            max_position_embeddings=self.context_len,
            attention_dropout=self.dropout,
            qkv_bias=self.qkv_bias,
            output_bias=True,
            causal=True,
        )

    @property
    def embedding_config(self) -> TokenEmbeddingConfig:
        return TokenEmbeddingConfig(vocab_size=self.vocab_size, hidden_size=self.emb_dim)

    @property
    def ffn_config(self) -> FFNConfig:
        return FFNConfig(hidden_size=self.emb_dim, intermediate_size=4 * self.emb_dim,
                         dropout=self.dropout)


def load_model_config(dataset_max_len: int, model_type: str = DEFAULT_MODEL_TYPE) -> GPT2Config:
    if model_type not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported GPT-2 model type: {model_type}")
    if dataset_max_len > BASE_CONFIG["context_length"]:
        raise ValueError(
            f"Dataset length {dataset_max_len} exceeds model context length "
            f"{BASE_CONFIG['context_length']}"
        )
    return GPT2Config(
        vocab_size=BASE_CONFIG["vocab_size"],
        context_len=BASE_CONFIG["context_length"],
        dropout=BASE_CONFIG["drop_rate"],
        qkv_bias=BASE_CONFIG["qkv_bias"],
        **MODEL_CONFIGS[model_type],
    )
