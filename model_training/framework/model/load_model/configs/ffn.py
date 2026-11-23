"""Reusable feed-forward network configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FFNConfig:
    """Two-layer MLP settings used by encoder-style transformer blocks."""

    hidden_size: int = 768
    intermediate_size: int = 3_072
    hidden_act: str = "gelu_tanh"
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.intermediate_size) <= 0:
            raise ValueError("FFN dimensions must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("FFN dropout must be in the range [0, 1)")
        if self.hidden_act != "gelu_tanh":
            raise ValueError("currently supported hidden_act is 'gelu_tanh'")
