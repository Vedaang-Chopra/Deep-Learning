"""Configuration for reusable pre-norm transformer encoder stacks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerEncoderConfig:
    num_hidden_layers: int = 12
    layer_norm_eps: float = 1e-6
    pre_norm: bool = True
    use_final_norm: bool = True

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive")
        if not self.pre_norm:
            raise ValueError("the current encoder blocks implement pre-norm only")
