"""Reusable feed-forward network configuration."""

from dataclasses import dataclass
from typing import Literal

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



@dataclass
class MoEConfig:
    
    ## Dense MLP within MoE
    hidden_dim:int = 7168      # Hidden dimension of dense MLP
    inter_dim: int = 18432     # Hidden dimension of dense MLP(Intermediate)
    moe_inter_dim: int = 2048  # Hidden dimension of each expert MLP
    n_dense_layers: int = 3    # Initial blocks using dense MLPs
    
    ## MoE Dimensions
    n_routed_experts: int = 256   # Total selectable experts
    n_shared_experts: int = 1     # Experts always activated
    n_activated_experts: int = 8  # Routed experts selected per token
    n_expert_groups: int = 8      # Divide routed experts into groups
    n_limited_groups: int = 4     # Select experts from top groups
    score_func: Literal["softmax", "sigmoid"] = "sigmoid"

    route_scale: float = 2.5      # Scale final routing weights