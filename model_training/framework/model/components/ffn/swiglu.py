"""SwiGLU feed-forward component for decoder models."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model_training.framework.model.load_model.configs.components.ffn import FFNConfig


class SwiGLU(nn.Module):
    def __init__(self, config:FFNConfig) -> None:
        super().__init__()
        
        ## Step-1: - Define the constants 
        self.h_dim = config.hidden_size
        self.int_dim = config.intermediate_size
        
        
        self.w1 = nn.Linear(self.h_dim, self.int_dim, bias=False)
        self.w3 = nn.Linear(self.h_dim, self.int_dim, bias=False)
        self.w2 = nn.Linear(self.int_dim, self.h_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.w1(x))
        up = self.w3(x)
        
        return self.w2(gate * up)