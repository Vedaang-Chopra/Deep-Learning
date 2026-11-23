import torch 
import torch.nn as nn
from torch.nn import functional as F

from model_training.framework.model.load_model.configs.qwen3 import Qwen3ModelConfig

class Qwen3FFn(nn.Module):
    
    def __init__(self, config: Qwen3ModelConfig):
        super().__init__()
        
        
        ## Step-1: - Setup all Config needed for this class
        self.emb_dim = config.emb_dim 
        self.hidden_dim = config.hidden_dim
        self.dtype = config.dtype
        
        
        ## Step-2: - Setup all layers 
        
        # 1. 3 Linear Layers 
        self.gate_proj = nn.Linear(self.emb_dim, self.hidden_dim, bias= False, dtype=self.dtype)
        self.up_proj = nn.Linear(self.emb_dim, self.hidden_dim, bias= False, dtype=self.dtype)
        self.down_proj = nn.Linear(self.hidden_dim, self.emb_dim, bias= False, dtype=self.dtype)
                
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        value = self.up_proj(x)
        return self.down_proj(F.silu(gate) * value)
    
