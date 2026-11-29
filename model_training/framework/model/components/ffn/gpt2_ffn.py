import torch 
import torch.nn as nn

from model_training.framework.model.load_model.configs.gpt2 import GPT2Config
from model_training.framework.model.load_model.configs.components.ffn import FFNConfig



class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))

class MLP(nn.Module):
    def __init__(self, config: GPT2Config | FFNConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # GPT-2 uses ``emb_dim``; vision configs use ``hidden_size``.
        self.embd_dim = getattr(config, "emb_dim", getattr(config, "hidden_size", None))
        if self.embd_dim is None:
            raise ValueError("MLP config must define emb_dim or hidden_size")
        
        
        hidden_dim = getattr(config, "intermediate_size", 4 * self.embd_dim)
        bias = getattr(config, "bias", True)
        self.c_fc = nn.Linear(self.embd_dim, hidden_dim, bias=bias)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(hidden_dim, self.embd_dim, bias=bias)
        # self.c_proj.NANOGPT_SCALE_INIT=1

    def forward(self, x):
        x = self.c_fc(x)
        x= self.gelu(x)
        x = self.c_proj(x)
        return x
