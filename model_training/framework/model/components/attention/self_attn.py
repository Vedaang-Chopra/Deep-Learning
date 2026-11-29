import torch 
import torch.nn as nn
from torch.nn import functional as F
import math

from model_training.framework.model.load_model.configs.gpt2 import GPT2Config


class FlashCausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        attention = config.attention_config
        if not attention.causal:
            raise ValueError("FlashCausalSelfAttention requires a causal attention config")

        self.c_attn = nn.Linear(config.emb_dim, 3 * config.emb_dim, bias=attention.qkv_bias)
        self.c_proj = nn.Linear(config.emb_dim, config.emb_dim, bias=attention.output_bias)
        self.c_proj.NANOGPT_SCALE_INIT =1
        self.n_head = config.n_head
        self.n_embd = config.emb_dim
        self.context_len = attention.max_position_embeddings
        self.dropout = attention.attention_dropout
        
    def forward(self, x):
        B, T, C = x.size()
        if T > self.context_len:
            raise ValueError("sequence exceeds context_len")
        
        qkv = self.c_attn(x)
        
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        
        # att = q @ k.transpose(-2, -1) 
        # att /= math.sqrt(k.size(-1))
        
        # att = att.masked_fill(self.bias[:, :, :T, :T]==0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        
        # y = att@v
        
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        
        y = y.transpose(1,2).contiguous().view(B, T, C)
        
        y = self.c_proj(y)
        
        return y





class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        assert config.emb_dim % config.n_head ==0 ## THis ensures embedding is split properly across the heads
         
        self.c_attn = nn.Linear(config.emb_dim, 3 * config.emb_dim)
        
        self.c_proj = nn.Linear(config.emb_dim, config.emb_dim)
        
        ### As Standard Deviations scale due to adding residual Streams, so we add this flag to ensure that during initialization we scale it down
        self.c_proj.NANOGPT_SCALE_INIT =1
                
        ## Regularization 
        self.n_head = config.n_head
        self.emb_dim = config.emb_dim
        
        self.register_buffer("bias", 
                            torch.tril(torch.ones(config.context_len, config.context_len)).view(
                            1, 1, config.context_len, config.context_len
                            ))
        
    def forward(self, x):
        B, T, C = x.size()          # Batch Size, Sequence Length, Embedding Dimensionality
        
        qkv = self.c_attn(x)
        
        q, k, v = qkv.split(self.emb_dim, dim=2)
        
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        
        att = q @ k.transpose(-2, -1) 
        att /= math.sqrt(k.size(-1))
        
        att = att.masked_fill(self.bias[:, :, :T, :T]==0, float('-inf'))
        att = F.softmax(att, dim=-1)
        
        y = att@v
        
        y = y.transpose(1,2).contiguous().view(B, T, C)
        
        y = self.c_proj(y)
        
        return y

## Fill this properly
# class CausalSelfAttention(nn.Module):
    
    
#     def __init__(self, ):
        
#         pass
    
#     def forward(self, ):
        


class FlashSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        assert config.embd_dim % config.n_head ==0 ## THis ensures embedding is split properly across the heads
        
        ## Configuraitons for Attention 
        
        self.embd_dim = config.embd_dim
        self.n_head = config.n_head
        self.context_len = config.context_len
        
        
        
        self.c_attn = nn.Linear(self.embd_dim, 3 * self.embd_dim)
        
        self.c_proj = nn.Linear(self.embd_dim, self.embd_dim)
        self.c_proj.NANOGPT_SCALE_INIT =1
        ## Regularization 
        
        self.register_buffer("bias", 
                            torch.tril(torch.ones(self.context_len, self.context_len)).view(
                            1, 1, self.context_len, self.context_len
                            ))
        
    def forward(self, x):
        B, T, C = x.size()          # Batch Size, Sequence Length, Embedding Dimensionality
        
        qkv = self.c_attn(x)
        
        q, k, v = qkv.split(self.embd_dim, dim=2)
        
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) ## (B, nh,  T, hs)
        
        # att = q @ k.transpose(-2, -1) 
        # att /= math.sqrt(k.size(-1))
        
        # att = att.masked_fill(self.bias[:, :, :T, :T]==0, float('-inf'))
        # att = F.softmax(att, dim=-1)
        
        # y = att@v
        
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        
        y = y.transpose(1,2).contiguous().view(B, T, C)
        
        y = self.c_proj(y)
        
        return y
