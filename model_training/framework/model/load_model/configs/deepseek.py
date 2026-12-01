    
from dataclasses import dataclass
from typing import Literal
from transformers import AutoConfig



@dataclass
class DeepSeekV3Config:
    # ==================================================
    # 1. Basic Transformer Configuration
    # ==================================================

    vocab_size: int = 129280   # Number of tokens in vocabulary
    max_seq_len: int = 16384   # Maximum sequence length (block_size)

    dim: int = 7168            # Embedding dimension (n_embd)
    n_layers: int = 61         # Number of transformer blocks (n_layer)
    n_heads: int = 128         # Number of attention heads (n_head)

    rms_norm_eps: float = 1e-6 # Numerical stability for RMSNorm

    # ==================================================
    # 2. Feed-Forward Network Configuration
    # ==================================================

    inter_dim: int = 18432     # Hidden dimension of dense MLP
    moe_inter_dim: int = 2048  # Hidden dimension of each expert MLP

    n_dense_layers: int = 3    # Initial blocks using dense MLPs
    # Remaining blocks use MoE

    # ==================================================
    # 3. Mixture of Experts (MoE)
    # ==================================================

    n_routed_experts: int = 256   # Total selectable experts
    n_shared_experts: int = 1     # Experts always activated
    n_activated_experts: int = 8  # Routed experts selected per token

    n_expert_groups: int = 8      # Divide routed experts into groups
    n_limited_groups: int = 4     # Select experts from top groups

    score_func: Literal["softmax", "sigmoid"] = "sigmoid"
    route_scale: float = 2.5      # Scale final routing weights

    # ==================================================
    # 4. Multi-Head Latent Attention (MLA)
    # ==================================================

    q_lora_rank: int = 1536       # Compressed query dimension
    kv_lora_rank: int = 512       # Compressed key-value dimension

    qk_nope_head_dim: int = 128   # Q/K dimension without RoPE
    qk_rope_head_dim: int = 64    # Q/K dimension with RoPE
    v_head_dim: int = 128         # Value dimension per head

    # ==================================================
    # 5. Rotary Positional Embeddings (RoPE + YaRN)
    # ==================================================

    original_seq_len: int = 4096 # Original context before extension
    rope_theta: float = 10000.0  # Base frequency for RoPE
    rope_factor: float = 40.0    # Context extension factor

    beta_fast: int = 32          # YaRN frequency correction
    beta_slow: int = 1           # YaRN frequency correction
    mscale: float = 1.0          # Attention scaling coefficient

    # ==================================================
    # 6. GPT-2 Compatible Aliases
    # ==================================================

    @property
    def n_embd(self):
        return self.dim

    @property
    def n_layer(self):
        return self.n_layers

    @property
    def n_head(self):
        return self.n_heads

    @property
    def block_size(self):
        return self.max_seq_len

    @property
    def qk_head_dim(self):
        return self.qk_nope_head_dim + self.qk_rope_head_dim
    



DEFAULT_MODEL_TYPE = "deepseek-v3-base"

MODEL_CONFIGS = {
    "deepseek-v3-base": "deepseek-ai/DeepSeek-V3-Base",
    "deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "deepseek-r1": "deepseek-ai/DeepSeek-R1",
}

def load_config(model_type=DEFAULT_MODEL_TYPE):
    return AutoConfig.from_pretrained(
        MODEL_CONFIGS[model_type]
    )