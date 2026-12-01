from dataclasses import dataclass, fields

@dataclass
class InklingTextConfig:

    # Embeddings
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    hidden_size: int = 2304
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    pad_token_id: int | None = None

    # Decoder
    num_hidden_layers: int = 24
    n_layers_per_attn_res_block: int = 6
    layer_types: list[str] | None = None

    # Full attention
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128

    # Sliding-window attention
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024

    # Relative positional information
    d_rel: int = 16
    rel_extent: int = 1024
    max_position_embeddings: int = 1048576
    log_scaling_alpha: float = 0.1
    log_scaling_n_floor: int = 8192

    # Attention normalization
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    attention_dropout: float = 0.0

    # Convolutions
    conv_kernel_size: int = 4
    number_of_conv_states: int = 4

    # Mixture of Experts
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 1152
    route_scale: float = 8.0
    scoring_func: str = "sigmoid"
    hidden_act: str = "silu"
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0

    # Recurrence
    loop_layer_index_start: int = 6
    loop_layer_index_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64

    # Output
    final_logit_softcapping: float = 30.0
    eos_token_id: int = 200006
    use_cache: bool = True

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                "hybrid" if (i + 1) % 6 == 0
                else "hybrid_sliding"
                for i in range(self.num_hidden_layers)
            ]

    @property
    def total_num_hidden_layers(self):
        core_layers = (
            self.loop_layer_index_end
            - self.loop_layer_index_start
        )

        return (
            self.num_hidden_layers
            + (self.loop_num_passes - 1) * core_layers
        )