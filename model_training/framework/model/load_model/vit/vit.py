"""A compact, encoder-only Vision Transformer."""

import torch
from torch import nn

from model_training.framework.model.components.attention.mha import MultiHeadAttention
from model_training.framework.model.components.other.embedding.embedding import PatchEmbedding
from model_training.framework.model.load_model.configs.components.ffn import FFNConfig
from model_training.framework.model.load_model.configs.vit import VisionTransformerConfig


class VisionMLP(nn.Module):
    def __init__(self, config: FFNConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
        self.activation = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.activation(self.fc1(x))))


class VisionTransformerBlock(nn.Module):
    def __init__(self, config: VisionTransformerConfig) -> None:
        super().__init__()
        eps = config.transformer.layer_norm_eps
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=eps)
        self.self_attn = MultiHeadAttention(config.attention)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=eps)
        self.mlp = VisionMLP(config.ffn)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.norm1(hidden_states))
        return hidden_states + self.mlp(self.norm2(hidden_states))


class VisionTransformer(nn.Module):
    """Transform image tensors ``(batch, channels, height, width)`` into tokens."""

    def __init__(self, config: VisionTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = PatchEmbedding(config.embedding)
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, config.num_image_tokens, config.hidden_size)
        )
        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, config.hidden_size))
            if config.embedding.use_cls_token
            else None
        )
        self.layers = nn.ModuleList(
            VisionTransformerBlock(config) for _ in range(config.transformer.num_hidden_layers)
        )
        self.final_norm = (
            nn.LayerNorm(config.hidden_size, eps=config.transformer.layer_norm_eps)
            if config.transformer.use_final_norm
            else nn.Identity()
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        expected_size = self.config.embedding.image_size
        if pixel_values.ndim != 4:
            raise ValueError("pixel_values must have shape (batch, channels, height, width)")
        if pixel_values.shape[1] != self.config.embedding.num_channels:
            raise ValueError("pixel_values has an unexpected number of channels")
        if pixel_values.shape[-2:] != (expected_size, expected_size):
            raise ValueError(f"pixel_values must have spatial size ({expected_size}, {expected_size})")

        hidden_states = self.embeddings(pixel_values)
        if self.cls_token is not None:
            hidden_states = torch.cat(
                (self.cls_token.expand(hidden_states.shape[0], -1, -1), hidden_states), dim=1
            )
        hidden_states = hidden_states + self.position_embeddings
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return self.final_norm(hidden_states)

class ViTMultiLabelClassifier(nn.Module):
    """Mean-pool ViT image tokens and predict independent class logits."""

    def __init__(self, encoder: VisionTransformer, num_classes: int):
        super().__init__()
        self.hidden_size = encoder.config.hidden_size
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = num_classes
        self.encoder = encoder
        self.classifier = nn.Linear(self.hidden_size, self.num_classes)

    def forward(self, image_input: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(image_input)
        pooled = tokens.mean(dim=1)
        return self.classifier(pooled)

