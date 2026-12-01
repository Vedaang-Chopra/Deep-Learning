"""Reusable token and image-patch embedding configurations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TokenEmbeddingConfig:
    """Vocabulary and vector dimensions for ``SimpleEmbedding``."""

    vocab_size: int
    hidden_size: int

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.hidden_size) <= 0:
            raise ValueError("vocab_size and hidden_size must be positive")

    @property
    def embd_dim(self) -> int:
        """Compatibility alias used by the existing embedding component."""
        return self.hidden_size


@dataclass(frozen=True)
class VisionEmbeddingConfig:
    """Image-to-patch-token settings for ``PatchEmbedding``."""

    image_size: int = 224
    patch_size: int = 16
    num_channels: int = 3
    hidden_size: int = 768
    use_cls_token: bool = False

    def __post_init__(self) -> None:
        if min(self.image_size, self.patch_size, self.num_channels, self.hidden_size) <= 0:
            raise ValueError("image, patch, channel, and hidden dimensions must be positive")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def num_positions(self) -> int:
        return self.num_patches + int(self.use_cls_token)


