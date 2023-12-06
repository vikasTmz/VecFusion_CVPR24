"""Convolutional building blocks for diffusion networks."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def timestep_embedding(timesteps: Tensor, channels: int) -> Tensor:
    """Encode a batch of diffusion timesteps with sinusoidal features."""
    half = channels // 2
    frequencies = torch.exp(
        -math.log(10000) * torch.arange(half, device=timesteps.device).float() / half
    )
    angles = timesteps.float()[:, None] * frequencies[None]
    embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return F.pad(embedding, (0, channels % 2))


def zero_module(module: nn.Module) -> nn.Module:
    """Initialize a residual projection to zero."""
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class GroupNorm32(nn.GroupNorm):
    """Compute normalization in float32 while preserving the input dtype."""

    def __init__(self, channels: int) -> None:
        super().__init__(32, channels)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).to(x.dtype)


class ResidualBlock(nn.Module):
    """Apply a spatial residual block with optional timestep conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_channels: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(
            GroupNorm32(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_channels, out_channels))
            if time_channels is not None
            else None
        )
        self.output = nn.Sequential(
            GroupNorm32(out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            zero_module(nn.Conv2d(out_channels, out_channels, 3, padding=1)),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x: Tensor, time: Tensor | None = None) -> Tensor:
        h = self.input(x)
        if self.time is not None:
            if time is None:
                raise ValueError("A timestep embedding is required for this residual block.")
            h = h + self.time(time).to(h.dtype)[:, :, None, None]
        return self.skip(x) + self.output(h)


class SpatialAttention(nn.Module):
    """Attend over image locations with independently projected heads."""

    def __init__(self, channels: int, head_channels: int = 32) -> None:
        super().__init__()
        self.heads = channels // head_channels
        self.norm = GroupNorm32(channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.projection = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        flat = x.flatten(2)
        q, k, v = (
            self.qkv(self.norm(flat))
            .reshape(batch, self.heads, 3 * channels // self.heads, height * width)
            .chunk(3, dim=2)
        )
        attended = F.scaled_dot_product_attention(
            q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)
        )
        attended = attended.transpose(-1, -2).reshape(batch, channels, height * width)
        return (flat + self.projection(attended)).reshape_as(x)


class Upsample(nn.Module):
    """Double spatial resolution before a learned convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class ConditionedSequential(nn.Sequential):
    """Pass timestep embeddings to residual blocks in a sequence."""

    def forward(self, x: Tensor, time: Tensor | None = None) -> Tensor:
        for layer in self:
            x = layer(x, time) if isinstance(layer, ResidualBlock) else layer(x)
        return x


def run_block(
    block: nn.Module,
    x: Tensor,
    time: Tensor | None,
    use_checkpoint: bool,
) -> Tensor:
    """Optionally recompute block activations during backpropagation."""
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(block, x, time, use_reentrant=False)
    return block(x, time)
