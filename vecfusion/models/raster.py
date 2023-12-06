"""Glyph-conditioned raster diffusion networks."""

import torch
from torch import Tensor, nn

from .blocks import (
    ConditionedSequential,
    GroupNorm32,
    ResidualBlock,
    SpatialAttention,
    Upsample,
    run_block,
    timestep_embedding,
    zero_module,
)


class RasterDenoiser(nn.Module):
    """Predict noise in four-channel glyph images conditioned on font and glyph IDs."""

    def __init__(
        self,
        num_fonts: int,
        num_glyphs: int,
        model_channels: int = 224,
        channel_mult: tuple[int, ...] = (1, 2, 3, 4),
        num_res_blocks: int = 2,
        attention_resolutions: tuple[int, ...] = (2, 4, 8),
        head_channels: int = 32,
        dropout: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_channels = model_channels
        self.gradient_checkpointing = gradient_checkpointing
        time_channels = 4 * model_channels
        self.time = nn.Sequential(
            nn.Linear(model_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.font = nn.Embedding(num_fonts, time_channels)
        self.glyph = nn.Embedding(num_glyphs, time_channels)
        self.down = nn.ModuleList(
            [ConditionedSequential(nn.Conv2d(4, model_channels, 3, padding=1))]
        )
        channels = model_channels
        skip_channels = [channels]
        resolution = 1
        for level, multiplier in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResidualBlock(channels, model_channels * multiplier, time_channels, dropout)
                ]
                channels = model_channels * multiplier
                if resolution in attention_resolutions:
                    layers.append(SpatialAttention(channels, head_channels))
                self.down.append(ConditionedSequential(*layers))
                skip_channels.append(channels)
            if level < len(channel_mult) - 1:
                self.down.append(
                    ConditionedSequential(nn.Conv2d(channels, channels, 3, stride=2, padding=1))
                )
                skip_channels.append(channels)
                resolution *= 2
        self.middle = ConditionedSequential(
            ResidualBlock(channels, channels, time_channels, dropout),
            SpatialAttention(channels, head_channels),
            ResidualBlock(channels, channels, time_channels, dropout),
        )
        self.up = nn.ModuleList()
        for level in reversed(range(len(channel_mult))):
            for index in range(num_res_blocks + 1):
                next_channels = model_channels * channel_mult[level]
                layers = [
                    ResidualBlock(
                        channels + skip_channels.pop(), next_channels, time_channels, dropout
                    )
                ]
                channels = next_channels
                if resolution in attention_resolutions:
                    layers.append(SpatialAttention(channels, head_channels))
                if level > 0 and index == num_res_blocks:
                    layers.append(Upsample(channels))
                    resolution //= 2
                self.up.append(ConditionedSequential(*layers))
        self.output = nn.Sequential(
            GroupNorm32(channels),
            nn.SiLU(),
            zero_module(nn.Conv2d(channels, 4, 3, padding=1)),
        )

    def forward(self, noisy: Tensor, timesteps: Tensor, condition: Tensor) -> Tensor:
        """Map BCHW images, B timesteps, and B×2 IDs to BCHW noise predictions."""
        time = self.time(timestep_embedding(timesteps, self.model_channels))
        time = time + self.font(condition[:, 0]) + self.glyph(condition[:, 1])
        skips = []
        h = noisy
        for block in self.down:
            h = run_block(block, h, time, self.gradient_checkpointing)
            skips.append(h)
        h = run_block(self.middle, h, time, self.gradient_checkpointing)
        for block in self.up:
            h = run_block(
                block, torch.cat((h, skips.pop()), dim=1), time, self.gradient_checkpointing
            )
        return self.output(h)


class RasterEncoder(nn.Module):
    """Encode four-channel raster fields into spatial conditioning tokens."""

    def __init__(
        self,
        image_size: int = 64,
        model_channels: int = 192,
        channel_mult: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attention_resolutions: tuple[int, ...] = (2, 4),
        head_channels: int = 32,
        dropout: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.blocks = nn.ModuleList(
            [ConditionedSequential(nn.Conv2d(4, model_channels, 3, padding=1))]
        )
        channels = model_channels
        resolution = 1
        for level, multiplier in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [ResidualBlock(channels, multiplier * model_channels, dropout=dropout)]
                channels = multiplier * model_channels
                if resolution in attention_resolutions:
                    layers.append(SpatialAttention(channels, head_channels))
                self.blocks.append(ConditionedSequential(*layers))
            if level < len(channel_mult) - 1:
                self.blocks.append(
                    ConditionedSequential(nn.Conv2d(channels, channels, 3, stride=2, padding=1))
                )
                resolution *= 2
        self.blocks.append(
            ConditionedSequential(
                ResidualBlock(channels, channels, dropout=dropout),
                SpatialAttention(channels, head_channels),
                ResidualBlock(channels, channels, dropout=dropout),
            )
        )
        self.position = nn.Embedding((image_size // resolution) ** 2, channels)

    def forward(self, image: Tensor) -> Tensor:
        """Return B×S×D spatial features with learned position embeddings."""
        h = image
        for block in self.blocks:
            h = run_block(block, h, None, self.gradient_checkpointing)
        tokens = h.flatten(2).transpose(1, 2)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        return tokens + self.position(positions)[None]
