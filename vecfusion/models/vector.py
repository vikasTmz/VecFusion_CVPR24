"""Raster-conditioned transformer for vector diffusion."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .blocks import timestep_embedding
from .raster import RasterEncoder


class Attention(nn.Module):
    """Apply multi-head attention followed by a residual post-normalization."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        batch, length, channels = x.shape
        q = self.query(x).reshape(batch, length, self.heads, -1).transpose(1, 2)
        k = self.key(context).reshape(batch, -1, self.heads, channels // self.heads).transpose(1, 2)
        v = (
            self.value(context)
            .reshape(batch, -1, self.heads, channels // self.heads)
            .transpose(1, 2)
        )
        h = (
            F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            .transpose(1, 2)
            .reshape(batch, length, channels)
        )
        return self.norm(x + self.dropout(self.output(h)))


class TransformerBlock(nn.Module):
    """Combine self-attention, raster cross-attention, and timestep conditioning."""

    def __init__(
        self, hidden_size: int, num_heads: int, time_channels: int, dropout: float
    ) -> None:
        super().__init__()
        self.self_attention = Attention(hidden_size, num_heads, dropout)
        self.cross_attention = Attention(hidden_size, num_heads, dropout)
        self.input = nn.Linear(hidden_size, 4 * hidden_size)
        self.output = nn.Linear(4 * hidden_size, hidden_size)
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_channels, hidden_size))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-12)

    def forward(self, x: Tensor, time: Tensor, context: Tensor) -> Tensor:
        h = self.self_attention(x, x)
        h = self.cross_attention(h, context)
        update = self.output(F.gelu(self.input(h))) + self.time(time)[:, None]
        return self.norm(h + self.dropout(update))


class VectorDenoiser(nn.Module):
    """Predict noise in grid bits, coordinate offsets, and three-bit path IDs."""

    def __init__(
        self,
        encoder: RasterEncoder,
        max_points: int = 256,
        grid_size: int = 16,
        hidden_size: int = 768,
        num_layers: int = 8,
        num_heads: int = 12,
        time_channels: int = 224,
        dropout: float = 0.1,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.time_channels = time_channels
        self.gradient_checkpointing = gradient_checkpointing
        features = 2 * (grid_size - 1).bit_length() + 5
        self.input = nn.Linear(features, hidden_size)
        self.position = nn.Embedding(max_points, hidden_size)
        self.time = nn.Sequential(
            nn.Linear(time_channels, time_channels * 4),
            nn.SiLU(),
            nn.Linear(time_channels * 4, time_channels * 4),
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_size, num_heads, time_channels * 4, dropout)
                for _ in range(num_layers)
            ]
        )
        self.output = nn.Linear(hidden_size, features)
        encoder_modules = set(self.encoder.modules())
        for module in self.modules():
            if module in encoder_modules:
                continue
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, noisy: Tensor, timesteps: Tensor, raster: Tensor) -> Tensor:
        """Map B×D×L vector features and BCHW raster fields to B×D×L noise."""
        context = self.encoder(raster)
        return self.predict_noise(noisy, timesteps, context)

    def predict_noise(self, noisy: Tensor, timesteps: Tensor, context: Tensor) -> Tensor:
        """Predict B×D×L noise using precomputed B×S×H raster features."""
        positions = torch.arange(noisy.shape[-1], device=noisy.device)
        h = self.input(noisy.transpose(1, 2)) + self.position(positions)[None]
        time = self.time(timestep_embedding(timesteps, self.time_channels))
        for block in self.blocks:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                h = checkpoint(block, h, time, context, use_reentrant=False)
            else:
                h = block(h, time, context)
        return self.output(h).transpose(1, 2)
