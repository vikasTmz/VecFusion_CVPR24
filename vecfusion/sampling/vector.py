"""Raster-conditioned vector diffusion sampling."""

from pathlib import Path

import torch
from torch import Tensor

from vecfusion.models.raster import RasterEncoder
from vecfusion.models.vector import VectorDenoiser

from .base import DiffusionSampler, load_sampling_state


class VectorSampler(DiffusionSampler):
    """Generate vector features from four-channel glyph raster fields."""

    def __init__(
        self,
        network: VectorDenoiser,
        alpha_bar: Tensor,
        model_config: dict,
        metadata: dict,
        global_step: int = 0,
        use_ema: bool = True,
    ) -> None:
        super().__init__(alpha_bar, model_config["timesteps"])
        self.network = network
        self.model_config = model_config
        self.metadata = metadata
        self.fonts = {int(key): name for key, name in metadata["fonts"].items()}
        self.glyphs = {int(key): name for key, name in metadata["glyphs"].items()}
        self.global_step = global_step
        self.use_ema = use_ema
        self.requires_grad_(False)
        self.eval()

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        use_ema: bool = True,
    ) -> "VectorSampler":
        """Load vector and raster-encoder weights strictly from a training checkpoint."""
        config, metadata, weights, alpha, step = load_sampling_state(path, "vector", use_ema)
        with torch.device("meta"):
            encoder = RasterEncoder(image_size=config["image_size"], **config["encoder"])
            network = VectorDenoiser(
                encoder,
                max_points=config["max_points"],
                grid_size=config["grid_size"],
                **config["vector"],
            )
        network.load_state_dict(weights, strict=True, assign=True)
        return cls(network, alpha, config, metadata, step, use_ema).to(device)

    @torch.inference_mode()
    def sample(
        self,
        raster: Tensor,
        method: str = "ddpm",
        steps: int | None = None,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        progress: bool = False,
    ) -> Tensor:
        """Return B×D×L vector features from B×4×H×W raster fields in [-1, 1]."""
        size = self.model_config["image_size"]
        if raster.ndim != 4 or raster.shape[1:] != (4, size, size) or len(raster) == 0:
            raise ValueError(f"Raster input must have shape B×4×{size}×{size} with B > 0.")
        if not raster.is_floating_point() or not torch.isfinite(raster).all():
            raise ValueError("Raster input must contain finite floating-point values.")
        if torch.any((raster < -1) | (raster > 1)):
            raise ValueError("Raster input values must lie in [-1, 1].")
        self.sampling_steps(method, steps, eta)
        raster = raster.to(device=self.alpha_bar.device, dtype=torch.float32)
        channels = 2 * (self.model_config["grid_size"] - 1).bit_length() + 5
        shape = (len(raster), channels, self.model_config["max_points"])
        was_training = self.training
        self.eval()
        try:
            context = self.network.encoder(raster)
            return self.draw(
                lambda noisy, times: self.network.predict_noise(noisy, times, context),
                shape,
                method,
                steps,
                eta,
                generator,
                progress,
            )
        finally:
            self.train(was_training)
