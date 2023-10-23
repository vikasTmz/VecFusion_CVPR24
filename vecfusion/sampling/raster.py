"""DDPM and DDIM sampling for glyph-conditioned raster diffusion."""

from pathlib import Path

import torch
from torch import Tensor

from vecfusion.models.raster import RasterDenoiser

from .base import DiffusionSampler, load_sampling_state


class RasterSampler(DiffusionSampler):
    """Generate four-channel raster fields using a trained noise predictor."""

    def __init__(
        self,
        network: RasterDenoiser,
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
    ) -> "RasterSampler":
        """Load a raster network strictly without creating training or dataset objects."""
        config, metadata, weights, alpha, step = load_sampling_state(path, "raster", use_ema)
        with torch.device("meta"):
            network = RasterDenoiser(
                num_fonts=metadata["num_fonts"],
                num_glyphs=metadata["num_glyphs"],
                **config["raster"],
            )
        network.load_state_dict(weights, strict=True, assign=True)
        return cls(network, alpha, config, metadata, step, use_ema).to(device)

    def validate_conditions(self, conditions: Tensor) -> None:
        """Require B×2 integer font/glyph IDs present in the checkpoint vocabulary."""
        if conditions.ndim != 2 or conditions.shape[1] != 2 or len(conditions) == 0:
            raise ValueError("Conditions must be a nonempty B×2 tensor of font/glyph IDs.")
        if conditions.dtype != torch.long:
            raise ValueError("Font/glyph conditions must use torch.long integer IDs.")
        for font, glyph in conditions.tolist():
            if font not in self.fonts or glyph not in self.glyphs:
                raise ValueError(
                    f"Font/glyph IDs ({font}, {glyph}) are absent from the checkpoint vocabulary."
                )

    @torch.inference_mode()
    def sample(
        self,
        conditions: Tensor,
        method: str = "ddpm",
        steps: int | None = None,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
        progress: bool = False,
    ) -> Tensor:
        """Return B×4×H×W fields in [-1, 1] from B×2 font/glyph IDs.

        The first channel is a grayscale glyph; the remaining channels encode
        control-point order. Pass a device-local generator for reproducible noise.
        """
        self.validate_conditions(conditions)
        self.sampling_steps(method, steps, eta)
        conditions = conditions.to(self.alpha_bar.device)
        size = self.model_config["image_size"]
        shape = (len(conditions), 4, size, size)
        was_training = self.training
        self.eval()
        try:
            return self.draw(
                lambda noisy, times: self.network(noisy, times, conditions),
                shape,
                method,
                steps,
                eta,
                generator,
                progress,
            )
        finally:
            self.train(was_training)
