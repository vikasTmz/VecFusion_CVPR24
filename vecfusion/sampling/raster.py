"""DDPM and DDIM sampling for glyph-conditioned raster diffusion."""

from pathlib import Path

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm

from vecfusion.models.raster import RasterDenoiser


class RasterSampler(nn.Module):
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
        super().__init__()
        if (
            alpha_bar.ndim != 1
            or len(alpha_bar) != model_config["timesteps"]
            or not torch.isfinite(alpha_bar).all()
            or not torch.all((alpha_bar > 0) & (alpha_bar < 1))
            or not torch.all(alpha_bar[1:] < alpha_bar[:-1])
        ):
            raise ValueError("Checkpoint contains an invalid diffusion schedule.")
        self.network = network
        self.model_config = model_config
        self.metadata = metadata
        self.fonts = {int(key): name for key, name in metadata["fonts"].items()}
        self.glyphs = {int(key): name for key, name in metadata["glyphs"].items()}
        self.global_step = global_step
        self.use_ema = use_ema
        previous = torch.cat((alpha_bar.new_ones(1), alpha_bar[:-1]))
        alpha = alpha_bar / previous
        beta = 1 - alpha
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("posterior_x0", beta * previous.sqrt() / (1 - alpha_bar))
        self.register_buffer("posterior_xt", (1 - previous) * alpha.sqrt() / (1 - alpha_bar))
        self.register_buffer("posterior_std", (beta * (1 - previous) / (1 - alpha_bar)).sqrt())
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
        saved = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        if saved.get("vecfusion") != {"schema_version": 1, "stage": "raster"}:
            raise ValueError("Expected a raster checkpoint with schema_version=1.")
        try:
            config = saved["hyper_parameters"]["model_config"]
            metadata = saved["hyper_parameters"]["data_metadata"]
            state = saved["state_dict"]
            alpha_bar = state["sqrt_alpha"].float().square()
            if config["stage"] != "raster":
                raise ValueError("Checkpoint model configuration must select the raster stage.")
            if use_ema and state["ema.n_averaged"].item() < 1:
                raise ValueError(
                    "Checkpoint EMA has no updates; select --no-ema to use raw weights."
                )
            prefix = "ema.module." if use_ema else "network."
            weights = {
                key.removeprefix(prefix): value
                for key, value in state.items()
                if key.startswith(prefix)
            }
            with torch.device("meta"):
                network = RasterDenoiser(
                    num_fonts=metadata["num_fonts"],
                    num_glyphs=metadata["num_glyphs"],
                    **config["raster"],
                )
            network.load_state_dict(weights, strict=True, assign=True)
            sampler = cls(network, alpha_bar, config, metadata, saved["global_step"], use_ema)
        except KeyError as exc:
            raise ValueError(f"Checkpoint is missing required field {exc}.") from exc
        return sampler.to(device)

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

    def sampling_steps(self, method: str, steps: int | None, eta: float) -> list[int]:
        """Return descending timesteps for the requested reverse process."""
        if method not in {"ddpm", "ddim"}:
            raise ValueError("Sampler must be ddpm or ddim.")
        if not 0 <= eta <= 1:
            raise ValueError("DDIM eta must lie in [0, 1].")
        total = len(self.alpha_bar)
        if method == "ddpm":
            if steps is not None or eta != 0:
                raise ValueError("--steps and --eta apply only to --sampler ddim.")
            return list(reversed(range(total)))
        count = min(50, total) if steps is None else steps
        if type(count) is not int or not 1 <= count <= total:
            raise ValueError(f"DDIM steps must be an integer in [1, {total}].")
        return torch.linspace(total - 1, 0, count).round().long().tolist()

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
        indices = self.sampling_steps(method, steps, eta)
        device = self.alpha_bar.device
        conditions = conditions.to(device)
        size = self.model_config["image_size"]
        shape = (len(conditions), 4, size, size)
        image = torch.randn(shape, device=device, generator=generator)
        was_training = self.training
        self.eval()
        try:
            for position, time in enumerate(
                tqdm(indices, desc=method.upper(), disable=not progress)
            ):
                times = torch.full((len(image),), time, dtype=torch.long, device=device)
                noise = self.network(image, times, conditions)
                alpha = self.alpha_bar[time]
                clean = ((image - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(-1, 1)
                if method == "ddpm":
                    image = self.posterior_x0[time] * clean + self.posterior_xt[time] * image
                    if time > 0:
                        image = image + self.posterior_std[time] * torch.randn(
                            shape,
                            device=device,
                            generator=generator,
                        )
                else:
                    previous = (
                        self.alpha_bar[indices[position + 1]]
                        if position + 1 < len(indices)
                        else alpha.new_tensor(1.0)
                    )
                    variance = ((1 - previous) / (1 - alpha) * (1 - alpha / previous)).clamp_min(0)
                    sigma = eta * variance.sqrt()
                    image = (
                        previous.sqrt() * clean
                        + (1 - previous - sigma.square()).clamp_min(0).sqrt() * noise
                    )
                    if eta > 0 and position + 1 < len(indices):
                        image = image + sigma * torch.randn(
                            shape, device=device, generator=generator
                        )
            if not torch.isfinite(image).all():
                raise FloatingPointError("Raster sampling produced nonfinite values.")
            return image.clamp(-1, 1)
        finally:
            self.train(was_training)
