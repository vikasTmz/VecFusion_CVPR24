"""Checkpoint loading and reverse diffusion for noise-prediction models."""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm


def load_sampling_state(
    path: str | Path,
    stage: str,
    use_ema: bool,
) -> tuple[dict, dict, dict[str, Tensor], Tensor, int]:
    """Read model settings, weights, and the trained schedule from a checkpoint."""
    saved = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    if saved.get("vecfusion") != {"schema_version": 1, "stage": stage}:
        raise ValueError(f"Expected a {stage} checkpoint with schema_version=1.")
    try:
        config = saved["hyper_parameters"]["model_config"]
        metadata = saved["hyper_parameters"]["data_metadata"]
        state = saved["state_dict"]
        if config["stage"] != stage:
            raise ValueError(f"Checkpoint model configuration must select the {stage} stage.")
        if use_ema and state["ema.n_averaged"].item() < 1:
            raise ValueError("Checkpoint EMA has no updates; select --no-ema to use raw weights.")
        prefix = "ema.module." if use_ema else "network."
        weights = {
            key.removeprefix(prefix): value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        return config, metadata, weights, state["sqrt_alpha"].float().square(), saved["global_step"]
    except KeyError as exc:
        raise ValueError(f"Checkpoint is missing required field {exc}.") from exc


class DiffusionSampler(nn.Module):
    """Apply DDPM or DDIM updates using a trained cumulative noise schedule."""

    def __init__(self, alpha_bar: Tensor, timesteps: int) -> None:
        super().__init__()
        if (
            alpha_bar.ndim != 1
            or len(alpha_bar) != timesteps
            or not torch.isfinite(alpha_bar).all()
            or not torch.all((alpha_bar > 0) & (alpha_bar < 1))
            or not torch.all(alpha_bar[1:] < alpha_bar[:-1])
        ):
            raise ValueError("Checkpoint contains an invalid diffusion schedule.")
        previous = torch.cat((alpha_bar.new_ones(1), alpha_bar[:-1]))
        alpha = alpha_bar / previous
        beta = 1 - alpha
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("posterior_x0", beta * previous.sqrt() / (1 - alpha_bar))
        self.register_buffer("posterior_xt", (1 - previous) * alpha.sqrt() / (1 - alpha_bar))
        self.register_buffer("posterior_std", (beta * (1 - previous) / (1 - alpha_bar)).sqrt())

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
    def draw(
        self,
        predict_noise: Callable[[Tensor, Tensor], Tensor],
        shape: tuple[int, ...],
        method: str,
        steps: int | None,
        eta: float,
        generator: torch.Generator | None,
        progress: bool,
    ) -> Tensor:
        """Denoise a Gaussian tensor and return normalized model features."""
        indices = self.sampling_steps(method, steps, eta)
        device = self.alpha_bar.device
        sample = torch.randn(shape, device=device, generator=generator)
        for position, time in enumerate(tqdm(indices, desc=method.upper(), disable=not progress)):
            times = torch.full((len(sample),), time, dtype=torch.long, device=device)
            noise = predict_noise(sample, times)
            alpha = self.alpha_bar[time]
            clean = ((sample - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(-1, 1)
            if method == "ddpm":
                sample = self.posterior_x0[time] * clean + self.posterior_xt[time] * sample
                if time > 0:
                    sample = sample + self.posterior_std[time] * torch.randn(
                        shape, device=device, generator=generator
                    )
            else:
                previous = (
                    self.alpha_bar[indices[position + 1]]
                    if position + 1 < len(indices)
                    else alpha.new_tensor(1.0)
                )
                variance = ((1 - previous) / (1 - alpha) * (1 - alpha / previous)).clamp_min(0)
                sigma = eta * variance.sqrt()
                sample = (
                    previous.sqrt() * clean
                    + (1 - previous - sigma.square()).clamp_min(0).sqrt() * noise
                )
                if eta > 0 and position + 1 < len(indices):
                    sample = sample + sigma * torch.randn(shape, device=device, generator=generator)
        if not torch.isfinite(sample).all():
            raise FloatingPointError("Sampling produced nonfinite values.")
        return sample.clamp(-1, 1)
