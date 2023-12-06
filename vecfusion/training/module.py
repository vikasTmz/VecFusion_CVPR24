"""Diffusion objectives and checkpoint state for glyph training."""

import copy
import math
import random

import numpy as np
import pytorch_lightning as pl
import torch
from torch import Tensor, nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from vecfusion.models.raster import RasterDenoiser, RasterEncoder
from vecfusion.models.vector import VectorDenoiser


class GlyphDiffusion(pl.LightningModule):
    """Train a raster or vector noise predictor with a cosine diffusion schedule."""

    def __init__(
        self, model_config: dict, data_metadata: dict, learning_rate: float | None = None
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.config = copy.deepcopy(model_config)
        self.data_metadata = copy.deepcopy(data_metadata)
        self.learning_rate = learning_rate or model_config["learning_rate"]
        self.stage = model_config["stage"]
        if self.stage == "raster":
            self.network = RasterDenoiser(
                num_fonts=data_metadata["num_fonts"],
                num_glyphs=data_metadata["num_glyphs"],
                **model_config["raster"],
            )
        else:
            encoder = RasterEncoder(
                image_size=model_config["image_size"], **model_config["encoder"]
            )
            self.network = VectorDenoiser(
                encoder,
                max_points=model_config["max_points"],
                grid_size=model_config["grid_size"],
                **model_config["vector"],
            )
        steps = model_config["timesteps"]
        offset = model_config["cosine_s"]
        time = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        cumulative = torch.cos((time + offset) / (1 + offset) * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(0, 0.999)
        alphas = (1 - betas).cumprod(0).float()
        self.register_buffer("sqrt_alpha", alphas.sqrt())
        self.register_buffer("sqrt_one_minus_alpha", (1 - alphas).sqrt())
        self.ema = AveragedModel(
            self.network,
            multi_avg_fn=get_ema_multi_avg_fn(model_config["ema_decay"]),
            use_buffers=True,
        )
        self.ema.requires_grad_(False)
        self._resume_rng = None

    def forward(self, noisy: Tensor, timesteps: Tensor, condition: Tensor) -> Tensor:
        """Predict noise using font/glyph IDs or raster conditioning for the chosen stage."""
        return self.network(noisy, timesteps, condition)

    def _noisy_batch(
        self, batch: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        target = batch["image"] if self.stage == "raster" else batch["vectors"]
        condition = batch["condition"] if self.stage == "raster" else batch["image"]
        timesteps = torch.randint(len(self.sqrt_alpha), (len(target),), device=target.device)
        noise = torch.randn_like(target)
        shape = (len(target),) + (1,) * (target.ndim - 1)
        noisy = self.sqrt_alpha[timesteps].view(shape) * target
        noisy = noisy + self.sqrt_one_minus_alpha[timesteps].view(shape) * noise
        mask = torch.ones_like(target) if self.stage == "raster" else batch["loss_mask"]
        return noisy, timesteps, condition, noise, mask

    @staticmethod
    def noise_loss(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
        """Average squared noise error over supervised features in each example."""
        difference = (prediction.float() - target.float()).square() * mask
        denominator = mask.flatten(1).sum(1)
        if torch.any(denominator == 0):
            raise ValueError("Every example must contain supervised vector features.")
        return (difference.flatten(1).sum(1) / denominator).mean()

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:
        noisy, timesteps, condition, noise, mask = self._noisy_batch(batch)
        loss = self.noise_loss(self(noisy, timesteps, condition), noise, mask)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Nonfinite {self.stage} training loss at step {self.global_step}."
            )
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(noisy),
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int) -> None:
        noisy, timesteps, condition, noise, mask = self._noisy_batch(batch)
        loss = self.noise_loss(self(noisy, timesteps, condition), noise, mask)
        ema_loss = self.noise_loss(self.ema(noisy, timesteps, condition), noise, mask)
        if not torch.isfinite(loss) or not torch.isfinite(ema_loss):
            raise FloatingPointError("Nonfinite validation loss.")
        self.log_dict(
            {"val/loss": loss, "val/loss_ema": ema_loss},
            on_step=False,
            on_epoch=True,
            batch_size=len(noisy),
            sync_dist=True,
        )

    def configure_optimizers(self) -> torch.optim.Optimizer:
        decay = self.config["weight_decay"]
        if self.stage == "raster":
            return torch.optim.AdamW(
                self.network.parameters(), lr=self.learning_rate, weight_decay=decay
            )
        decayed = set()
        for module_name, module in self.network.named_modules():
            for name, _ in module.named_parameters(recurse=False):
                full_name = f"{module_name}.{name}" if module_name else name
                if module_name.startswith("encoder") or (
                    name == "weight" and isinstance(module, nn.Linear)
                ):
                    decayed.add(full_name)
        parameters = dict(self.network.named_parameters())
        groups = [
            {
                "params": [p for name, p in parameters.items() if name in decayed],
                "weight_decay": decay,
            },
            {
                "params": [p for name, p in parameters.items() if name not in decayed],
                "weight_decay": 0.0,
            },
        ]
        return torch.optim.AdamW(groups, lr=self.learning_rate)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure) -> None:
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self.ema.update_parameters(self.network)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["vecfusion"] = {"schema_version": 1, "stage": self.stage}
        state = np.random.get_state()
        checkpoint["rng_state"] = {
            "python": random.getstate(),
            "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if checkpoint.get("vecfusion") != {"schema_version": 1, "stage": self.stage}:
            raise ValueError("Checkpoint stage or schema does not match this model.")
        self._resume_rng = checkpoint.get("rng_state")

    def on_train_start(self) -> None:
        if self._resume_rng is None:
            return
        state = self._resume_rng
        random.setstate(state["python"])
        numpy_state = state["numpy"]
        np.random.set_state(
            (numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
        )
        torch.set_rng_state(state["torch"].cpu())
        if torch.cuda.is_available() and state["cuda"]:
            if len(state["cuda"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(state["cuda"])
        self._resume_rng = None
