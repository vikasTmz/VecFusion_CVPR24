"""Run metadata and configuration persistence."""

import importlib.metadata
import json
import platform
from pathlib import Path

import pytorch_lightning as pl
from omegaconf import OmegaConf


class OptimizerStepLimit(pl.Callback):
    """Stop training after a total number of optimizer updates."""

    def __init__(self, max_steps: int) -> None:
        self.max_steps = max_steps

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        trainer.should_stop |= trainer.global_step >= self.max_steps

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        trainer.should_stop |= trainer.global_step >= self.max_steps


class RunMetadata(pl.Callback):
    """Save resolved run settings once distributed workers are initialized."""

    def __init__(self, config: dict, data_metadata: dict) -> None:
        self.config = config
        self.data_metadata = data_metadata

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not trainer.is_global_zero or trainer.fast_dev_run:
            return
        output = Path(self.config["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(self.config), output / "config.yaml")
        (output / "data.json").write_text(
            json.dumps(self.data_metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        versions = {"python": platform.python_version(), "platform": platform.platform()}
        for package in ("vecfusion", "torch", "torchvision", "pytorch-lightning", "numpy"):
            versions[package] = importlib.metadata.version(package)
        (output / "environment.json").write_text(
            json.dumps(versions, indent=2) + "\n", encoding="utf-8"
        )
