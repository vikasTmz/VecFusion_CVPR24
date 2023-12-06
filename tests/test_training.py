"""Real one-step training, checkpoint, and resume checks for both stages."""

import copy
import subprocess
import sys
from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint

from vecfusion.training.callbacks import OptimizerStepLimit
from vecfusion.training.data import FontDataModule
from vecfusion.training.module import GlyphDiffusion


@pytest.mark.parametrize("stage", ["raster", "vector"])
def test_training_checkpoint_and_resume(tiny_config: dict, tmp_path: Path, stage: str):
    config = copy.deepcopy(tiny_config)
    config["trainer"].update(max_epochs=4, limit_train_batches=3, accumulate_grad_batches=2)
    config["model"]["stage"] = stage
    config["model"][stage]["gradient_checkpointing"] = True
    if stage == "vector":
        config["model"]["encoder"]["gradient_checkpointing"] = True
    pl.seed_everything(23, workers=True)
    data = FontDataModule(config["data"], config["model"])
    data.setup()
    model = GlyphDiffusion(config["model"], data.metadata)
    initial = {name: p.detach().clone() for name, p in model.network.named_parameters()}
    saver = ModelCheckpoint(
        dirpath=tmp_path / stage,
        save_last=True,
        save_top_k=0,
        save_on_train_epoch_end=True,
    )
    options = dict(config["trainer"])
    max_steps = options.pop("max_steps")
    trainer = pl.Trainer(
        **options,
        logger=False,
        callbacks=[saver, OptimizerStepLimit(max_steps)],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=data)
    assert trainer.global_step == 1
    assert torch.isfinite(trainer.callback_metrics["train/loss"])
    assert torch.isfinite(trainer.callback_metrics["val/loss_ema"])
    assert any(not torch.equal(p, initial[name]) for name, p in model.network.named_parameters())
    assert model.ema.n_averaged.item() == 1
    checkpoint = Path(saver.last_model_path)
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["optimizer_states"][0]["state"]
    assert saved["vecfusion"]["stage"] == stage
    assert len(saved["rng_state"]["numpy"][1]) == 624
    loaded = GlyphDiffusion.load_from_checkpoint(checkpoint, weights_only=True)
    model.eval()
    loaded.eval()
    shape = (1, 4, 16, 16) if stage == "raster" else (1, 13, 16)
    noisy = torch.randn(shape)
    time = torch.tensor([2])
    condition = (
        torch.zeros(1, 2, dtype=torch.long) if stage == "raster" else torch.randn(1, 4, 16, 16)
    )
    with torch.inference_mode():
        torch.testing.assert_close(model(noisy, time, condition), loaded(noisy, time, condition))
    loaded.train()
    options["max_epochs"] = 4
    resumed = pl.Trainer(
        **options,
        logger=False,
        callbacks=[OptimizerStepLimit(2)],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    resumed.fit(
        loaded, datamodule=FontDataModule(config["data"], config["model"]), ckpt_path=checkpoint
    )
    assert resumed.global_step == 2
    assert loaded.ema.n_averaged.item() == 2


def test_vector_loss_masks_only_padded_coordinates():
    target = torch.zeros(1, 13, 16)
    mask = torch.ones_like(target)
    mask[:, :10, 13:] = 0
    prediction = target.clone()
    prediction[:, :10, 13:] = 100
    assert GlyphDiffusion.noise_loss(prediction, target, mask) == 0
    prediction[:, 10:, 13:] = 1
    assert GlyphDiffusion.noise_loss(prediction, target, mask) > 0


def test_cli_writes_checkpoint_and_resumes(tiny_config: dict, tmp_path: Path):
    path = tmp_path / "train.yaml"
    OmegaConf.save(OmegaConf.create(tiny_config), path)
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "main.py"),
        "--config",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    output = Path(tiny_config["output_dir"])
    checkpoint = output / "checkpoints/last.ckpt"
    assert checkpoint.is_file()
    assert (output / "config.yaml").is_file()
    assert list((output / "tensorboard").rglob("events.out.tfevents.*"))
    assert list((output / "csv").rglob("metrics.csv"))
    overwrite = subprocess.run(command, capture_output=True, text=True, timeout=40)
    assert overwrite.returncode != 0 and "not empty" in overwrite.stderr
    resumed = subprocess.run(
        command + ["--resume", str(checkpoint), "--max-steps", "2", "--max-epochs", "2"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert torch.load(checkpoint, weights_only=True)["global_step"] == 2


def test_vector_cli_fast_dev_run(tiny_config: dict, tmp_path: Path):
    tiny_config["model"]["stage"] = "vector"
    path = tmp_path / "vector.yaml"
    OmegaConf.save(OmegaConf.create(tiny_config), path)
    result = subprocess.run(
        [sys.executable, "main.py", "--config", str(path), "--fast-dev-run"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert not list(Path(tiny_config["output_dir"]).rglob("*.ckpt"))


@pytest.mark.parametrize("stage", ["raster", "vector"])
def test_supplied_model_shapes(stage: str):
    from vecfusion.training.config import as_dict, load_config

    root = Path(__file__).resolve().parents[1]
    config = as_dict(load_config([root / "configs" / f"{stage}.yaml"]))
    with torch.device("meta"):
        model = GlyphDiffusion(config["model"], {"num_fonts": 2, "num_glyphs": 2})
        shape = (1, 4, 64, 64) if stage == "raster" else (1, 13, 256)
        condition = (
            torch.zeros(1, 2, dtype=torch.long) if stage == "raster" else torch.zeros(1, 4, 64, 64)
        )
        output = model(torch.zeros(shape), torch.zeros(1, dtype=torch.long), condition)
    assert output.shape == shape
