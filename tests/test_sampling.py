"""Raster reverse diffusion, checkpoint loading, and image export contracts."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from PIL import Image
from pytorch_lightning.callbacks import ModelCheckpoint
from torch import nn

from vecfusion.sampling.cli import build_parser, run_sampling
from vecfusion.sampling.raster import RasterSampler
from vecfusion.training.data import FontDataModule
from vecfusion.training.module import GlyphDiffusion


@pytest.fixture
def sampling_device() -> torch.device:
    return torch.device(os.environ.get("VECFUSION_TEST_DEVICE", "cpu"))


@pytest.fixture
def raster_checkpoint(tiny_config: dict, tmp_path: Path, sampling_device: torch.device) -> Path:
    pl.seed_everything(23, workers=True)
    data = FontDataModule(tiny_config["data"], tiny_config["model"])
    data.setup()
    model = GlyphDiffusion(tiny_config["model"], data.metadata)
    saver = ModelCheckpoint(dirpath=tmp_path / "checkpoints", save_last=True, save_top_k=0)
    options = dict(tiny_config["trainer"], max_steps=-1)
    if sampling_device.type == "cuda":
        options.update(accelerator="gpu", devices=[sampling_device.index or 0])
    trainer = pl.Trainer(
        **options,
        logger=False,
        callbacks=[saver],
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=data)
    assert trainer.global_step == 1
    return Path(saver.last_model_path)


class KnownImageNoise(nn.Module):
    """Return the exact diffusion noise for a known clean image."""

    def __init__(self, alpha: torch.Tensor):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.register_buffer("target", torch.linspace(-0.75, 0.75, 64).reshape(1, 4, 4, 4))
        self.visited = []

    def forward(self, image, time, condition):
        self.visited.append(time[0].item())
        alpha = self.alpha[time].reshape(-1, 1, 1, 1)
        return (image - alpha.sqrt() * self.target) / (1 - alpha).sqrt()


@pytest.mark.parametrize(
    "method,steps,eta", [("ddpm", None, 0), ("ddim", 3, 0), ("ddim", 3, 1), ("ddim", 1, 0)]
)
def test_reverse_diffusion_recovers_known_image(sampling_device, method, steps, eta):
    alpha = torch.tensor([0.95, 0.8, 0.6, 0.3, 0.01])
    predictor = KnownImageNoise(alpha)
    sampler = RasterSampler(
        predictor,
        alpha,
        {"image_size": 4, "timesteps": 5},
        {"fonts": {0: "font"}, "glyphs": {0: "A"}},
    ).to(sampling_device)
    sampler.train()
    output = sampler.sample(
        torch.tensor([[0, 0]]),
        method=method,
        steps=steps,
        eta=eta,
        generator=torch.Generator(device=sampling_device).manual_seed(7),
    )
    torch.testing.assert_close(output, predictor.target, atol=1e-5, rtol=1e-5)
    assert predictor.visited == sampler.sampling_steps(method, steps, eta)
    assert not output.requires_grad
    assert sampler.training and predictor.training


def test_checkpoint_ema_raw_weights_and_seed(raster_checkpoint, sampling_device):
    saved = torch.load(raster_checkpoint, map_location="cpu", weights_only=True)
    for use_ema, prefix in ((True, "ema.module."), (False, "network.")):
        sampler = RasterSampler.from_checkpoint(raster_checkpoint, sampling_device, use_ema)
        for key, tensor in sampler.network.state_dict().items():
            torch.testing.assert_close(tensor.cpu(), saved["state_dict"][prefix + key])
        for method in ("ddpm", "ddim"):

            def sample(seed):
                return sampler.sample(
                    torch.tensor([[0, 0], [1, 1]]),
                    method=method,
                    generator=torch.Generator(device=sampling_device).manual_seed(seed),
                )

            first = sample(303)
            torch.testing.assert_close(first, sample(303), atol=0, rtol=0)
            assert not torch.equal(first, sample(304))
            assert first.shape == (2, 4, 16, 16)
            assert torch.isfinite(first).all() and first.min() >= -1 and first.max() <= 1
        with pytest.raises(ValueError, match="vocabulary"):
            sampler.sample(torch.tensor([[999, 0]]))
        with pytest.raises(ValueError, match="torch.long"):
            sampler.sample(torch.tensor([[0.5, 0.0]]))
        with pytest.raises(ValueError, match="DDIM steps"):
            sampler.sample(torch.tensor([[0, 0]]), method="ddim", steps=11)


def test_incompatible_checkpoint_is_rejected(raster_checkpoint, tmp_path):
    saved = torch.load(raster_checkpoint, map_location="cpu", weights_only=True)
    path = tmp_path / "invalid.ckpt"
    saved["vecfusion"]["stage"] = "vector"
    torch.save(saved, path)
    with pytest.raises(ValueError, match="raster checkpoint"):
        RasterSampler.from_checkpoint(path)
    saved["vecfusion"]["stage"] = "raster"
    saved["state_dict"].pop("ema.module.font.weight")
    torch.save(saved, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        RasterSampler.from_checkpoint(path)


def test_sampling_cli_exports_partial_batch_and_ground_truth(
    raster_checkpoint,
    tiny_config,
    tmp_path,
    sampling_device,
):
    config = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create(tiny_config), config)
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "sample_font_raster.py"),
        "-r",
        str(raster_checkpoint),
        "--name",
        "nested/raster",
        "-l",
        str(tmp_path / "results"),
        "-n",
        "3",
        "-v",
        "--batch_size",
        "2",
        "--config",
        str(config),
        "--index",
        str(Path(tiny_config["data"]["root"]) / "train.npy"),
        "--save-ground-truth",
        "--quiet",
        "--device",
        str(sampling_device),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "results/samples/nested/raster"
    manifest = json.loads((output / "sampling.json").read_text())
    assert len(manifest["samples"]) == 3
    assert manifest["global_step"] == 1 and manifest["use_ema"]
    assert len(list((output / "img").glob("*_gt.png"))) == 6
    for sample in manifest["samples"]:
        fields = np.load(output / sample["raster_fields"], allow_pickle=False)
        assert fields.shape == (4, 16, 16) and fields.dtype == np.float32
        with Image.open(output / sample["glyph_png"]) as image:
            assert image.mode == "L" and image.size == (16, 16)
        with Image.open(output / sample["field_png"]) as image:
            assert image.mode == "RGB" and image.size == (16, 16)
    overwritten = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert overwritten.returncode != 0 and "already exists" in overwritten.stderr
    standalone = command[:4] + [
        "--font-id",
        "0",
        "--glyph-id",
        "1",
        "--sampler",
        "ddim",
        "--steps",
        "3",
        "--name",
        "standalone",
        "-l",
        str(tmp_path / "results"),
        "-n",
        "1",
        "--batch-size",
        "2",
        "--quiet",
        "--device",
        str(sampling_device),
    ]
    completed = subprocess.run(standalone, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert len(list((tmp_path / "results/samples/standalone/numpy").glob("*.npy"))) == 1
    args = build_parser().parse_args(command[2:])
    args.name = "../outside"
    with pytest.raises(ValueError, match="relative path"):
        run_sampling(args)
    args.name = "too-many"
    args.n_samples = 4
    with pytest.raises(ValueError, match="index with 3 rows"):
        run_sampling(args)
    wrong_config = copy.deepcopy(tiny_config)
    wrong_config["model"]["image_size"] = 32
    OmegaConf.save(OmegaConf.create(wrong_config), config)
    args.name = "wrong-config"
    args.n_samples = 1
    with pytest.raises(ValueError, match="image_size"):
        run_sampling(args)


def test_sampling_help_and_packaged_entry_point(tmp_path):
    result = subprocess.run(
        [str(Path(sys.executable).parent / "vecfusion-sample-raster"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0 and "--gpu-id" in result.stdout
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import vecfusion.sampling.cli; assert 'torch' not in sys.modules",
        ],
        check=True,
        timeout=20,
    )
