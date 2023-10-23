"""Vector decoding and checkpoint-to-SVG sampling contracts."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from PIL import Image
from pytorch_lightning.callbacks import ModelCheckpoint
from torch import nn

from vecfusion.data.geometry import contours_to_svg, decode_vectors, encode_vectors
from vecfusion.sampling.inputs import RasterInputs, check_raster_contract
from vecfusion.sampling.vector import VectorSampler
from vecfusion.sampling.vector_cli import build_parser, validate_options
from vecfusion.training.data import FontDataModule
from vecfusion.training.module import GlyphDiffusion


@pytest.fixture
def device() -> torch.device:
    return torch.device(os.environ.get("VECFUSION_TEST_DEVICE", "cpu"))


@pytest.fixture
def trained_stages(tiny_config: dict, tmp_path: Path, device: torch.device) -> dict:
    paths = {}
    for stage in ("raster", "vector"):
        config = copy.deepcopy(tiny_config)
        config["model"]["stage"] = stage
        data = FontDataModule(config["data"], config["model"])
        data.setup()
        pl.seed_everything(23, workers=True)
        model = GlyphDiffusion(config["model"], data.metadata)
        saver = ModelCheckpoint(
            dirpath=tmp_path / stage / "checkpoints", save_last=True, save_top_k=0
        )
        options = dict(config["trainer"], max_steps=-1, limit_train_batches=2)
        if device.type == "cuda":
            options.update(accelerator="gpu", devices=[device.index or 0])
        trainer = pl.Trainer(
            **options,
            logger=False,
            callbacks=[saver],
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model, datamodule=data)
        assert trainer.global_step == 2
        paths[stage] = Path(saver.last_model_path)
        OmegaConf.save(OmegaConf.create(config), tmp_path / stage / "config.yaml")
    return paths


@pytest.mark.parametrize("grid_size", [8, 16, 32])
def test_vector_geometry_round_trip_all_path_ids(grid_size):
    curve = np.array([[0.15, 0.25], [0.25, 0.15], [0.35, 0.45], [0.15, 0.25]], dtype=np.float32)
    contours = [curve + i * 0.05 for i in range(7)]
    features, _ = encode_vectors(contours, 32, 7, grid_size)
    original = features.copy()
    decoded = decode_vectors(features, 7, grid_size)
    assert decoded.path_ids == list(range(7))
    assert decoded.padding_points == 4 and decoded.unused_points == 0
    assert decoded.closed_paths == decoded.clipped_coordinates == 0
    for actual, expected in zip(decoded.contours, contours):
        np.testing.assert_allclose(actual, expected, atol=1e-7)
    np.testing.assert_array_equal(features, original)
    reconstructed, _ = encode_vectors(decoded.contours, 32, 7, grid_size)
    np.testing.assert_allclose(reconstructed, features, atol=1e-6)
    root = ElementTree.fromstring(contours_to_svg(decoded.contours))
    assert root.attrib["viewBox"] == "0 0 1 1"


def test_empty_and_incomplete_predictions_are_reported():
    features = np.zeros((13, 11), dtype=np.float32)
    features[-3:] = 1
    decoded = decode_vectors(features, 7, 16)
    assert decoded.contours == [] and decoded.padding_points == 11
    assert decoded.summary()["status"] == "empty"
    ElementTree.fromstring(contours_to_svg(decoded.contours))
    features[-3:] = -1
    features[8, 0] = -1
    features[8, 9] = 1
    decoded = decode_vectors(features, 7, 16)
    assert decoded.unused_points == 1 and len(decoded.contours[0]) == 10
    assert decoded.clipped_coordinates == 1 and decoded.closed_paths == 1
    np.testing.assert_array_equal(decoded.contours[0][0], decoded.contours[0][-1])
    features[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        decode_vectors(features, 7, 16)


class KnownVectorNoise(nn.Module):
    """Return exact noise for a known encoded contour."""

    def __init__(self, alpha, target):
        super().__init__()
        self.encoder = nn.Identity()
        self.register_buffer("alpha", alpha)
        self.register_buffer("target", target)

    def predict_noise(self, noisy, times, context):
        alpha = self.alpha[times, None, None]
        return (noisy - alpha.sqrt() * self.target) / (1 - alpha).sqrt()


@pytest.mark.parametrize("method,steps,eta", [("ddpm", None, 0), ("ddim", 3, 0), ("ddim", 3, 1)])
def test_vector_reverse_process_recovers_encoded_contour(device, method, steps, eta):
    curve = np.array([[0.2, 0.2], [0.5, 0.1], [0.8, 0.8], [0.2, 0.2]], dtype=np.float32)
    encoded, _ = encode_vectors([curve], 8, 7, 16)
    target = torch.from_numpy(encoded)[None]
    alpha = torch.tensor([0.95, 0.8, 0.6, 0.3, 0.01])
    network = KnownVectorNoise(alpha, target)
    sampler = VectorSampler(
        network,
        alpha,
        {"image_size": 8, "timesteps": 5, "grid_size": 16, "max_points": 8},
        {"fonts": {}, "glyphs": {}},
    ).to(device)
    output = sampler.sample(
        torch.zeros(1, 4, 8, 8),
        method=method,
        steps=steps,
        eta=eta,
        generator=torch.Generator(device=device).manual_seed(7),
    )
    torch.testing.assert_close(output.cpu(), target, atol=1e-5, rtol=1e-5)
    decoded = decode_vectors(output[0].cpu().numpy(), 7, 16)
    np.testing.assert_allclose(decoded.contours[0], curve, atol=1e-5)
    assert not output.requires_grad


def test_vector_checkpoint_cached_encoder_and_inputs(trained_stages, device):
    checkpoint = trained_stages["vector"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    raster = torch.rand(2, 4, 16, 16, device=device) * 2 - 1
    for use_ema, prefix in ((True, "ema.module."), (False, "network.")):
        sampler = VectorSampler.from_checkpoint(checkpoint, device, use_ema)
        for key, value in sampler.network.state_dict().items():
            torch.testing.assert_close(value.cpu(), saved["state_dict"][prefix + key])
        noisy = torch.zeros(2, 13, 16, device=device)
        time = torch.ones(2, device=device, dtype=torch.long)
        with torch.inference_mode():
            context = sampler.network.encoder(raster)
            torch.testing.assert_close(
                sampler.network(noisy, time, raster),
                sampler.network.predict_noise(noisy, time, context),
            )
        calls = []
        handle = sampler.network.encoder.register_forward_hook(lambda *args: calls.append(1))
        sampler.train()
        for method in ("ddpm", "ddim"):
            generator = torch.Generator(device=device).manual_seed(303)
            before = len(calls)
            first = sampler.sample(raster, method=method, generator=generator)
            assert len(calls) == before + 1 and sampler.training
            repeated = sampler.sample(
                raster, method=method, generator=torch.Generator(device=device).manual_seed(303)
            )
            torch.testing.assert_close(first, repeated, rtol=0, atol=0)
            assert first.shape == (2, 13, 16) and torch.isfinite(first).all()
        handle.remove()
        with pytest.raises(ValueError, match="shape"):
            sampler.sample(torch.zeros(1, 3, 16, 16))
        with pytest.raises(ValueError, match="finite"):
            sampler.sample(torch.full((1, 4, 16, 16), float("nan")))
        with pytest.raises(ValueError, match="lie in"):
            sampler.sample(torch.full((1, 4, 16, 16), 1.5))
    with pytest.raises(ValueError, match="vector checkpoint"):
        VectorSampler.from_checkpoint(trained_stages["raster"])


def test_vector_cli_inputs_cascade_and_lmdb(trained_stages, tiny_config, tmp_path, device):
    root = Path(__file__).resolve().parents[1]
    results = tmp_path / "results"

    def run(script, *args):
        command = [
            sys.executable,
            str(root / script),
            *map(str, args),
            "-l",
            str(results),
            "--device",
            str(device),
            "--quiet",
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr

    run(
        "sample_font_raster.py",
        "-r",
        trained_stages["raster"],
        "--font-id",
        "0",
        "--glyph-id",
        "1",
        "--name",
        "raster",
        "-n",
        "3",
        "--batch-size",
        "2",
        "--sampler",
        "ddim",
        "--steps",
        "3",
    )
    run(
        "sample_font.py",
        "-r",
        trained_stages["vector"],
        "--raster-input",
        results / "samples/raster",
        "--name",
        "stored",
        "-n",
        "3",
        "--batch_size",
        "2",
        "--sampler",
        "ddim",
        "--custom_steps",
        "3",
        "--eta",
        "1",
        "--vis_format",
        "both",
    )
    run(
        "sample_font.py",
        "-r",
        trained_stages["vector"],
        "--raster-checkpoint",
        trained_stages["raster"],
        "--use_raster",
        "True",
        "--font-id",
        "0",
        "--glyph-id",
        "1",
        "--name",
        "cascade",
        "--sampler",
        "ddim",
        "--steps",
        "3",
        "--raster-sampler",
        "ddpm",
        "--eta",
        "0.5",
    )
    run(
        "sample_font.py",
        "-r",
        trained_stages["vector"],
        "--config",
        tmp_path / "vector/config.yaml",
        "--index",
        Path(tiny_config["data"]["root"]) / "train.npy",
        "--name",
        "lmdb",
        "-n",
        "3",
        "--batch_size",
        "2",
        "-v",
        "--use_raster",
        "False",
        "--mode",
        "run",
        "--cfg_value",
        "1",
        "--save-ground-truth",
    )
    for name, count, source in (
        ("stored", 3, "raster_samples"),
        ("cascade", 1, "raster_checkpoint"),
        ("lmdb", 3, "lmdb"),
    ):
        output = results / "samples" / name
        manifest = json.loads((output / "sampling.json").read_text())
        assert len(manifest["samples"]) == count and manifest["conditioning"] == source
        if name == "cascade":
            assert manifest["raster"]["sampler"] == "ddpm"
            assert manifest["raster"]["steps"] == 10 and manifest["raster"]["eta"] == 0
            assert manifest["raster"]["seed"] == manifest["seed"] + 1
        for sample in manifest["samples"]:
            fields = np.load(output / sample["raster_fields"], allow_pickle=False)
            vectors = np.load(output / sample["vectors"], allow_pickle=False)
            assert fields.shape == (4, 16, 16) and vectors.shape == (13, 16)
            assert np.isfinite(vectors).all()
            ElementTree.fromstring((output / sample["svg"]).read_text())
            with Image.open(output / sample["png"]) as image:
                assert image.size == (256, 256)
            assert sample["geometry"]["status"] in {"ok", "empty"}
            if name == "lmdb":
                assert sample["ground_truth"]["geometry"]["point_counts"] == [13]
                assert sample["ground_truth"]["geometry"]["unused_points"] == 0


def test_raster_input_schema_and_model_contract(tiny_config, tmp_path):
    data = np.zeros((3, 4, 16, 16), dtype=np.float32)
    path = tmp_path / "fields.npy"
    np.save(path, data)
    inputs = RasterInputs(path, tiny_config["model"])
    assert len(inputs) == 3 and inputs[2].shape == (4, 16, 16)
    with pytest.raises(ValueError, match="image_size"):
        check_raster_contract({**tiny_config["model"], "image_size": 32}, tiny_config["model"])
    manifest = {
        "schema_version": 1,
        "model": tiny_config["model"],
        "samples": [{"raster_fields": "../fields.npy"}],
    }
    folder = tmp_path / "samples"
    folder.mkdir()
    (folder / "sampling.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="stay within"):
        RasterInputs(folder, tiny_config["model"])


def test_vector_cli_flags_and_packaged_help(tmp_path):
    parser = build_parser()
    args = parser.parse_args(
        [
            "-r",
            "vector.ckpt",
            "--config",
            "vector.yaml",
            "--use_raster",
            "False",
            "--vis_format",
            "svg",
            "--batch_size",
            "2",
            "-v",
        ]
    )
    validate_options(args)
    assert args.use_raster is False and args.vis_format == "svg"
    args.use_raster = True
    with pytest.raises(ValueError, match="requires --raster-checkpoint"):
        validate_options(args)
    args.use_raster = None
    args.cfg_value = 2
    with pytest.raises(ValueError, match="--cfg-value 1"):
        validate_options(args)
    result = subprocess.run(
        [str(Path(sys.executable).parent / "vecfusion-sample-vector"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0 and "--raster-input" in result.stdout
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import vecfusion.sampling.vector_cli; assert 'torch' not in sys.modules",
        ],
        check=True,
        timeout=20,
    )
