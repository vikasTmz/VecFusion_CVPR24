"""Configuration validation and command-line contracts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from vecfusion.training.cli import build_parser
from vecfusion.training.config import load_config, validate_config


def test_config_paths_and_override_precedence(tmp_path: Path):
    path = tmp_path / "train.yaml"
    path.write_text("data:\n  root: glyphs\n  batch_size: 4\noutput_dir: runs\n")
    result = load_config([path], ["data.batch_size=2"])
    assert result.data.root == str(tmp_path / "glyphs")
    assert result.output_dir == str(tmp_path / "runs")
    assert result.data.batch_size == 2


def test_unknown_key_rejected(tmp_path: Path):
    path = tmp_path / "train.yaml"
    path.write_text("trainer:\n  max_epocs: 10\n")
    with pytest.raises(ConfigKeyError):
        load_config([path])


def test_default_paths_resolve_from_config_directory(tmp_path: Path):
    folder = tmp_path / "configs"
    folder.mkdir()
    path = folder / "train.yaml"
    path.write_text("model:\n  stage: raster\n")
    config = load_config([path])
    assert config.data.root == str(tmp_path / "data/fonts")
    assert config.output_dir == str(tmp_path / "outputs/raster")


@pytest.mark.parametrize(
    "override",
    [
        "model.grid_size=15",
        "model.max_paths=8",
        "data.batch_size=0",
        "trainer.devices=[]",
        "model.raster.model_channels=31",
        "trainer.max_steps=0",
    ],
)
def test_invalid_config_rejected(tiny_config: dict, override: str):
    config = OmegaConf.merge(tiny_config, OmegaConf.from_dotlist([override]))
    with pytest.raises(ValueError):
        validate_config(config)


def test_supplied_cli_spelling():
    args = build_parser().parse_args(
        [
            "--base",
            "configs/raster.yaml",
            "-t",
            "--gpus",
            "0,",
            "--num_gpus",
            "1",
            "-l",
            "outputs/train",
            "-k",
            "10",
            "--scale_lr",
            "False",
        ]
    )
    assert args.train and not args.scale_lr
    assert args.gpus == "0," and args.save_top_k == 10


def test_cli_import_does_not_import_torch():
    code = "import sys; from vecfusion.training.cli import build_parser; build_parser().parse_args(['--help'])"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0
    assert "--config" in result.stdout
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import vecfusion.training.cli; assert 'torch' not in sys.modules",
        ],
        check=True,
        timeout=20,
    )


def test_packaged_help_outside_checkout(tmp_path: Path):
    result = subprocess.run(
        [str(Path(sys.executable).parent / "vecfusion-train"), "--help"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
