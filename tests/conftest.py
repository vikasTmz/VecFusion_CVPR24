"""Small SVG glyph datasets and model settings for training checks."""

from pathlib import Path

import lmdb
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from vecfusion.training.config import TrainingConfig


@pytest.fixture(scope="session", autouse=True)
def small_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def glyph_data(tmp_path: Path) -> Path:
    root = tmp_path / "glyphs"
    root.mkdir()
    records = np.asarray(
        [
            ["font0", "A", "0", "0", "1", "13"],
            ["font0", "B", "0", "1", "1", "13"],
            ["font1", "A", "1", "0", "1", "13"],
            ["font1", "B", "1", "1", "1", "13"],
        ]
    )
    np.save(root / "train.npy", records[:3])
    np.save(root / "val.npy", records[3:])
    with lmdb.open(str(root / "glyphs.lmdb"), map_size=1024 * 1024) as env:
        with env.begin(write=True) as transaction:
            for index, row in enumerate(records):
                right = 75 + index
                svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path d="M20 20 H{right} V80 H20 Z"/></svg>'
                transaction.put((row[0] + row[1]).encode(), svg.encode())
    return root


@pytest.fixture
def tiny_config(glyph_data: Path, tmp_path: Path) -> dict:
    config = OmegaConf.to_container(OmegaConf.structured(TrainingConfig), resolve=True)
    config["data"].update(root=str(glyph_data), batch_size=1, num_workers=0)
    config["output_dir"] = str(tmp_path / "run")
    config["model"].update(image_size=16, max_points=16, timesteps=10)
    for key in ("raster", "encoder"):
        config["model"][key].update(
            model_channels=32,
            channel_mult=[1, 2],
            num_res_blocks=1,
            attention_resolutions=[2],
        )
    config["model"]["vector"].update(
        hidden_size=64, num_heads=2, num_layers=1, time_channels=32, dropout=0.0
    )
    config["trainer"].update(
        accelerator="cpu",
        max_steps=1,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
    )
    return config
