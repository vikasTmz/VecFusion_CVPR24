"""Geometry, supervision masks, and LMDB dataset contracts."""

from pathlib import Path

import numpy as np
import pytest
from torch.utils.data import DataLoader

from vecfusion.data.fonts import FontDataset, close_readers, load_index
from vecfusion.data.geometry import encode_vectors, raster_fields, svg_control_points
from vecfusion.training.data import FontDataModule


def test_lmdb_sample_and_worker_loading(tiny_config: dict):
    module = FontDataModule(tiny_config["data"], tiny_config["model"])
    module.setup()
    sample = module.datasets["train"][0]
    assert sample["image"].shape == (4, 16, 16)
    assert sample["vectors"].shape == sample["loss_mask"].shape == (13, 16)
    assert sample["image"].min() >= -1 and sample["image"].max() <= 1
    assert sample["loss_mask"][:10, 13:].sum() == 0
    assert sample["loss_mask"][10:, 13:].sum() == 9
    assert sample["vectors"][10:, 13:].eq(1).all()
    expected = module.datasets["validation"][0]
    assert expected["image"].equal(module.datasets["validation"][0]["image"])
    loader = DataLoader(module.datasets["train"], num_workers=2, batch_size=1)
    assert len(list(loader)) == 3
    close_readers()


def test_missing_lmdb_key_is_not_replaced(glyph_data: Path):
    records = np.asarray([["missing", "A", "0", "0"]])
    dataset = FontDataset(records, glyph_data / "glyphs.lmdb", 16, 16, 7, 16)
    with pytest.raises(KeyError, match="missingA"):
        dataset[0]
    close_readers()


def test_object_index_rejected(tmp_path: Path):
    path = tmp_path / "index.npy"
    np.save(path, np.asarray([["font", "A", 0, 0]], dtype=object))
    with pytest.raises(ValueError):
        load_index(path)


def test_index_overlap_rejected(tiny_config: dict):
    tiny_config["data"]["validation_index"] = "train.npy"
    with pytest.raises(ValueError, match="overlapping"):
        FontDataModule(tiny_config["data"], tiny_config["model"]).setup()


def test_vector_coordinate_encoding_round_trip():
    points = np.asarray([[0.1, 0.2], [0.3, 0.4], [0.6, 0.7], [0.1, 0.2]], dtype=np.float32)
    features, mask = encode_vectors([points], 8, 7, 16)
    bits = features[:8, :4].T.reshape(4, 2, 4) > 0
    grid = (bits * 2 ** np.arange(4)).sum(axis=-1)
    restored = grid / 15 + features[8:10, :4].T / 25
    np.testing.assert_allclose(restored, points, atol=1e-7)
    assert np.all(mask[10:, 4:] == 1)


def test_geometry_limits_are_not_truncated():
    with pytest.raises(ValueError, match="limits"):
        encode_vectors([np.zeros((7, 2))], 4, 7, 16)


def test_filled_glyph_and_hole():
    svg = '<svg viewBox="0 0 100 100"><path d="M10 10 H90 V90 H10 Z M30 30 V70 H70 V30 Z"/></svg>'
    contours = svg_control_points(svg)
    image = raster_fields(contours, 32)
    assert image[0, 16, 16] > 0.9
    assert image[0, 8, 16] < -0.9
    assert len(contours) == 2


def test_quadratic_conversion_and_invalid_svg():
    contours = svg_control_points(
        '<svg viewBox="0 0 10 10"><path d="M2 5 Q5 1 8 5 Q5 9 2 5 Z"/></svg>'
    )
    assert contours[0].shape == (7, 2)
    with pytest.raises(ValueError, match="closed"):
        svg_control_points('<svg viewBox="0 0 10 10"><path d="M2 2 L8 8"/></svg>')
