"""Read indexed SVG glyphs from LMDB."""

import atexit
import os
from pathlib import Path
from xml.etree.ElementTree import ParseError

import lmdb
import numpy as np
import torch
from defusedxml.common import DefusedXmlException
from torch.utils.data import Dataset

from .geometry import encode_vectors, raster_fields, svg_control_points, svg_fill_rule

_READERS: dict[str, lmdb.Environment] = {}
_READER_PID = os.getpid()


def close_readers() -> None:
    """Close LMDB readers owned by the current process."""
    for reader in _READERS.values():
        reader.close()
    _READERS.clear()


atexit.register(close_readers)


def open_reader(path: Path) -> lmdb.Environment:
    """Share one read-only LMDB handle per path and worker process."""
    global _READER_PID
    if _READER_PID != os.getpid():
        close_readers()
        _READER_PID = os.getpid()
    key = str(path.resolve())
    if key not in _READERS:
        _READERS[key] = lmdb.open(
            key,
            readonly=True,
            lock=False,
            readahead=False,
            subdir=path.is_dir(),
            max_readers=512,
        )
    return _READERS[key]


def load_index(path: Path) -> np.ndarray:
    """Load font name, glyph name, font ID, and glyph ID columns from an NPY file."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing glyph index: {path}")
    records = np.load(path, allow_pickle=False)
    if records.ndim != 2 or records.shape[0] == 0 or records.shape[1] < 4:
        raise ValueError(f"{path} must be a nonempty N×4 (or wider) string array.")
    if records.dtype.kind not in {"U", "S"}:
        raise ValueError(f"{path} must contain a NumPy string array, without pickled objects.")
    records = records.astype(str)
    if np.any(records[:, :2] == ""):
        raise ValueError(f"{path} contains empty font or glyph names.")
    try:
        ids = records[:, 2:4].astype(np.int64)
    except ValueError as exc:
        raise ValueError(f"{path} contains noninteger font/glyph IDs.") from exc
    if np.any(ids < 0):
        raise ValueError(f"{path} contains negative font/glyph IDs.")
    records[:, 2:4] = ids.astype(str)
    return records


class FontDataset(Dataset):
    """Produce raster targets, vector targets, and conditioning IDs from SVG glyphs."""

    def __init__(
        self,
        records: np.ndarray,
        lmdb_path: Path,
        image_size: int,
        max_points: int,
        max_paths: int,
        grid_size: int,
        key_separator: str = "",
        repeat: int = 1,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.lmdb_path = lmdb_path
        self.image_size = image_size
        self.max_points = max_points
        self.max_paths = max_paths
        self.grid_size = grid_size
        self.key_separator = key_separator
        self.repeat = repeat
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records) * self.repeat

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.records[index % len(self.records)]
        key = self.key_separator.join(row[:2])
        with open_reader(self.lmdb_path).begin() as transaction:
            value = transaction.get(key.encode("utf-8"))
        if value is None:
            raise KeyError(f"Glyph {key!r} is missing from {self.lmdb_path}.")
        try:
            svg = value.decode("utf-8")
            contours = svg_control_points(svg, augment=self.augment)
            vectors, loss_mask = encode_vectors(
                contours, self.max_points, self.max_paths, self.grid_size
            )
            image = raster_fields(contours, self.image_size, svg_fill_rule(svg))
        except (ValueError, UnicodeError, ParseError, DefusedXmlException) as exc:
            raise ValueError(f"Invalid glyph {key!r}: {exc}") from exc
        return {
            "image": torch.from_numpy(image),
            "vectors": torch.from_numpy(vectors),
            "loss_mask": torch.from_numpy(loss_mask),
            "condition": torch.tensor(row[2:4].astype(np.int64)),
        }
