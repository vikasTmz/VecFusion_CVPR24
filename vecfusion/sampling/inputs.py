"""Load four-channel conditioning fields exported by raster sampling."""

import json
from pathlib import Path

import numpy as np


def check_raster_contract(raster_config: dict, vector_config: dict) -> None:
    """Require both stages to agree on raster size and geometry representation."""
    for key in ("image_size", "max_points", "max_paths", "grid_size"):
        if raster_config.get(key) != vector_config[key]:
            raise ValueError(f"Raster and vector configurations disagree on {key}.")


class RasterInputs:
    """Read a raster sampling manifest, NPY file, or directory of NPY fields."""

    def __init__(self, path: Path, model_config: dict) -> None:
        self.items: list[dict] = []
        path = path.expanduser().resolve()
        if path.is_dir() and (path / "sampling.json").is_file():
            path = path / "sampling.json"
        if path.suffix == ".json":
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if (
                manifest.get("schema_version") != 1
                or manifest.get("model", {}).get("stage") != "raster"
            ):
                raise ValueError("Expected a raster sampling manifest with schema_version=1.")
            check_raster_contract(manifest["model"], model_config)
            for record in manifest.get("samples", []):
                relative = record.get("raster_fields")
                if not isinstance(relative, str):
                    raise ValueError("Every raster manifest sample must specify raster_fields.")
                field_path = (path.parent / relative).resolve()
                if not field_path.is_relative_to(path.parent):
                    raise ValueError("Raster field paths must stay within the sample directory.")
                array = self._open(field_path)
                if array.ndim != 3:
                    raise ValueError(f"Manifest fields must contain one 4×H×W array: {field_path}")
                labels = {
                    key: record[key]
                    for key in ("font_id", "glyph_id", "font_name", "glyph_name")
                    if key in record
                }
                self.items.append({"path": field_path, "row": None, "labels": labels})
        else:
            files = sorted(path.glob("*.npy")) if path.is_dir() else [path]
            for field_path in files:
                array = self._open(field_path)
                if array.ndim == 3:
                    self.items.append({"path": field_path, "row": None, "labels": {}})
                elif array.ndim == 4:
                    self.items.extend(
                        {"path": field_path, "row": i, "labels": {}} for i in range(len(array))
                    )
                else:
                    raise ValueError(
                        f"Raster fields must have shape 4×H×W or B×4×H×W: {field_path}"
                    )
        if not self.items:
            raise ValueError(f"No raster fields found in {path}.")

    @staticmethod
    def _open(path: Path) -> np.ndarray:
        if path.suffix != ".npy":
            raise ValueError(f"Raster fields must be stored as NPY arrays: {path}")
        return np.load(path, allow_pickle=False, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> np.ndarray:
        item = self.items[index]
        array = self._open(item["path"])
        return array if item["row"] is None else array[item["row"]]
