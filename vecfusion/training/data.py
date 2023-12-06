"""Lightning data module for indexed glyph datasets."""

import hashlib
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from vecfusion.data.fonts import FontDataset, close_readers, load_index


class FontDataModule(pl.LightningDataModule):
    """Load explicit train/validation splits with a shared font and glyph vocabulary."""

    def __init__(self, data_config: dict, model_config: dict) -> None:
        super().__init__()
        self.config = data_config
        self.model_config = model_config
        self.datasets = {}
        self.metadata = {}

    def setup(self, stage: str | None = None) -> None:
        if self.datasets:
            return
        root = Path(self.config["root"])
        lmdb_path = root / self.config["lmdb"]
        if not lmdb_path.exists():
            raise FileNotFoundError(f"Missing glyph LMDB: {lmdb_path}")
        train = load_index(root / self.config["train_index"])
        validation = load_index(root / self.config["validation_index"])
        separator = self.config["key_separator"]
        train_keys = [separator.join(row[:2]) for row in train]
        val_keys = [separator.join(row[:2]) for row in validation]
        if len(set(train_keys)) != len(train_keys) or len(set(val_keys)) != len(val_keys):
            raise ValueError("Dataset indexes contain duplicate LMDB keys.")
        if set(train_keys) & set(val_keys):
            raise ValueError("Training and validation indexes contain overlapping glyphs.")
        all_records = np.concatenate((train[:, :4], validation[:, :4]))
        ids = all_records[:, 2:4].astype(np.int64)
        mappings = []
        for column, label in ((0, "font"), (1, "glyph")):
            mapping = {}
            reverse = {}
            for row, row_ids in zip(all_records, ids):
                name, identifier = str(row[column]), int(row_ids[column])
                if (identifier in mapping and mapping[identifier] != name) or (
                    name in reverse and reverse[name] != identifier
                ):
                    raise ValueError(f"Inconsistent {label} names and IDs across dataset splits.")
                mapping[identifier] = name
                reverse[name] = identifier
            mappings.append(mapping)
        for column, label in ((0, "font"), (1, "glyph")):
            if not set(validation[:, column + 2]) <= set(train[:, column + 2]):
                raise ValueError(f"Validation {label} IDs must also occur in training.")
        self.metadata = {
            "schema_version": 1,
            "num_fonts": int(ids[:, 0].max()) + 1,
            "num_glyphs": int(ids[:, 1].max()) + 1,
            "fonts": mappings[0],
            "glyphs": mappings[1],
            "train_index_sha256": hashlib.sha256(
                (root / self.config["train_index"]).read_bytes()
            ).hexdigest(),
            "validation_index_sha256": hashlib.sha256(
                (root / self.config["validation_index"]).read_bytes()
            ).hexdigest(),
        }
        common = {
            key: self.model_config[key]
            for key in ("image_size", "max_points", "max_paths", "grid_size")
        }
        self.datasets = {
            "train": FontDataset(
                train,
                lmdb_path,
                **common,
                key_separator=separator,
                repeat=self.config["repeat"],
                augment=self.config["augment"],
            ),
            "validation": FontDataset(validation, lmdb_path, **common, key_separator=separator),
        }

    def _loader(self, split: str) -> DataLoader:
        return DataLoader(
            self.datasets[split],
            batch_size=self.config["batch_size"],
            shuffle=split == "train",
            num_workers=self.config["num_workers"],
            persistent_workers=self.config["num_workers"] > 0,
            pin_memory=self.trainer.accelerator.__class__.__name__ == "CUDAAccelerator"
            if self.trainer
            else False,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("validation")

    def teardown(self, stage: str | None = None) -> None:
        close_readers()
