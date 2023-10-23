"""Generate glyph rasters and control-point fields from a trained checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch
    from omegaconf import DictConfig


LOGGER = logging.getLogger(__name__)


def build_parser(stage: str = "raster", description: str | None = None) -> argparse.ArgumentParser:
    """Build the sampling CLI without importing model or rendering libraries."""
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument(
        "-r",
        "--resume",
        "--checkpoint",
        type=Path,
        required=True,
        help=f"{stage.title()} checkpoint or training run directory.",
    )
    parser.add_argument(
        "--config", type=Path, help="Training YAML; selects its validation index by default."
    )
    parser.add_argument(
        "--index", type=Path, help="NPY index of font/glyph pairs to sample, in row order."
    )
    parser.add_argument("--data-root", type=Path, help="Override the configured data directory.")
    parser.add_argument("--font-id", type=int, help="Font ID to sample without an index.")
    parser.add_argument("--glyph-id", type=int, help="Glyph ID to sample without an index.")
    parser.add_argument(
        "--start-index", type=int, default=0, help="First row to read from the index."
    )
    parser.add_argument(
        "--name",
        default=stage,
        help="Output name beneath LOGDIR/samples; subdirectories are allowed.",
    )
    parser.add_argument("-l", "--logdir", type=Path, default=Path("results"))
    parser.add_argument(
        "-n",
        "--n-samples",
        "--n_samples",
        type=int,
        default=1,
        help="Number of glyph samples to save.",
    )
    parser.add_argument("--batch-size", "--batch_size", type=int, default=1)
    parser.add_argument("--sampler", choices=("ddpm", "ddim"), default="ddpm")
    parser.add_argument(
        "-v",
        "--vanilla-sample",
        "--vanilla_sample",
        action="store_true",
        help="Use full DDPM sampling (the default).",
    )
    parser.add_argument(
        "-c",
        "--steps",
        "--custom-steps",
        "--custom_steps",
        type=int,
        help="DDIM denoising steps; defaults to at most 50.",
    )
    parser.add_argument(
        "-e",
        "--eta",
        type=float,
        default=0.0,
        help="DDIM noise level in [0, 1]; zero is deterministic given initial noise.",
    )
    parser.add_argument("--seed", type=int, default=303)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    device.add_argument("--gpu-id", "--gpu_id", type=int, help="CUDA device index.")
    parser.add_argument(
        "--ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use EMA weights (default); --no-ema selects raw weights.",
    )
    parser.add_argument(
        "--save-ground-truth",
        action="store_true",
        help="Also render target SVGs from the LMDB specified by --config.",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide progress bars.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse options and generate raster samples."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        output = run_sampling(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    LOGGER.info("Saved %d samples to %s", args.n_samples, output)


def select_records(
    args: argparse.Namespace,
    fonts: dict[int, str],
    glyphs: dict[int, str],
    config: DictConfig | None,
) -> np.ndarray:
    """Resolve requested font/glyph pairs and verify their checkpoint vocabulary."""
    import numpy as np

    if args.font_id is not None:
        if args.font_id not in fonts or args.glyph_id not in glyphs:
            raise ValueError("Font/glyph IDs are absent from the checkpoint vocabulary.")
        records = np.asarray(
            [
                [
                    fonts[args.font_id],
                    glyphs[args.glyph_id],
                    str(args.font_id),
                    str(args.glyph_id),
                ]
            ]
            * args.n_samples
        )
    else:
        from vecfusion.data.fonts import load_index

        path = (
            args.index.expanduser().resolve()
            if args.index
            else Path(config.data.root) / config.data.validation_index
        )
        records = load_index(path)
        end = args.start_index + args.n_samples
        if end > len(records):
            raise ValueError(
                f"Requested rows [{args.start_index}, {end}) from an index with {len(records)} rows."
            )
        records = records[args.start_index : end, :4]
        for font, glyph, font_id, glyph_id in records:
            if fonts.get(int(font_id)) != font or glyphs.get(int(glyph_id)) != glyph:
                raise ValueError(
                    f"Index names for font/glyph IDs ({font_id}, {glyph_id}) differ from the checkpoint."
                )
    return records


def save_images(fields: np.ndarray, folder: Path, stem: str, suffix: str) -> None:
    """Save grayscale glyph and RGB control-point previews from normalized fields."""
    import numpy as np
    from PIL import Image

    pixels = np.rint((fields.clip(-1, 1) + 1) * 127.5).astype(np.uint8)
    Image.fromarray(pixels[0]).save(folder / f"{stem}_font_{suffix}.png")
    Image.fromarray(pixels[1:].transpose(1, 2, 0)).save(folder / f"{stem}_field_{suffix}.png")


def run_sampling(args: argparse.Namespace) -> Path:
    """Load a raster checkpoint, sample selected conditions, and export fields."""
    if args.n_samples < 1 or args.batch_size < 1 or args.start_index < 0:
        raise ValueError(
            "Sample count and batch size must be positive; start-index must be nonnegative."
        )
    if not 0 <= args.seed < 2**63:
        raise ValueError("Seed must be an integer in [0, 2**63).")
    if args.vanilla_sample and args.sampler != "ddpm":
        raise ValueError("-v selects DDPM; omit it when selecting --sampler ddim.")
    if (args.font_id is None) != (args.glyph_id is None):
        raise ValueError("Provide --font-id and --glyph-id together.")
    if args.font_id is not None and (args.index is not None or args.start_index != 0):
        raise ValueError(
            "Explicit font/glyph IDs cannot be combined with --index or --start-index."
        )
    if args.font_id is None and args.index is None and args.config is None:
        raise ValueError("Provide --config, --index, or both --font-id and --glyph-id.")
    if (args.save_ground_truth or args.data_root is not None) and args.config is None:
        raise ValueError("--save-ground-truth and --data-root require --config.")
    output = sampling_output(args.logdir, args.name)
    checkpoint = resolve_checkpoint(args.resume)

    import numpy as np
    import torch

    from .raster import RasterSampler

    config = None
    if args.config is not None:
        from vecfusion.training.config import load_config

        config = load_config([args.config])
        if args.data_root is not None:
            config.data.root = str(args.data_root.expanduser().resolve())
    device = resolve_device(args.device, args.gpu_id)
    sampler = RasterSampler.from_checkpoint(checkpoint, device=device, use_ema=args.ema)
    indices = sampler.sampling_steps(args.sampler, args.steps, args.eta)
    if config is not None:
        for key in ("stage", "image_size", "timesteps", "cosine_s", "raster"):
            if config.model[key] != sampler.model_config[key]:
                raise ValueError(f"Configuration model.{key} differs from the checkpoint.")
    records = select_records(args, sampler.fonts, sampler.glyphs, config)
    dataset = None
    if args.save_ground_truth:
        from vecfusion.data.fonts import FontDataset

        database = Path(config.data.root) / config.data.lmdb
        if not database.exists():
            raise FileNotFoundError(f"Missing glyph LMDB: {database}")
        geometry = {
            key: sampler.model_config[key]
            for key in ("image_size", "max_points", "max_paths", "grid_size")
        }
        dataset = FontDataset(
            records, database, **geometry, key_separator=config.data.key_separator
        )
    output.mkdir(parents=True, exist_ok=False)
    (output / "img").mkdir()
    (output / "numpy").mkdir()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    LOGGER.info(
        "Sampling with %s on %s using %s weights",
        args.sampler.upper(),
        device,
        "EMA" if args.ema else "raw",
    )
    manifest = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "global_step": sampler.global_step,
        "sampler": args.sampler,
        "steps": len(indices),
        "eta": args.eta,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "device": str(device),
        "use_ema": args.ema,
        "model": sampler.model_config,
        "samples": [],
    }
    try:
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            conditions = torch.from_numpy(batch[:, 2:4].astype(np.int64))
            fields = (
                sampler.sample(
                    conditions,
                    method=args.sampler,
                    steps=args.steps,
                    eta=args.eta,
                    generator=generator,
                    progress=not args.quiet,
                )
                .cpu()
                .numpy()
            )
            for offset, (row, field) in enumerate(zip(batch, fields)):
                index = start + offset
                font, glyph, font_id, glyph_id = row
                stem = f"{index:06d}_font-{font_id}_glyph-{glyph_id}"
                save_images(field, output / "img", stem, "pred")
                np.save(output / "numpy" / f"{stem}.npy", field, allow_pickle=False)
                if dataset is not None:
                    save_images(dataset[index]["image"].numpy(), output / "img", stem, "gt")
                manifest["samples"].append(
                    {
                        "font_id": int(font_id),
                        "glyph_id": int(glyph_id),
                        "font_name": str(font),
                        "glyph_name": str(glyph),
                        "glyph_png": f"img/{stem}_font_pred.png",
                        "field_png": f"img/{stem}_field_pred.png",
                        "raster_fields": f"numpy/{stem}.npy",
                    }
                )
    finally:
        if dataset is not None:
            from vecfusion.data.fonts import close_readers

            close_readers()
    (output / "sampling.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def sampling_output(logdir: Path, name_value: str) -> Path:
    """Validate a fresh output directory beneath LOGDIR/samples."""
    name = Path(name_value)
    if not name_value or name.is_absolute() or ".." in name.parts or name == Path("."):
        raise ValueError("--name must be a nonempty relative path without '..'.")
    root = logdir.expanduser().resolve() / "samples"
    output = (root / name).resolve()
    if not output.is_relative_to(root.resolve()):
        raise ValueError("--name must stay within the sampling output directory.")
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}. Choose a new --name.")
    return output


def resolve_checkpoint(path: Path) -> Path:
    """Resolve a checkpoint file or a training run directory."""
    checkpoint = path.expanduser().resolve()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoints" / "last.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    return checkpoint


def resolve_device(requested: str, gpu_id: int | None) -> torch.device:
    """Select a CPU or visible CUDA device without changing CUDA visibility."""
    import torch

    selected_device = f"cuda:{gpu_id}" if gpu_id is not None else requested
    if selected_device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected_device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Sampling supports cpu or cuda:N devices.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "CUDA is unavailable; install a CUDA-enabled PyTorch build or select --device cpu."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is not visible to this process.")
        device = torch.device(
            "cuda", device.index if device.index is not None else torch.cuda.current_device()
        )
        torch.cuda.set_device(device)
    return device
