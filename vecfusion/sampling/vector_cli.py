"""Generate vector glyphs from raster fields or a two-stage diffusion cascade."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .cli import build_parser as common_parser
from .cli import resolve_checkpoint, resolve_device, sampling_output, save_images, select_records

if TYPE_CHECKING:
    import numpy as np
    from omegaconf import DictConfig

    from vecfusion.data.fonts import FontDataset

LOGGER = logging.getLogger(__name__)


def parse_bool(value: str) -> bool:
    """Parse an explicit Boolean argument."""
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def build_parser() -> argparse.ArgumentParser:
    """Build vector sampling options without importing models or renderers."""
    parser = common_parser(stage="vector", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--raster-input",
        type=Path,
        help="Raster sample directory/manifest, NPY file, or directory of NPY fields.",
    )
    source.add_argument(
        "--raster-checkpoint",
        type=Path,
        help="Generate conditioning with this first-stage checkpoint.",
    )
    parser.add_argument(
        "--raster-sampler",
        choices=("ddpm", "ddim"),
        help="First-stage sampler; defaults to --sampler.",
    )
    parser.add_argument(
        "--raster-steps", type=int, help="First-stage DDIM steps; defaults to --steps."
    )
    parser.add_argument(
        "--raster-eta", type=float, help="First-stage DDIM noise level; defaults to --eta."
    )
    parser.add_argument(
        "--raster-seed", type=int, help="First-stage noise seed; defaults to seed + 1."
    )
    parser.add_argument(
        "--format",
        "--vis-format",
        "--vis_format",
        dest="vis_format",
        choices=("svg", "png", "both"),
        default="both",
        help="Output format; vector features are always saved as NPY.",
    )
    parser.add_argument(
        "--preview-size", type=int, default=256, help="PNG width and height in pixels."
    )
    parser.add_argument("--fill-rule", choices=("nonzero", "evenodd"), default="nonzero")
    parser.add_argument(
        "--use-raster",
        "--use_raster",
        type=parse_bool,
        nargs="?",
        const=True,
        default=None,
        help="Enable first-stage generation; requires --raster-checkpoint.",
    )
    parser.add_argument(
        "--cfg-value", "--cfg_value", type=float, default=1.0, help=argparse.SUPPRESS
    )
    parser.add_argument("--mode", choices=("run",), default="run", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse options and generate SVG glyphs and raster previews."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        output = run_sampling(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    LOGGER.info("Saved %d vector samples to %s", args.n_samples, output)


def validate_options(args: argparse.Namespace) -> None:
    """Reject incompatible conditioning sources and sampling settings."""
    if args.n_samples < 1 or args.batch_size < 1 or args.start_index < 0 or args.preview_size < 1:
        raise ValueError(
            "Sample count, batch size, and preview size must be positive; start-index must be nonnegative."
        )
    if not 0 <= args.seed < 2**63:
        raise ValueError("Seed must be an integer in [0, 2**63).")
    if args.raster_seed is not None and not 0 <= args.raster_seed < 2**63:
        raise ValueError("Raster seed must be an integer in [0, 2**63).")
    if args.vanilla_sample and args.sampler != "ddpm":
        raise ValueError("-v selects DDPM; omit it when selecting --sampler ddim.")
    if args.cfg_value != 1:
        raise ValueError(
            "This checkpoint architecture supports conditional sampling with --cfg-value 1 only."
        )
    if (args.font_id is None) != (args.glyph_id is None):
        raise ValueError("Provide --font-id and --glyph-id together.")
    if args.font_id is not None and (args.index is not None or args.start_index != 0):
        raise ValueError(
            "Explicit font/glyph IDs cannot be combined with --index or --start-index."
        )
    if args.use_raster is True and args.raster_checkpoint is None:
        raise ValueError("--use-raster requires --raster-checkpoint.")
    if args.use_raster is False and args.raster_checkpoint is not None:
        raise ValueError("--use-raster false conflicts with --raster-checkpoint.")
    if args.raster_checkpoint is None and any(
        value is not None
        for value in (args.raster_sampler, args.raster_steps, args.raster_eta, args.raster_seed)
    ):
        raise ValueError("First-stage sampler options require --raster-checkpoint.")
    if args.raster_input is not None and (args.index is not None or args.font_id is not None):
        raise ValueError("--raster-input selects its own samples; omit --index and font/glyph IDs.")
    if args.raster_input is None and args.raster_checkpoint is None and args.config is None:
        raise ValueError(
            "Provide --raster-input, --raster-checkpoint, or --config for LMDB conditioning."
        )
    if (
        args.raster_checkpoint is not None
        and args.font_id is None
        and args.index is None
        and args.config is None
    ):
        raise ValueError("Cascade sampling requires --config, --index, or explicit font/glyph IDs.")
    if (args.data_root is not None or args.save_ground_truth) and args.config is None:
        raise ValueError("--data-root and --save-ground-truth require --config.")


def make_dataset(config: DictConfig, records: np.ndarray, model_config: dict) -> FontDataset:
    """Create an unaugmented LMDB dataset for conditioning or target export."""
    from vecfusion.data.fonts import FontDataset

    database = Path(config.data.root) / config.data.lmdb
    if not database.exists():
        raise FileNotFoundError(f"Missing glyph LMDB: {database}")
    geometry = {
        key: model_config[key] for key in ("image_size", "max_points", "max_paths", "grid_size")
    }
    return FontDataset(records, database, **geometry, key_separator=config.data.key_separator)


def export_vectors(
    features: np.ndarray,
    output: Path,
    stem: str,
    suffix: str,
    model_config: dict,
    args: argparse.Namespace,
) -> dict:
    """Save decoded vector geometry and its prediction diagnostics."""
    import cairosvg
    import numpy as np

    from vecfusion.data.geometry import contours_to_svg, decode_vectors

    decoded = decode_vectors(features, model_config["max_paths"], model_config["grid_size"])
    svg = contours_to_svg(decoded.contours, args.fill_rule)
    result = {"geometry": decoded.summary(), "vectors": f"numpy/{stem}_vectors_{suffix}.npy"}
    np.save(output / result["vectors"], features, allow_pickle=False)
    if args.vis_format in {"svg", "both"}:
        result["svg"] = f"img/{stem}_vector_{suffix}.svg"
        (output / result["svg"]).write_text(svg, encoding="utf-8")
    if args.vis_format in {"png", "both"}:
        result["png"] = f"img/{stem}_vector_{suffix}.png"
        cairosvg.svg2png(
            bytestring=svg.encode("utf-8"),
            write_to=str(output / result["png"]),
            output_width=args.preview_size,
            output_height=args.preview_size,
            background_color="white",
        )
    return result


def run_sampling(args: argparse.Namespace) -> Path:
    """Generate vectors from stored rasters, generated rasters, or LMDB targets."""
    validate_options(args)
    output = sampling_output(args.logdir, args.name)
    checkpoint = resolve_checkpoint(args.resume)
    raster_checkpoint = (
        resolve_checkpoint(args.raster_checkpoint) if args.raster_checkpoint else None
    )

    import numpy as np
    import torch

    from .inputs import RasterInputs, check_raster_contract
    from .raster import RasterSampler
    from .vector import VectorSampler

    config = None
    if args.config is not None:
        from vecfusion.training.config import load_config

        config = load_config([args.config])
        if args.data_root is not None:
            config.data.root = str(args.data_root.expanduser().resolve())
    device = resolve_device(args.device, args.gpu_id)
    sampler = VectorSampler.from_checkpoint(checkpoint, device, args.ema)
    schedule = sampler.sampling_steps(args.sampler, args.steps, args.eta)
    if config is not None:
        for key in (
            "stage",
            "image_size",
            "max_points",
            "max_paths",
            "grid_size",
            "timesteps",
            "cosine_s",
            "vector",
            "encoder",
        ):
            if config.model[key] != sampler.model_config[key]:
                raise ValueError(f"Configuration model.{key} differs from the checkpoint.")
    raster_sampler = None
    raster_method = args.raster_sampler or args.sampler
    raster_steps = args.steps if raster_method == "ddim" else None
    raster_eta = args.eta if raster_method == "ddim" else 0.0
    raster_options = {
        "method": raster_method,
        "steps": args.raster_steps if args.raster_steps is not None else raster_steps,
        "eta": args.raster_eta if args.raster_eta is not None else raster_eta,
    }
    if raster_checkpoint is not None:
        raster_sampler = RasterSampler.from_checkpoint(raster_checkpoint, device, args.ema)
        check_raster_contract(raster_sampler.model_config, sampler.model_config)
        raster_schedule = raster_sampler.sampling_steps(**raster_options)
    inputs = None
    records = None
    if args.raster_input is not None:
        inputs = RasterInputs(args.raster_input, sampler.model_config)
        if args.start_index + args.n_samples > len(inputs):
            raise ValueError(f"Requested samples exceed the {len(inputs)} available raster inputs.")
        selected_items = inputs.items[args.start_index : args.start_index + args.n_samples]
        labels = [
            dict(item["labels"], raster_source=str(item["path"]), raster_row=item["row"])
            for item in selected_items
        ]
        if args.save_ground_truth:
            keys = ("font_name", "glyph_name", "font_id", "glyph_id")
            if not all(all(key in item for key in keys) for item in labels):
                raise ValueError(
                    "Ground-truth export requires raster manifest font/glyph names and IDs."
                )
            records = np.asarray([[str(item[key]) for key in keys] for item in labels])
    else:
        vocabulary = raster_sampler if raster_sampler is not None else sampler
        records = select_records(args, vocabulary.fonts, vocabulary.glyphs, config)
        labels = [
            {
                "font_name": str(row[0]),
                "glyph_name": str(row[1]),
                "font_id": int(row[2]),
                "glyph_id": int(row[3]),
            }
            for row in records
        ]
    dataset = None
    if args.save_ground_truth or (inputs is None and raster_sampler is None):
        dataset = make_dataset(config, records, sampler.model_config)
    output.mkdir(parents=True, exist_ok=False)
    (output / "img").mkdir()
    (output / "numpy").mkdir()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    raster_seed = args.raster_seed if args.raster_seed is not None else (args.seed + 1) % 2**63
    raster_generator = torch.Generator(device=device).manual_seed(raster_seed)
    source = (
        "raster_samples"
        if inputs is not None
        else "raster_checkpoint"
        if raster_sampler is not None
        else "lmdb"
    )
    manifest = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "global_step": sampler.global_step,
        "model": sampler.model_config,
        "device": str(device),
        "use_ema": args.ema,
        "sampler": args.sampler,
        "steps": len(schedule),
        "eta": args.eta,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "conditioning": source,
        "fill_rule": args.fill_rule,
        "samples": [],
    }
    if raster_sampler is not None:
        manifest["raster"] = {
            "checkpoint": str(raster_checkpoint),
            "global_step": raster_sampler.global_step,
            "sampler": raster_options["method"],
            "steps": len(raster_schedule),
            "eta": raster_options["eta"],
            "seed": raster_seed,
        }
    LOGGER.info(
        "Sampling vectors with %s on %s using %s conditioning", args.sampler.upper(), device, source
    )
    try:
        for start in range(0, args.n_samples, args.batch_size):
            end = min(start + args.batch_size, args.n_samples)
            targets = [dataset[i] for i in range(start, end)] if dataset is not None else None
            if inputs is not None:
                raster = torch.from_numpy(
                    np.stack([inputs[i + args.start_index] for i in range(start, end)])
                )
            elif raster_sampler is not None:
                conditions = torch.from_numpy(records[start:end, 2:4].astype(np.int64))
                raster = raster_sampler.sample(
                    conditions,
                    **raster_options,
                    generator=raster_generator,
                    progress=not args.quiet,
                )
            else:
                raster = torch.stack([target["image"] for target in targets])
            vectors = (
                sampler.sample(
                    raster,
                    method=args.sampler,
                    steps=args.steps,
                    eta=args.eta,
                    generator=generator,
                    progress=not args.quiet,
                )
                .cpu()
                .numpy()
            )
            fields = raster.float().cpu().numpy()
            for offset, features in enumerate(vectors):
                index = start + offset
                stem = f"{index:06d}"
                entry = {
                    **labels[index],
                    **export_vectors(features, output, stem, "pred", sampler.model_config, args),
                }
                entry["raster_fields"] = f"numpy/{stem}_raster.npy"
                np.save(output / entry["raster_fields"], fields[offset], allow_pickle=False)
                if args.vis_format in {"png", "both"}:
                    save_images(fields[offset], output / "img", stem, "conditioning")
                if args.save_ground_truth:
                    entry["ground_truth"] = export_vectors(
                        targets[offset]["vectors"].numpy(),
                        output,
                        stem,
                        "gt",
                        sampler.model_config,
                        args,
                    )
                manifest["samples"].append(entry)
    finally:
        if dataset is not None:
            from vecfusion.data.fonts import close_readers

            close_readers()
    (output / "sampling.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    empty = sum(item["geometry"]["status"] == "empty" for item in manifest["samples"])
    if empty:
        LOGGER.warning(
            "%d of %d predictions contain no complete contours; see sampling.json.",
            empty,
            args.n_samples,
        )
    return output
