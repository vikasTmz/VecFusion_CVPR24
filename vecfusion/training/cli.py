"""Command-line interface for glyph diffusion training."""

import argparse
import logging
import os
from pathlib import Path


def parse_bool(value: str) -> bool:
    """Parse explicit Boolean command-line values."""
    if value.lower() in {"true", "1", "yes"}:
        return True
    if value.lower() in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false.")


def build_parser() -> argparse.ArgumentParser:
    """Build the training CLI without importing model or accelerator libraries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        "--base",
        nargs="+",
        type=Path,
        required=True,
        help="YAML configuration files, merged left to right.",
    )
    parser.add_argument(
        "--data-root", type=Path, help="Directory containing LMDB and split indexes."
    )
    parser.add_argument(
        "--output-dir",
        "--logdir",
        "-l",
        type=Path,
        help="Run directory for checkpoints, logs, and configuration.",
    )
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu", "cuda", "mps"))
    parser.add_argument(
        "--devices", help="Device count, or comma-separated GPU IDs (for example 0,1)."
    )
    parser.add_argument("--gpus", help="Comma-separated GPU IDs (for example 0,).")
    parser.add_argument("--num_gpus", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--precision", choices=("32-true", "16-mixed", "bf16-mixed"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--save-top-k", "--topk", "-k", type=int)
    parser.add_argument(
        "--scale-lr", "--scale_lr", type=parse_bool, nargs="?", const=True, default=None
    )
    parser.add_argument("--no-scale-lr", dest="scale_lr", action="store_false", default=None)
    parser.add_argument(
        "--resume", "-r", type=Path, help="Checkpoint file or run directory to resume."
    )
    parser.add_argument("--train", "-t", type=parse_bool, nargs="?", const=True, default=True)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate the specified checkpoint without training.",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run one training and one validation batch without writing checkpoints.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved configuration and exit without loading data or models.",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override configuration fields using dotted keys.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Resolve configuration and launch a bounded Lightning training run."""
    parser = build_parser()
    args = parser.parse_args(argv)
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    from .config import as_dict, load_config, validate_config

    try:
        config = load_config(args.config, args.set)
        updates = {
            "data.root": args.data_root,
            "output_dir": args.output_dir,
            "data.batch_size": args.batch_size,
            "data.num_workers": args.num_workers,
            "trainer.accelerator": args.accelerator,
            "trainer.precision": args.precision,
            "trainer.max_steps": args.max_steps,
            "trainer.max_epochs": args.max_epochs,
            "seed": args.seed,
            "save_top_k": args.save_top_k,
            "scale_lr": args.scale_lr,
        }
        for key, value in updates.items():
            if value is not None:
                if isinstance(value, Path):
                    value = str(value.expanduser().resolve())
                OmegaConf.update(config, key, value)
        if args.devices is not None and args.gpus is not None:
            raise ValueError("Choose either --devices or --gpus.")
        if args.gpus is not None:
            if args.accelerator not in {None, "auto", "gpu", "cuda"}:
                raise ValueError("--gpus requires a GPU accelerator.")
            config.trainer.accelerator = "gpu"
            config.trainer.devices = [int(value) for value in args.gpus.split(",") if value.strip()]
        elif args.devices is not None:
            config.trainer.devices = (
                [int(value) for value in args.devices.split(",") if value.strip()]
                if "," in args.devices
                else int(args.devices)
            )
        if args.num_gpus is not None:
            selected = config.trainer.devices
            count = selected if isinstance(selected, int) else len(selected)
            if args.num_gpus != count:
                raise ValueError("--num_gpus must match the selected device count.")
        validate_config(config)
        if args.print_config:
            print(OmegaConf.to_yaml(config))
            return
        if (args.validate or not args.train) and args.resume is None:
            raise ValueError("Validation requires --resume with a trained checkpoint.")
        if args.fast_dev_run and args.resume is not None:
            raise ValueError(
                "Use --max-steps for resume checks; --fast-dev-run starts a new check."
            )
    except (ValueError, OSError, OmegaConfBaseException) as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_training(as_dict(config), args)


def run_training(config: dict, args: argparse.Namespace) -> None:
    """Create the data module, restore optional state, and execute training."""
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger

    from .callbacks import OptimizerStepLimit, RunMetadata
    from .data import FontDataModule
    from .module import GlyphDiffusion

    pl.seed_everything(config["seed"], workers=True)
    output = Path(config["output_dir"])
    checkpoint_path = None
    if args.resume is not None:
        checkpoint_path = args.resume.expanduser().resolve()
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "checkpoints" / "last.ckpt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    elif (
        output.exists()
        and any(output.iterdir())
        and not args.fast_dev_run
        and int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0
    ):
        raise FileExistsError(
            f"Run directory is not empty: {output}. Choose a new --output-dir or use --resume."
        )
    data = FontDataModule(config["data"], config["model"])
    data.setup("fit")
    trainer_config = dict(config["trainer"])
    devices = trainer_config["devices"]
    device_count = devices if isinstance(devices, int) else len(devices)
    learning_rate = config["model"]["learning_rate"]
    if config["scale_lr"]:
        learning_rate *= (
            config["data"]["batch_size"]
            * device_count
            * trainer_config["num_nodes"]
            * trainer_config["accumulate_grad_batches"]
        )
    logging.info("Stage: %s; learning rate: %.6g", config["model"]["stage"], learning_rate)
    if checkpoint_path is not None:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        hyperparameters = saved.get("hyper_parameters", {})
        if hyperparameters.get("model_config") != config["model"]:
            raise ValueError(
                "Checkpoint model configuration differs from the requested configuration."
            )
        if hyperparameters.get("data_metadata") != data.metadata:
            raise ValueError("Checkpoint vocabulary or split indexes differ from this dataset.")
        if hyperparameters.get("learning_rate") != learning_rate:
            raise ValueError(
                "Effective learning rate differs from the checkpoint; resume must preserve optimizer settings."
            )
        del saved
    model = GlyphDiffusion(config["model"], data.metadata, learning_rate)
    checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints",
        filename="epoch={epoch:04d}-step={step}",
        auto_insert_metric_name=False,
        monitor="val/loss_ema",
        mode="min",
        save_top_k=config["save_top_k"],
        save_last=True,
        every_n_epochs=trainer_config["check_val_every_n_epoch"],
        save_on_train_epoch_end=True,
        save_on_exception=True,
    )
    callbacks = [RunMetadata(config, data.metadata)]
    if not args.fast_dev_run:
        callbacks.extend([checkpoint, LearningRateMonitor(logging_interval="step")])
    max_steps = trainer_config.pop("max_steps")
    if max_steps > 0:
        callbacks.append(OptimizerStepLimit(max_steps))
    trainer = pl.Trainer(
        **trainer_config,
        default_root_dir=str(output),
        callbacks=callbacks,
        logger=False
        if args.fast_dev_run
        else [
            CSVLogger(str(output), name="csv"),
            TensorBoardLogger(str(output), name="tensorboard"),
        ],
        fast_dev_run=args.fast_dev_run,
        enable_checkpointing=not args.fast_dev_run,
        strategy="ddp" if device_count * trainer_config["num_nodes"] > 1 else "auto",
        enable_model_summary=False,
    )
    if args.validate or not args.train:
        trainer.validate(model, datamodule=data, ckpt_path=str(checkpoint_path))
    else:
        trainer.fit(
            model, datamodule=data, ckpt_path=str(checkpoint_path) if checkpoint_path else None
        )
