"""Typed configuration for raster and vector training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclass
class ConvConfig:
    model_channels: int = 224
    channel_mult: list[int] = field(default_factory=lambda: [1, 2, 3, 4])
    num_res_blocks: int = 2
    attention_resolutions: list[int] = field(default_factory=lambda: [2, 4, 8])
    head_channels: int = 32
    dropout: float = 0.0
    gradient_checkpointing: bool = False


@dataclass
class VectorConfig:
    hidden_size: int = 768
    num_layers: int = 8
    num_heads: int = 12
    time_channels: int = 224
    dropout: float = 0.1
    gradient_checkpointing: bool = False


@dataclass
class ModelConfig:
    stage: str = "raster"
    image_size: int = 64
    max_points: int = 256
    max_paths: int = 7
    grid_size: int = 16
    timesteps: int = 1000
    cosine_s: float = 0.008
    learning_rate: float = 3.24e-5
    weight_decay: float = 0.01
    ema_decay: float = 0.9999
    raster: ConvConfig = field(default_factory=ConvConfig)
    vector: VectorConfig = field(default_factory=VectorConfig)
    encoder: ConvConfig = field(
        default_factory=lambda: ConvConfig(
            model_channels=192,
            channel_mult=[1, 2, 4],
            attention_resolutions=[2, 4],
        )
    )


@dataclass
class DataConfig:
    root: str = "../data/fonts"
    lmdb: str = "glyphs.lmdb"
    train_index: str = "train.npy"
    validation_index: str = "val.npy"
    key_separator: str = ""
    batch_size: int = 32
    num_workers: int = 8
    repeat: int = 1
    augment: bool = False


@dataclass
class TrainerConfig:
    accelerator: str = "auto"
    devices: Any = 1
    num_nodes: int = 1
    precision: str = "32-true"
    max_epochs: int = 100
    max_steps: int = -1
    accumulate_grad_batches: int = 1
    gradient_clip_val: float = 0.0
    log_every_n_steps: int = 50
    check_val_every_n_epoch: int = 1
    num_sanity_val_steps: int = 2
    limit_train_batches: Any = 1.0
    limit_val_batches: Any = 1.0
    deterministic: bool = False
    benchmark: bool = False


@dataclass
class TrainingConfig:
    seed: int = 23
    output_dir: str = "../outputs/raster"
    save_top_k: int = 10
    scale_lr: bool = False
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)


def load_config(paths: list[Path], overrides: list[str] | None = None) -> DictConfig:
    """Merge YAML files, resolve file-relative roots, and apply explicit overrides."""
    if not paths:
        raise ValueError("Provide at least one configuration file.")
    config = OmegaConf.structured(TrainingConfig)
    base = paths[0].expanduser().resolve().parent
    config.data.root = str((base / config.data.root).resolve())
    config.output_dir = str((base / config.output_dir).resolve())
    for path in paths:
        path = path.expanduser().resolve()
        incoming = OmegaConf.load(path)
        if not isinstance(incoming, DictConfig):
            raise ValueError(f"Configuration must be a mapping: {path}")
        for key in ("data.root", "output_dir"):
            value = OmegaConf.select(incoming, key)
            if value is not None:
                candidate = Path(value).expanduser()
                if not candidate.is_absolute():
                    candidate = path.parent / candidate
                OmegaConf.update(incoming, key, str(candidate.resolve()))
        config = OmegaConf.merge(config, incoming)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Use key=value for configuration overrides: {override!r}")
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides or []))
    for key in ("data.root", "output_dir"):
        OmegaConf.update(
            config, key, str(Path(OmegaConf.select(config, key)).expanduser().resolve())
        )
    OmegaConf.resolve(config)
    validate_config(config)
    return config


def validate_config(config: DictConfig) -> None:
    """Reject incompatible architecture, dataset, and trainer settings."""
    m, d, t = config.model, config.data, config.trainer
    if m.stage not in {"raster", "vector"}:
        raise ValueError("model.stage must be raster or vector.")
    for key in ("model.image_size", "model.max_points", "data.batch_size", "data.repeat"):
        if OmegaConf.select(config, key) < 1:
            raise ValueError(f"{key} must be positive.")
    if not 1 <= m.max_paths <= 7:
        raise ValueError("model.max_paths must be in [1, 7]; the eighth path code denotes padding.")
    if m.grid_size < 2 or m.grid_size & (m.grid_size - 1):
        raise ValueError("model.grid_size must be a power of two greater than one.")
    if m.timesteps < 2 or m.cosine_s < 0:
        raise ValueError("Use at least two diffusion steps and a nonnegative cosine_s.")
    if m.learning_rate <= 0 or m.weight_decay < 0 or not 0 <= m.ema_decay < 1:
        raise ValueError("Invalid learning rate, weight decay, or EMA decay.")
    active = [m.raster] if m.stage == "raster" else [m.encoder]
    for network in active:
        if network.model_channels < 32 or network.model_channels % 32:
            raise ValueError("Convolutional model_channels must be a positive multiple of 32.")
        if not network.channel_mult or network.num_res_blocks < 1 or network.head_channels < 1:
            raise ValueError(
                "Convolutional levels, residual blocks, and head channels must be positive."
            )
        if network.channel_mult[0] != 1 or any(v < 1 for v in network.channel_mult):
            raise ValueError("channel_mult must start at one and contain positive values.")
        if any(network.model_channels * v % network.head_channels for v in network.channel_mult):
            raise ValueError("Every feature width must be divisible by head_channels.")
        if m.image_size % (2 ** (len(network.channel_mult) - 1)):
            raise ValueError("image_size must be divisible by the network downsampling factor.")
        if not 0 <= network.dropout < 1:
            raise ValueError("Dropout must lie in [0, 1).")
    if m.stage == "vector":
        v = m.vector
        if v.num_heads < 1 or v.num_layers < 1 or v.hidden_size < 1 or v.time_channels < 2:
            raise ValueError("Vector widths, heads, and layers must be positive.")
        if v.hidden_size % v.num_heads:
            raise ValueError("Vector hidden_size must be divisible by num_heads.")
        if v.hidden_size != m.encoder.model_channels * m.encoder.channel_mult[-1]:
            raise ValueError(
                "Vector hidden_size must equal the raster encoder's final channel count."
            )
        if not 0 <= v.dropout < 1:
            raise ValueError("Vector dropout must lie in [0, 1).")
    if d.num_workers < 0 or t.accumulate_grad_batches < 1 or t.num_nodes < 1:
        raise ValueError("Invalid worker count, accumulation steps, or node count.")
    if config.save_top_k < -1:
        raise ValueError("save_top_k must be -1, zero, or a positive integer.")
    if t.max_epochs < -1 or t.max_steps < -1 or (t.max_epochs == -1 and t.max_steps == -1):
        raise ValueError("Set a finite max_epochs or max_steps limit.")
    if t.max_epochs == 0 or t.max_steps == 0:
        raise ValueError("Training limits must allow at least one step or epoch.")
    if t.deterministic and t.benchmark:
        raise ValueError("Disable benchmark when deterministic execution is requested.")
    if t.precision not in {"32-true", "16-mixed", "bf16-mixed"}:
        raise ValueError("trainer.precision must be 32-true, 16-mixed, or bf16-mixed.")
    if t.log_every_n_steps < 1 or t.check_val_every_n_epoch < 1 or t.num_sanity_val_steps < 0:
        raise ValueError(
            "Logging/validation intervals must be positive; sanity steps must be nonnegative."
        )
    if t.gradient_clip_val < 0:
        raise ValueError("trainer.gradient_clip_val must be nonnegative.")
    for key in ("limit_train_batches", "limit_val_batches"):
        value = t[key]
        if type(value) is int:
            valid = value > 0
        elif type(value) is float:
            valid = 0 < value <= 1
        else:
            valid = False
        if not valid:
            raise ValueError(
                f"trainer.{key} must be a positive batch count or a fraction in (0, 1]."
            )
    if t.accelerator not in {"auto", "cpu", "gpu", "cuda", "mps"}:
        raise ValueError("Unsupported trainer.accelerator.")
    devices = t.devices
    if isinstance(devices, int):
        if isinstance(devices, bool) or devices < 1:
            raise ValueError("trainer.devices must be a positive count or a list of device IDs.")
    elif OmegaConf.is_list(devices) or isinstance(devices, list):
        if (
            not devices
            or any(type(v) is not int or v < 0 for v in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError("Device IDs must be unique nonnegative integers.")
        if t.accelerator == "cpu":
            raise ValueError("CPU devices must be a count, not a list of GPU IDs.")
    else:
        raise ValueError("trainer.devices must be a positive count or a list of device IDs.")


def as_dict(config: DictConfig) -> dict:
    """Convert a resolved configuration to portable checkpoint metadata."""
    return OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
