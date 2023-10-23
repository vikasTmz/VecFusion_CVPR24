<div align="center">

<h1>VecFusion</h1>

**Vector Font Generation with Diffusion**

<i>CVPR 2024 Highlight</i>

**[Vikas Thamizharasan]()<sup>1,2\*</sup>**, **[Difan Liu]()<sup>2\*</sup>**,
**[Shantanu Agarwal]()<sup>1</sup>**, **[Matthew Fisher]()<sup>2</sup>**, 
**[Michael Gharbi]()<sup>2</sup>**, **[Oliver Wang]()<sup>3</sup>**, 
**[Alec Jacobson]()<sup>2,4</sup>**, **[Evangelos Kalogerakis ]()<sup>1</sup>**, 


<sup>1</sup>University of Massachusetts Amherst <sup>2</sup> Adobe Research 
<sup>3</sup> Google Research 
<sup>4</sup> University of Toronto

[![arXiv](https://img.shields.io/badge/arXiv-2312.10540-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2312.10540)
[![Project Page](https://img.shields.io/badge/Project_Page-vikastmz.github.io/VecFusion/-111111.svg)](https://vikastmz.github.io/VecFusion/)

</div>

VecFusion trains a raster diffusion model for glyph images and control-point
fields, followed by a raster-conditioned vector diffusion model. Both stages
train from scratch.

## Installation

Use Python 3.11. From the repository root:

```bash
conda env create --file environment.yaml
conda activate vecfusion
python -m pip install -e . --no-deps
```

The environment installs the Python dependencies and Cairo for SVG rendering.
GPU training requires a compatible NVIDIA driver. For a CPU-only environment:

```bash
conda create -n vecfusion-cpu -c conda-forge python=3.11 pip cairo
conda activate vecfusion-cpu
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

## Data

Place `glyphs.lmdb`, `train.npy`, and `val.npy` in a data directory. LMDB contains
UTF-8 SVG glyphs; the indexes identify their font and glyph IDs. See the
[data format](docs/data.md) for keys, index columns, and SVG requirements.

## Training

```bash
# Stage 1: raster diffusion
python main.py --config configs/raster.yaml --data-root /path/to/fonts \
  --accelerator gpu --devices 0, --output-dir outputs/raster

# Stage 2: vector diffusion
python main.py --config configs/vector.yaml --data-root /path/to/fonts \
  --accelerator gpu --devices 0, --output-dir outputs/vector
```

The vector stage trains on raster fields computed from the SVG targets, so its
training command does not need a raster-stage checkpoint. Use
`--accelerator cpu --devices 1` for CPU execution.

Each run saves `config.yaml`, dataset metadata, CSV/TensorBoard logs, and
`checkpoints/last.ckpt`. The best checkpoints are selected by EMA validation loss.

```bash
# Resume model, optimizer, and EMA state
python main.py --config outputs/raster/config.yaml \
  --resume outputs/raster/checkpoints/last.ckpt

# Check one training batch and one validation batch without saving checkpoints
python main.py --config configs/raster.yaml --data-root /path/to/fonts \
  --batch-size 1 --num-workers 0 --fast-dev-run
```

Use `--set trainer.max_steps=1000` for configuration overrides, `--print-config`
to inspect resolved settings, and `python main.py --help` for all options.

## Sampling

**Stage I**: Sample raster glyphs and control-point fields into `results/samples/raster`:

```bash
python sample_font_raster.py -r outputs/raster/checkpoints/last.ckpt --config outputs/raster/config.yaml --name raster -l results -n 1 -v --batch_size 1 --gpu-id 2
```

**Stage II**: Generate SVG glyphs and PNG previews from those raster samples:

```bash
python sample_font.py -r outputs/vector/checkpoints/last.ckpt --raster-input results/samples/raster --name vector -l results -n 1 --batch-size 1 --gpu-id 2
```

Use `--raster-checkpoint` with `--config` or font/glyph IDs to run both stages;
`--config` alone uses LMDB raster targets. See [sampling options](docs/sampling.md).

## Citation

```bibtex
@inproceedings{thamizharasan2024vecfusion,
  title={VecFusion: Vector Font Generation with Diffusion},
  author={Thamizharasan, Vikas and Liu, Difan and Agarwal, Shantanu and Fisher, Matthew
          and Gharbi, Micha\"el and Wang, Oliver and Jacobson, Alec and Kalogerakis, Evangelos},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2024}
}
```
