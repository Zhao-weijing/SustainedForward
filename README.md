# <div align="center">Sustained Forward (SF)</div>

<p align="center">
  <strong>Mitigating Feature Degradation in Deep Forward-Forward Networks</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#method">Method</a> |
  <a href="#results">Results</a> |
  <a href="#installation">Installation</a> |
  <a href="#training">Training</a> |
  <a href="#repository-structure">Repository Structure</a>
</p>

## Overview

This repository provides the CIFAR implementation of **Sustained Forward (SF)**,
introduced in *Mitigating Feature Degradation in Deep Forward-Forward Networks*.

Forward-Forward (FF) learning is a promising alternative to backpropagation, but its
layer-wise local optimization can cause **feature degradation** in deep networks.
SF addresses this problem with a dual-mechanism design that sustains informative
feature propagation across depth and substantially improves the performance of deep
FF models.

SF is built on the
[DeeperForward](https://github.com/tobysunsun/deeperforward) backbone and focuses
on improving the depth scalability of Forward-Forward training rather than replacing
end-to-end backpropagation.

## Method

SF contains two main components:

- **Cross-layer Gradient Momentum (CGM)**: propagates cross-layer feature-gradient
  momentum to provide richer learning signals for deeper layers.
- **Local Feature Reconstruction (LFR)**: reconstructs local features and injects
  them back into the main network to compensate for information loss.

In the paper, these two components are motivated by a theoretical and empirical
analysis of feature degradation in deep FF networks.

## Results

Unless otherwise stated, the paper reports the main benchmark results **without
standard data augmentation**.

### Main benchmark results

| Method | CIFAR-10 | CIFAR-100 | Tiny ImageNet |
| --- | ---: | ---: | ---: |
| DeeperForward | 86.07 ± 0.07 | 53.52 ± 0.18 | 43.87 ± 0.71 |
| **SF (ours)** | **86.10 ± 0.23** | **59.58 ± 0.23** | **49.96 ± 0.85** |



## Installation

Recommended environment: Python 3.11 with PyTorch and torchvision.

```bash
conda create -n sf python=3.11
conda activate sf
python -m pip install -r requirements.txt
```

## Training

The released scripts correspond to the CIFAR workflow in the paper.

### Stage 1: LFR pretraining

```bash
bash scripts/run_pretrain_cifar10.sh
```

This produces the reconstruction checkpoint:

```text
artifacts/checkpoints/pretrained_recon_cifar10.pth
```

### Stage 2: SF training on CIFAR-10

```bash
bash scripts/run_train_sf_cifar10.sh
```

The default outputs are written to:

```text
runs/cifar10_sf_example/
```

including `training.log`, `accuracy.csv`, `checkpoint_best.pth`, `model.pth`, and
`layer_acc.csv`.

### CIFAR-100

For CIFAR-100 experiments, switch the task to `cifar100` and use the corresponding
reconstruction checkpoint in `train_sf.py`.

## Repository Structure

| Path | Description |
| --- | --- |
| `source/pretrain_reconstruction.py` | LFR pretraining entry point |
| `source/train_sf.py` | SF training entry point |
| `source/sf_release/models/` | SF model implementation |
| `source/sf_release/data/` | CIFAR dataloaders |
| `source/sf_release/utils/` | Checkpoint utilities |
| `configs/` | Example training configurations |
| `scripts/` | Convenience launch scripts |
| `tests/` | Lightweight unit tests |
