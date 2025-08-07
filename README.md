# Neural Space‑Time Modeling (NSTM) for Motion‑Corrected MRI

A self-supervised framework for motion-corrected MRI reconstruction that jointly learns image content and nonrigid motion fields directly from k-space — without prior data, calibration, or pretraining.

```bibtex
@inproceedings{nstm_moco_2025,
  title     = {Neural Space-Time Modeling for Motion-Corrected MR Reconstruction},
  author    = {Aizada Nurdinova and Wenqi Huang and Daniel Abraham and Jaehyeok Bae and Yimeng Lin and Kawin Setsompop and Brian Hargreaves},
  booktitle = {Proceedings of the 28th International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
  year      = {2025}
}
```

---

## Overview

NSTM addresses motion artifacts in long MRI acquisitions by modeling both temporal image contrast and deformation fields as coordinate-based neural functions (INRs). It reconstructs dynamic images optimizing directly from raw k-space.

---

## Repository Structure

```
nstm/
├── configs/         # YAML config files
├── data/            # Example motion-corrupted brain MRF data
├── env/             # Conda environment setup
├── scripts/         # Jupyter notebooks
├── src/             # INR models, motion/image networks, data loading, and training
├── main.py          # Training & inference
└── README.md
```

---

## Getting Started

### 1. Environment Setup

```bash
cd env/
conda env create -f moco.yml
conda activate moco
```

Install tinycudann manually:
```bash
pip install git+https://github.com/NVlabs/tiny-cuda-nn.git
```

### 2. Prepare Data

Follow the data format in `src/dataset_loader.py` or adapt it to your dataset. A toy brain MRF dataset is included under `data/`.

### 3. Configure

Edit or create your `.yml` files under `configs/`.

### 4. Train

```bash
python main.py --config configs/config.yaml --model_config configs/model_config.yaml
```

Or explore interactively with `scripts/train.ipynb`.

---
nurdaiza@stanford.edu, August 2025 