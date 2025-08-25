# FSOD-Aerial-DeFRCN: A Reproducible Few-Shot Object Detection Demo For Aerial Images

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch 1.12.1](https://img.shields.io/badge/PyTorch-1.12.1-ee4c2c.svg)
![Detectron2 0.6](https://img.shields.io/badge/Detectron2-0.6-blueviolet.svg)

This repository provides a complete, reproducible pipeline for Few-Shot Object Detection (FSOD) on aerial imagery using [DeFRCN](https://github.com/er-muyue/DeFRCN). It demonstrates how to prepare a miniature version of the VisDrone or DIOR datasets, generate deterministic few-shot splits, run a full base-training and novel-class fine-tuning workflow, and automatically generate a technical report with metrics and visualizations.

The entire process is designed to run efficiently on a single consumer-grade GPU.

---

## Key Features

*   **FSOD Pipeline:** From data preparation to evaluation and reporting.
*   **Aerial Imagery Focus:** Tailored for VisDrone (preferred) and DIOR datasets.
*   **Reproducible & Deterministic:** Uses a fixed random seed (`42`) for data sampling and k-shot splits.
*   **Single-GPU Friendly:** Optimized with short schedules and small data subsets to run in a few hours.
*   **Automated Reporting:** Generates a markdown report with COCO metrics (AP/AP50) and result images.
*   **Configurable:** Easily customize datasets, class splits (base/novel), and shot counts via CLI.

## Getting Started

### 1. Prerequisites
*   Linux (or WSL2 on Windows)
*   NVIDIA GPU with CUDA 11.3+
*   Conda or Python 3.8 `venv`
*   Git

### 2. Setup
Clone the repository and run the setup script. This will create the environment, install dependencies, and initialize the `DeFRCN` submodule.
```bash
git clone https://github.com/TTNamUS/FSOD-Aerial-DeFRCN.git
cd FSOD-Aerial-DeFRCN
bash scripts/setup.sh
```

### 3. Data Preparation
#### VisDrone (preferred):

Manual download (if needed):
  - Make root: `mkdir -p datasets/visdrone && cd datasets/visdrone`
  - Train zip: [VisDrone2019-DET-train](https://drive.google.com/file/d/1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn/view)
  - Val zip:   [VisDrone2019-DET-val](https://drive.google.com/file/d/1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59/view)
  - Unzip to get `VisDrone2019-DET-{train,val}/{images,annotations}` and run the command above.

Download the VisDrone dataset and run the preparation script. This creates a small COCO-formatted subset. 
```bash
# Run the preparation script for VisDrone
python scripts/prepare_visdrone.py \
  --root ${DATA_ROOT:-datasets/visdrone} \
  --classes car pedestrian bicycle bus \
  --max-train 150 --max-val 50 --seed 42
```

### 4. Run the Full Pipeline
The following commands will generate the few-shot splits, run base pre-training, fine-tune for each K-shot setting, and finally evaluate all models to produce a report.
```bash
# 1. Generate K-shot splits (K=1, 5, 10)
python scripts/make_k_shot.py \
  --dataset visdrone_coco \
  --novel bicycle pedestrian \
  --base car bus \
  --shots 1 5 10 --seed 42

# 2. Run base model pre-training
bash scripts/train_defrcn_base.sh

# 3. Run few-shot fine-tuning for each K
for K in 1 5 10; do
  bash scripts/finetune_defrcn_kshot.sh \
    configs/defrcn_visdrone_fewshot.yaml \
    outputs/base/model_final.pth \
    outputs \
    $K
done

# 4. Evaluate all checkpoints and generate the report
python scripts/eval_and_vis.py \
  --exp-root outputs \
  --report reports/technical_report.md
```

### 5. Check the Results
Your results are now available!
*   **Metrics:** `outputs/metrics.csv`
*   **Visualizations:** `outputs/vis/`
*   **Full Report:** `reports/technical_report.md`
*   **Checkpoints:** `outputs/base/` and `outputs/kshot_K*/`


## Customization
This project is designed to be easily configurable:
*   **Dataset:** Change classes, image counts, and the base/novel split using CLI arguments in `scripts/prepare_*.py` and `scripts/make_k_shot.py`.
*   **Training:** Adjust hyperparameters like learning rate, batch size, and iterations in the `.yaml` files inside the `configs/` directory.
*   **Model:** The model architecture (e.g., backbone depth) can be modified in the configs.

## Troubleshooting
*   **CUDA/Version Mismatch:** Ensure your installed PyTorch and Detectron2 versions are compatible with your NVIDIA driver and CUDA toolkit. The provided `setup.sh` targets CUDA 11.3.
*   **Out of Memory (OOM):** If you encounter OOM errors, try reducing `SOLVER.IMS_PER_BATCH` in the active `.yaml` config file.
*   **Path Errors:** Ensure the dataset exists at the path specified by the `--root` argument or the `DATA_ROOT` environment variable.

## References
- DeFRCN: https://github.com/er-muyue/DeFRCN
- Detectron2: https://github.com/facebookresearch/detectron2
- VisDrone: https://github.com/VisDrone/VisDrone-Dataset
- DIOR: http://www.escience.cn/people/gongcheng/DIOR.html