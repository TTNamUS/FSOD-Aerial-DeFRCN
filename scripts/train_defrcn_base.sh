#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/train_defrcn_base.sh configs/defrcn_visdrone_base.yaml outputs/base

CFG=${1:-configs/defrcn_visdrone_base.yaml}
OUT=${2:-outputs/base}
NUM_GPUS=${NUM_GPUS:-1}

PY=${PYTHON:-python}
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

echo "[INFO] Base training with $CFG -> $OUT"

$PY third_party/DeFRCN/main.py \
  --num-gpus $NUM_GPUS \
  --config-file "$CFG" \
  --opts \
  OUTPUT_DIR "$OUT" \
  DATASETS.TRAIN "('visdrone_train_mini',)" \
  DATASETS.TEST "('visdrone_val_mini',)" \
  MODEL.ROI_HEADS.NUM_CLASSES 4
