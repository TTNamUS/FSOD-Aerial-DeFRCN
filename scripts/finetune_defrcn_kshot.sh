#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/finetune_defrcn_kshot.sh configs/defrcn_visdrone_fewshot.yaml outputs/base/model_final.pth outputs 5

CFG=${1:-configs/defrcn_visdrone_fewshot.yaml}
BASE_WEIGHTS=${2:-outputs/base/model_final.pth}
OUT_ROOT=${3:-outputs}
K=${4:-5}
NUM_GPUS=${NUM_GPUS:-1}

PY=${PYTHON:-python}
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

OUT_DIR="$OUT_ROOT/kshot_K${K}"
DS_NAME="visdrone_train_mini_kshot_K${K}"

echo "[INFO] Few-shot fine-tune K=$K with $CFG -> $OUT_DIR"

$PY third_party/DeFRCN/main.py \
  --num-gpus $NUM_GPUS \
  --config-file "$CFG" \
  --opts \
  OUTPUT_DIR "$OUT_DIR" \
  DATASETS.TRAIN "('${DS_NAME}',)" \
  DATASETS.TEST "('visdrone_val_mini',)" \
  MODEL.WEIGHTS "$BASE_WEIGHTS" \
  MODEL.ROI_HEADS.NUM_CLASSES 4
