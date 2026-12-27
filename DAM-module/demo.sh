#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
MODEL_NAME="${MODEL_NAME:-sfnet}"
NUM_CLASSES="${NUM_CLASSES:-6}"
DATA_FOLDER="${DATA_FOLDER:-../datasets/blur/images}"
CKPT_PATH="${CKPT_PATH:-./save/Linear/Linear_path_${MODEL_NAME}_lr_0.1/last.pth}"

echo "=========================================================="
echo " Starting DAM Classifier Demo"
echo " Model:       $MODEL_NAME"
echo " Data folder: $DATA_FOLDER"
echo " Checkpoint:  $CKPT_PATH"
echo "=========================================================="

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 demo_class.py \
  --model "$MODEL_NAME" \
  --n_cls "$NUM_CLASSES" \
  --data_folder "$DATA_FOLDER" \
  --ckpt "$CKPT_PATH" \
  --batch_size 8 \
  "$@"

echo "=========================================================="
echo " Inference Completed!"
echo "=========================================================="