#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
MODEL_NAME="${MODEL_NAME:-sfnet}"
NUM_CLASSES="${NUM_CLASSES:-6}"
SUPCON_CKPT="${SUPCON_CKPT:-./save/SupCon/path_models/ckpt_epoch_20.pth}"
DATA_DIR="${DATA_DIR:-../datasets}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-../datasets/Output_Dataset}"
LINEAR_CKPT="${LINEAR_CKPT:-./save/Linear/Linear_path_${MODEL_NAME}_lr_0.1/last.pth}"
SAVE_DIR="${SAVE_DIR:-./eval_results}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 main_classifier.py \
  --model "$MODEL_NAME" \
  --dataset path \
  --data_folder "$DATA_DIR" \
  --ckpt "$SUPCON_CKPT" \
  --n_cls "$NUM_CLASSES" \
  --batch_size 64 \
  --learning_rate 0.1 \
  --weight_decay 1e-4 \
  --epochs 2 \
  --print_freq 5

echo "=================================================="
echo "==> Running classifier inference & evaluation..."
echo "=================================================="

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 infer_classifier.py \
  --model "$MODEL_NAME" \
  --data_folder "$EVAL_DATA_DIR" \
  --n_cls "$NUM_CLASSES" \
  --ckpt "$LINEAR_CKPT" \
  --batch_size 64 \
  --save_dir "$SAVE_DIR"

echo "=================================================="
echo "==> Done! Evaluation outputs saved to: $SAVE_DIR"
echo "=================================================="