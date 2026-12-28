#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
MODEL_NAME="${MODEL_NAME:-sfnet}"
CKPT_PATH="${CKPT_PATH:-./save/SupCon/path_models/ckpt_epoch_20.pth}"
DATA_FOLDER="${DATA_FOLDER:-../datasets/Output_Dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-./visualize}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 infer.py \
  --dataset path \
  --ckpt "$CKPT_PATH" \
  --data_folder "$DATA_FOLDER" \
  --output_dir "$OUTPUT_DIR" \
  --model "$MODEL_NAME" \
  "$@"