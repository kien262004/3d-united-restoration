#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
MODEL_NAME="${MODEL_NAME:-sfnet}"
DATA_FOLDER="${DATA_FOLDER:-../datasets/train}"
VAL_FOLDER="${VAL_FOLDER:-../datasets/small_val}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 main_supcon_new.py \
  --batch_size 64 \
  --learning_rate 0.001 \
  --temp 0.1 \
  --cosine \
  --num_workers 4 \
  --epochs 100 \
  --lr_decay_epochs "50,80,90,95" \
  --dataset path \
  --data_folder "$DATA_FOLDER" \
  --val_folder "$VAL_FOLDER" \
  --mean "(0.4914, 0.4822, 0.4465)" \
  --std "(0.2675, 0.2565, 0.2761)" \
  --method SupCon \
  --print_freq 10 \
  --save_freq 5 \
  --model "$MODEL_NAME" \
  --size 112 \
  "$@"
