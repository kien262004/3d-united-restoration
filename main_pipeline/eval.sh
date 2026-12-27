#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
ROOTDIR="${ROOTDIR:-.}"
EXPNAME="${EXPNAME:-bench_01}"
EVAL_DATASET="${EVAL_DATASET:-scene_test}"
FOLDER_NAME="${FOLDER_NAME:-output_scene}"
DEGRAD_MODEL="${DEGRAD_MODEL:-sfnet}"
DEGRAD_CKPT="${DEGRAD_CKPT:-sfnet_new_linear.pth}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 -W ignore eval_transibr.py \
  --config configs/transibr_bigger_full.txt \
  --rootdir "$ROOTDIR" \
  --expname "$EXPNAME" \
  --degrad_model "$DEGRAD_MODEL" \
  --degrad_ckpt "$DEGRAD_CKPT" \
  --run_val \
  --eval_dataset "$EVAL_DATASET" \
  --typeofmodel yesstrgth_dyndeg_emb_wgt_strenc \
  --viewtrans_depth 8 \
  --rendtrans_depth 8 \
  --N_samples 64 \
  --chunk_size 2000 \
  --folder_name "$FOLDER_NAME" \
  "$@"