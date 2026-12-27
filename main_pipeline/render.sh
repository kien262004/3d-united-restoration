#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
ROOTDIR="${ROOTDIR:-.}"
EXPNAME="${EXPNAME:-bench_01}"
EVAL_DATASET="${EVAL_DATASET:-llff_render}"
EVAL_SCENE="${EVAL_SCENE:-still}"
FOLDER_NAME="${FOLDER_NAME:-render_video}"
CKPT_PATH="${CKPT_PATH:-}"

EXTRA_ARGS=()
if [[ -n "$CKPT_PATH" ]]; then
  EXTRA_ARGS+=(--ckpt_path "$CKPT_PATH")
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 -W ignore render_gsn.py \
  --config configs/transibr_bigger_full.txt \
  --rootdir "$ROOTDIR" \
  --expname "$EXPNAME" \
  --run_val \
  --eval_dataset "$EVAL_DATASET" \
  --eval_scenes "$EVAL_SCENE" \
  --llffhold 8 \
  --folder_name "$FOLDER_NAME" \
  --typeofmodel yesstrgth_dyndeg_emb_wgt_strenc \
  --viewtrans_depth 8 \
  --rendtrans_depth 8 \
  --render_stride 2 \
  --N_samples 64 \
  --chunk_size 4000 \
  "${EXTRA_ARGS[@]}" \
  "$@"
