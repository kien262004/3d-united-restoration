#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
ROOTDIR="${ROOTDIR:-.}"
EXPNAME="${EXPNAME:-finetune_defocus}"
FT_CORRUP="${FT_CORRUP:-defocus}"
DEGRAD_MODEL="${DEGRAD_MODEL:-sfnet}"
DEGRAD_CKPT="${DEGRAD_CKPT:-sfnet_new_linear.pth}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 -W ignore finetune.py \
  --config configs/transibr_bigger_full_finetune.txt \
  --rootdir "$ROOTDIR" \
  --expname "$EXPNAME" \
  --degrad_model "$DEGRAD_MODEL" \
  --degrad_ckpt "$DEGRAD_CKPT" \
  --n_iters 50000 \
  --i_img 10000 \
  --N_rand 324 \
  --i_weights 1000 \
  --finetune \
  --ft_corrup "$FT_CORRUP" \
  --typeofmodel yesstrgth_dyndeg_emb_wgt_strenc \
  --viewtrans_depth 8 \
  --rendtrans_depth 8 \
  --train_dataset llff_test_dyn \
  --eval_dataset llff_test_dyn \
  "$@"
