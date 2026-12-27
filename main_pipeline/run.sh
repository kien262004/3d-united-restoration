#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${GPU_ID:-0}"
ROOTDIR="${ROOTDIR:-.}"
EXPNAME="${EXPNAME:-bench_01}"
DEGRAD_MODEL="${DEGRAD_MODEL:-sfnet}"
DEGRAD_CKPT="${DEGRAD_CKPT:-sfnet_new_linear.pth}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python3 -W ignore train.py \
  --config configs/transibr_bigger_full.txt \
  --rootdir "$ROOTDIR" \
  --expname "$EXPNAME" \
  --degrad_model "$DEGRAD_MODEL" \
  --degrad_ckpt "$DEGRAD_CKPT" \
  --n_iters 300000 \
  --N_rand 324 \
  --i_img 10000 \
  --i_weights 10000 \
  --typeofmodel yesstrgth_dyndeg_emb_wgt_strenc \
  --pretrained_allweights \
  --viewtrans_depth 8 \
  --rendtrans_depth 8 \
  --ft_corrup gen \
  --train_dataset llff_dyn+ibrnet_collected_dyn \
  --eval_dataset aleth_nerf \
  --sample_mode center \
  --N_samples 64 \
  --eval_scenes bike \
  "$@"
