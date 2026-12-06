#!/usr/bin/env bash
set -euo pipefail

fold="${1:?Usage: $0 <fold: 1|2|3> <data_root>}"
data_root="${2:?Usage: $0 <fold: 1|2|3> <data_root>}"

python training/train.py \
  --checkpoint_dir "checkpoints/dolos/fold${fold}" \
  --backbone_path pretrained/clip_pretrained.pth \
  --train_list_path "annotations/DOLOS_train_v${fold}.txt" \
  --val_list_path "annotations/DOLOS_test_v${fold}.txt" \
  --data_root "${data_root}" \
  --epochs 100 \
  --lr 1e-4 \
  --batch_size 16 \
  --num_frames 8 \
  --tsn_sampling \
  --auto_augment rand-m7-n4-mstd0.5-inc1 \
  --mean 0.48145466 0.4578275 0.40821073 \
  --std 0.26862954 0.26130258 0.27577711 \
  --num_workers 6

