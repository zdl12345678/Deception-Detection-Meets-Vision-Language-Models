#!/usr/bin/env bash
set -euo pipefail

checkpoint="${1:?Usage: $0 <checkpoint> <validation_list> <data_root>}"
validation_list="${2:?Usage: $0 <checkpoint> <validation_list> <data_root>}"
data_root="${3:?Usage: $0 <checkpoint> <validation_list> <data_root>}"

python training/train.py \
  --eval_only \
  --checkpoint_path "${checkpoint}" \
  --backbone_path pretrained/clip_pretrained.pth \
  --val_list_path "${validation_list}" \
  --data_root "${data_root}" \
  --num_frames 8 \
  --tsn_sampling \
  --mean 0.48145466 0.4578275 0.40821073 \
  --std 0.26862954 0.26130258 0.27577711

