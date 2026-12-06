#!/usr/bin/env bash
set -euo pipefail

data_root="${1:?Usage: $0 <data_root>}"

for group in BF BM WF WM; do
  bash scripts/train_mu3d.sh "${group}" "${data_root}"
done

