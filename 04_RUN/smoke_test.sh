#!/usr/bin/env bash
set -euo pipefail
BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/kaggle/working/miniforge3/envs/opencd310/bin/python}"
OPENCD_DIR="${OPENCD_DIR:-/kaggle/working/open-cd-v3}"
DATA_ROOT="${DATA_ROOT:-/kaggle/working/VMD-RiverBank-OpenCD-V3}"
SMOKE_ROOT="${SMOKE_ROOT:-/kaggle/working/riverbank_smoke_bit}"
[ ! -e "${SMOKE_ROOT}" ] || { echo "Choose a fresh SMOKE_ROOT"; exit 2; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen PYTHONPATH="${OPENCD_DIR}:${PYTHONPATH:-}"
head -n 192 "${DATA_ROOT}/splits/train_v3_balanced.txt" > "${DATA_ROOT}/splits/train_v3_smoke.txt"
cd "${OPENCD_DIR}"
"${PYTHON}" tools/train.py projects/vmd_riverbank/configs/v3/bit_v3b_precision_balanced.py \
  --work-dir "${SMOKE_ROOT}" \
  --cfg-options "train_dataloader.dataset.data_root=${DATA_ROOT}" "val_dataloader.dataset.data_root=${DATA_ROOT}" "test_dataloader.dataset.data_root=${DATA_ROOT}" train_dataloader.dataset.ann_file=splits/train_v3_smoke.txt train_cfg.max_epochs=1 train_cfg.val_interval=1 default_hooks.checkpoint.max_keep_ckpts=1
