#!/usr/bin/env bash
set -euo pipefail
PYTHON="${PYTHON:-/kaggle/working/miniforge3/envs/opencd310/bin/python}"
OPENCD_DIR="${OPENCD_DIR:-/kaggle/working/open-cd-v3}"
DATA_ROOT="${DATA_ROOT:-/kaggle/working/VMD-RiverBank-OpenCD-V3}"
RUN_ROOT="${RUN_ROOT:-/kaggle/working/riverbank_full100_runs}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen PYTHONPATH="${OPENCD_DIR}:${PYTHONPATH:-}"
mkdir -p "${RUN_ROOT}"
declare -A CFG=(
 [bit]=bit_v3b_precision_balanced.py
 [fc_ef]=fc_ef_v3b_precision_balanced.py
 [fc_siam_diff]=fc_siam_diff_v3b_precision_balanced.py
 [snunet]=snunet_v3b_precision_balanced.py
 [changeformer]=changeformer_mit_b0_v3b_precision_balanced.py
 [tinycd]=tinycd_ms3_v3b_precision_balanced.py
)
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then MODELS=(bit fc_ef fc_siam_diff snunet changeformer tinycd); fi
cd "${OPENCD_DIR}"
for key in "${MODELS[@]}"; do
  cfg="${CFG[$key]:-}"; [ -n "$cfg" ] || { echo "Unknown model: $key"; exit 2; }
  [ ! -e "${RUN_ROOT}/${key}" ] || { echo "Refusing to replace ${RUN_ROOT}/${key}"; exit 2; }
  echo "===== TRAIN $key / 100 epochs ====="
  "${PYTHON}" tools/train.py "projects/vmd_riverbank/configs/v3/${cfg}" --work-dir "${RUN_ROOT}/${key}" --cfg-options "train_dataloader.dataset.data_root=${DATA_ROOT}" "val_dataloader.dataset.data_root=${DATA_ROOT}" "test_dataloader.dataset.data_root=${DATA_ROOT}"
done
