#!/usr/bin/env bash
set -euo pipefail

BUNDLE=/kaggle/input/<opencd-dataset>/RIVERBANK_OPENCD_REPRODUCIBILITY_FINAL
OPENCD=/kaggle/working/open-cd-v3
PY=/kaggle/working/miniforge3/envs/opencd310/bin/python
CONFIG=$OPENCD/projects/vmd_riverbank/configs/v3/riverbank_snunet_best_v5.py
WORK_DIR=/kaggle/working/riverbank_snunet_best_v5_full100

# Cài môi trường
bash "$BUNDLE/02_ENVIRONMENT/setup_kaggle_exact.sh"

# Huấn luyện
cd "$OPENCD"

"$PY" tools/train.py   "$CONFIG"   --work-dir "$WORK_DIR"

# Tìm best checkpoint
BEST_CKPT=$(find   "$WORK_DIR"   -name 'best_rb_Score_selection_epoch_*.pth'   | head -n 1)

# Test overall
"$PY" tools/test.py   "$CONFIG"   "$BEST_CKPT"   --work-dir   /kaggle/working/riverbank_snunet_best_v5_tests/overall   --cfg-options   test_dataloader.dataset.data_root=/kaggle/working/VMD-RiverBank-OpenCD-V3   test_dataloader.dataset.ann_file=splits/test.txt   test_dataloader.batch_size=1   test_dataloader.num_workers=2
