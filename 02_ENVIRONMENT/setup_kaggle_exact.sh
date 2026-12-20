#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MINIFORGE_DIR="${MINIFORGE_DIR:-/kaggle/working/miniforge3}"
ENV_NAME="${ENV_NAME:-opencd310}"
OPENCD_DIR="${OPENCD_DIR:-/kaggle/working/open-cd-v3}"
OPENCD_REF="${OPENCD_REF:-v1.1.0}"
INSTALLER="/kaggle/working/Miniforge3-Linux-x86_64.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen
export PYTHONNOUSERSITE=1

if [ -e "${OPENCD_DIR}" ] || [ -L "${OPENCD_DIR}" ]; then
  echo "Refusing to replace existing checkout: ${OPENCD_DIR}. Use a fresh Kaggle session or a new OPENCD_DIR." >&2
  exit 2
fi

if [ ! -x "${MINIFORGE_DIR}/bin/conda" ]; then
  if [ ! -f "${INSTALLER}" ]; then
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O "${INSTALLER}"
  fi
  bash "${INSTALLER}" -b -p "${MINIFORGE_DIR}"
fi

source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -n "${ENV_NAME}" python=3.10.20 pip -y
fi
conda activate "${ENV_NAME}"
PYTHON="${MINIFORGE_DIR}/envs/${ENV_NAME}/bin/python"

"${PYTHON}" -m pip install --upgrade pip==24.3.1 setuptools==69.5.1 wheel==0.43.0
"${PYTHON}" -m pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 torchaudio==2.1.2+cu118 --index-url https://download.pytorch.org/whl/cu118
"${PYTHON}" -m pip install numpy==1.26.4 scipy==1.12.0 pandas==2.2.3 rasterio==1.3.11 matplotlib==3.10.9 pillow tqdm ftfy regex openmim==0.3.9
"${PYTHON}" -m pip install mmengine==0.10.1
"${MINIFORGE_DIR}/envs/${ENV_NAME}/bin/mim" install "mmcv==2.1.0"
"${PYTHON}" -m pip install mmpretrain==1.1.1 mmsegmentation==1.2.2 mmdet==3.2.0

git clone --depth 1 --branch "${OPENCD_REF}" https://github.com/likyoo/open-cd.git "${OPENCD_DIR}"
cd "${OPENCD_DIR}"
"${PYTHON}" -m pip install -e .

"${PYTHON}" "${BUNDLE_ROOT}/01_FINAL_SOURCE/tools/patch_opencd_runtime.py" "${OPENCD_DIR}"
"${PYTHON}" "${BUNDLE_ROOT}/01_FINAL_SOURCE/tools/install_overlay.py" "${OPENCD_DIR}" --bundle-root "${BUNDLE_ROOT}/01_FINAL_SOURCE"

# Re-lock packages that can be changed by OpenMMLab dependencies.
"${PYTHON}" -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python || true
"${PYTHON}" -m pip install --force-reinstall --no-cache-dir numpy==1.26.4 scipy==1.12.0
"${PYTHON}" -m pip install --no-cache-dir --no-deps opencv-python==4.10.0.84

export PYTHONPATH="${OPENCD_DIR}:${PYTHONPATH:-}"
"${PYTHON}" "${BUNDLE_ROOT}/02_ENVIRONMENT/verify_environment.py" --open-cd-dir "${OPENCD_DIR}"
"${PYTHON}" -m pip freeze > "${OPENCD_DIR}/projects/vmd_riverbank/PIP_FREEZE_ACTUAL.txt"

git rev-parse HEAD > "${OPENCD_DIR}/projects/vmd_riverbank/OPENCD_COMMIT.txt"
echo "[PASS] Environment ready"
echo "Python: ${PYTHON}"
echo "Open-CD: ${OPENCD_DIR}"
