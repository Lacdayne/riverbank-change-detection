
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

from mmengine import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint

import opencd
import riverbank_opencd
from opencd.registry import DATASETS, MODELS

ROOT = Path("/kaggle/working")
DATA_ROOT = ROOT / "VMD-RiverBank-OpenCD-V3"
OUT_ROOT = ROOT / "QUALITATIVE_ALL_MODELS"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ========= CHỈNH TẠI ĐÂY NẾU CẦN =========
EXPORT_ALL_TEST = False

SELECTED_INDICES = {
    "test_2024_2025.txt": [0, 25, 50, 75, 100, 125],
    "test_2025_2026.txt": [0, 25, 50, 75, 100, 125],
}

MODEL_RELEASES = {
    "BIT": ROOT / "BIT_V3B_FULL100_RELEASE",
    "FC-EF": ROOT / "FC_EF_V3B_FULL100_RELEASE",
    "FC-Siam-Diff": ROOT / "FC_SIAM_DIFF_V3B_FULL100_RELEASE",
    "SNUNet-CD": ROOT / "SNUNET_V3B_FULL100_RELEASE",
    "ChangeFormer": ROOT / "CHANGEFORMER_MIT_B0_V3B_FULL100_RELEASE",
    "TinyCD-MS3": ROOT / "TINYCD_MS3_V3B_FULL100_RELEASE",
}

PALETTE = {
    0: np.array([160, 160, 160], dtype=np.uint8),   # stable
    1: np.array([220,  60,  60], dtype=np.uint8),   # erosion
    2: np.array([ 70, 120, 240], dtype=np.uint8),   # deposition
    255: np.array([255, 255, 255], dtype=np.uint8), # ignore
}

CLASS_NAMES = {
    0: "stable",
    1: "erosion",
    2: "deposition",
    255: "ignore",
}


def ensure_release_dir(path: Path) -> Path:
    if path.exists():
        return path
    zip_path = Path(str(path) + ".zip")
    if zip_path.exists():
        print(f"[INFO] Extracting {zip_path.name}")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(path.parent)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def find_best_checkpoint(release_dir: Path) -> Path:
    candidates = sorted(release_dir.glob("best_rb_Score_selection_epoch_*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No best checkpoint in {release_dir}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def find_config(release_dir: Path) -> Path:
    candidates = [
        p for p in release_dir.glob("*.py")
        if p.name not in {"models.py", "v3_extensions.py", "__init__.py"}
    ]
    if not candidates:
        raise FileNotFoundError(f"No config .py in {release_dir}")
    candidates = sorted(
        candidates,
        key=lambda p: (
            0 if "v3" in p.stem.lower() else 1,
            len(p.name),
            p.name,
        )
    )
    return candidates[0]


def read_patch_ids(split_file_name: str):
    split_path = DATA_ROOT / "splits" / split_file_name
    lines = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return lines


def stretch_rgb(rgb_hwc: np.ndarray) -> np.ndarray:
    rgb = rgb_hwc.astype(np.float32)
    lo = np.percentile(rgb, 2, axis=(0, 1), keepdims=True)
    hi = np.percentile(rgb, 98, axis=(0, 1), keepdims=True)
    rgb = (rgb - lo) / (hi - lo + 1e-6)
    rgb = np.clip(rgb, 0, 1)
    return rgb


def s2_to_rgb(x_chw: np.ndarray) -> np.ndarray:
    # Giả định 5 band theo kiểu [B, G, R, NIR, SWIR].
    # Nếu band order của bạn khác, đổi index ở đây.
    if x_chw.shape[0] >= 3:
        rgb = np.stack([x_chw[2], x_chw[1], x_chw[0]], axis=-1)
    else:
        rgb = np.repeat(x_chw[0][..., None], 3, axis=-1)
    return stretch_rgb(rgb)


def mask_to_color(mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for value, color in PALETTE.items():
        out[mask == value] = color
    return out


def build_model_and_dataset(config_path: Path, checkpoint_path: Path, ann_file_rel: str):
    cfg = Config.fromfile(str(config_path))
    cfg.test_dataloader.dataset.ann_file = ann_file_rel

    init_default_scope("opencd")

    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    return model, dataset, device


def predict_one(model, dataset, index: int):
    sample = dataset[index]
    batch = pseudo_collate([sample])
    processed = model.data_preprocessor(batch, training=False)

    inputs = processed["inputs"].to(next(model.parameters()).device)

    with torch.no_grad():
        preds = model.predict(inputs, processed["data_samples"])

    x = processed["inputs"][0].detach().cpu().numpy()
    gt = processed["data_samples"][0].gt_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    pred = preds[0].pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)

    a = x[:5]
    b = x[5:10]
    return a, b, gt, pred


def save_single_model_panel(out_path: Path, model_name: str, split_name: str, patch_id: str,
                            a, b, gt, pred):
    rgb_a = s2_to_rgb(a)
    rgb_b = s2_to_rgb(b)
    gt_rgb = mask_to_color(gt)
    pred_rgb = mask_to_color(pred)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(rgb_a)
    axes[0].set_title("A")
    axes[0].axis("off")

    axes[1].imshow(rgb_b)
    axes[1].set_title("B")
    axes[1].axis("off")

    axes[2].imshow(gt_rgb)
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")

    axes[3].imshow(pred_rgb)
    axes[3].set_title("Prediction")
    axes[3].axis("off")

    fig.suptitle(f"{model_name} | {split_name} | {patch_id}", fontsize=12)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_comparison_panel(out_path: Path, split_name: str, patch_id: str, shared_a, shared_b, shared_gt, pred_dict):
    model_names = list(pred_dict.keys())

    ncols = 3 + len(model_names)
    fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 4))

    axes[0].imshow(s2_to_rgb(shared_a))
    axes[0].set_title("A")
    axes[0].axis("off")

    axes[1].imshow(s2_to_rgb(shared_b))
    axes[1].set_title("B")
    axes[1].axis("off")

    axes[2].imshow(mask_to_color(shared_gt))
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")

    for col, model_name in enumerate(model_names, start=3):
        axes[col].imshow(mask_to_color(pred_dict[model_name]))
        axes[col].set_title(model_name)
        axes[col].axis("off")

    fig.suptitle(f"All-model comparison | {split_name} | {patch_id}", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    cache = {}

    for model_name, release_dir in MODEL_RELEASES.items():
        release_dir = ensure_release_dir(release_dir)
        config_path = find_config(release_dir)
        checkpoint_path = find_best_checkpoint(release_dir)

        print("=" * 80)
        print("[MODEL]", model_name)
        print("Config      :", config_path.name)
        print("Checkpoint  :", checkpoint_path.name)

        for split_file_name in SELECTED_INDICES.keys():
            patch_ids = read_patch_ids(split_file_name)
            ann_file_rel = f"splits/{split_file_name}"

            model, dataset, device = build_model_and_dataset(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                ann_file_rel=ann_file_rel,
            )

            if EXPORT_ALL_TEST:
                indices = list(range(len(dataset)))
            else:
                indices = [i for i in SELECTED_INDICES[split_file_name] if i < len(dataset)]

            model_out_dir = OUT_ROOT / split_file_name.replace(".txt", "") / model_name
            model_out_dir.mkdir(parents=True, exist_ok=True)

            for idx in indices:
                patch_id = patch_ids[idx] if idx < len(patch_ids) else f"idx_{idx:03d}"
                a, b, gt, pred = predict_one(model, dataset, idx)

                cache[(split_file_name, idx, model_name)] = {
                    "a": a,
                    "b": b,
                    "gt": gt,
                    "pred": pred,
                    "patch_id": patch_id,
                }

                out_path = model_out_dir / f"{idx:03d}_{patch_id}.png"
                save_single_model_panel(
                    out_path=out_path,
                    model_name=model_name,
                    split_name=split_file_name.replace(".txt", ""),
                    patch_id=patch_id,
                    a=a,
                    b=b,
                    gt=gt,
                    pred=pred,
                )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # tạo bảng so sánh nhiều mô hình trên cùng sample
    for split_file_name in SELECTED_INDICES.keys():
        if EXPORT_ALL_TEST:
            indices = range(len(read_patch_ids(split_file_name)))
        else:
            indices = SELECTED_INDICES[split_file_name]

        comp_dir = OUT_ROOT / split_file_name.replace(".txt", "") / "_comparison_all_models"
        comp_dir.mkdir(parents=True, exist_ok=True)

        for idx in indices:
            first_key = (split_file_name, idx, list(MODEL_RELEASES.keys())[0])
            if first_key not in cache:
                continue

            shared = cache[first_key]
            patch_id = shared["patch_id"]
            pred_dict = {}

            ok = True
            for model_name in MODEL_RELEASES.keys():
                key = (split_file_name, idx, model_name)
                if key not in cache:
                    ok = False
                    break
                pred_dict[model_name] = cache[key]["pred"]

            if not ok:
                continue

            out_path = comp_dir / f"{idx:03d}_{patch_id}_comparison.png"
            save_comparison_panel(
                out_path=out_path,
                split_name=split_file_name.replace(".txt", ""),
                patch_id=patch_id,
                shared_a=shared["a"],
                shared_b=shared["b"],
                shared_gt=shared["gt"],
                pred_dict=pred_dict,
            )

    print("\n[PASS] Xuất qualitative hoàn tất.")
    print("Output:", OUT_ROOT)


if __name__ == "__main__":
    main()
