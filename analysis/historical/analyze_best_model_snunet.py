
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
OUT_ROOT = ROOT / "BEST_MODEL_SNUNET_ANALYSIS"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

RELEASE_DIR = ROOT / "SNUNET_V3B_FULL100_RELEASE"

CLASS_LABELS = ["stable", "erosion", "deposition"]
VALID_CLASSES = [0, 1, 2]


def ensure_release_dir(path: Path) -> Path:
    if path.exists():
        return path
    zip_path = Path(str(path) + ".zip")
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(path.parent)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def find_best_checkpoint(release_dir: Path) -> Path:
    cands = sorted(release_dir.glob("best_rb_Score_selection_epoch_*.pth"))
    if not cands:
        raise FileNotFoundError(release_dir)
    return max(cands, key=lambda p: p.stat().st_mtime)


def find_config(release_dir: Path) -> Path:
    cands = [
        p for p in release_dir.glob("*.py")
        if p.name not in {"models.py", "v3_extensions.py", "__init__.py"}
    ]
    if not cands:
        raise FileNotFoundError(release_dir)
    cands = sorted(cands, key=lambda p: (0 if "v3" in p.stem.lower() else 1, len(p.name), p.name))
    return cands[0]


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
    return model, dataset


def predict_one(model, dataset, index: int):
    sample = dataset[index]
    batch = pseudo_collate([sample])
    processed = model.data_preprocessor(batch, training=False)

    inputs = processed["inputs"].to(next(model.parameters()).device)

    with torch.no_grad():
        preds = model.predict(inputs, processed["data_samples"])

    gt = processed["data_samples"][0].gt_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    pred = preds[0].pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.uint8)
    return gt, pred


def update_confmat(conf, gt, pred):
    valid = gt != 255
    gt = gt[valid]
    pred = pred[valid]

    for g in VALID_CLASSES:
        for p in VALID_CLASSES:
            conf[g, p] += np.sum((gt == g) & (pred == p))


def binary_change_f1(gt, pred):
    valid = gt != 255
    gt = gt[valid]
    pred = pred[valid]

    gt_change = (gt != 0).astype(np.uint8)
    pred_change = (pred != 0).astype(np.uint8)

    tp = np.sum((gt_change == 1) & (pred_change == 1))
    fp = np.sum((gt_change == 0) & (pred_change == 1))
    fn = np.sum((gt_change == 1) & (pred_change == 0))

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return f1


def plot_confusion(conf, out_counts, out_norm):
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(conf)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_LABELS)
    ax.set_yticklabels(CLASS_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title("SNUNet-CD confusion matrix (counts)")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(conf[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_counts, dpi=220, bbox_inches="tight")
    plt.close(fig)

    row_sum = conf.sum(axis=1, keepdims=True) + 1e-12
    conf_norm = conf / row_sum

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(conf_norm, vmin=0, vmax=1)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_LABELS)
    ax.set_yticklabels(CLASS_LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title("SNUNet-CD confusion matrix (row-normalized)")

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{conf_norm[i, j]:.2f}", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_norm, dpi=220, bbox_inches="tight")
    plt.close(fig)


def metrics_from_conf(conf):
    precision = []
    recall = []
    f1 = []

    for cls in VALID_CLASSES:
        tp = conf[cls, cls]
        fp = conf[:, cls].sum() - tp
        fn = conf[cls, :].sum() - tp

        p = tp / (tp + fp + 1e-12)
        r = tp / (tp + fn + 1e-12)
        f = 2 * p * r / (p + r + 1e-12)

        precision.append(p)
        recall.append(r)
        f1.append(f)

    return np.array(precision), np.array(recall), np.array(f1)


def main():
    RELEASE = ensure_release_dir(RELEASE_DIR)
    config_path = find_config(RELEASE)
    checkpoint_path = find_best_checkpoint(RELEASE)

    print("Config     :", config_path)
    print("Checkpoint :", checkpoint_path)

    splits = {
        "test_all": "splits/test.txt",
        "test_2024_2025": "splits/test_2024_2025.txt",
        "test_2025_2026": "splits/test_2025_2026.txt",
    }

    per_split_change_f1 = {}
    per_patch_f1 = {}
    conf_all = np.zeros((3, 3), dtype=np.int64)

    for split_name, ann_rel in splits.items():
        model, dataset = build_model_and_dataset(config_path, checkpoint_path, ann_rel)

        split_f1_list = []

        conf_split = np.zeros((3, 3), dtype=np.int64)

        for idx in range(len(dataset)):
            gt, pred = predict_one(model, dataset, idx)

            f1_patch = binary_change_f1(gt, pred)
            split_f1_list.append(float(f1_patch))

            update_confmat(conf_split, gt, pred)

            if split_name == "test_all":
                update_confmat(conf_all, gt, pred)

        per_patch_f1[split_name] = split_f1_list
        per_split_change_f1[split_name] = float(np.mean(split_f1_list))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # histogram patch-level F1 cho từng split
        plt.figure(figsize=(7, 4))
        plt.hist(split_f1_list, bins=20)
        plt.xlabel("Patch-level F1_change")
        plt.ylabel("Count")
        plt.title(f"SNUNet-CD patch-level F1_change distribution | {split_name}")
        plt.tight_layout()
        plt.savefig(OUT_ROOT / f"{split_name}_patch_f1_hist.png", dpi=220, bbox_inches="tight")
        plt.close()

        # metrics per split từ confusion
        p, r, f = metrics_from_conf(conf_split)

        x = np.arange(3)
        w = 0.25
        plt.figure(figsize=(8, 4))
        plt.bar(x - w, p, width=w, label="Precision")
        plt.bar(x, r, width=w, label="Recall")
        plt.bar(x + w, f, width=w, label="F1")
        plt.xticks(x, CLASS_LABELS)
        plt.ylim(0, 1.0)
        plt.ylabel("Score")
        plt.title(f"SNUNet-CD per-class metrics | {split_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_ROOT / f"{split_name}_per_class_metrics.png", dpi=220, bbox_inches="tight")
        plt.close()

    # confusion matrix test_all
    plot_confusion(
        conf_all,
        OUT_ROOT / "snunet_confusion_counts.png",
        OUT_ROOT / "snunet_confusion_normalized.png",
    )

    # so sánh mean patch-level F1_change giữa 2 cặp năm
    compare_names = ["test_2024_2025", "test_2025_2026"]
    values = [per_split_change_f1[k] for k in compare_names]

    plt.figure(figsize=(6, 4))
    plt.bar(compare_names, values)
    plt.ylim(0, 1.0)
    plt.ylabel("Mean patch-level F1_change")
    plt.title("SNUNet-CD robustness across temporal pairs")
    plt.tight_layout()
    plt.savefig(OUT_ROOT / "snunet_patch_f1_by_period.png", dpi=220, bbox_inches="tight")
    plt.close()

    print("[PASS] SNUNet analysis done.")
    print("Output:", OUT_ROOT)


if __name__ == "__main__":
    main()
