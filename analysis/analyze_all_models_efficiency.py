from __future__ import annotations

import shutil
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mmengine import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint

import opencd
import riverbank_opencd

from opencd.registry import DATASETS, MODELS


ROOT = Path(os.environ["RB_RELEASE_ROOT"])

OPENCD_DIR = Path(os.environ["RB_OPENCD_DIR"])

DATA_ROOT = Path(os.environ["RB_DATA_ROOT"])

OUTPUT_ROOT = Path(os.environ["RB_OUTPUT_ROOT"])

if OUTPUT_ROOT.exists():
    raise FileExistsError(OUTPUT_ROOT)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


MODEL_SPECS = {
    "BIT": {
        "release": (
            ROOT
            / "BIT_V3B_FULL100_RELEASE"
        ),
        "config": (
            "bit_v3b_precision_balanced.py"
        ),
        "score": 0.5937,
    },
    "FC-EF": {
        "release": (
            ROOT
            / "FC_EF_V3B_FULL100_RELEASE"
        ),
        "config": (
            "fc_ef_v3b_precision_balanced.py"
        ),
        "score": 0.5219,
    },
    "FC-Siam-Diff": {
        "release": (
            ROOT
            / "FC_SIAM_DIFF_V3B_FULL100_RELEASE"
        ),
        "config": (
            "fc_siam_diff_v3b_precision_balanced.py"
        ),
        "score": 0.4807,
    },
    "SNUNet-CD": {
        "release": (
            ROOT
            / "SNUNET_V3B_FULL100_RELEASE"
        ),
        "config": (
            "snunet_v3b_precision_balanced.py"
        ),
        "score": 0.7663,
    },
    "ChangeFormer": {
        "release": (
            ROOT
            / "CHANGEFORMER_MIT_B0_V3B_FULL100_RELEASE"
        ),
        "config": (
            "changeformer_mit_b0_v3b_precision_balanced.py"
        ),
        "score": 0.6311,
    },
    "TinyCD-MS3": {
        "release": (
            ROOT
            / "TINYCD_MS3_V3B_FULL100_RELEASE"
        ),
        "config": (
            "tinycd_ms3_v3b_precision_balanced.py"
        ),
        "score": 0.6224,
    },
}


def find_file(
    directory,
    pattern,
):
    matches = list(
        directory.rglob(pattern)
    )

    assert matches, (
        directory,
        pattern,
    )

    return sorted(
        matches,
        key=lambda path: (
            len(path.parts),
            str(path),
        ),
    )[0]


def model_predict(
    model,
    inputs,
    data_samples,
):
    return model.predict(
        inputs,
        data_samples,
    )


device = torch.device(
    "cuda:0"
    if torch.cuda.is_available()
    else "cpu"
)

rows = []

for model_name, specification in (
    MODEL_SPECS.items()
):
    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    config_path = find_file(
        specification["release"],
        specification["config"],
    )

    epochs = {"BIT":59,"FC_EF":49,"FC_SIAM_DIFF":77,"SNUNET":47,"CHANGEFORMER_MIT_B0":71,"TINYCD_MS3":75}
    key = specification["release"].name.removesuffix("_V3B_FULL100_RELEASE")
    hits = list(specification["release"].rglob(f"best_rb_Score_selection_epoch_{epochs[key]}.pth"))
    assert len(hits)==1, hits
    checkpoint_path = hits[0]

    cfg = Config.fromfile(
        str(config_path)
    )

    cfg.test_dataloader.dataset.data_root = (
        str(DATA_ROOT)
    )

    cfg.test_dataloader.dataset.ann_file = (
        "splits/test.txt"
    )

    init_default_scope("opencd")

    model = MODELS.build(
        cfg.model
    )

    load_checkpoint(
        model,
        str(checkpoint_path),
        map_location="cpu", strict=True,
    )

    model.to(device)
    model.eval()

    dataset = DATASETS.build(
        cfg.test_dataloader.dataset
    )

    batch = pseudo_collate([
        dataset[0]
    ])

    processed = model.data_preprocessor(
        batch,
        training=False,
    )

    inputs = processed[
        "inputs"
    ].to(device)

    data_samples = processed[
        "data_samples"
    ]

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # Warm-up.
    with torch.no_grad():
        for _ in range(10):
            model_predict(
                model,
                inputs,
                data_samples,
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    timings = []

    with torch.no_grad():
        for _ in range(40):
            if torch.cuda.is_available():
                start_event = (
                    torch.cuda.Event(
                        enable_timing=True
                    )
                )

                end_event = (
                    torch.cuda.Event(
                        enable_timing=True
                    )
                )

                start_event.record()

                model_predict(
                    model,
                    inputs,
                    data_samples,
                )

                end_event.record()
                torch.cuda.synchronize()

                timings.append(
                    start_event.elapsed_time(
                        end_event
                    )
                )

            else:
                start_time = time.perf_counter()

                model_predict(
                    model,
                    inputs,
                    data_samples,
                )

                timings.append(
                    (
                        time.perf_counter()
                        - start_time
                    )
                    * 1000
                )

    peak_memory_mb = (
        torch.cuda.max_memory_allocated()
        / 1024**2
        if torch.cuda.is_available()
        else np.nan
    )

    rows.append({
        "Model": model_name,
        "Score_selection": (
            specification["score"]
        ),
        "Parameters_million": (
            parameter_count / 1e6
        ),
        "Trainable_parameters_million": (
            trainable_count / 1e6
        ),
        "Checkpoint_MB": (
            checkpoint_path.stat().st_size
            / 1024**2
        ),
        "Latency_ms_mean": float(
            np.mean(timings)
        ),
        "Latency_ms_std": float(
            np.std(timings)
        ),
        "Peak_GPU_memory_MB": (
            peak_memory_mb
        ),
    })

    print(rows[-1])

    del model
    del dataset
    del batch
    del processed
    del inputs

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


df = pd.DataFrame(rows)

df.to_csv(
    OUTPUT_ROOT
    / "efficiency_metrics.csv",
    index=False,
    encoding="utf-8-sig",
)


def scatter_plot(
    x_column,
    x_label,
    file_name,
):
    fig, axis = plt.subplots(
        figsize=(8, 6)
    )

    axis.scatter(
        df[x_column],
        df["Score_selection"],
        s=100,
    )

    for _, row in df.iterrows():
        axis.annotate(
            row["Model"],
            (
                row[x_column],
                row["Score_selection"],
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )

    axis.set_xlabel(x_label)

    axis.set_ylabel(
        "Historical V3 selection score (not remeasured)"
    )

    axis.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_ROOT / file_name,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


scatter_plot(
    "Parameters_million",
    "Number of parameters (millions)",
    "01_score_vs_parameters.png",
)

scatter_plot(
    "Latency_ms_mean",
    "Mean inference latency (ms/patch)",
    "02_score_vs_latency.png",
)

scatter_plot(
    "Peak_GPU_memory_MB",
    "Peak GPU memory (MB)",
    "03_score_vs_peak_memory.png",
)


fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5),
)

for axis, column, title in [
    (
        axes[0],
        "Parameters_million",
        "Parameters",
    ),
    (
        axes[1],
        "Latency_ms_mean",
        "Latency",
    ),
    (
        axes[2],
        "Peak_GPU_memory_MB",
        "Peak GPU memory",
    ),
]:
    ordered = df.sort_values(
        column
    )

    axis.barh(
        ordered["Model"],
        ordered[column],
    )

    axis.set_title(title)
    axis.set_xlabel(column)

fig.tight_layout()

fig.savefig(
    OUTPUT_ROOT
    / "04_computational_profile.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


archive = shutil.make_archive(
    str(OUTPUT_ROOT),
    "zip",
    root_dir=ROOT,
    base_dir=OUTPUT_ROOT.name,
)

print("\n[PASS] Efficiency analysis complete.")
print("Output:", OUTPUT_ROOT)
print("ZIP:", archive)
