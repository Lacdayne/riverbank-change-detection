#!/usr/bin/env python3
"""Regenerate V3 plots and CSV tables from the saved model registry.

This reads recorded metrics; it does not load checkpoints or run inference.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIGURE_NAMES = (
    "01_score_selection_ranking.png",
    "02_overall_metrics_grouped.png",
    "03_classwise_f1.png",
    "04_precision_recall_tradeoff.png",
    "05_score_by_period.png",
)
METRIC_KEYS = (
    "F1_change", "F1_erosion", "F1_deposition", "F1_directional_hmean",
    "Precision_change", "Recall_change", "Score_selection",
)
PERIODS = ("2024_2025", "2025_2026")
MODEL_KEYS = {"bit", "fc_ef", "fc_siam_diff", "snunet", "changeformer", "tinycd"}


def find_bundle_root(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else list(Path(__file__).resolve().parents)
    for path in candidates:
        root = path.expanduser().resolve()
        if (root / "01_FINAL_SOURCE" / "MODEL_REGISTRY_FINAL.json").is_file():
            return root
    raise FileNotFoundError(
        "Cannot locate MODEL_REGISTRY_FINAL.json. Pass --bundle-root <RiverBank bundle>."
    )


def checked_metrics(metrics: dict, label: str) -> dict:
    values = {}
    for key in METRIC_KEYS:
        if key not in metrics:
            raise ValueError(f"Missing {key} in {label}")
        value = float(metrics[key])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid metric {key}={value} in {label}")
        values[key] = value
    return values


def read_registry(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    if set(registry) != MODEL_KEYS:
        raise ValueError(f"Expected six V3 model keys: {sorted(MODEL_KEYS)}")
    overall, by_period = [], []
    for key, info in registry.items():
        base = {"Model": info["display_name"], "Model_key": key,
                "Best_epoch": info["best_epoch"], "Seed": info["seed"]}
        overall.append({**base, **checked_metrics(info["overall_metrics"], key)})
        for period in PERIODS:
            by_period.append({**base, "Period": period.replace("_", "-"),
                              **checked_metrics(info["period_metrics"][period], f"{key}/{period}")})
    df = pd.DataFrame(overall).sort_values("Score_selection", ascending=False).reset_index(drop=True)
    df_period = pd.DataFrame(by_period)
    # Preserve the overall ranking in the period table, too.
    order = {name: index for index, name in enumerate(df["Model"])}
    df_period = (df_period.assign(_order=df_period["Model"].map(order))
                 .sort_values(["_order", "Period"]).drop(columns="_order").reset_index(drop=True))
    return df, df_period


def save_plot(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def draw_figures(df: pd.DataFrame, df_period: pd.DataFrame, figures: Path) -> None:
    names = df["Model"].tolist()
    x = np.arange(len(df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, df["Score_selection"])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Selection score", title="V3 overall benchmark ranking")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    save_plot(fig, figures / FIGURE_NAMES[0])

    for index, fields, labels, title, ylabel in (
        (1, ("F1_change", "F1_directional_hmean", "Score_selection"),
         ("F1 change", "Directional H-mean", "Selection score"),
         "V3 overall performance comparison", "Score"),
        (2, ("F1_erosion", "F1_deposition", "F1_change"),
         ("F1 erosion", "F1 deposition", "F1 change"),
         "V3 class-wise and binary-change F1", "F1 score"),
    ):
        fig, ax = plt.subplots(figsize=(12, 6))
        for offset, field, label in zip((-width, 0, width), fields, labels):
            ax.bar(x + offset, df[field], width=width, label=label)
        ax.set_xticks(x, names, rotation=20, ha="right")
        ax.set(ylim=(0, 1), ylabel=ylabel, title=title)
        ax.legend()
        save_plot(fig, figures / FIGURE_NAMES[index])

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(df["Recall_change"], df["Precision_change"], s=80)
    # Offset nearby points in different directions for readability.
    offsets = {"BIT": (-5, -12), "TinyCD-MS3": (8, 7),
               "ChangeFormer MIT-B0": (8, -15), "FC-Siam-Diff": (-5, 8),
               "SNUNet-CD": (8, 8), "FC-EF": (8, 7)}
    for _, row in df.iterrows():
        dx, dy = offsets.get(row["Model"], (5, 5))
        ax.annotate(row["Model"], (row["Recall_change"], row["Precision_change"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=9,
                    ha="right" if dx < 0 else "left")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall change", ylabel="Precision change",
           title="V3 precision–recall trade-off (recorded operating points)")
    ax.grid(True, alpha=0.25)
    save_plot(fig, figures / FIGURE_NAMES[3])

    pivot = df_period.pivot(index="Model", columns="Period", values="Score_selection").loc[names]
    fig, ax = plt.subplots(figsize=(12, 6))
    w = 0.36
    ax.bar(x - w / 2, pivot["2024-2025"], width=w, label="2024-2025")
    ax.bar(x + w / 2, pivot["2025-2026"], width=w, label="2025-2026")
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set(ylim=(0, 1), ylabel="Selection score", title="V3 performance by held-out test period")
    ax.legend()
    save_plot(fig, figures / FIGURE_NAMES[4])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, help="Root containing 01_FINAL_SOURCE")
    parser.add_argument("--output-root", type=Path, help="Output folder (default: <bundle>/results)")
    parser.add_argument("--overwrite", action="store_true", help="Replace generated files only; never delete a directory")
    parser.add_argument("--zip", action="store_true", help="Also create <output-root>.zip with generated files")
    args = parser.parse_args()
    root = find_bundle_root(args.bundle_root)
    registry_path = root / "01_FINAL_SOURCE" / "MODEL_REGISTRY_FINAL.json"
    df, df_period = read_registry(registry_path)
    output = (args.output_root or root / "results").expanduser().resolve()
    tables, figures = output / "tables", output / "figures"
    paths = [tables / "benchmark_overall.csv", tables / "benchmark_by_period.csv",
             *[figures / name for name in FIGURE_NAMES], output / "README.md"]
    zip_path = output.parent / (output.name + ".zip")
    existing = [p for p in paths + ([zip_path] if args.zip else []) if p.exists()]
    if existing and not args.overwrite:
        parser.error("Output already exists. Use a new --output-root or --overwrite: " + str(existing[0]))
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths[0], index=False, encoding="utf-8-sig", float_format="%.4f")
    df_period.to_csv(paths[1], index=False, encoding="utf-8-sig", float_format="%.4f")
    draw_figures(df, df_period, figures)
    # Preserve additional log-audit / prediction documentation on regeneration.
    notes_path = output / "README.md"
    previous = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
    marker = "\n## Saved training log evidence"
    extra = marker + previous.split(marker, 1)[1] if marker in previous else ""
    notes_path.write_text(
        "# Recorded V3 benchmark results\n\n"
        "Generated from `01_FINAL_SOURCE/MODEL_REGISTRY_FINAL.json`. "
        "These are saved, rounded, single-seed (42) results measuring agreement with pseudo-labels. "
        "No model was re-trained or evaluated to create these files. "
        "The overall metrics are pooled benchmark results, not the arithmetic mean of period scores. "
        "The precision–recall plot shows one operating point per model, not a PR curve.\n" + extra,
        encoding="utf-8",
    )
    if args.zip:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                archive.write(path, arcname=str(path.relative_to(output)).replace("\\", "/"))
        print("[PASS] ZIP:", zip_path)
    print("[PASS] Source registry:", registry_path)
    print("[PASS] Recorded metrics plotted:", output)
    print("[INFO] No inference or training performed.")


if __name__ == "__main__":
    main()
