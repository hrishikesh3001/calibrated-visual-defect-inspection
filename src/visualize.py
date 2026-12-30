import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def load_metrics(arch: str) -> dict:
    path = Path("outputs") / f"{arch}_metrics.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_confusion_matrices(res: dict, eff: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, data, title in [
        (axes[0], res, "ResNet-18 (99.26%)"),
        (axes[1], eff, "EfficientNet-B0 (99.63%)"),
    ]:
        cm = np.array(data["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Held-Out Test Confusion Matrices (270 Images)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_model_comparison(res: dict, eff: dict, out_dir: Path) -> None:
    labels = ["Accuracy", "Macro F1", "1 - Brier"]
    res_vals = [res["accuracy"], res["macro_f1"], 1.0 - res["brier_after"]]
    eff_vals = [eff["accuracy"], eff["macro_f1"], 1.0 - eff["brier_after"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(x - width / 2, res_vals, width, label="ResNet-18")
    ax1.bar(x + width / 2, eff_vals, width, label="EfficientNet-B0")
    ax1.set_ylim(0.97, 1.005)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("Quality & Calibration (Higher is Better)")
    ax1.legend()

    archs = ["ResNet-18", "EfficientNet-B0"]
    latencies = [res["avg_latency_ms_per_image"], eff["avg_latency_ms_per_image"]]
    ax2.bar(archs, latencies, width=0.45)
    ax2.set_ylabel("ms / image (CPU)")
    ax2.set_title("Average CPU Inference Latency (Lower is Better)")
    for i, v in enumerate(latencies):
        ax2.text(i, v + 0.6, f"{v:.2f} ms", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=200)
    plt.close(fig)


def plot_calibration_summary(res: dict, eff: dict, out_dir: Path) -> None:
    labels = ["ECE Before", "ECE After", "Brier Before", "Brier After"]
    res_vals = [res["ece_before"], res["ece_after"], res["brier_before"], res["brier_after"]]
    eff_vals = [eff["ece_before"], eff["ece_after"], eff["brier_before"], eff["brier_after"]]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - width / 2, res_vals, width, label=f"ResNet-18 (T={res['temperature']:.4f})")
    ax.bar(x + width / 2, eff_vals, width, label=f"EfficientNet-B0 (T={eff['temperature']:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (Lower is Better)")
    ax.set_title("Post-Hoc Temperature Scaling Impact")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_summary.png", dpi=200)
    plt.close(fig)


def plot_subgroup_bins(out_dir: Path) -> None:
    splits_path = Path("data/splits/neu_cls_splits.csv")
    if not splits_path.exists():
        return
    df = pd.read_csv(splits_path)
    cols = [c for c in ["brightness_bin", "contrast_bin"] if c in df.columns]
    if not cols:
        return

    fig, axes = plt.subplots(1, len(cols), figsize=(10, 3.8))
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        ct = pd.crosstab(df["split"], df[col])
        ct.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title(f"Split by {col}")
        ax.set_xlabel("")
        ax.set_ylabel("Images")
    fig.tight_layout()
    fig.savefig(out_dir / "subgroup_bins.png", dpi=200)
    plt.close(fig)


def main() -> None:
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    res = load_metrics("resnet18")
    eff = load_metrics("efficientnet_b0")

    plot_confusion_matrices(res, eff, out_dir)
    plot_model_comparison(res, eff, out_dir)
    plot_calibration_summary(res, eff, out_dir)
    plot_subgroup_bins(out_dir)

    docs_fig_dir = Path("docs/figures")
    docs_fig_dir.mkdir(parents=True, exist_ok=True)
    for png in out_dir.glob("*.png"):
        shutil.copy2(png, docs_fig_dir / png.name)

    print(f"Saved figures to {out_dir} and copied to {docs_fig_dir}")


if __name__ == "__main__":
    main()