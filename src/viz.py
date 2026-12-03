"""All figures. Everything is written to disk with the Agg backend (no display)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

FIGSIZE_WIDE = (12.0, 4.2)
DPI = 160


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "savefig.dpi": DPI,
        }
    )


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Training curves  (basic requirement #4)
# --------------------------------------------------------------------------- #
def plot_curves(
    history: Sequence[Dict[str, Any]],
    path: str,
    best_epoch: Optional[int] = None,
    early_stop_epoch: Optional[int] = None,
) -> str:
    _style()
    epochs = [h["epoch"] for h in history]
    best_val = max(h["val_acc"] for h in history) if history else None
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

    legend_title = None
    if best_epoch is not None:
        legend_title = f"best: epoch {best_epoch}"
        if best_val is not None:
            legend_title += f" (val {best_val:.4f})"

    for key, label, ax in [("loss", "Loss", axes[0]), ("acc", "Accuracy", axes[1])]:
        ax.plot(epochs, [h[f"train_{key}"] for h in history], "-o", ms=3,
                label="train", color="#1f77b4")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], "-s", ms=3,
                label="validation", color="#d62728")
        if best_epoch is not None:
            ax.axvline(best_epoch, ls="--", lw=1.2, color="green", alpha=0.8)
        if early_stop_epoch is not None:
            ax.axvline(early_stop_epoch, ls=":", lw=1.2, color="gray", alpha=0.9)
        ax.set_xlabel("epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{label} per epoch")
        ax.margins(y=0.10)
        if len(epochs) <= 25:
            ax.set_xticks(epochs)
        ax.legend(frameon=False, title=legend_title, fontsize=9,
                  title_fontsize=9, loc="best")
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Confusion matrix  (basic requirement #5)
# --------------------------------------------------------------------------- #
def plot_confusion(
    counts: np.ndarray, class_names: Sequence[str], path: str
) -> str:
    _style()
    counts = np.asarray(counts)
    row_sums = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(
        counts, row_sums, out=np.zeros_like(counts, dtype=float), where=row_sums > 0
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))
    fig.subplots_adjust(wspace=0.45)
    for ax, data, fmt, title, cbar_label in [
        (axes[0], counts, "d", "Confusion matrix (counts)", "samples"),
        (axes[1], normalized, ".2f", "Confusion matrix (row-normalised)", "proportion"),
    ]:
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues", square=True, ax=ax,
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={"label": cbar_label, "shrink": 0.85},
            annot_kws={"size": 8},
        )
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)
    return _save(fig, path)


def plot_per_class(per_class: Sequence[Dict[str, Any]], path: str) -> str:
    _style()
    names = [row["class"] for row in per_class]
    accs = [row["accuracy"] for row in per_class]
    f1s = [row["f1"] for row in per_class]

    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    x = np.arange(len(names))
    width = 0.4
    ax.bar(x - width / 2, accs, width, label="accuracy", color="#4c72b0")
    ax.bar(x + width / 2, f1s, width, label="F1", color="#dd8452")
    for xi, value in zip(x - width / 2, accs):
        ax.text(xi, value + 0.005, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    mean_acc = float(np.mean(accs))
    ax.axhline(mean_acc, ls="--", lw=1.2, color="gray",
               label=f"mean accuracy {mean_acc:.4f}")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("score")
    ax.set_title("Per-class accuracy and F1")
    ax.legend(frameon=False, ncol=3)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Misclassified sample grids  (basic requirement #6)
# --------------------------------------------------------------------------- #
def plot_sample_grid(
    images: np.ndarray,
    targets: np.ndarray,
    preds: np.ndarray,
    confs: np.ndarray,
    class_names: Sequence[str],
    indices: Sequence[int],
    path: str,
    cols: int = 6,
    title: str = "",
) -> str:
    """Grid of uint8 HWC images annotated with true / predicted / confidence."""
    _style()
    n = len(indices)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.75, rows * 2.05))
    axes = np.atleast_2d(axes)

    for ax in axes.ravel():
        ax.axis("off")

    for ax, idx in zip(axes.ravel(), indices):
        image = images[idx]
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 1)
        ax.imshow(image)
        true_name = class_names[int(targets[idx])]
        pred_name = class_names[int(preds[idx])]
        ok = true_name == pred_name
        ax.set_title(
            f"t: {true_name}\np: {pred_name} {confs[idx]:.2f}",
            fontsize=8,
            color="#2a7a2a" if ok else "#b22222",
        )
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_confidence(
    correct_conf: np.ndarray,
    wrong_conf: np.ndarray,
    path: str,
    ece: Optional[float] = None,
    accuracy: Optional[float] = None,
) -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bins = np.linspace(0, 1, 21)
    ax.hist(correct_conf, bins=bins, alpha=0.65, label="correct", color="#2a7a2a",
            density=True)
    ax.hist(wrong_conf, bins=bins, alpha=0.65, label="wrong", color="#b22222",
            density=True)
    ax.set_xlabel("max softmax probability")
    ax.set_ylabel("density")
    subtitle = []
    if accuracy is not None:
        subtitle.append(f"accuracy={accuracy:.4f}")
    if ece is not None:
        subtitle.append(f"ECE={ece:.4f}")
    ax.set_title("Confidence distribution " + ("(" + ", ".join(subtitle) + ")" if subtitle else ""))
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_reliability(
    confs: np.ndarray, correct: np.ndarray, path: str, n_bins: int = 15, ece: float = 0.0
) -> str:
    """Reliability diagram: is the model's confidence trustworthy?"""
    _style()
    edges = np.linspace(0, 1, n_bins + 1)
    centers, accs, counts = [], [], []
    for i in range(n_bins):
        mask = (confs > edges[i]) & (confs <= edges[i + 1])
        if mask.sum() == 0:
            continue
        centers.append(float(confs[mask].mean()))
        accs.append(float(correct[mask].mean()))
        counts.append(int(mask.sum()))

    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="perfect calibration")
    ax.bar(
        centers, accs, width=1.0 / n_bins * 0.9, alpha=0.75, color="#4c72b0",
        label="observed accuracy",
    )
    ax2 = ax.twinx()
    ax2.plot(centers, np.array(counts) / max(sum(counts), 1), ".", color="#dd8452",
             label="fraction of samples")
    ax2.set_ylabel("fraction of samples")
    ax2.grid(False)
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability diagram (ECE={ece:.4f})")
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, path)
