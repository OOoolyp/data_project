"""Plot 2-D projections of ResNet-18 features: scratch vs fine-tuning depth.

Reads the ``.npz`` files written by ``scripts/extract_features.py``, takes a
class-balanced test subset, standardises each model's features separately, and
renders a 1x4 t-SNE comparison by default (``--include-pca`` adds a PCA row):

    default:    row 1: t-SNE to 2-D (PCA-50 pre-processing)
    --include-pca: row 1 PCA-2, row 2 t-SNE-2

Each panel is embedded independently; t-SNE axes have no physical meaning and
positions are not comparable across panels. The per-panel kNN / silhouette
scores provide the quantitative anchor.

Usage
-----
    python scripts/plot_feature_space.py
    python scripts/plot_feature_space.py --per-class 200 --out reports/figs/feature_space_resnet.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Allow `python scripts/plot_feature_space.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CLASS_NAMES  # noqa: E402


RUNS = [
    ("T1 scratch", "t1_resnet18_scratch"),
    ("T2 linear probe", "t2_resnet18_linear"),
    ("T6 layer4 + head", "t6_resnet18_layer4"),
    ("T3 full fine-tune", "t3_resnet18_finetune"),
]


def stratified_subset(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in range(len(CLASS_NAMES)):
        idx = np.flatnonzero(labels == cls)
        if idx.size < per_class:
            raise ValueError(f"class {cls} has only {idx.size} samples")
        chosen.extend(rng.choice(idx, per_class, replace=False).tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def load_run(features_dir: str, run: str):
    path = os.path.join(features_dir, f"{run}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing features: {path}")
    payload = np.load(path)
    return payload["features"], payload["labels"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Feature-space comparison figure")
    parser.add_argument("--features-dir", default="reports/features")
    parser.add_argument("--runs-root", default="outputs/transfer")
    parser.add_argument("--out", default="reports/figs/feature_space_resnet.png")
    parser.add_argument("--metrics-out", default="reports/feature_metrics.csv")
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--tsne-iter", type=int, default=1000)
    parser.add_argument("--include-pca", action="store_true",
                        help="also render a PCA row (default: t-SNE only)")
    args = parser.parse_args()

    # Import pyplot only after argument parsing so --help stays fast.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # All runs use the same test loader order; verify that before subsetting.
    first_features, base_labels = load_run(args.features_dir, RUNS[0][1])
    for _, run in RUNS[1:]:
        _, labels = load_run(args.features_dir, run)
        if labels.shape != base_labels.shape or not np.array_equal(labels, base_labels):
            raise ValueError(f"test labels differ for {run}")

    subset = stratified_subset(base_labels, args.per_class, args.seed)
    y = base_labels[subset]

    results = []
    for label, run in RUNS:
        print(f"[{label}] loading {run} ...", flush=True)
        features, _ = load_run(args.features_dir, run)
        X = features[subset]

        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)

        pca2 = (
            PCA(n_components=2, random_state=args.seed).fit_transform(Xs)
            if args.include_pca else None
        )
        pca50 = PCA(n_components=50, random_state=args.seed).fit_transform(Xs)

        knn = float(
            cross_val_score(
                KNeighborsClassifier(n_neighbors=10),
                pca50, y, cv=3, n_jobs=1,
            ).mean()
        )
        silhouette = float(silhouette_score(pca50, y))

        print(f"[{label}] t-SNE ({args.per_class * len(CLASS_NAMES)} points) ...",
              flush=True)
        tsne = TSNE(
            n_components=2,
            perplexity=args.perplexity,
            init="pca",
            learning_rate="auto",
            max_iter=args.tsne_iter,
            random_state=args.seed,
        )
        tsne2 = tsne.fit_transform(pca50)

        meta_path = os.path.join(args.runs_root, run, "test_metrics.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        test_acc = float(meta["test"]["accuracy"])

        results.append(
            {
                "label": label,
                "run": run,
                "acc": test_acc,
                "knn": knn,
                "silhouette": silhouette,
                "pca2": pca2,
                "tsne2": tsne2,
            }
        )
        print(
            f"[{label}] test {test_acc * 100:.2f}% | "
            f"kNN {knn * 100:.2f}% | silhouette {silhouette:.4f}",
            flush=True,
        )

    colours = plt.get_cmap("tab10").colors
    point_colours = np.array([colours[i] for i in range(len(CLASS_NAMES))])[y]

    rows = [("tsne2", "t-SNE")]
    if args.include_pca:
        rows = [("pca2", "PCA"), ("tsne2", "t-SNE")]

    fig, axes = plt.subplots(
        len(rows), 4,
        figsize=(18, 4.9 if len(rows) == 1 else 8.2),
        squeeze=False,
    )
    for row, (key, axis_name) in enumerate(rows):
        for col, res in enumerate(results):
            ax = axes[row, col]
            points = res[key]
            ax.scatter(
                points[:, 0], points[:, 1],
                c=point_colours, s=5, alpha=0.75, linewidths=0,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(f"{axis_name}-1", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{axis_name}-2", fontsize=8)
            ax.set_title(
                f"{res['label']}\n"
                f"{res['acc'] * 100:.2f}%  |  kNN {res['knn'] * 100:.1f}%  |  "
                f"sil {res['silhouette']:.3f}",
                fontsize=10,
            )

    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", markersize=7,
            markerfacecolor=colours[i], markeredgecolor="none",
            label=CLASS_NAMES[i],
        )
        for i in range(len(CLASS_NAMES))
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=len(CLASS_NAMES),
        frameon=False, fontsize=8, markerscale=1.2,
    )
    title = "t-SNE of ResNet-18 features: scratch vs different fine-tuning depths"
    if args.include_pca:
        title = "ResNet-18 feature space: scratch vs different fine-tuning depths"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.10 if len(rows) == 1 else 0.06, 1, 0.93])

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    pdf_path = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    metrics_dir = os.path.dirname(args.metrics_out)
    if metrics_dir:
        os.makedirs(metrics_dir, exist_ok=True)
    with open(args.metrics_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "label", "test_acc", "knn10", "silhouette"])
        for res in results:
            writer.writerow(
                [
                    res["run"],
                    res["label"],
                    f"{res['acc']:.6f}",
                    f"{res['knn']:.6f}",
                    f"{res['silhouette']:.6f}",
                ]
            )

    print(f"\nwrote {args.out}")
    print(f"wrote {pdf_path}")
    print(f"wrote {args.metrics_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
