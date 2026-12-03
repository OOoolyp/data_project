"""Draw the width sweep figure from a directory of run outputs.

    python scripts/plot_width_sweep.py --runs outputs/width --out graph/width_sweep.png

Each sub-directory of --runs must contain config.json and test_metrics.json
(what `python -m src.train` writes). Runs with an incomplete record are skipped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 160
FIGSIZE = (11.0, 3.9)


def load_runs(root: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(glob.glob(os.path.join(root, "*"))):
        cfg_p = os.path.join(run_dir, "config.json")
        met_p = os.path.join(run_dir, "test_metrics.json")
        if not (os.path.exists(cfg_p) and os.path.exists(met_p)):
            print(f"skip (incomplete): {run_dir}")
            continue
        cfg = json.load(open(cfg_p, encoding="utf-8"))["config"]
        met = json.load(open(met_p, encoding="utf-8"))
        rows.append(
            {
                "run": os.path.basename(run_dir),
                "width": int(cfg["model"]["width"]),
                "epochs": int(cfg["train"]["epochs"]),
                "pct_start": float(cfg["train"]["scheduler"]["pct_start"]),
                "es": bool(cfg["train"]["early_stopping"]["enabled"]),
                "seed": int(cfg["train"]["seed"]),
                "params": int(met["params"]["total"]),
                "test_acc": float(met["test"]["accuracy"]) * 100.0,
                "test_loss": float(met["test"]["loss"]),
                "best_epoch": int(met["best_epoch"]),
            }
        )
    rows.sort(key=lambda r: r["width"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/width")
    ap.add_argument("--out", default="graph/width_sweep.png")
    args = ap.parse_args()

    rows = load_runs(args.runs)
    if not rows:
        raise SystemExit(f"no complete runs under {args.runs!r}")

    widths = np.array([r["width"] for r in rows], dtype=float)
    acc = np.array([r["test_acc"] for r in rows])
    loss = np.array([r["test_loss"] for r in rows])
    peak = int(np.argmax(acc))

    # every run in one figure must share one recipe, otherwise the curve is not
    # interpretable as an ablation over width alone
    recipes = {(r["epochs"], r["pct_start"], r["es"], r["seed"]) for r in rows}
    if len(recipes) > 1:
        print(f"WARNING: mixed recipes in one plot: {sorted(recipes)}")
    ep, pct, es, seed = rows[0]["epochs"], rows[0]["pct_start"], rows[0]["es"], rows[0]["seed"]

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)

    # powers of two only: labelling every width collides once the points bunch up
    ticks = [t for t in (32, 64, 128, 256, 512) if widths.min() <= t <= widths.max()]
    if ticks[-1] != widths.max():
        ticks.append(int(widths.max()))

    def _fmt_x(ax) -> None:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=9)
        ax.minorticks_off()
        ax.set_xlabel("width")
        ax.set_xlim(widths.min() / 1.5, widths.max() * 1.5)

    # ---- (a) test accuracy -------------------------------------------------
    ax = axes[0]
    ax.plot(widths, acc, "-o", ms=6, lw=1.8, color="#1f77b4")
    ax.plot(widths[peak], acc[peak], "o", ms=12, mfc="none", mew=2.0, color="#d62728")
    ax.annotate(
        f"w={int(widths[peak])}, {acc[peak]:.2f}%",
        xy=(widths[peak], acc[peak]),
        xytext=(9, 11),
        textcoords="offset points",
        ha="left",
        fontsize=9,
        color="#d62728",
    )
    _fmt_x(ax)
    ax.set_ylim(acc.min() - 0.6, acc.max() + 0.45)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"(a) test accuracy  ({ep} epoch, seed {seed})", fontsize=10)

    # ---- (b) test loss -----------------------------------------------------
    ax = axes[1]
    ax.plot(widths, loss, "-s", ms=5, lw=1.8, color="#d62728")
    best_loss = int(np.argmin(loss))
    ax.plot(widths[best_loss], loss[best_loss], "o", ms=12, mfc="none", mew=2.0, color="#1f77b4")
    ax.annotate(
        f"w={int(widths[best_loss])}, {loss[best_loss]:.4f}",
        xy=(widths[best_loss], loss[best_loss]),
        xytext=(9, -13),
        textcoords="offset points",
        ha="left",
        fontsize=9,
        color="#1f77b4",
    )
    _fmt_x(ax)
    ax.set_ylim(loss.min() - 0.012, loss.max() + 0.012)
    ax.set_ylabel("test loss")
    ax.set_title("(b) test loss", fontsize=10)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=DPI)
    plt.close(fig)

    print(f"wrote {args.out}")
    print(f"{'width':>6} {'params':>12} {'acc':>8} {'loss':>8} {'best_ep':>8}")
    for r in rows:
        print(f"{r['width']:>6} {r['params']:>12,} {r['test_acc']:>7.2f}% {r['test_loss']:>8.4f} {r['best_epoch']:>8}")


if __name__ == "__main__":
    main()
