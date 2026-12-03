"""Compose the evaluation panel: confusion matrix (counts) + confident errors + reliability.

    python scripts/compose_eval_panel.py --run outputs/outputs/f_final_w96_e80 --out graph/eval_panel.png

The run's confusion_matrix.png holds two panels (counts and row-normalised). Only the
counts panel is kept, so the left panel is cut at the all-white gap between them.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

DPI = 200


def _to_array(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def split_counts_panel(arr: np.ndarray, lo: float = 0.35, hi: float = 0.70) -> np.ndarray:
    """Cut the two-panel confusion figure at the blank gutter between the panels."""
    ink = (arr < 250).any(axis=2).sum(axis=0)  # non-white pixels per column
    w = arr.shape[1]
    best_run, best_start = 0, None
    start = None
    for x in range(int(w * lo), int(w * hi)):
        if ink[x] == 0:
            if start is None:
                start = x
        else:
            if start is not None and x - start > best_run:
                best_run, best_start = x - start, start
            start = None
    if start is not None and int(w * hi) - start > best_run:
        best_run, best_start = int(w * hi) - start, start
    if best_start is None or best_run < 4:
        raise SystemExit("could not find the gutter between the two confusion panels")
    cut = best_start + best_run // 2
    print(f"  gutter x=[{best_start},{best_start + best_run}) -> keep columns 0..{cut}")
    return arr[:, :cut]


def trim(arr: np.ndarray, pad: int = 8) -> np.ndarray:
    """Drop the surrounding white margin."""
    mask = (arr < 250).any(axis=2)
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    return arr[y0:y1, x0:x1]


def strip_title(arr: np.ndarray, frac: float = 0.55) -> np.ndarray:
    """Remove the panel's own title line so the composite can carry one header row.

    Only the left `frac` of the columns is inspected, because a colour bar on the
    right edge fills every row with ink and would hide the blank band.
    Returns the input unchanged when no safe band is found.
    """
    h = arr.shape[0]
    ink = (arr[:, : int(arr.shape[1] * frac)] < 250).any(axis=2).sum(axis=1)
    limit = int(h * 0.30)

    y = 0
    while y < limit and ink[y] == 0:
        y += 1                      # skip the top margin
    if y >= limit:
        return arr
    while y < limit and ink[y] > 0:
        y += 1                      # walk through the title text
    band_start = y
    while y < limit and ink[y] == 0:
        y += 1                      # walk through the gap below the title
    if y - band_start < 3 or y >= h or ink[y] == 0:
        return arr                  # no clean gap: keep the original title
    cut = band_start + (y - band_start) // 2
    if cut > h * 0.25:
        return arr
    print(f"  stripped title rows 0..{cut}")
    return arr[cut:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/outputs/f_final_w96_e80")
    ap.add_argument("--out", default="graph/eval_panel.png")
    ap.add_argument("--height", type=float, default=4.3)
    args = ap.parse_args()

    cm_path = os.path.join(args.run, "confusion_matrix.png")
    grid_path = os.path.join(args.run, "analysis", "error_grid_confident.png")
    rel_path = os.path.join(args.run, "analysis", "reliability.png")
    for p in (cm_path, grid_path, rel_path):
        if not os.path.exists(p):
            raise SystemExit(f"missing: {p}")

    print("cutting counts panel")
    cm = trim(strip_title(split_counts_panel(_to_array(cm_path))))
    grid = trim(strip_title(_to_array(grid_path)))
    rel = trim(strip_title(_to_array(rel_path)))

    panels = [cm, grid, rel]
    ratios = [a.shape[1] / a.shape[0] for a in panels]
    print("  aspect ratios:", [round(r, 3) for r in ratios])

    total_w = sum(ratios)
    fig_w = 15.0
    fig_h = args.height
    # height of one panel in inches once the widths are distributed by aspect ratio
    label_h = 0.34
    usable_h = fig_h - label_h
    if usable_h * total_w > fig_w:
        usable_h = fig_w / total_w
        fig_h = usable_h + label_h
        fig_w = 15.0

    plt.rcParams.update({"font.size": 10})
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=ratios, wspace=0.05,
                          left=0.002, right=0.998, top=0.90, bottom=0.01)

    titles = ["(a) confusion matrix (counts)",
              "(b) most confident mistakes",
              "(c) reliability diagram"]
    for i, (arr, title) in enumerate(zip(panels, titles)):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(arr)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, pad=6)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=DPI, facecolor="white")
    plt.close(fig)

    out = Image.open(args.out)
    print(f"wrote {args.out}  {out.size}  ratio={out.size[0] / out.size[1]:.2f}")


if __name__ == "__main__":
    main()
