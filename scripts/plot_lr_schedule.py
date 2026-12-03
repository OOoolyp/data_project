"""生成基线 OneCycleLR 的学习率走势图。

用途
----
报告里需要一张图说明基线到底怎么调学习率。这里不靠"凭印象画曲线"，
而是从该次运行的 config.json 读出真实参数重建 OneCycleLR，再把训练日志
里记录的每轮学习率叠上去核对。两者吻合才说明图画对了。

用法
----
    python scripts/plot_lr_schedule.py --run outputs/outputs/f0_gpu
    python scripts/plot_lr_schedule.py --run outputs/outputs/f0_long80 --out graph/lr_schedule_80.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def load_run_config(run_dir: str) -> dict:
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["config"]


def rebuild_schedule(
    epochs: int,
    steps_per_epoch: int,
    max_lr: float,
    pct_start: float,
    div_factor: float,
    final_div_factor: float,
) -> np.ndarray:
    """按训练时的同一套参数重建每步学习率。"""
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=max_lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=epochs * steps_per_epoch,
        pct_start=pct_start,
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )
    lrs = []
    for _ in range(epochs * steps_per_epoch):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])
    return np.asarray(lrs)


def read_recorded_lr(metrics_csv: str):
    if not os.path.exists(metrics_csv):
        return np.array([]), np.array([])
    epochs, lrs = [], []
    with open(metrics_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            lrs.append(float(row["lr"]))
    return np.asarray(epochs), np.asarray(lrs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/outputs/f0_gpu")
    ap.add_argument("--out", default="graph/lr_schedule.png")
    args = ap.parse_args()

    cfg = load_run_config(args.run)
    train_cfg = cfg["train"]
    sch = train_cfg.get("scheduler", {})
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    n_train = int(round(50000 * (1 - float(cfg["data"].get("val_frac", 0.1)))))
    steps_per_epoch = math.ceil(n_train / batch_size)
    max_lr = float(sch.get("max_lr", train_cfg["optimizer"]["lr"]))
    pct_start = float(sch.get("pct_start", 0.3))
    div_factor = float(sch.get("div_factor", 25.0))
    final_div = float(sch.get("final_div_factor", 1000.0))

    print(f"config -> epochs={epochs} batch={batch_size} steps/epoch={steps_per_epoch}")
    print(f"          max_lr={max_lr} pct_start={pct_start} "
          f"div={div_factor} final_div={final_div}")

    lrs = rebuild_schedule(epochs, steps_per_epoch, max_lr,
                           pct_start, div_factor, final_div)
    steps = np.arange(len(lrs)) + 1
    ep_of_step = steps / steps_per_epoch

    rec_ep, rec_lr = read_recorded_lr(os.path.join(args.run, "metrics.csv"))
    if len(rec_lr):
        theo = np.array([lrs[min(int(e * steps_per_epoch) - 1, len(lrs) - 1)]
                         for e in rec_ep])
        rel = np.abs(theo - rec_lr) / np.maximum(np.abs(rec_lr), 1e-12)
        print(f"核对 {len(rec_lr)} 轮，最大相对误差 {rel.max():.2e}")
        print(f"  峰值出现在第 {rec_ep[rec_lr.argmax()]:.0f} 轮，值 {rec_lr.max():.6f}")
        print(f"  末轮 {rec_lr[-1]:.3e}")
        if rel.max() > 1e-4:
            print("[warn] 重建曲线与训练日志不一致，请检查 config")

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "savefig.dpi": 170,
    })

    fig, ax = plt.subplots(figsize=(11.0, 3.5))
    ax.plot(ep_of_step, lrs, color="#1f77b4", lw=1.6,
            label="learning rate, updated per batch")

    warm_ep = epochs * pct_start
    ax.axvspan(0, warm_ep, color="#ffd166", alpha=0.28, lw=0)
    ax.axvline(warm_ep, color="#c98a00", ls="--", lw=1.0, alpha=0.9)

    if len(rec_lr):
        ax.plot(rec_ep, rec_lr, "o", ms=3.6, color="#d62728",
                label="recorded at the end of each epoch")

    peak_ep = float(np.argmax(lrs) + 1) / steps_per_epoch
    ax.annotate(f"peak {max_lr}", xy=(peak_ep, max_lr),
                xytext=(peak_ep + 2.0, max_lr * 0.90), fontsize=9, color="#8a5a00",
                arrowprops=dict(arrowstyle="->", color="#8a5a00", lw=1))
    ax.text(warm_ep / 2, max_lr * 0.55, "warmup", ha="center", fontsize=9,
            color="#8a5a00")
    ax.text(warm_ep + (epochs - warm_ep) / 2, max_lr * 0.78, "annealing",
            ha="center", fontsize=9, color="#1f77b4")
    ax.annotate(f"final {lrs[-1]:.1e}", xy=(epochs, lrs[-1]),
                xytext=(epochs - 15, max_lr * 0.09), fontsize=9, color="#1f77b4",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1))

    ax.set_xlim(0, epochs + 1)
    ax.set_ylim(-0.004, max_lr * 1.12)
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate")
    ax.set_title(f"OneCycleLR schedule, {epochs} epochs, "
                 f"peak {max_lr}, warmup {warm_ep:.0f} epochs")
    ax.legend(frameon=False, loc="upper right", fontsize=9)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
