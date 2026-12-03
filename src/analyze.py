"""Post-hoc misclassification analysis (basic requirement #6).

Reads `predictions.npz` + `test_metrics.json` from a finished run and writes:

    analysis/summary.md            numbers + narrative skeleton for the report
    analysis/summary.json          same, machine readable
    analysis/confusion_pairs.csv   ranked off-diagonal confusions
    analysis/per_class_errors.csv  per-class error counts
    analysis/error_grid_random.png     24 randomly sampled errors
    analysis/error_grid_confident.png  24 most *confidently* wrong samples
    analysis/confidence_hist.png  confidence of correct vs wrong
    analysis/reliability.png      calibration diagram (ECE)

Usage
-----
    python -m src.analyze --run outputs/b0_baseline
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix

from src.utils import load_json, save_json
from src.viz import plot_confidence, plot_reliability, plot_sample_grid


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def expected_calibration_error(
    confs: np.ndarray, correct: np.ndarray, n_bins: int = 15
) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(confs)
    if total == 0:
        return 0.0
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > edges[i]) & (confs <= edges[i + 1])
        if mask.sum() == 0:
            continue
        ece += mask.sum() / total * abs(correct[mask].mean() - confs[mask].mean())
    return float(ece)


def rank_confusion_pairs(
    cm: np.ndarray, class_names: Sequence[str], top: int = 12
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, true_name in enumerate(class_names):
        support = cm[i].sum()
        for j, pred_name in enumerate(class_names):
            if i == j or cm[i, j] == 0:
                continue
            rows.append(
                {
                    "true": true_name,
                    "pred": pred_name,
                    "count": int(cm[i, j]),
                    "rate_of_true_class": float(cm[i, j] / support) if support else 0.0,
                }
            )
    rows.sort(key=lambda r: r["count"], reverse=True)
    return rows[:top]


def per_class_errors(
    targets: np.ndarray, preds: np.ndarray, class_names: Sequence[str]
) -> List[Dict[str, Any]]:
    rows = []
    for idx, name in enumerate(class_names):
        mask = targets == idx
        support = int(mask.sum())
        errors = int((preds[mask] != targets[mask]).sum()) if support else 0
        rows.append(
            {
                "class": name,
                "support": support,
                "errors": errors,
                "class_accuracy": float(1.0 - errors / support) if support else 0.0,
            }
        )
    rows.sort(key=lambda r: r["class_accuracy"])
    return rows


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Misclassification analysis")
    parser.add_argument("--run", required=True, help="run directory, e.g. outputs/b0_baseline")
    parser.add_argument("--n-samples", type=int, default=24, help="errors per grid")
    parser.add_argument("--cols", type=int, default=6, help="grid columns")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_dir = args.run
    if not os.path.isdir(run_dir):
        print(f"[error] run dir not found: {run_dir}")
        return 2

    pred_path = os.path.join(run_dir, "predictions.npz")
    metrics_path = os.path.join(run_dir, "test_metrics.json")
    if not os.path.exists(pred_path):
        print(f"[error] missing {pred_path}; run src.train first")
        return 2

    payload = np.load(pred_path)
    logits = payload["logits"].astype(np.float64)
    targets = payload["targets"]
    images = payload["images"]

    class_names = None
    if os.path.exists(metrics_path):
        class_names = load_json(metrics_path).get("class_names")
    if not class_names:
        class_names = [f"class_{i}" for i in range(logits.shape[1])]

    out_dir = os.path.join(run_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    probs = softmax(logits)
    preds = logits.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = preds == targets
    accuracy = float(correct.mean())
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))

    wrong_idx = np.flatnonzero(~correct)
    rows = per_class_errors(targets, preds, class_names)
    pairs = rank_confusion_pairs(cm, class_names)
    ece = expected_calibration_error(confs.astype(np.float64), correct.astype(np.float64))

    conf_correct = confs[correct]
    conf_wrong = confs[~correct]
    stats = {
        "num_samples": int(len(targets)),
        "num_errors": int(len(wrong_idx)),
        "accuracy": accuracy,
        "mean_conf_correct": float(conf_correct.mean()) if len(conf_correct) else 0.0,
        "mean_conf_wrong": float(conf_wrong.mean()) if len(conf_wrong) else 0.0,
        "median_conf_wrong": float(np.median(conf_wrong)) if len(conf_wrong) else 0.0,
        "share_wrong_above_0.9": float((conf_wrong > 0.9).mean()) if len(conf_wrong) else 0.0,
        "ece": ece,
    }

    print(f"accuracy      : {accuracy:.4f}")
    print(f"errors        : {len(wrong_idx)} / {len(targets)}")
    print(f"mean conf     : correct {stats['mean_conf_correct']:.4f} | "
          f"wrong {stats['mean_conf_wrong']:.4f}")
    print(f"ECE           : {ece:.4f}")

    # --------------------------- figures --------------------------- #
    if len(wrong_idx):
        rng = np.random.default_rng(args.seed)
        k = min(args.n_samples, len(wrong_idx))
        random_pick = np.sort(rng.choice(wrong_idx, size=k, replace=False))
        plot_sample_grid(
            images, targets, preds, confs, class_names, random_pick,
            os.path.join(out_dir, "error_grid_random.png"),
            cols=args.cols, title="Random misclassified test samples",
        )

        confident_pick = wrong_idx[np.argsort(-conf_wrong)][:k]
        plot_sample_grid(
            images, targets, preds, confs, class_names, confident_pick,
            os.path.join(out_dir, "error_grid_confident.png"),
            cols=args.cols, title="Most confident mistakes (high-confidence errors)",
        )

    plot_confidence(
        conf_correct, conf_wrong, os.path.join(out_dir, "confidence_hist.png"),
        ece=ece, accuracy=accuracy,
    )
    plot_reliability(
        confs.astype(np.float64), correct.astype(np.float64),
        os.path.join(out_dir, "reliability.png"), ece=ece,
    )

    # --------------------------- tables ---------------------------- #
    with open(os.path.join(out_dir, "confusion_pairs.csv"), "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["true", "pred", "count", "rate_of_true_class"])
        writer.writeheader()
        writer.writerows(pairs)

    with open(os.path.join(out_dir, "per_class_errors.csv"), "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "support", "errors", "class_accuracy"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "run": run_dir,
        "stats": stats,
        "confusion_pairs": pairs,
        "per_class": rows,
    }
    save_json(summary, os.path.join(out_dir, "summary.json"))

    # --------------------------- markdown -------------------------- #
    lines: List[str] = []
    lines.append(f"# 误分类分析（{os.path.basename(run_dir)}）")
    lines.append("")
    lines.append("## 1. 总体")
    lines.append("")
    lines.append(f"- 测试样本数：**{stats['num_samples']}**")
    lines.append(f"- 错误样本数：**{stats['num_errors']}**")
    lines.append(f"- 总体准确率：**{accuracy:.4f}**")
    lines.append(f"- 平均置信度：正确样本 **{stats['mean_conf_correct']:.4f}** / "
                 f"错误样本 **{stats['mean_conf_wrong']:.4f}**")
    lines.append(f"- 高置信度错误（confidence > 0.9）占全部错误的比例："
                 f"**{stats['share_wrong_above_0.9'] * 100:.1f}%**")
    lines.append(f"- 期望校准误差 ECE（15 bins）：**{ece:.4f}**")
    lines.append("")
    lines.append("## 2. 最容易被混淆的类别对（按错误数排序）")
    lines.append("")
    lines.append("| 真实类别 | 预测类别 | 错误数 | 占该真实类别比例 |")
    lines.append("|---|---|---:|---:|")
    for row in pairs:
        lines.append(
            f"| {row['true']} | {row['pred']} | {row['count']} | "
            f"{row['rate_of_true_class'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("## 3. 各类别错误统计（按类内准确率升序）")
    lines.append("")
    lines.append("| 类别 | 样本数 | 错误数 | 类内准确率 |")
    lines.append("|---|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['class']} | {row['support']} | {row['errors']} | "
            f"{row['class_accuracy'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("## 4. 图")
    lines.append("")
    lines.append("- `error_grid_random.png`：随机抽取的错误样本（真实 / 预测 / 置信度）")
    lines.append("- `error_grid_confident.png`：置信度最高的错误样本")
    lines.append("- `confidence_hist.png`：正确与错误样本的置信度分布")
    lines.append("- `reliability.png`：可靠性图（ECE）")
    lines.append("")
    lines.append("## 5. 待人工归类的观察点（写报告时按图填写）")
    lines.append("")
    lines.append("1. **语义相近**：混淆对是否集中在 cat↔dog、deer↔horse、")
    lines.append("   automobile↔truck、bird↔airplane 这类视觉上相似的类别之间？")
    lines.append("2. **背景主导**：airplane/ship 的错误是否多发生在天空/水面不典型的图上，")
    lines.append("   即模型可能在利用背景而非目标本身（shortcut learning）。")
    lines.append("3. **目标过小或遮挡**：错误样本是否常出现目标占比小、多物体、被遮挡。")
    lines.append("4. **图像质量**：是否集中于低对比度、模糊、曝光异常的低质量样本。")
    lines.append("5. **高置信度错误**：`error_grid_confident.png` 中的样本最难被阈值机制拦截，")
    lines.append("   说明模型在部分区域存在系统性盲区。")
    lines.append("6. **类别不平衡**：类别准确率最低的几类是否与混淆对中出现的类别一致？")
    lines.append("")
    lines.append("> 以上数字由 `python -m src.analyze` 自动生成；")
    lines.append("> 定性结论需结合图片人工判断后再写入实验报告。")

    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"analysis written -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
