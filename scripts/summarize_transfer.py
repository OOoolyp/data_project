"""Summarise transfer runs: accuracy, delta vs baseline, McNemar p, bootstrap CI.

Usage
-----
    python scripts/summarize_transfer.py \
        --runs outputs/transfer \
        --baseline outputs/outputs/f_final_w96_e80

The script reads ``test_metrics.json`` and ``predictions.npz`` from each run,
so it works on runs produced by ``src.train`` without any extra bookkeeping.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def load_run(run_dir: str) -> Tuple[Dict, Optional[np.ndarray], Optional[np.ndarray]]:
    with open(os.path.join(run_dir, "test_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    pred_path = os.path.join(run_dir, "predictions.npz")
    if not os.path.exists(pred_path):
        return metrics, None, None
    payload = np.load(pred_path)
    return metrics, payload["logits"], payload["targets"]


def collect_dirs(paths: Sequence[str]) -> List[str]:
    run_dirs: List[str] = []
    for path in paths:
        if os.path.isfile(os.path.join(path, "test_metrics.json")):
            run_dirs.append(path)
        elif os.path.isdir(path):
            for child in sorted(glob.glob(os.path.join(path, "*"))):
                if os.path.isfile(os.path.join(child, "test_metrics.json")):
                    run_dirs.append(child)
        else:
            print(f"[warn] not a run directory: {path}")
    return run_dirs


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test (binomial, p=0.5), log-space stable."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # log C(n, i) - n*log(2), accumulated with logsumexp so n can be large.
    log_terms = np.array(
        [
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            - n * math.log(2.0)
            for i in range(k + 1)
        ],
        dtype=np.float64,
    )
    log_tail = float(np.logaddexp.reduce(log_terms))
    return min(1.0, 2.0 * math.exp(log_tail))


def bootstrap_ci(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[float, float]:
    """95% percentile CI for (acc_a - acc_b), in percentage points."""
    rng = np.random.default_rng(seed)
    n = int(correct_a.size)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = correct_a[idx].mean() - correct_b[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo * 100.0), float(hi * 100.0)


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Transfer-run summary")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="one or more run dirs, or a parent dir containing them")
    parser.add_argument("--baseline", required=True, help="baseline run dir")
    parser.add_argument("--out", default="reports/transfer_summary",
                        help="output prefix (creates .csv and .md)")
    args = parser.parse_args()

    base_metrics, base_logits, base_targets = load_run(args.baseline)
    base_acc = float(base_metrics["test"]["accuracy"])
    base_correct = None
    if base_logits is not None:
        base_correct = base_logits.argmax(axis=1) == base_targets

    rows: List[Dict[str, object]] = []
    for run_dir in collect_dirs(args.runs):
        metrics, logits, targets = load_run(run_dir)
        acc = float(metrics["test"]["accuracy"])
        model_cfg = metrics.get("config", {}).get("model", {}) or {}
        params = float(metrics.get("params", {}).get("total", 0)) / 1e6
        train_min = float(metrics.get("total_train_time_s", 0.0)) / 60.0

        correct = None
        p_value = None
        ci_low = None
        ci_high = None
        if logits is not None and base_correct is not None:
            if targets.shape == base_targets.shape and np.array_equal(targets, base_targets):
                correct = logits.argmax(axis=1) == targets
                b = int(np.sum(correct & ~base_correct))
                c = int(np.sum(~correct & base_correct))
                p_value = mcnemar_exact(b, c)
                ci_low, ci_high = bootstrap_ci(correct, base_correct)
            else:
                print(f"[warn] test targets differ, skipping McNemar: {run_dir}")

        rows.append(
            {
                "run": os.path.basename(os.path.normpath(run_dir)),
                "model": str(model_cfg.get("name", "—")),
                "init": ("pretrained" if model_cfg.get("pretrained") else "scratch")
                        if "pretrained" in model_cfg else "—",
                "params_m": params,
                "train_min": train_min,
                "acc": acc * 100.0,
                "delta_pp": (acc - base_acc) * 100.0,
                "ci_low_pp": ci_low,
                "ci_high_pp": ci_high,
                "p_mcnemar": p_value,
            }
        )

    # Baseline row first, then runs by accuracy.
    rows.sort(key=lambda r: -float(r["acc"]))
    rows.insert(
        0,
        {
            "run": os.path.basename(os.path.normpath(args.baseline)),
            "model": "baseline",
            "init": "scratch",
            "params_m": float(base_metrics.get("params", {}).get("total", 0)) / 1e6,
            "train_min": float(base_metrics.get("total_train_time_s", 0.0)) / 60.0,
            "acc": base_acc * 100.0,
            "delta_pp": 0.0,
            "ci_low_pp": 0.0,
            "ci_high_pp": 0.0,
            "p_mcnemar": None,
        },
    )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    csv_path = args.out + ".csv"
    md_path = args.out + ".md"

    fieldnames = [
        "run", "model", "init", "params_m", "train_min",
        "acc", "delta_pp", "ci_low_pp", "ci_high_pp", "p_mcnemar",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key in ("params_m", "train_min", "acc", "delta_pp", "ci_low_pp", "ci_high_pp"):
                if out[key] is not None:
                    out[key] = f"{float(out[key]):.4f}"
            if out["p_mcnemar"] is not None:
                out["p_mcnemar"] = f"{float(out['p_mcnemar']):.6g}"
            writer.writerow(out)

    lines = [
        "# Transfer summary",
        "",
        f"Baseline: `{args.baseline}` — test acc **{base_acc * 100:.2f}%**",
        "",
        "| Run | Model | Init | Params (M) | Train (min) | Test acc | Δ vs baseline | 95% CI (pp) | McNemar p |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ci = (
            f"[{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}]"
            if row["ci_low_pp"] is not None else "—"
        )
        lines.append(
            f"| {row['run']} | {row['model']} | {row['init']} | "
            f"{float(row['params_m']):.2f} | {float(row['train_min']):.1f} | "
            f"{float(row['acc']):.2f}% | {float(row['delta_pp']):+.2f} pp | "
            f"{ci} | {fmt_p(row['p_mcnemar'])} |"
        )
    lines.append("")
    lines.append("> Δ and CI are percentage points; p-values are two-sided exact McNemar.")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print(f"\nwrote {csv_path}\nwrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
