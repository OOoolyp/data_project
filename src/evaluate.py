"""Metric computation: accuracy / top-k / per-class precision-recall-F1 / confusion matrix."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader


@torch.inference_mode()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return concatenated logits and targets for the whole loader."""
    from src.utils import autocast

    model.eval()
    non_blocking = device.type == "cuda"
    logits_all: List[torch.Tensor] = []
    targets_all: List[torch.Tensor] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=non_blocking)
        with autocast(device, use_amp):
            out = model(images)
        logits_all.append(out.detach().float().cpu())
        targets_all.append(targets.detach().cpu())
    if not logits_all:
        raise RuntimeError("empty loader")
    return torch.cat(logits_all, dim=0), torch.cat(targets_all, dim=0)


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 3) -> float:
    k = min(k, logits.size(1))
    topk = logits.topk(k, dim=1).indices
    hit = topk.eq(targets.view(-1, 1)).any(dim=1)
    return float(hit.float().mean().item())


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: Sequence[str],
    criterion: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """All scalar metrics the report needs, as plain Python types."""
    logits = logits.float()
    targets_np = targets.numpy()
    preds = logits.argmax(dim=1)
    preds_np = preds.numpy()
    num_classes = len(class_names)
    labels = list(range(num_classes))

    accuracy = float((preds == targets).float().mean().item())
    precision, recall, f1, support = precision_recall_fscore_support(
        targets_np, preds_np, labels=labels, zero_division=0
    )
    cm = confusion_matrix(targets_np, preds_np, labels=labels)

    per_class: List[Dict[str, Any]] = []
    for idx, name in enumerate(class_names):
        per_class.append(
            {
                "class": name,
                "accuracy": float(recall[idx]),          # per-class accuracy == recall
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
        )

    weighted_f1 = float(np.average(f1, weights=support)) if support.sum() else 0.0
    losses: Optional[float] = None
    if criterion is not None:
        losses = float(criterion(logits, targets).item())

    return {
        "accuracy": accuracy,
        "top3_accuracy": topk_accuracy(logits, targets, 3),
        "macro_f1": float(f1.mean()),
        "weighted_f1": weighted_f1,
        "num_samples": int(targets.numel()),
        "loss": losses,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def per_class_dataframe(metrics: Dict[str, Any]):
    """Per-class metrics as a pandas DataFrame (for CSV export)."""
    import pandas as pd

    return pd.DataFrame(metrics["per_class"])


def format_metrics_table(metrics: Dict[str, Any]) -> List[str]:
    """Human-readable table for the log."""
    lines = [
        f"{'class':<12}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}{'support':>9}",
        "-" * 53,
    ]
    for row in metrics["per_class"]:
        lines.append(
            f"{row['class']:<12}{row['accuracy']:>8.4f}{row['precision']:>8.4f}"
            f"{row['recall']:>8.4f}{row['f1']:>8.4f}{row['support']:>9d}"
        )
    lines.append("-" * 53)
    lines.append(
        f"{'overall':<12}{metrics['accuracy']:>8.4f}{'':>24}"
        f"{metrics['num_samples']:>9d}"
    )
    lines.append(f"top-3 accuracy : {metrics['top3_accuracy']:.4f}")
    lines.append(f"macro F1       : {metrics['macro_f1']:.4f}")
    lines.append(f"weighted F1    : {metrics['weighted_f1']:.4f}")
    return lines
