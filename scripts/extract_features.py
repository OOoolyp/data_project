"""Extract 512-d ResNet-18 penultimate features for the transfer runs.

The features are taken from ``model.net.avgpool`` (global average pooling after
layer4), so all four runs share the same 512-d representation regardless of how
many layers were fine-tuned.

Usage
-----
    python scripts/extract_features.py --device cpu
    python scripts/extract_features.py --device cuda --batch-size 256
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow `python scripts/extract_features.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import build_datasets  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import resolve_device  # noqa: E402


DEFAULT_RUNS = [
    "t1_resnet18_scratch",
    "t2_resnet18_linear",
    "t6_resnet18_layer4",
    "t3_resnet18_finetune",
]


def load_run_model(run_dir: str, device: torch.device):
    with open(os.path.join(run_dir, "test_metrics.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    cfg = meta["config"]
    # The checkpoint contains every weight; skip the ImageNet download.
    cfg["model"]["pretrained"] = False
    model = build_model(cfg).to(device)
    ckpt_path = os.path.join(run_dir, "best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg


@torch.inference_mode()
def extract(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    features = []
    labels = []

    def hook(_module, _inputs, output):
        features.append(output.flatten(1).detach().cpu())

    handle = model.net.avgpool.register_forward_hook(hook)
    try:
        for images, targets in tqdm(loader, desc="extract", ncols=90):
            images = images.to(device, non_blocking=device.type == "cuda")
            model(images)
            labels.append(targets)
    finally:
        handle.remove()

    return (
        torch.cat(features).numpy().astype(np.float32),
        torch.cat(labels).numpy().astype(np.int64),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract ResNet-18 features")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS,
                        help="run names under outputs/transfer")
    parser.add_argument("--root", default="outputs/transfer")
    parser.add_argument("--out-dir", default="reports/features")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=0,
                        help="0 = use all logical cores")
    args = parser.parse_args()

    device = resolve_device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out_dir, exist_ok=True)

    for run in args.runs:
        run_dir = os.path.join(args.root, run)
        if not os.path.exists(os.path.join(run_dir, "best.pt")):
            raise FileNotFoundError(f"missing checkpoint: {run_dir}/best.pt")

        model, cfg = load_run_model(run_dir, device)
        datasets = build_datasets(cfg["data"])
        loader = DataLoader(
            datasets["test"], batch_size=args.batch_size, shuffle=False,
            num_workers=0,
        )
        features, labels = extract(model, loader, device)
        out_path = os.path.join(args.out_dir, f"{run}.npz")
        np.savez_compressed(
            out_path,
            features=features,
            labels=labels,
            indices=np.arange(len(labels), dtype=np.int64),
        )
        print(f"{run}: features {features.shape}, labels {labels.shape} -> {out_path}")
        del model

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
