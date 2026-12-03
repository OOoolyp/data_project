"""Train a CNN on CIFAR-10 and emit every artifact the report needs.

Usage
-----
    python -m src.train --config configs/baseline.yaml
    python -m src.train --config configs/baseline.yaml --set train.epochs=2 --set output.run_name=smoke

Per-run artefacts (all inside the run directory)
------------------------------------------------
    config.json            exact config + CLI overrides
    environment.json       python / torch / cpu / git commit
    train.log              full console log
    metrics.csv            per-epoch train/val loss & accuracy
    history.json           the same numbers, as JSON
    curves.png             loss / accuracy curves                 (requirement 4)
    best.pt / last.pt      checkpoints
    test_metrics.json      accuracy, top-3, per-class, confusion
    per_class.csv          per-class precision / recall / F1
    confusion_matrix.png   counts + row-normalised                (requirement 5)
    per_class_accuracy.png per-class accuracy bars
    predictions.npz        test logits / targets / raw images     (input for analyze.py)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src import __version__
from src.data import build_datasets, build_loaders, class_distribution
from src.evaluate import (
    compute_metrics,
    format_metrics_table,
    per_class_dataframe,
    predict,
)
from src.models import build_model, count_parameters
from src.utils import (
    AverageMeter,
    apply_overrides,
    autocast,
    config_to_lines,
    environment_info,
    format_seconds,
    get_in,
    load_config,
    make_grad_scaler,
    make_run_dir,
    resolve_amp,
    resolve_device,
    save_json,
    set_seed,
    setup_logger,
)
from src.viz import plot_confusion, plot_curves, plot_per_class


# --------------------------------------------------------------------------- #
# Optimiser / scheduler
# --------------------------------------------------------------------------- #
def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """`cfg` is the `train:` section (it holds `optimizer:`).

    Only parameters with ``requires_grad=True`` are handed to the optimiser;
    frozen backbones would otherwise get useless momentum buffers.
    """
    opt_cfg = cfg.get("optimizer", {}) or {}
    name = str(opt_cfg.get("name", "sgd")).lower()
    lr = float(opt_cfg.get("lr", 0.1))
    wd = float(opt_cfg.get("weight_decay", 5e-4))

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters; check the freeze setting")

    if name == "sgd":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=float(opt_cfg.get("momentum", 0.9)),
            weight_decay=wd,
            nesterov=bool(opt_cfg.get("nesterov", True)),
        )
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(f"unknown optimizer: {name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: Dict[str, Any],
    steps_per_epoch: int,
    epochs: int,
) -> Tuple[Optional[Any], str]:
    """Return (scheduler, step_unit); step_unit is 'batch' or 'epoch'."""
    sch_cfg = cfg.get("scheduler", {}) or {}
    name = str(sch_cfg.get("name", "onecycle")).lower()

    if name in ("none", "constant"):
        return None, "epoch"

    if name == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(sch_cfg.get("max_lr", optimizer.defaults["lr"])),
            total_steps=max(1, steps_per_epoch * epochs),
            pct_start=float(sch_cfg.get("pct_start", 0.3)),
            div_factor=float(sch_cfg.get("div_factor", 25.0)),
            final_div_factor=float(sch_cfg.get("final_div_factor", 1000.0)),
        )
        return scheduler, "batch"

    if name == "cosine":
        return (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs)),
            "epoch",
        )
    if name == "step":
        return (
            torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=int(sch_cfg.get("step_size", 10)),
                gamma=float(sch_cfg.get("gamma", 0.1)),
            ),
            "epoch",
        )
    raise ValueError(f"unknown scheduler: {name}")


# --------------------------------------------------------------------------- #
# One epoch
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scheduler_unit: str,
    device: torch.device,
    epoch: int,
    epochs: int,
    scaler: Optional[Any] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    batch_time = AverageMeter()
    non_blocking = device.type == "cuda"

    pbar = tqdm(
        loader, desc=f"epoch {epoch:02d}/{epochs}",
        ncols=96, leave=False, file=sys.stdout,
    )
    for images, targets in pbar:
        t_start = time.time()

        images = images.to(device, non_blocking=non_blocking)
        targets = targets.to(device, non_blocking=non_blocking)

        with autocast(device, use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None and scheduler_unit == "batch":
            scheduler.step()

        n = targets.size(0)
        acc = (logits.detach().float().argmax(dim=1) == targets).float().mean().item()
        loss_meter.update(loss.item(), n)
        acc_meter.update(acc, n)
        batch_time.update(time.time() - t_start)

        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            acc=f"{acc_meter.avg:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.4f}",
        )
    pbar.close()

    return {
        "loss": loss_meter.avg,
        "acc": acc_meter.avg,
        "epoch_time": batch_time.avg * len(loader),
    }


@torch.inference_mode()
def run_validation(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float]:
    logits, targets = predict(model, loader, device, use_amp=use_amp)
    loss = float(criterion(logits, targets).item())
    acc = float((logits.argmax(dim=1) == targets).float().mean().item())
    return loss, acc


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN on CIFAR-10 (当代人工智能 作业三)"
    )
    parser.add_argument("--config", required=True, help="path to a yaml config")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override a config entry, e.g. --set train.epochs=40",
    )
    parser.add_argument(
        "--device", default=None,
        help="auto / cpu / cuda / cuda:1 (overrides train.device)",
    )
    parser.add_argument(
        "--amp", default=None, choices=["auto", "true", "false"],
        help="mixed precision, CUDA only (overrides train.amp)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args.set)

    output_root = str(get_in(cfg, "output.root", "outputs"))
    run_name = str(get_in(cfg, "output.run_name", "run"))
    run_dir = make_run_dir(output_root, run_name)
    logger = setup_logger(run_dir)

    seed = int(get_in(cfg, "train.seed", 42))
    deterministic = bool(get_in(cfg, "train.deterministic", True))
    set_seed(seed, deterministic=deterministic)

    threads = int(get_in(cfg, "train.threads", 0)) or max(1, (os.cpu_count() or 8) // 2)
    torch.set_num_threads(threads)

    device = resolve_device(
        args.device if args.device is not None else get_in(cfg, "train.device", "auto")
    )
    amp_spec = args.amp if args.amp is not None else get_in(cfg, "train.amp", "auto")
    use_amp = resolve_amp(amp_spec, device)
    scaler = make_grad_scaler(use_amp) if use_amp else None

    train_cfg: Dict[str, Any] = cfg["train"]
    data_cfg: Dict[str, Any] = cfg["data"]

    logger.info("=" * 78)
    logger.info(f"CIFAR-10 training | src v{__version__}")
    logger.info(f"run dir : {run_dir}")
    logger.info(f"device  : {device}   threads: {torch.get_num_threads()}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        logger.info(
            f"gpu     : {torch.cuda.get_device_name(device)}  "
            f"{props.total_memory / 1024**3:.1f} GB  sm{props.major}{props.minor}"
        )
        logger.info(
            f"amp     : {use_amp}   cudnn.benchmark: {torch.backends.cudnn.benchmark}   "
            f"cudnn.deterministic: {torch.backends.cudnn.deterministic}"
        )
    else:
        logger.info("amp     : False (CPU only)")
    logger.info("config:")
    for line in config_to_lines(cfg):
        logger.info(line)
    logger.info("=" * 78)

    save_json(
        {"config": cfg, "argv": sys.argv, "src_version": __version__,
         "device": str(device), "amp": use_amp},
        os.path.join(run_dir, "config.json"),
    )
    save_json(environment_info(device), os.path.join(run_dir, "environment.json"))

    # ------------------------------- data ------------------------------- #
    t0 = time.time()
    datasets = build_datasets(data_cfg)
    batch_size = int(train_cfg.get("batch_size", 128))
    loaders = build_loaders(
        datasets, data_cfg, batch_size, seed,
        pin_memory=data_cfg.get("pin_memory", None),
    )

    class_names = datasets["class_names"]
    raw_targets = datasets["train"].dataset.targets
    train_counts = class_distribution(raw_targets, datasets["train_idx"], len(class_names))
    val_counts = class_distribution(raw_targets, datasets["val_idx"], len(class_names))

    logger.info(f"data ready in {time.time() - t0:.1f}s")
    logger.info(f"split file : {datasets['split_file']}")
    logger.info(
        f"train {len(datasets['train_idx'])} | val {len(datasets['val_idx'])} "
        f"| test {len(datasets['test'])}"
    )
    logger.info(f"train per class : {train_counts}")
    logger.info(f"val   per class : {val_counts}")
    logger.info(
        f"augmentation: {data_cfg.get('augmentation', True)} | "
        f"normalize: {data_cfg.get('normalize', True)}"
    )

    # ------------------------------ model ------------------------------- #
    model = build_model(cfg).to(device)
    n_params = count_parameters(model)
    logger.info(
        f"model: {cfg['model'].get('name')} | params {n_params['total']:,} "
        f"({n_params['total'] / 1e6:.2f}M) | "
        f"trainable {n_params['trainable']:,} ({n_params['trainable'] / 1e6:.2f}M)"
    )

    bn_batches = int(getattr(model, "bn_recalib_batches", 0) or 0)
    if bn_batches > 0 and hasattr(model, "recalibrate_bn"):
        logger.info(f"recalibrating BN running stats on {bn_batches} train batches ...")
        t_bn = time.time()
        model.recalibrate_bn(loaders["train"], device, batches=bn_batches)
        logger.info(f"BN recalibration finished in {time.time() - t_bn:.1f}s")

    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(get_in(cfg, "train.loss.label_smoothing", 0.0))
    )
    optimizer = build_optimizer(model, train_cfg)

    epochs = int(train_cfg.get("epochs", 40))
    steps_per_epoch = len(loaders["train"])
    scheduler, scheduler_unit = build_scheduler(
        optimizer, train_cfg, steps_per_epoch, epochs
    )
    logger.info(
        f"epochs {epochs} | batches/epoch {steps_per_epoch} | "
        f"optimizer {train_cfg.get('optimizer', {}).get('name')} | "
        f"scheduler {train_cfg.get('scheduler', {}).get('name')} "
        f"({scheduler_unit} step)"
    )

    # ------------------------------ loop -------------------------------- #
    csv_file = open(os.path.join(run_dir, "metrics.csv"), "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow(
        ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time"]
    )

    history: List[Dict[str, Any]] = []
    best_val_acc, best_epoch, no_improve = -1.0, -1, 0
    best_path = os.path.join(run_dir, "best.pt")
    last_path = os.path.join(run_dir, "last.pt")

    early_cfg = train_cfg.get("early_stopping", {}) or {}
    use_early = bool(early_cfg.get("enabled", True))
    patience = int(early_cfg.get("patience", 10))

    logger.info("-" * 78)
    start = time.time()
    early_stop_epoch: Optional[int] = None

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(
            model, loaders["train"], criterion, optimizer,
            scheduler, scheduler_unit, device, epoch, epochs,
            scaler=scaler, use_amp=use_amp,
        )
        if scheduler is not None and scheduler_unit == "epoch":
            scheduler.step()

        val_loss, val_acc = run_validation(
            model, loaders["val"], criterion, device, use_amp=use_amp
        )
        lr = float(optimizer.param_groups[0]["lr"])

        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time": tr["epoch_time"],
            }
        )
        writer.writerow(
            [epoch, f"{lr:.6g}", f"{tr['loss']:.6f}", f"{tr['acc']:.6f}",
             f"{val_loss:.6f}", f"{val_acc:.6f}", f"{tr['epoch_time']:.1f}"]
        )
        csv_file.flush()

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, no_improve = val_acc, epoch, 0
            torch.save(
                {"epoch": epoch, "val_acc": val_acc, "model_state": model.state_dict()},
                best_path,
            )
            flag = "  *best"
        else:
            no_improve += 1
            flag = ""

        logger.info(
            f"epoch {epoch:02d}/{epochs} | "
            f"train {tr['loss']:.4f}/{tr['acc']:.4f} | "
            f"val {val_loss:.4f}/{val_acc:.4f} | lr {lr:.4f} | "
            f"{format_seconds(tr['epoch_time'])}{flag}"
        )

        if use_early and no_improve >= patience:
            early_stop_epoch = epoch
            logger.info(
                f"early stopping at epoch {epoch}: val_acc did not improve for "
                f"{patience} epochs (best {best_val_acc:.4f} @ epoch {best_epoch})"
            )
            break

    total_time = time.time() - start
    csv_file.close()
    torch.save(
        {"epoch": history[-1]["epoch"], "val_acc": history[-1]["val_acc"],
         "model_state": model.state_dict()},
        last_path,
    )
    logger.info(
        f"training finished in {format_seconds(total_time)} | "
        f"best epoch {best_epoch} val_acc {best_val_acc:.4f}"
    )

    save_json(history, os.path.join(run_dir, "history.json"))
    plot_curves(
        history, os.path.join(run_dir, "curves.png"),
        best_epoch=best_epoch, early_stop_epoch=early_stop_epoch,
    )
    logger.info(f"curves saved -> {os.path.join(run_dir, 'curves.png')}")

    # ------------- test evaluation (once, best checkpoint) -------------- #
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    logger.info("-" * 78)
    logger.info(
        f"evaluating best checkpoint (epoch {checkpoint['epoch']}, "
        f"val_acc {checkpoint['val_acc']:.4f}) on the untouched test set"
    )
    test_logits, test_targets = predict(
        model, loaders["test"], device, use_amp=use_amp
    )
    test_metrics = compute_metrics(
        test_logits, test_targets, class_names, criterion=criterion
    )
    for line in format_metrics_table(test_metrics):
        logger.info(line)

    counts = np.asarray(test_metrics["confusion_matrix"])
    plot_confusion(counts, class_names, os.path.join(run_dir, "confusion_matrix.png"))
    plot_per_class(test_metrics["per_class"], os.path.join(run_dir, "per_class_accuracy.png"))
    per_class_dataframe(test_metrics).to_csv(
        os.path.join(run_dir, "per_class.csv"), index=False
    )

    raw_images = getattr(datasets.get("test_raw"), "data", None)
    if raw_images is None:
        raw_images = np.zeros((len(test_targets), 32, 32, 3), dtype=np.uint8)
    np.savez_compressed(
        os.path.join(run_dir, "predictions.npz"),
        logits=test_logits.numpy().astype(np.float32),
        targets=test_targets.numpy().astype(np.int64),
        images=np.asarray(raw_images, dtype=np.uint8),
    )

    summary = {
        "run_dir": run_dir,
        "config": cfg,
        "class_names": list(class_names),
        "best_epoch": int(checkpoint["epoch"]),
        "best_val_acc": float(checkpoint["val_acc"]),
        "best_val_loss": float(history[int(checkpoint["epoch"]) - 1]["val_loss"]),
        "test": test_metrics,
        "history": history,
        "total_train_time_s": total_time,
        "params": n_params,
        "split_file": datasets["split_file"],
        "num_train": len(datasets["train_idx"]),
        "num_val": len(datasets["val_idx"]),
        "num_test": len(datasets["test"]),
        "early_stop_epoch": early_stop_epoch,
        "device": str(device),
        "amp": use_amp,
        "environment": environment_info(device),
    }
    save_json(summary, os.path.join(run_dir, "test_metrics.json"))

    logger.info("-" * 78)
    logger.info(f"TEST accuracy : {test_metrics['accuracy']:.4f}")
    logger.info(f"TEST top-3    : {test_metrics['top3_accuracy']:.4f}")
    logger.info(f"TEST macro F1 : {test_metrics['macro_f1']:.4f}")
    logger.info(
        f"best val acc  : {checkpoint['val_acc']:.4f} (epoch {checkpoint['epoch']})"
    )
    logger.info(f"artefacts     : {run_dir}")
    logger.info("=" * 78)

    # machine-greppable summary for ablation runs
    print(f"TEST_ACCURACY={test_metrics['accuracy']:.6f}")
    print(f"BEST_VAL_ACC={checkpoint['val_acc']:.6f}")
    print(f"RUN_DIR={run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
