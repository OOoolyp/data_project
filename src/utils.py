"""Shared utilities: reproducibility, config I/O, logging, meters, env info."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG we rely on, so two identical runs give identical numbers.

    `deterministic=True` also forces cuDNN into deterministic mode (reproducible
    but slower); `False` enables cuDNN autotuning instead (faster, and the
    per-run numbers can differ in the last digit).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(torch.cuda.is_available() and not deterministic)


# --------------------------------------------------------------------------- #
# Device / mixed precision
# --------------------------------------------------------------------------- #
def resolve_device(spec: Any = None) -> torch.device:
    """Turn a config value into a torch.device.

    Accepts: None / "auto" / "cpu" / "cuda" / "gpu" / "cuda:1" ...
    "auto" picks CUDA when available, otherwise CPU.
    """
    text = "auto" if spec is None else str(spec).strip().lower()
    if text in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if text in ("gpu",):
        text = "cuda"

    if text.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device is set to CUDA but torch.cuda.is_available() is False.\n"
                "  - check the driver:  nvidia-smi\n"
                "  - check the build:   python -c \"import torch; print(torch.version.cuda)\"\n"
                "  - a CPU-only wheel was probably installed; reinstall from the CUDA index"
            )
        return torch.device(text)

    return torch.device(text)


def resolve_amp(spec: Any, device: torch.device) -> bool:
    """Decide whether to use fp16 autocast. AMP is CUDA-only, so CPU always gets False."""
    if device.type != "cuda":
        return False
    if spec is None:
        return True
    if isinstance(spec, bool):
        return spec
    text = str(spec).strip().lower()
    if text in ("", "auto"):
        return True
    return text in ("true", "1", "yes", "on")


def make_grad_scaler(enabled: bool):
    """GradScaler with a signature that works across torch 2.x."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast(device: torch.device, enabled: bool):
    """Autocast context; a no-op when AMP is off."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_generator(seed: int) -> torch.Generator:
    """DataLoader shuffling uses its own generator; seed it explicitly."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) if path.endswith((".yaml", ".yml")) else json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def _parse_scalar(text: str) -> Any:
    low = text.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null", "~"):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def set_by_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Sequence[str]]) -> Dict[str, Any]:
    """Apply `--set a.b=1` style overrides in place."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got: {item!r}")
        key, value = item.split("=", 1)
        set_by_path(cfg, key.strip(), _parse_scalar(value.strip()))
    return cfg


def get_in(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


# --------------------------------------------------------------------------- #
# JSON helpers (numpy / torch aware)
# --------------------------------------------------------------------------- #
def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return str(obj)


def save_json(obj: Any, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Run directory & logging
# --------------------------------------------------------------------------- #
def make_run_dir(root: str, name: str) -> str:
    """Create `root/name`, adding `_r1`, `_r2` ... if it already exists."""
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, name)
    if os.path.exists(path):
        i = 1
        while os.path.exists(f"{path}_r{i}"):
            i += 1
        path = f"{path}_r{i}"
    os.makedirs(path)
    return path


def setup_logger(run_dir: str) -> logging.Logger:
    logger = logging.getLogger("cifar")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(os.path.join(run_dir, "train.log"), encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def environment_info(device: Optional[torch.device] = None) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "git_commit": _git_commit(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / 1024**3, 1)
        info["gpu_capability"] = f"{props.major}.{props.minor}"
        info["gpu_count"] = torch.cuda.device_count()
    if device is not None:
        info["device_used"] = str(device)
        if device.type == "cuda":
            info["device_name"] = torch.cuda.get_device_name(device)
    return info


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


# --------------------------------------------------------------------------- #
# Metric bookkeeping
# --------------------------------------------------------------------------- #
class AverageMeter:
    """Weighted running mean (weighted by batch size)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    m, s = divmod(seconds, 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def config_to_lines(cfg: Dict[str, Any], prefix: str = "") -> List[str]:
    """Flatten a nested config into printable `key = value` lines."""
    lines: List[str] = []
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            lines.extend(config_to_lines(value, prefix=f"{name}."))
        else:
            lines.append(f"  {name} = {value}")
    return lines
