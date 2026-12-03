"""Model definitions and registry.

The registry exists so extra architectures can be added later without touching
the training script. For the basic assignment only `cifar_vgg` is needed.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Type

import torch
import torch.nn as nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    ViT_B_16_Weights,
    mobilenet_v3_small,
    resnet18,
    vit_b_16,
)

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register(name: str) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    def decorator(cls: Type[nn.Module]) -> Type[nn.Module]:
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


class ConvBNReLU(nn.Module):
    """3x3 conv -> optional BatchNorm -> ReLU (the basic building block)."""

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True) -> None:
        super().__init__()
        # With BN the conv bias is redundant, so drop it (saves parameters).
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn)
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


@register("cifar_vgg")
class CifarVGG(nn.Module):
    """A VGG-style CNN sized for 32x32 inputs.

    Structure (default width=64):

        stage1: 3  -> 64    64x32x32   (2 x ConvBNReLU, MaxPool)
        stage2: 64 -> 128   128x16x16  (2 x ConvBNReLU, MaxPool)
        stage3: 128-> 256   256x8x8    (2 x ConvBNReLU, MaxPool)
        GAP -> Dropout -> Linear(256 -> 10)

    Design notes
    ------------
    * All 3x3 kernels: two stacked 3x3 have the receptive field of one 5x5 but
      fewer parameters and an extra non-linearity.
    * BatchNorm after every conv: stabilises the activation distribution, which
      is what lets plain SGD run at lr=0.1.
    * Global average pooling instead of a large FC layer: 2 570 parameters in
      the head instead of ~41 000, and it keeps spatial localisation for
      Grad-CAM later.
    * The last conv output has a 36x36 receptive field, i.e. it already sees the
      whole 32x32 image.
    """

    def __init__(
        self,
        num_classes: int = 10,
        width: int = 64,
        use_bn: bool = True,
        dropout: float = 0.5,
        blocks_per_stage: int = 2,
    ) -> None:
        super().__init__()
        channels = [width, width * 2, width * 4]

        stages: List[nn.Module] = []
        in_ch = 3
        for stage_id, out_ch in enumerate(channels):
            for _ in range(blocks_per_stage):
                stages.append(ConvBNReLU(in_ch, out_ch, use_bn=use_bn))
                in_ch = out_ch
            if stage_id < len(channels) - 1:
                stages.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*stages)

        head: List[nn.Module] = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
        if dropout and dropout > 0:
            head.append(nn.Dropout(p=float(dropout)))
        head.append(nn.Linear(channels[-1], num_classes))
        self.classifier = nn.Sequential(*head)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- #
# Transfer-learning backbones (bonus track)
# --------------------------------------------------------------------------- #
def _set_trainable(module: nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad = trainable


def _set_bn_eval(module: nn.Module) -> None:
    """Keep BatchNorm running stats frozen while the surrounding net trains."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


@register("resnet18_cifar")
class ResNet18Cifar(nn.Module):
    """torchvision ResNet-18 adapted to 32x32 CIFAR-10.

    Only the stem and the classifier are touched; layer1-4 keep the exact
    torchvision topology and (optionally) the ImageNet weights.

    stem
    ----
    * ``"s0"``     keep the pretrained 7x7 conv, change stride 2 -> 1, drop
                   maxpool. All pretrained tensors load without a shape change,
                   and layer1 still sees 32x32.
    * ``"s1"``     replace conv1 with a random 3x3/s1 conv, drop maxpool.
                   bn1 is re-initialised; recalibrate it on CIFAR afterwards.
    * ``"native"`` leave the torchvision stem untouched (use with 224x224).

    freeze
    ------
    * ``"none"``      all parameters trainable (full fine-tuning)
    * ``"backbone"``  only ``fc`` trainable (linear probe)
    * ``"layer4"``    ``layer4`` + ``fc`` trainable, everything else frozen

    With a frozen backbone the BN layers stay in eval mode; call
    :meth:`recalibrate_bn` when the backbone was randomly initialised (T4) or
    when CIFAR statistics are preferred over the pretrained ones.
    """

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        freeze: str = "none",
        stem: str = "s0",
        bn_recalib_batches: int = 0,
    ) -> None:
        super().__init__()
        if freeze not in ("none", "backbone", "layer4"):
            raise ValueError(f"unknown freeze mode: {freeze!r}")
        if stem not in ("s0", "s1", "native"):
            raise ValueError(f"unknown stem: {stem!r}")

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        if stem == "s0":
            net.conv1.stride = (1, 1)
            net.maxpool = nn.Identity()
        elif stem == "s1":
            net.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(net.conv1.weight, mode="fan_out", nonlinearity="relu")
            net.maxpool = nn.Identity()
            nn.init.ones_(net.bn1.weight)
            nn.init.zeros_(net.bn1.bias)
            net.bn1.running_mean.zero_()
            net.bn1.running_var.fill_(1.0)
        # stem == "native": keep torchvision's 7x7/s2 conv + maxpool.

        in_features = net.fc.in_features
        net.fc = nn.Linear(in_features, num_classes)

        self.net = net
        self.freeze = freeze
        self.stem = stem
        self.bn_recalib_batches = int(bn_recalib_batches)
        self._apply_freeze()

    def _apply_freeze(self) -> None:
        if self.freeze == "none":
            return
        _set_trainable(self.net, False)
        if self.freeze in ("backbone", "layer4"):
            _set_trainable(self.net.fc, True)
        if self.freeze == "layer4":
            _set_trainable(self.net.layer4, True)

    def train(self, mode: bool = True) -> "ResNet18Cifar":
        super().train(mode)
        if self.freeze in ("backbone", "layer4"):
            _set_bn_eval(self.net)
            if mode and self.freeze == "layer4":
                for m in self.net.layer4.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.train()
        return self

    @torch.no_grad()
    def recalibrate_bn(
        self,
        loader,
        device: torch.device,
        batches: int = 200,
    ) -> None:
        """Update BN running stats on the target train set (conv weights frozen)."""
        self.eval()
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
        non_blocking = device.type == "cuda"
        for i, (images, _) in enumerate(loader):
            if i >= batches:
                break
            self.net(images.to(device, non_blocking=non_blocking))
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@register("mobilenet_v3_small")
class MobileNetV3Small(nn.Module):
    """torchvision MobileNetV3-Small with a fresh 10-class head.

    The native 3x3/s2 stem is kept. At 32x32 the final feature map collapses
    to 1x1 (576 channels), so the main efficiency run uses 224x224; a 32x32
    variant can be run as an explicit resolution ablation.
    """

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        freeze: str = "none",
    ) -> None:
        super().__init__()
        if freeze not in ("none", "backbone"):
            raise ValueError(f"unknown freeze mode: {freeze!r}")

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        net = mobilenet_v3_small(weights=weights)
        in_features = net.classifier[3].in_features
        net.classifier[3] = nn.Linear(in_features, num_classes)

        self.net = net
        self.freeze = freeze
        if freeze == "backbone":
            _set_trainable(net, False)
            _set_trainable(net.classifier[3], True)

    def train(self, mode: bool = True) -> "MobileNetV3Small":
        super().train(mode)
        if self.freeze == "backbone":
            _set_bn_eval(self.net)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@register("vit_b_16")
class ViTB16(nn.Module):
    """torchvision ViT-B/16 (Base, patch 16, 224x224 input) with a 10-class head."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = True,
        freeze: str = "none",
    ) -> None:
        super().__init__()
        if freeze not in ("none", "backbone"):
            raise ValueError(f"unknown freeze mode: {freeze!r}")

        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        net = vit_b_16(weights=weights)
        in_features = net.heads.head.in_features
        net.heads.head = nn.Linear(in_features, num_classes)

        self.net = net
        self.freeze = freeze
        if freeze == "backbone":
            _set_trainable(net, False)
            _set_trainable(net.heads, True)

    def train(self, mode: bool = True) -> "ViTB16":
        super().train(mode)
        if self.freeze == "backbone":
            self.net.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate the model described by the `model:` section of the config."""
    model_cfg = dict(cfg["model"])
    name = model_cfg.pop("name")
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")
    model_cfg.setdefault("num_classes", int(cfg.get("data", {}).get("num_classes", 10)))
    return MODEL_REGISTRY[name](**model_cfg)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
