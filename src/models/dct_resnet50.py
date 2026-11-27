"""DCT ResNet-50 (Person B): same backbone as rgb_resnet50, frequency-domain input.

Input: [0, 1] RGB, B x 3 x H x W. Each channel goes through an orthonormal 2D
DCT-II, then log-magnitude, following Frank et al. (2020). Log scaling matters:
raw coefficients span several orders of magnitude and the high-frequency ones,
where generator artifacts live, would otherwise be swamped by the DC term.
"""

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from src.models import register

ROOT = Path(__file__).resolve().parents[2]


def dct_matrix(n: int) -> torch.Tensor:
    """Orthonormal DCT-II matrix D, so that D @ x @ D.T is the 2D DCT of x."""
    k = torch.arange(n).unsqueeze(1).double()
    i = torch.arange(n).unsqueeze(0).double()
    d = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2 / n)
    d[0] /= math.sqrt(2)
    return d.float()


class DCTResNet50(nn.Module):
    """stats: path (relative to the repo) to per-coefficient mean / std of the
    log-DCT over the training split, from scripts/compute_dct_stats.py. With it,
    every coefficient is standardized separately, as in Frank et al.; this
    removes the average spectrum (which falls steeply with frequency and would
    otherwise dominate the input). Without it, the input is only normalized per
    channel by a BatchNorm layer."""

    def __init__(self, num_outputs: int, size: int = 256, pretrained: bool = True,
                 stats: str | None = None):
        super().__init__()
        self.register_buffer("D", dct_matrix(size), persistent=False)
        if stats:
            st = torch.load(ROOT / stats, map_location="cpu")
            self.register_buffer("mean", st["mean"])
            self.register_buffer("std", st["std"])
            self.input_norm = None
        else:
            self.input_norm = nn.BatchNorm2d(3)
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_outputs)

    def log_dct(self, x):
        z = self.D @ (x * 255) @ self.D.T
        return torch.log(z.abs() + 1e-3)

    def forward(self, x):
        z = self.log_dct(x)
        z = (z - self.mean) / self.std if self.input_norm is None else self.input_norm(z)
        return self.backbone(z)


@register("dct_resnet50")
def build(num_outputs: int, size: int = 256, pretrained: bool = True, stats: str | None = None):
    return DCTResNet50(num_outputs, size, pretrained, stats)
