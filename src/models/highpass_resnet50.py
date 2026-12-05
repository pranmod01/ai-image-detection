"""High-pass ResNet-50 (Person B): frequency input in the pixel domain.

Input: [0, 1] RGB, B x 3 x H x W. A Gaussian-blurred copy is subtracted from
the image, leaving only the fine detail (the high-frequency residual), where
resampling, compression and generator traces sit and most of the photo's
content does not. The residual goes to a standard ImageNet-pretrained ResNet-50,
so the network is the same as rgb_resnet50 and only the input differs.

  augment  training only: random horizontal flip and a random crop whose offset
           is a multiple of 8, so the JPEG block grid keeps its position.
           Neither changes brightness, colour, sharpness or compression (the
           classical edits). Evaluation always uses the full image.
  init_from  path (relative to the repo) to another run's best.pt. Its weights
           are loaded for everything except the output layer, e.g. to start the
           regression run from the trained ordinal detector.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

from src.models import register

ROOT = Path(__file__).resolve().parents[2]


class HighPassResNet50(nn.Module):
    def __init__(self, num_outputs: int, pretrained: bool = True, sigma: float = 1.0,
                 augment: bool = False, crop: int = 224):
        super().__init__()
        self.augment, self.crop = augment, crop
        r = max(1, round(3 * sigma))
        g = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * sigma ** 2))
        self.register_buffer("g", (g / g.sum()), persistent=False)
        self.r = r
        self.input_norm = nn.BatchNorm2d(3)          # the residual is tiny; rescale it
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_outputs)

    def residual(self, x):
        c = x.shape[1]
        p = F.pad(x, (self.r,) * 4, mode="reflect")
        p = F.conv2d(p, self.g.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        p = F.conv2d(p, self.g.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
        return x - p

    def augment_batch(self, x):
        b, _, h, w = x.shape
        flip = torch.rand(b, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        i = int(torch.randint(0, (h - self.crop) // 8 + 1, (1,))) * 8
        j = int(torch.randint(0, (w - self.crop) // 8 + 1, (1,))) * 8
        return x[:, :, i:i + self.crop, j:j + self.crop]

    def forward(self, x):
        if self.training and self.augment:
            x = self.augment_batch(x)
        return self.backbone(self.input_norm(self.residual(x) * 255))

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.backbone.layer4[-1]


@register("highpass_resnet50")
def build(num_outputs: int, pretrained: bool = True, sigma: float = 1.0,
          augment: bool = False, crop: int = 224, init_from: str | None = None):
    model = HighPassResNet50(num_outputs, pretrained, sigma, augment, crop)
    if init_from and pretrained:      # predict.py passes pretrained=False: best.pt follows
        state = torch.load(ROOT / init_from, map_location="cpu")
        state = {k: v for k, v in state.items() if not k.startswith("backbone.fc.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith("backbone.fc.") for k in missing)
    return model
