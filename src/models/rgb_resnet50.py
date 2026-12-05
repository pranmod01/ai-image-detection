"""RGB ResNet-50: ImageNet-pretrained, fine-tuned end-to-end on raw pixels.

Input: [0, 1] RGB, B x 3 x H x W (256 x 256 from the shared pipeline). The model
applies ImageNet normalization itself, so data loading is identical for every
detector. Follows Wang et al. (2020): a standard ImageNet ResNet-50 with its
1000-class layer replaced by a task head, and every layer updated in training.

No augmentation: the shared dataset has none, and color, blur or JPEG
augmentation would mimic the classical edits the model is meant to tell apart.
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from src.models import register

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RGBResNet50(nn.Module):
    def __init__(self, num_outputs: int, pretrained: bool = True):
        super().__init__()
        # Constants, not learned; persistent=False keeps them out of the checkpoint.
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
                             persistent=False)
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_outputs)

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)

    @property
    def gradcam_layer(self) -> nn.Module:
        """Last conv block, the standard Grad-CAM target for ResNets."""
        return self.backbone.layer4[-1]


@register("rgb_resnet50")
def build(num_outputs: int, pretrained: bool = True):
    return RGBResNet50(num_outputs, pretrained)