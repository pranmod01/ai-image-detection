"""Block-DCT ResNet-50 (Person B): frequency input that keeps spatial layout.

Input: [0, 1] RGB, B x 3 x H x W with H, W multiples of 8. The image is
converted to YCbCr and cut into 8 x 8 blocks on the JPEG grid; each block gets
an orthonormal 2D DCT-II. The 64 coefficients of a block become channels, so a
256 x 256 image turns into a 192 x 32 x 32 map (64 frequencies x 3 colour
channels): one channel per frequency, one spatial position per block.

Unlike the full-image DCT of dct_resnet50, "energy at frequency k" means the
same thing at every position, which is what a convolution assumes, and a local
edit (inpainting) stays local.

Network, following Gueguen et al. (2018), "Faster Neural Networks Straight from
JPEG": the 32 x 32 map has the resolution a ResNet-50 has at the input of its
second stage (stride 8), so the RGB stem and first stage are replaced by a small
new stem and the ImageNet-pretrained stages 2-4 are kept.

  signed   false: log(1 + |c|), the log-magnitude used for the full-image DCT.
           true:  sign(c) * log(1 + |c|), which keeps the coefficient's sign.
  augment  training only: random horizontal flip and a random crop whose offset
           is a multiple of 8, so blocks stay on the JPEG grid. Neither changes
           brightness, colour, sharpness or compression (the classical edits).
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from src.models import register
from src.models.dct_resnet50 import dct_matrix

# ITU-R BT.601 RGB -> YCbCr, the transform JPEG uses (offsets dropped: they only
# move the DC coefficient by a constant).
YCBCR = [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]]
BLOCK = 8


class BlockDCTResNet50(nn.Module):
    def __init__(self, num_outputs: int, pretrained: bool = True, signed: bool = False,
                 augment: bool = False, crop: int = 224, dropout: float = 0.0):
        super().__init__()
        self.signed, self.augment, self.crop = signed, augment, crop
        self.register_buffer("D", dct_matrix(BLOCK), persistent=False)
        self.register_buffer("M", torch.tensor(YCBCR), persistent=False)
        c = 3 * BLOCK * BLOCK
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.stem = nn.Sequential(
            nn.BatchNorm2d(c),                       # per-frequency input normalization
            nn.Conv2d(c, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4
        # Stage 2 normally halves the resolution; the block map is already at its
        # output resolution, so its first block runs at stride 1.
        self.layer2[0].conv2.stride = (1, 1)
        self.layer2[0].downsample[0].stride = (1, 1)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(r.fc.in_features, num_outputs))

    def block_dct(self, x):
        """[0, 1] RGB, B x 3 x H x W  ->  B x 192 x H/8 x W/8."""
        b, _, h, w = x.shape
        y = torch.einsum("ij,bjhw->bihw", self.M, x * 255)
        blk = y.view(b, 3, h // BLOCK, BLOCK, w // BLOCK, BLOCK).permute(0, 1, 2, 4, 3, 5)
        c = self.D @ blk @ self.D.T                                   # B,3,h/8,w/8,8,8
        c = c.permute(0, 1, 4, 5, 2, 3).reshape(b, 3 * BLOCK * BLOCK, h // BLOCK, w // BLOCK)
        z = torch.log1p(c.abs())
        return z * c.sign() if self.signed else z

    def augment_batch(self, x):
        b, _, h, w = x.shape
        flip = torch.rand(b, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        i = int(torch.randint(0, (h - self.crop) // BLOCK + 1, (1,))) * BLOCK
        j = int(torch.randint(0, (w - self.crop) // BLOCK + 1, (1,))) * BLOCK
        return x[:, :, i:i + self.crop, j:j + self.crop]

    def forward(self, x):
        if self.training and self.augment:
            x = self.augment_batch(x)
        z = self.stem(self.block_dct(x))
        return self.head(self.layer4(self.layer3(self.layer2(z))))


@register("blockdct_resnet50")
def build(num_outputs: int, pretrained: bool = True, signed: bool = False,
          augment: bool = False, crop: int = 224, dropout: float = 0.0):
    return BlockDCTResNet50(num_outputs, pretrained, signed, augment, crop, dropout)
