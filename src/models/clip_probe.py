"""CLIP linear probe (Person C): frozen CLIP image encoder + one trainable linear layer.

Input: [0, 1] RGB, B x 3 x H x W (the shared dataset's 256 x 256 standardized
images). Inside `forward`, images are resized to CLIP's input size, normalized
with CLIP's own mean/std, embedded by the frozen encoder, L2-normalized, and
mapped to `num_outputs` by a linear head.

Why a frozen encoder: the probe asks whether the edit classes are already
linearly separable in CLIP's general-purpose embedding space (as in UnivFD,
Ojha et al. 2023), so only the head is trained. That keeps it a fair contrast
with the end-to-end trained ResNets.

Works with every label setup in src/train/train.py, because the head's width
is the `num_outputs` the training script passes in (4 for ordinal, 1 for
regression).

Requires `open_clip_torch` (in requirements.txt). It is imported only when a
probe is built, so importing src.models never fails for the other detectors on
a machine without it.

Pretrained weights are downloaded on first use (ViT-L-14/openai is ~900 MB) to
`cache_dir`, or to the Hugging Face cache (HF_HOME) if unset. On clusters with
a small home quota, point either at group storage.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import register

# CLIP's normalization constants (OpenAI CLIP). Used only if the loaded model doesn't carry its own (open_clip normally attaches them to `model.visual`).
OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPProbe(nn.Module):
    def __init__(self, num_outputs: int, arch: str = "ViT-L-14", pretrained="openai",
                 normalize: bool = True, cache_dir: str | None = None, half: bool = True,
                 feature_scale: float | None = None):
        super().__init__()
        import open_clip

        # The shared train.yaml uses `pretrained: true/false`; accept that too.
        if pretrained is True:
            pretrained = "openai"
        elif pretrained is False:
            pretrained = None

        clip = open_clip.create_model(arch, pretrained=pretrained, cache_dir=cache_dir)
        # Keep only the image tower; the text tower is never used.
        self.encoder = clip.visual
        self.encoder.requires_grad_(False)
        self.encoder.eval()

        size = getattr(self.encoder, "image_size", 224)
        self.input_size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        mean = getattr(self.encoder, "image_mean", None) or OPENAI_MEAN
        std = getattr(self.encoder, "image_std", None) or OPENAI_STD
        # Non-persistent: constants, not weights, so they stay out of best.pt.
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        self.normalize = normalize
        # Run the frozen encoder in float16 on a GPU (CUDA or Apple MPS): ~3x faster,
        # embeddings match float32 to cosine similarity > 0.9999. The head stays float32.
        self.half = half
        # Unit-length embeddings have tiny coordinates (~1/sqrt(D) = 0.036 for D=768),
        # so a linear head on them needs very large weights and learns very slowly
        # at the shared learning rate. Scaling by sqrt(D) puts each coordinate at
        # ~1 (the same role as CLIP's own logit scale). Default: sqrt(D) when
        # normalizing, else 1.
        dim = self.encoder.output_dim
        if feature_scale is None:
            feature_scale = dim ** 0.5 if normalize else 1.0
        self.feature_scale = float(feature_scale)
        self.head = nn.Linear(dim, num_outputs)

    def train(self, mode: bool = True):
        """train.py calls model.train() every epoch; only the head may switch
        mode. The encoder stays in eval so it behaves identically in training
        and evaluation (no dropout)."""
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen CLIP embedding for [0, 1] RGB images (B x D). Also used later
        for embedding analysis and CLIP semantic distance."""
        if x.shape[-2:] != self.input_size:
            # Crop would cut off the image borders where an inpainted region may sit.
            x = F.interpolate(x, size=self.input_size, mode="bicubic",
                              align_corners=False, antialias=True).clamp(0, 1)
        x = (x - self.mean) / self.std
        use_half = self.half and x.device.type in ("cuda", "mps")
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=use_half):
            z = self.encoder(x).float()
        return F.normalize(z, dim=-1) if self.normalize else z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x) * self.feature_scale)


@register("clip_probe")
def build(num_outputs: int, arch: str = "ViT-L-14", pretrained="openai",
          normalize: bool = True, cache_dir: str | None = None, half: bool = True,
          feature_scale: float | None = None):
    return CLIPProbe(num_outputs, arch=arch, pretrained=pretrained, normalize=normalize,
                     cache_dir=cache_dir, half=half, feature_scale=feature_scale)
