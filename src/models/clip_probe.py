"""CLIP linear probe: frozen CLIP image encoder + one trainable linear layer.

Input: [0, 1] RGB, B x 3 x H x W. Images are resized to CLIP's input size,
normalized with CLIP's mean/std, embedded by the frozen encoder, L2-normalized,
and mapped to `num_outputs` by a linear head. Only the head is trained, so the
probe measures whether the edit classes are linearly separable in CLIP's
embedding space (as in UnivFD, Ojha et al. 2023).

Optional variants (off by default):
  input_mode="crop"  center-crop to CLIP's input size instead of resizing.
  layers=[...]       concatenate the class token of these transformer blocks
                     (1-indexed) instead of using the final embedding.

Requires `open_clip_torch`; it is imported only when a probe is built.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import register

# OpenAI CLIP normalization, used if the encoder does not carry its own
OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


class CLIPProbe(nn.Module):
    def __init__(self, num_outputs: int, arch: str = "ViT-L-14", pretrained="openai",
                 normalize: bool = True, cache_dir: str | None = None, half: bool = True,
                 feature_scale: float | None = None, input_mode: str = "resize",
                 layers: list[int] | None = None, quick_gelu: bool | None = None):
        super().__init__()
        import open_clip

        if input_mode not in ("resize", "crop"):
            raise ValueError(f"input_mode must be 'resize' or 'crop', got {input_mode!r}")
        self.input_mode = input_mode

        # The shared train.yaml uses `pretrained: true/false`
        if pretrained is True:
            pretrained = "openai"
        elif pretrained is False:
            pretrained = None

        # OpenAI's weights were trained with QuickGELU, but open_clip's ViT-L-14 uses
        # GELU. predict.py builds the model with pretrained=False, so the configs set
        # quick_gelu explicitly.
        if quick_gelu is None:
            quick_gelu = pretrained == "openai"
        self.quick_gelu = bool(quick_gelu)
        clip = open_clip.create_model(arch, pretrained=pretrained, cache_dir=cache_dir,
                                      force_quick_gelu=self.quick_gelu)
        # Keep only the image tower
        self.encoder = clip.visual
        self.encoder.requires_grad_(False)
        self.encoder.eval()

        size = getattr(self.encoder, "image_size", 224)
        self.input_size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        mean = getattr(self.encoder, "image_mean", None) or OPENAI_MEAN
        std = getattr(self.encoder, "image_std", None) or OPENAI_STD
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        self.normalize = normalize
        self.half = half   # float16 encoder on GPU; the head stays float32

        self.layers = sorted(layers) if layers else None
        self._block_tokens: dict[int, torch.Tensor] = {}
        if self.layers:
            blocks = self.encoder.transformer.resblocks
            if self.layers[0] < 1 or self.layers[-1] > len(blocks):
                raise ValueError(f"layers must be in 1..{len(blocks)}, got {self.layers}")
            for i in self.layers:
                blocks[i - 1].register_forward_hook(self._save_class_token(i))
            dim = self.encoder.transformer.width
            in_features = dim * len(self.layers)
        else:
            dim = self.encoder.output_dim
            in_features = dim

        # Unit-length features have entries around 1/sqrt(dim); scaling them back
        # up to ~1 lets the head train at a normal learning rate
        if feature_scale is None:
            feature_scale = dim ** 0.5 if normalize else 1.0
        self.feature_scale = float(feature_scale)
        self.head = nn.Linear(in_features, num_outputs)

    def _save_class_token(self, i: int):
        def hook(module, inputs, output):
            # Blocks are batch-first (B x tokens x width); token 0 is the class token
            self._block_tokens[i] = output[:, 0]
        return hook

    def train(self, mode: bool = True):
        """Only the head switches mode; the frozen encoder always stays in eval."""
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Frozen CLIP features for [0, 1] RGB images (B x D)."""
        if x.shape[-2:] != self.input_size:
            if self.input_mode == "crop":
                h, w = self.input_size
                top = (x.shape[-2] - h) // 2
                left = (x.shape[-1] - w) // 2
                x = x[..., top:top + h, left:left + w]
            else:
                x = F.interpolate(x, size=self.input_size, mode="bicubic",
                                  align_corners=False, antialias=True).clamp(0, 1)
        x = (x - self.mean) / self.std
        use_half = self.half and x.device.type in ("cuda", "mps")
        self._block_tokens.clear()
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=use_half):
            z = self.encoder(x).float()
        if self.layers:
            tokens = [self._block_tokens[i].float() for i in self.layers]
            if self.normalize:
                tokens = [F.normalize(t, dim=-1) for t in tokens]
            return torch.cat(tokens, dim=-1)
        return F.normalize(z, dim=-1) if self.normalize else z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x) * self.feature_scale)


@register("clip_probe")
def build(num_outputs: int, arch: str = "ViT-L-14", pretrained="openai",
          normalize: bool = True, cache_dir: str | None = None, half: bool = True,
          feature_scale: float | None = None, input_mode: str = "resize",
          layers: list[int] | None = None, quick_gelu: bool | None = None):
    return CLIPProbe(num_outputs, arch=arch, pretrained=pretrained, normalize=normalize,
                     cache_dir=cache_dir, half=half, feature_scale=feature_scale,
                     input_mode=input_mode, layers=layers, quick_gelu=quick_gelu)
