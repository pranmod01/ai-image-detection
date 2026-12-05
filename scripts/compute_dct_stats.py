"""Per-coefficient log-DCT statistics for dct_resnet50 (Frank et al. style).

Mean and standard deviation of every log-DCT coefficient (3 x H x W) over the
TRAIN split only, after the same filters as training. dct_resnet50 standardizes
its input with them when model_kwargs.stats points at the output file.

Usage:
    python scripts/compute_dct_stats.py --config configs/train.yaml
Output: data/processed/dct_stats.pt  ({"mean", "std", "n"})
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import EditDataset, apply_filters, load_metadata  # noqa: E402
from src.models.dct_resnet50 import DCTResNet50  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "train.yaml"))
    ap.add_argument("--out", default="data/processed/dct_stats.pt")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_cfg = yaml.safe_load(open(ROOT / cfg["data_config"]))
    df = apply_filters(load_metadata([ROOT / p for p in cfg["metadata"]]), cfg.get("filters", {}))
    df = df[df["split"] == "train"].assign(target=0.0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DCTResNet50(1, data_cfg["preprocess"]["size"], pretrained=False).to(device)

    n, s1, s2 = 0, 0.0, 0.0
    loader = DataLoader(EditDataset(df, ROOT / data_cfg["data_root"]), batch_size=128,
                        num_workers=8)
    with torch.no_grad():
        for x, _, _ in tqdm(loader, desc="dct stats"):
            z = model.log_dct(x.to(device)).double()
            n, s1, s2 = n + len(z), s1 + z.sum(0), s2 + (z * z).sum(0)
    mean = s1 / n
    std = (s2 / n - mean * mean).clamp_min(1e-8).sqrt()
    torch.save({"mean": mean.float().cpu(), "std": std.float().cpu(), "n": n}, ROOT / args.out)
    print(f"Wrote {args.out} from {n} train images")


if __name__ == "__main__":
    main()
