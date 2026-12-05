"""Edit magnitude for every image: LPIPS between the image and its source photo.

This is the regression target ("how much did the image change?"). It is
measured the same way for every class, on the standardized images the
detectors see, with the same LPIPS model (AlexNet) as the classical filter and
the IP2P check:

    real                 0
    classical            the `lpips` column make_classical.py already wrote. It
                         compares against the equally cropped source, so a crop
                         is not counted as a content change.
    everything else      LPIPS(data/processed/real/<source_id>.jpg, image)

Output: data/processed/lpips.csv with columns image_id, lpips (one row per
image in the given metadata files).

Usage (CPU is fine; a few minutes):
    python scripts/compute_lpips.py
    python scripts/compute_lpips.py --metadata data/processed/metadata_diffusion.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / yaml.safe_load(open(ROOT / "configs" / "data.yaml"))["data_root"]
DEFAULT_METADATA = ["metadata_real.csv", "metadata_classical.csv", "metadata_diffusion.csv",
                    "metadata_matched_ip2p.csv", "metadata_matched_classical.csv",
                    "metadata_heldout_sdxl.csv"]


class Pairs(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    @staticmethod
    def load(path: Path) -> torch.Tensor:
        x = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(x).permute(2, 0, 1)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.load(DATA / r["source_path"]), self.load(DATA / r["path"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", nargs="+",
                    default=[str(DATA / "processed" / m) for m in DEFAULT_METADATA])
    ap.add_argument("--out", default=str(DATA / "processed" / "lpips.csv"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(m) for m in args.metadata if Path(m).exists()],
                   ignore_index=True).drop_duplicates("image_id")
    if "lpips" not in df:
        df["lpips"] = np.nan
    df.loc[df["class"] == "real", "lpips"] = 0.0
    stored = (df["class"] == "classical") & df["lpips"].notna()
    todo = df[~stored & (df["class"] != "real")].copy()
    real = pd.read_csv(DATA / "processed" / "metadata_real.csv").set_index("source_id")["path"]
    todo["source_path"] = todo["source_id"].map(real)
    print(f"{len(df)} images: {int((df['class'] == 'real').sum())} real (0), "
          f"{int(stored.sum())} classical (stored), {len(todo)} to compute")

    import lpips
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    scores = []
    with torch.no_grad():
        for a, b in tqdm(DataLoader(Pairs(todo), batch_size=args.batch_size,
                                    num_workers=args.workers), desc="lpips"):
            scores += model(a.to(device), b.to(device)).flatten().tolist()
    df.loc[todo.index, "lpips"] = scores

    df[["image_id", "lpips"]].round({"lpips": 4}).to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
