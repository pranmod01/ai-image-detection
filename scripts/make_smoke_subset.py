"""Write a tiny copy of the metadata CSVs (N images per class per split) for a
quick CPU test of a detector. Images are not copied; rows point at the same files.

    python scripts/make_smoke_subset.py            # 16 per class per split
    python scripts/make_smoke_subset.py --n 8
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "scratch" / "smoke"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16, help="images per class per split")
    ap.add_argument("--files", nargs="+",
                    default=["metadata_real.csv", "metadata_classical.csv"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        df = pd.read_csv(SRC / name)
        small = df.groupby(["split", "class"], group_keys=False).head(args.n)
        small.to_csv(OUT / name, index=False)
        print(f"{name}: {len(small)} rows")
    print(f"Wrote {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()