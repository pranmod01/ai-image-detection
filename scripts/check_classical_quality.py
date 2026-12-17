"""Quality check for the classical edits: do they look like ordinary touch-ups?

For each classical operation (the recipe's main operation, metadata edit_type)
this draws original / edited pairs, labeled with the full recipe and LPIPS:

  random_<op>.png    random edits                 (what a typical edit looks like)
  extreme_<op>.png   the highest-LPIPS edits      (the strongest ones: are any broken?)
  overview.png       2 random + 2 extreme per op  (one figure for the report)

and measures clipping, the usual way a tone edit goes wrong (blown highlights,
crushed shadows): the share of pixels with luminance <= 5 or >= 250, before
and after the edit.

  stats.csv          per operation: count, LPIPS (median / p95 / max), number of
                     operations per recipe, clipping before / after, and how many
                     edits add more than --clip-flag of clipped pixels
  flagged.csv        those edits, worst first (look at them)

Run from the repo root (CPU, a minute or two):
  python scripts/check_classical_quality.py
  python scripts/check_classical_quality.py --split test --n 8
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
matplotlib.use("Agg")

OPS = ["brightness", "contrast", "saturation", "white_balance", "crop", "sharpen", "jpeg"]


def describe_op(op: dict) -> str:
    """Short label for one operation of a recipe."""
    n, p = op["name"], op["params"]
    if n in ("brightness", "contrast", "saturation"):
        return f"{n} x{p['factor']:.2f}"
    if n == "white_balance":
        return f"{'warmer' if p['shift'] > 0 else 'cooler'} {abs(p['shift']) * 100:.0f}%"
    if n == "crop":
        return f"crop {p['keep'] * 100:.0f}%"
    if n == "sharpen":
        return f"sharpen {p['percent']}%"
    if n == "jpeg":
        return f"jpeg q{p['quality']}"
    return n


def recipe_label(params: str) -> str:
    try:
        return " + ".join(describe_op(o) for o in json.loads(params))
    except (TypeError, ValueError, KeyError):
        return ""


def clipped(path: Path) -> float:
    """Share of pixels that are blown out or crushed: luminance >= 250 or <= 5."""
    y = np.asarray(Image.open(path).convert("L"))
    return float(((y <= 5) | (y >= 250)).mean())


def grid(rows: pd.DataFrame, title: str, data_root: Path, out: Path, pairs_per_row: int = 2,
         dpi: int = 130):
    ncol = 2 * pairs_per_row
    nrow = int(np.ceil(len(rows) / pairs_per_row))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.4, nrow * 2.75), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (_, r) in enumerate(rows.iterrows()):
        a, b = axes[i // pairs_per_row, 2 * (i % pairs_per_row)], \
            axes[i // pairs_per_row, 2 * (i % pairs_per_row) + 1]
        a.imshow(Image.open(data_root / r["orig_path"]).convert("RGB"))
        a.set_title("original", fontsize=6.5, loc="left")
        b.imshow(Image.open(data_root / r["path"]).convert("RGB"))
        b.set_title(f"{r['recipe']}\nLPIPS {r['lpips']:.3f}", fontsize=6.5, loc="left")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default="data/processed/metadata_classical.csv")
    ap.add_argument("--lpips", default="data/processed/lpips.csv")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", default="all", help="train / val / test, or all (default)")
    ap.add_argument("--n", type=int, default=6, help="pairs per random / extreme grid")
    ap.add_argument("--clip-flag", type=float, default=0.05,
                    help="flag edits that add more than this share of clipped pixels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/quality/classical")
    args = ap.parse_args()

    data_root = ROOT / args.data_root
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / args.metadata, low_memory=False)
    df = df.loc[:, ~df.columns.duplicated()]
    if args.split != "all":
        df = df[df["split"] == args.split]
    lp_file = ROOT / args.lpips
    if lp_file.exists():   # same LPIPS as the rest of the project
        df["lpips"] = df["image_id"].map(pd.read_csv(lp_file).set_index("image_id")["lpips"])
    df["orig_path"] = "processed/real/" + df["source_id"] + ".jpg"
    df = df[[(data_root / p).exists() for p in df["orig_path"]]].reset_index(drop=True)
    df["recipe"] = df["params"].map(recipe_label)
    df["n_ops"] = df["params"].map(lambda p: len(json.loads(p)))

    print(f"Measuring clipping on {len(df)} edits and their originals...")
    df["clip_orig"] = [clipped(data_root / p) for p in df["orig_path"]]
    df["clip_edit"] = [clipped(data_root / p) for p in df["path"]]
    df["clip_added"] = df["clip_edit"] - df["clip_orig"]
    df["flagged"] = df["clip_added"] > args.clip_flag

    g = df.groupby("edit_type")
    stats = pd.DataFrame({
        "n": g.size(),
        "lpips_median": g["lpips"].median(),
        "lpips_p95": g["lpips"].quantile(0.95),
        "lpips_max": g["lpips"].max(),
        "mean_n_ops": g["n_ops"].mean(),
        "clip_orig_mean": g["clip_orig"].mean(),
        "clip_edit_mean": g["clip_edit"].mean(),
        "n_flagged": g["flagged"].sum(),
    }).reindex([o for o in OPS if o in g.groups])
    stats.loc["all"] = [len(df), df["lpips"].median(), df["lpips"].quantile(0.95),
                        df["lpips"].max(), df["n_ops"].mean(), df["clip_orig"].mean(),
                        df["clip_edit"].mean(), df["flagged"].sum()]
    stats.round(4).to_csv(out / "stats.csv")
    cols = ["image_id", "edit_type", "recipe", "lpips", "clip_orig", "clip_edit", "clip_added", "path"]
    df[df["flagged"]].sort_values("clip_added", ascending=False)[cols].round(4).to_csv(
        out / "flagged.csv", index=False)

    rng = np.random.default_rng(args.seed)
    overview = []
    for op in stats.index.drop("all"):
        d = df[df["edit_type"] == op]
        rand = d.iloc[np.sort(rng.choice(len(d), min(args.n, len(d)), replace=False))]
        ext = d.sort_values("lpips", ascending=False).head(args.n)
        grid(rand, f"classical / {op}: random edits ({len(d)} total)", data_root,
             out / f"random_{op}.png")
        grid(ext, f"classical / {op}: highest-LPIPS edits", data_root, out / f"extreme_{op}.png")
        overview.append(pd.concat([rand.head(2), ext.head(2)]))
    grid(pd.concat(overview), "Classical edits: 2 random + 2 highest-LPIPS per operation "
         "(main operation; recipes may add 1-2 more)", data_root, out / "overview.png",
         pairs_per_row=4, dpi=90)

    with pd.option_context("display.width", 200):
        print(stats.round(3).to_string())
    print(f"\n{int(df['flagged'].sum())} of {len(df)} edits add more than "
          f"{args.clip_flag:.0%} clipped pixels (see flagged.csv); "
          f"{int((df['clip_added'] > 0.3).sum())} add more than 30%")
    print(f"Wrote {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
