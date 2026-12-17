"""Example images for a run: what it gets right and where it goes wrong.

Each grid shows sampled images next to their original photo, labeled with the
edit type, true class, prediction and LPIPS to the original.

Ordinal runs: correct_<class>.png for each class, and <true>_as_<pred>.png for
each kind of 3-way mistake (ai_as_no_edit and ai_as_edit_no_ai are AI edits
that fooled the detector).
Regression and score runs: class_<class>.png, plus over_/under_<class>.png with
the highest and lowest scores in each class.
Also writes cases.csv with every image in every case.

  python scripts/show_examples.py --run results/clip_probe_layers_ordinal
  python scripts/show_examples.py --run results/rgb_resnet50_ordinal --set heldout_sdxl --n 12
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.contract import CLASSES  # noqa: E402
from src.eval.evaluate import run_info  # noqa: E402
from src.eval.metrics import (CLASS_TO_GROUP, GROUPS, LEVEL_TO_GROUP, add_lpips,  # noqa: E402
                              add_scores, infer_kind)

matplotlib.use("Agg")


def cases_ordinal(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    true_g = df["class"].map(CLASS_TO_GROUP)
    pred_g = df["pred"].astype(int).map(lambda p: LEVEL_TO_GROUP[p])
    cases = {}
    for c in CLASSES:
        cases[f"correct_{c}"] = df[(df["class"] == c) & (df["pred"] == df["true_level"])]
    for t, tg in enumerate(GROUPS):
        for p, pg in enumerate(GROUPS):
            if t != p:
                # most confident mistakes first: furthest predicted level from the truth
                d = df[(true_g == t) & (pred_g == p)]
                cases[f"{tg}_as_{pg}"] = d.iloc[np.argsort(-np.abs(d["level_score"] - d["true_level"]))]
    return cases


def cases_score(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cases = {}
    for c in CLASSES:
        d = df[df["class"] == c].sort_values("level_score")
        if d.empty:
            continue
        cases[f"class_{c}"] = d
        cases[f"over_{c}"] = d.iloc[::-1]
        cases[f"under_{c}"] = d
    return cases


def label(r: pd.Series, kind: str) -> str:
    lp = "" if pd.isna(r.get("lpips")) else f"  LPIPS {r['lpips']:.2f}"
    if kind == "ordinal":
        pred = f"pred {CLASSES[int(r['pred'])]}"
    else:
        pred = f"score {r['level_score']:.3f}"
    return f"{r['class']} / {r['edit_type']} ({r['editor']}){lp}\n{pred}"


def grid(rows: pd.DataFrame, title: str, kind: str, data_root: Path, out: Path) -> None:
    ncol = 4
    # Edited images are shown next to their original (2 pairs per row); real ones alone
    per_row = ncol if (rows["class"] == "real").all() else 2
    nrow = int(np.ceil(len(rows) / per_row))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.6, nrow * 2.9), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (_, r) in enumerate(rows.iterrows()):
        col = (i % per_row) * (ncol // per_row)
        a = axes[i // per_row, col]
        a.imshow(Image.open(data_root / r["path"]).convert("RGB"))
        a.set_title(label(r, kind), fontsize=6.5, loc="left")
        orig = data_root / "processed/real" / f"{r['source_id']}.jpg"
        if per_row == 2 and r["class"] != "real" and orig.exists():
            b = axes[i // per_row, col + 1]
            b.imshow(Image.open(orig).convert("RGB"))
            b.set_title("original", fontsize=6.5, loc="left")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder, e.g. results/<run_name>")
    ap.add_argument("--set", default="test", help="predictions_<set>.csv (default: test)")
    ap.add_argument("--n", type=int, default=8, help="images per grid (default: 8)")
    ap.add_argument("--pick", choices=["random", "top"], default="random",
                    help="random sample of each case, or its most extreme images (default: random)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--lpips", default="data/processed/lpips.csv")
    ap.add_argument("--out", help="output folder (default: <run>/examples/<set>)")
    args = ap.parse_args()

    run = ROOT / args.run
    _, label_setup = run_info(run)
    df = pd.read_csv(run / f"predictions_{args.set}.csv", low_memory=False)
    kind = infer_kind(df, label_setup)
    lpips_file = ROOT / args.lpips
    df = add_lpips(add_scores(df, kind), lpips_file if lpips_file.exists() else None)
    out = Path(args.out) if args.out else run / "examples" / args.set
    out.mkdir(parents=True, exist_ok=True)

    cases = cases_ordinal(df) if kind == "ordinal" else cases_score(df)
    listing, rng = [], np.random.default_rng(args.seed)
    for name, d in cases.items():
        if not name.startswith(("over_", "under_")):
            listing.append(d.assign(case=name))
        if d.empty:
            print(f"{name:28} 0 images")
            continue
        if args.pick == "top" or name.startswith(("over_", "under_")):
            rows = d.head(args.n)
        else:
            rows = d.iloc[np.sort(rng.choice(len(d), min(args.n, len(d)), replace=False))]
        grid(rows, f"{run.name} / {args.set} / {name}  ({len(d)} images, {len(rows)} shown)",
             kind, ROOT / args.data_root, out / f"{name}.png")
        print(f"{name:28} {len(d):5} images")

    cols = ["case", "image_id", "source_id", "path", "class", "edit_type", "editor", "lpips",
            "pred", "level_score", "edit_score"]
    pd.concat(listing)[lambda d: [c for c in cols if c in d]].to_csv(out / "cases.csv", index=False)
    print(f"Wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
