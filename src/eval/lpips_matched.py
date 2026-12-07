"""Held-out editor at matched edit size (Person B).

SDXL changes an image less than SD 1.5 at the same strength or mask (lower
LPIPS to the source photo), so part of the drop on the held-out set could come
from smaller edits and not from the unfamiliar editor. This compares the two
editors on images with the same LPIPS:

  bins      per LPIPS bin and editor: how the detector scores the images
  matched   each SDXL image paired one-to-one with an SD 1.5 test image of the
            same edit type whose LPIPS is within --caliper; metrics on the pairs

Uses the same files and score columns as src/eval/evaluate.py. For each run
that has predictions_test.csv and a predictions_*heldout*.csv:

  python -m src.eval.lpips_matched --runs results/highpass_resnet50_aug_ordinal

Writes:
  <run>/eval/lpips_bins_<name>.csv      one row per edit type x LPIPS bin x editor
  <run>/eval/lpips_matched_<name>.csv   one row per edit type (+ "all"), all images
                                        and LPIPS-matched pairs side by side
  <summary> (default results/summary_lpips_matched.csv)  the "all" rows of every run
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.analyses import HELDOUT_EDIT_TYPES
from src.eval.evaluate import ROOT, find_runs, load, run_info
from src.eval.metrics import _auc

BINS = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 1.0]


def describe(d: pd.DataFrame, reals: pd.DataFrame, kind: str) -> dict:
    """How the detector scores the edited images `d`; AUROC is against `reals`."""
    out = {"n": int(len(d)),
           "mean_lpips": d["lpips"].mean(),
           "mean_level_score": d["level_score"].mean(),
           "auroc_vs_real": _auc(np.r_[np.zeros(len(reals)), np.ones(len(d))],
                                 np.r_[reals["edit_score"], d["edit_score"]]) if len(d) else None}
    if kind == "ordinal":
        out["flagged_edited"] = (d["pred"] >= 1).mean()      # not called real
        out["flagged_ai"] = (d["pred"] >= 2).mean()          # called vae_only or above
        out["acc"] = (d["pred"] == d["true_level"]).mean()
        out["mean_pred_level"] = d["pred"].mean()
    return out


def pair_by_lpips(a: pd.DataFrame, b: pd.DataFrame, caliper: float) -> tuple[list, list]:
    """Greedy one-to-one pairing of rows of `a` and `b` in LPIPS order: each row
    is used at most once and paired rows differ by at most `caliper`."""
    a, b = a.sort_values("lpips"), b.sort_values("lpips")
    la, lb = a["lpips"].to_numpy(), b["lpips"].to_numpy()
    ia, ib, i, j = [], [], 0, 0
    while i < len(a) and j < len(b):
        if abs(la[i] - lb[j]) <= caliper:
            ia.append(a.index[i]); ib.append(b.index[j]); i += 1; j += 1
        elif la[i] < lb[j]:
            i += 1
        else:
            j += 1
    return ia, ib


def compare(held: pd.DataFrame, test: pd.DataFrame, kind: str, caliper: float):
    """(bins table, matched table) for one run."""
    photos = set(held["source_id"])
    same = test[test["source_id"].isin(photos)]
    reals = same[same["class"] == "real"]
    types = sorted(set(held["edit_type"]) & (HELDOUT_EDIT_TYPES - {"none"}))
    sides = {"in_distribution": same[same["edit_type"].isin(types)].dropna(subset=["lpips"]),
             "heldout": held[held["edit_type"].isin(types)].dropna(subset=["lpips"])}

    bins = []
    for side, d in sides.items():
        cut = pd.cut(d["lpips"], BINS, include_lowest=True)
        for (etype, b), g in d.groupby(["edit_type", cut], observed=True):
            bins.append({"edit_type": etype, "lpips_bin": f"{b.left:.2f}-{b.right:.2f}",
                         "side": side, **describe(g, reals, kind)})
        for b, g in d.groupby(cut, observed=True):
            bins.append({"edit_type": "all", "lpips_bin": f"{b.left:.2f}-{b.right:.2f}",
                         "side": side, **describe(g, reals, kind)})
    bins = pd.DataFrame(bins).sort_values(["edit_type", "lpips_bin", "side"])

    ind, out = sides["in_distribution"], sides["heldout"]
    pairs_in, pairs_out = [], []
    rows = []

    def row(etype, sample, d_in, d_out):
        r = {"edit_type": etype, "sample": sample}
        for side, d in (("in_distribution", d_in), ("heldout", d_out)):
            r.update({f"{k}_{side}": v for k, v in describe(d, reals, kind).items()})
        for k in ("auroc_vs_real", "flagged_edited", "flagged_ai", "acc", "mean_level_score"):
            a, b = r.get(f"{k}_in_distribution"), r.get(f"{k}_heldout")
            if a is not None and b is not None:
                r[f"gap_{k}"] = a - b
        return r

    for etype in types:
        a, b = ind[ind["edit_type"] == etype], out[out["edit_type"] == etype]
        ia, ib = pair_by_lpips(a, b, caliper)
        pairs_in += ia; pairs_out += ib
        rows.append(row(etype, "all images", a, b))
        rows.append(row(etype, "lpips matched", a.loc[ia], b.loc[ib]))
    rows.append(row("all", "all images", ind, out))
    rows.append(row("all", "lpips matched", ind.loc[pairs_in], out.loc[pairs_out]))
    return bins, pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["results"])
    ap.add_argument("--lpips", default="data/processed/lpips.csv")
    ap.add_argument("--caliper", type=float, default=0.01,
                    help="largest LPIPS difference within a matched pair (default 0.01)")
    ap.add_argument("--summary", default="results/summary_lpips_matched.csv")
    args = ap.parse_args()

    lpips_file = ROOT / args.lpips
    if not lpips_file.exists():
        raise SystemExit(f"no {args.lpips}: run scripts/compute_lpips.py first")

    summary = []
    for run in find_runs(args.runs):
        model, label_setup = run_info(run)
        files = {p.stem.removeprefix("predictions_"): p for p in sorted(run.glob("predictions_*.csv"))}
        held_names = [n for n in files if "heldout" in n]
        if "test" not in files or not held_names:
            continue
        test, kind = load(files["test"], label_setup, lpips_file)
        out_dir = run / "eval"
        out_dir.mkdir(exist_ok=True)
        for name in held_names:
            held, _ = load(files[name], label_setup, lpips_file)
            bins, matched = compare(held, test, kind, args.caliper)
            bins.round(4).to_csv(out_dir / f"lpips_bins_{name}.csv", index=False)
            matched.round(4).to_csv(out_dir / f"lpips_matched_{name}.csv", index=False)
            top = matched[matched["edit_type"] == "all"]
            summary.append(top.assign(run=run.name, model=model, kind=kind, set=name,
                                      caliper=args.caliper))
            print(f"evaluated {run.name} / {name}")

    if not summary:
        raise SystemExit("no run with both predictions_test.csv and a held-out predictions file")
    summary = pd.concat(summary, ignore_index=True)
    lead = ["run", "model", "kind", "set", "caliper", "edit_type", "sample"]
    summary = summary[lead + [c for c in summary.columns if c not in lead]].dropna(axis=1, how="all")
    out = Path(args.summary)
    out = out if out.is_absolute() else ROOT / out
    summary.round(4).to_csv(out, index=False)

    show = [c for c in ["run", "sample", "n_heldout", "mean_lpips_in_distribution",
                        "mean_lpips_heldout", "auroc_vs_real_in_distribution",
                        "auroc_vs_real_heldout", "flagged_ai_in_distribution",
                        "flagged_ai_heldout", "gap_mean_level_score"] if c in summary]
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary[show].round(3).to_string(index=False))
    print(f"\nWrote {out}  (+ lpips_bins_*.csv, lpips_matched_*.csv in <run>/eval/)")


if __name__ == "__main__":
    main()
