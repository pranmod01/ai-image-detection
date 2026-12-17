"""Shared evaluation: scores every prediction file of every run the
same way and collects one comparison table. Needs only the run folders 
written by src/train/train.py and src/train/predict.py.

  python -m src.eval.evaluate --runs results/*
  python -m src.eval.evaluate --runs results/clip_probe_ordinal results/rgb_resnet50_ordinal_all

What each predictions_<name>.csv in a run folder is used for:
  test, val          main metrics, per-class / per-edit-type table, VAE-only control,
                     confusion matrix (ordinal runs)
  *heldout*          held-out editor (SDXL) vs. the same photos in distribution;
                     real images come from the run's predictions_test.csv
  *matched*          PIL vs. InstructPix2Pix lighting pairs (test split by default)
  anything else      main metrics and per-group table

Writes:
  <run>/eval/<name>.json              all metrics for that file
  <run>/eval/per_group_<name>.csv     per class x edit_type x editor
  <run>/eval/confusion_<name>.png     ordinal runs, 5 classes
  <run>/eval/confusion3_<name>.png    ordinal runs, no edit / edit without AI / AI
  <run>/eval/pairs_<name>.csv         matched sets: one row per pair
  <summary> (default results/summary.csv)  one row per (run, prediction file),
                                      the headline numbers, for the report table
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from src.data.contract import CLASSES
from src.eval.analyses import heldout, matched_pairs, vae_control
from src.eval.metrics import (GROUPS, add_lpips, add_scores, evaluate_predictions,
                              infer_kind, per_group)

ROOT = Path(__file__).resolve().parents[2]

# Headline columns of the summary table, in order.
SUMMARY_KEYS = ["n", "acc", "balanced_acc", "mae_levels", "off_by_one_acc",
                "binary_acc", "binary_balanced_acc", "auroc_edited",
                "acc3", "balanced_acc3", "frac_ai_missed", "auroc_ai_vs_not",
                "spearman_level", "spearman_lpips", "spearman_lpips_edited",
                "mae", "rmse", "spearman_target"]


def find_runs(paths: list[str]) -> list[Path]:
    """Run folders among `paths`; a folder without predictions is searched one level down."""
    runs = []
    for p in map(Path, paths):
        p = p if p.is_absolute() else ROOT / p
        if not p.is_dir():
            continue
        if any(p.glob("predictions_*.csv")):
            runs.append(p)
        else:
            runs += sorted(d for d in p.iterdir() if d.is_dir() and any(d.glob("predictions_*.csv")))
    return sorted(set(runs))


def run_info(run: Path) -> tuple[str, str | None]:
    """(model name, label setup) from the run's config.yaml, if it has one."""
    cfg_file = run / "config.yaml"
    if not cfg_file.exists():
        return run.name, None
    cfg = yaml.safe_load(open(cfg_file)) or {}
    train = cfg.get("train", cfg)
    return train.get("model", run.name), train.get("label_setup")


def load(path: Path, label_setup: str | None, lpips_file) -> tuple[pd.DataFrame, str]:
    df = pd.read_csv(path, low_memory=False)
    kind = infer_kind(df, label_setup)
    return add_lpips(add_scores(df, kind), lpips_file), kind


def clean(obj):
    """JSON-safe: NaN -> null, numpy scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def plot_confusion(conf: list[list[int]], labels: list[str], title: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    m = np.array(conf, dtype=float)
    rows = m.sum(1, keepdims=True)
    frac = np.divide(m, rows, out=np.zeros_like(m), where=rows > 0)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if m[i, j]:
                ax.text(j, i, f"{frac[i, j]:.2f}\n({int(m[i, j])})", ha="center", va="center",
                        fontsize=7, color="white" if frac[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def evaluate_run(run: Path, lpips_file, matched_splits) -> list[dict]:
    model, label_setup = run_info(run)
    out_dir = run / "eval"
    out_dir.mkdir(exist_ok=True)
    files = {p.stem.removeprefix("predictions_"): p for p in sorted(run.glob("predictions_*.csv"))}
    test = load(files["test"], label_setup, lpips_file)[0] if "test" in files else None
    rows = []

    for name, path in files.items():
        df, kind = load(path, label_setup, lpips_file)
        row = {"run": run.name, "model": model, "kind": kind, "set": name}

        if "matched" in name:
            res, pairs = matched_pairs(df, kind, matched_splits)
            pairs.to_csv(out_dir / f"pairs_{name}.csv", index=False)
            row.update({f"matched_{k}": v for k, v in res.items() if not isinstance(v, dict)})
        elif "heldout" in name:
            res = heldout(df, test, kind)
            row.update({k: res["heldout"].get(k) for k in SUMMARY_KEYS})
            row.update({f"gap_{k}": v for k, v in res.get("gap", {}).items()})
            row.update({f"vae_{k}": v for k, v in res["vae_control"].items()
                        if not isinstance(v, dict)})
        else:
            res = evaluate_predictions(df, kind)
            res["vae_control"] = vae_control(df, kind)
            row.update({k: res.get(k) for k in SUMMARY_KEYS})
            row.update({f"vae_{k}": v for k, v in res["vae_control"].items()
                        if not isinstance(v, dict)})

        if "matched" not in name:
            per_group(df, kind).to_csv(out_dir / f"per_group_{name}.csv", index=False)
        main = res.get("heldout", res)
        if main.get("confusion"):
            plot_confusion(main["confusion"], CLASSES, f"{run.name} / {name}",
                           out_dir / f"confusion_{name}.png")
        if main.get("confusion3"):
            plot_confusion(main["confusion3"], GROUPS, f"{run.name} / {name} (3-way)",
                           out_dir / f"confusion3_{name}.png")

        with open(out_dir / f"{name}.json", "w") as f:
            json.dump(clean({"run": run.name, "model": model, "kind": kind, **res}), f, indent=1)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["results"],
                    help="run folders, or folders containing run folders (default: results)")
    ap.add_argument("--lpips", default="data/processed/lpips.csv",
                    help="per-image LPIPS for the ranking metrics ('' to skip)")
    ap.add_argument("--matched-splits", nargs="*", default=["test"],
                    help="splits used for matched pairs (default: test; none = all)")
    ap.add_argument("--summary", default="results/summary.csv", help="combined table")
    args = ap.parse_args()

    lpips_file = ROOT / args.lpips if args.lpips else None
    if lpips_file is not None and not lpips_file.exists():
        print(f"no {args.lpips}: skipping LPIPS metrics")
        lpips_file = None

    runs = find_runs(args.runs)
    if not runs:
        raise SystemExit(f"no run folders with predictions_*.csv under {args.runs}")

    rows = []
    for run in runs:
        print(f"evaluating {run.relative_to(ROOT) if run.is_relative_to(ROOT) else run}")
        rows += evaluate_run(run, lpips_file, args.matched_splits or None)

    summary = pd.DataFrame(rows)
    summary = summary.dropna(axis=1, how="all")
    out = Path(args.summary)
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False)

    show = [c for c in ["run", "set", "acc", "balanced_acc", "acc3", "auroc_edited",
                        "auroc_ai_vs_not",
                        "spearman_level", "spearman_lpips", "vae_flagged_edited_vae",
                        "gap_balanced_acc", "matched_frac_ai_higher_level"] if c in summary]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[show].round(3).to_string(index=False))
    print(f"\nWrote {out}  (+ per-run details in <run>/eval/)")


if __name__ == "__main__":
    main()
