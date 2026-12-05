"""Score any metadata CSV with a trained detector, without retraining.

train.py only evaluates the val/test split of the data a model was trained on.
This script loads a finished run (its config.yaml and best.pt) and scores any
images: the held-out editor set, the VAE-only control, matched pairs, or a whole
new metadata file. Works for every registered detector.

  python -m src.train.predict --run results/<run_name> \
      --metadata data/processed/metadata_heldout.csv --name heldout

  # only some rows:
  python -m src.train.predict --run results/<run_name> \
      --metadata data/processed/metadata_diffusion.csv --name vae_test \
      --classes vae_only --split test

Writes <run>/predictions_<name>.csv in the same format as train.py's prediction
files (metadata columns + target + pred + out_k), so the shared evaluation code
reads both the same way. `target` is empty for rows the run's label setup gives
no target (e.g. classical images in a regression run); those rows still get
scores.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import EditDataset, add_targets, load_metadata
from src.models import build_model
from src.train.train import num_outputs, predict

ROOT = Path(__file__).resolve().parents[2]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_run(run_dir: Path, device: str):
    """Rebuild the model from the run's saved config and load best.pt."""
    saved = yaml.safe_load(open(run_dir / "config.yaml"))
    cfg, data_cfg = saved["train"], saved["data"]
    kwargs = dict(cfg.get("model_kwargs", {}))
    if "pretrained" in kwargs:
        kwargs["pretrained"] = False   # weights come from best.pt; skip the download
    model = build_model(cfg["model"], num_outputs=num_outputs(cfg["label_setup"]), **kwargs)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device).eval(), cfg, data_cfg


def with_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add the run's targets where defined, keeping rows that have none (NaN)."""
    t = add_targets(df, cfg)[["image_id", "target"]]
    return df.drop(columns=["target"], errors="ignore").merge(t, on="image_id", how="left")


@torch.no_grad()
def score(model, df, data_root, cfg, device, batch_size, num_workers) -> pd.DataFrame:
    loader = DataLoader(EditDataset(df, data_root), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device == "cuda")
    outs, idx = [], []
    for x, _, i in loader:
        outs.append(model(x.to(device)).float().cpu())
        idx.append(i)
    out, idx = torch.cat(outs), torch.cat(idx)
    res = df.iloc[idx.numpy()].reset_index(drop=True)
    res["pred"] = predict(out, cfg["label_setup"]).numpy()
    for k in range(out.shape[1]):
        res[f"out_{k}"] = out[:, k].numpy()
    return res


def summarize(res: pd.DataFrame, label_setup: str) -> pd.DataFrame:
    g = res.groupby("class")
    s = pd.DataFrame({"n": g.size(), "mean_pred": g["pred"].mean()})
    if label_setup == "ordinal":
        s["flagged_edited"] = g["pred"].apply(lambda p: (p >= 1).mean())
        has_t = res.dropna(subset=["target"])
        if not has_t.empty:
            s["acc"] = has_t.groupby("class").apply(lambda d: (d["pred"] == d["target"]).mean())
    else:
        has_t = res.dropna(subset=["target"])
        if not has_t.empty:
            s["mae"] = has_t.groupby("class").apply(lambda d: (d["pred"] - d["target"]).abs().mean())
    return s.round(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory, e.g. results/<run_name>")
    ap.add_argument("--metadata", nargs="+", required=True, help="metadata CSV(s) to score")
    ap.add_argument("--name", required=True, help="output: predictions_<name>.csv")
    ap.add_argument("--split", nargs="+", help="keep only these splits (default: all rows)")
    ap.add_argument("--classes", nargs="+", help="keep only these classes (default: all)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    run_dir = ROOT / args.run
    device = pick_device()
    model, cfg, data_cfg = load_run(run_dir, device)

    df = load_metadata([ROOT / p for p in args.metadata])
    if args.split:
        df = df[df["split"].isin(args.split)]
    if args.classes:
        df = df[df["class"].isin(args.classes)]
    if df.empty:
        raise ValueError("no rows left after --split / --classes filters")
    df = with_targets(df.reset_index(drop=True), cfg)

    print(f"Scoring {len(df)} images with {cfg['model']} ({cfg['label_setup']}) "
          f"from {args.run} on {device}")
    res = score(model, df, ROOT / data_cfg["data_root"], cfg, device,
                args.batch_size, args.num_workers)

    out = run_dir / f"predictions_{args.name}.csv"
    res.to_csv(out, index=False)
    summary = summarize(res, cfg["label_setup"])
    print(summary.to_string())
    with open(run_dir / f"summary_{args.name}.json", "w") as f:
        json.dump(summary.reset_index().to_dict("records"), f, indent=1)
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()