"""Shared training script. Every detector is trained and evaluated through this
file, so labels, losses and saved predictions are the same for all models.

  python -m src.train.train --config configs/train.yaml

Label setups:
  ordinal     K-1 sigmoid outputs, output k predicts "class index > k"
              (cumulative-link / CORAL-style); prediction = number of outputs > 0.5.
  regression  one output, MSE on the edit-magnitude target (see add_targets).

Data (config `filters` and `sampling`, see src/data/dataset.py): images that
failed their generation check and photos without every class are dropped. With
sampling.one_per_class, each training epoch uses one randomly chosen image per
(photo, class), and the per-epoch val metrics that pick the checkpoint use a
fixed one-per-class subset of val, so no class outweighs another.

Writes to <out_root>/<run_name>/: config.yaml (resolved), metrics.jsonl (one line
per epoch), best.pt (lowest val loss), predictions_{val,test}.csv. The
prediction CSVs cover EVERY val / test image (not the balanced subset) and are
the input to the shared evaluation code.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.contract import CLASSES
from src.data.dataset import (EditDataset, OnePerClassSampler, add_targets, apply_filters,
                              load_metadata, one_per_class)
from src.models import build_model

ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def num_outputs(label_setup: str) -> int:
    return len(CLASSES) - 1 if label_setup == "ordinal" else 1


def loss_fn(out: torch.Tensor, y: torch.Tensor, label_setup: str) -> torch.Tensor:
    if label_setup == "ordinal":
        k = torch.arange(out.shape[1], device=out.device)
        return F.binary_cross_entropy_with_logits(out, (y[:, None] > k).float())
    return F.mse_loss(out[:, 0], y)


def predict(out: torch.Tensor, label_setup: str) -> torch.Tensor:
    if label_setup == "ordinal":
        return (out.sigmoid() > 0.5).sum(1).float()
    return out[:, 0]


@torch.no_grad()
def evaluate(model, loader, cfg, device):
    """Returns (summary metrics, per-image predictions)."""
    model.eval()
    outs, ys, idx = [], [], []
    for x, y, i in loader:
        outs.append(model(x.to(device)).float().cpu())
        ys.append(y)
        idx.append(i)
    out, y, idx = torch.cat(outs), torch.cat(ys), torch.cat(idx)
    pred = predict(out, cfg["label_setup"])
    metrics = {"loss": loss_fn(out, y, cfg["label_setup"]).item(),
               "mae": (pred - y).abs().mean().item()}
    if cfg["label_setup"] == "ordinal":
        metrics["acc"] = (pred == y).float().mean().item()
    preds = pd.DataFrame({"row": idx.numpy(), "target": y.numpy(), "pred": pred.numpy()})
    for k in range(out.shape[1]):
        preds[f"out_{k}"] = out[:, k].numpy()
    return metrics, preds


def make_loaders(df, data_root, cfg):
    """train / val / test loaders, plus `select`: the val set used each epoch to
    pick the checkpoint (a fixed one-per-class subset when sampling is on)."""
    balanced = cfg.get("sampling", {}).get("one_per_class", False)
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
              pin_memory=torch.cuda.is_available())
    loaders = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"no images in split {split!r}; is the metadata too small?")
        if split == "train" and balanced:
            loaders[split] = DataLoader(EditDataset(part, data_root),
                                        sampler=OnePerClassSampler(part, cfg["seed"]), **kw)
        else:
            g = torch.Generator().manual_seed(cfg["seed"])
            loaders[split] = DataLoader(EditDataset(part, data_root), shuffle=split == "train",
                                        generator=g, **kw)
        if split == "val":
            sel = one_per_class(part, cfg["seed"]) if balanced else part
            loaders["select"] = DataLoader(EditDataset(sel, data_root), **kw)
    return loaders


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    data_cfg = yaml.safe_load(open(ROOT / cfg["data_config"]))
    seed_everything(cfg["seed"])
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"   # Apple-silicon GPU, as in predict.py; CUDA machines are unaffected
    else:
        device = "cpu"
    print(f"device: {device}")

    df = apply_filters(load_metadata([ROOT / p for p in cfg["metadata"]]), cfg.get("filters", {}))
    df = add_targets(df, cfg)
    loaders = make_loaders(df, ROOT / data_cfg["data_root"], cfg)
    counts = df.groupby(["split", "class"]).size().unstack(fill_value=0)
    print(f"{len(df)} images from {df['source_id'].nunique()} photos\n{counts}")
    print(f"per epoch: {len(loaders['train'].sampler)} train images, "
          f"{len(loaders['select'].dataset)} val images for checkpoint selection")

    run_dir = ROOT / cfg["out_root"] / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"train": cfg, "data": data_cfg}, open(run_dir / "config.yaml", "w"),
                   sort_keys=False)

    model = build_model(cfg["model"], num_outputs=num_outputs(cfg["label_setup"]),
                        **cfg.get("model_kwargs", {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    best = float("inf")
    with open(run_dir / "metrics.jsonl", "w") as log:
        for epoch in range(cfg["epochs"]):
            model.train()
            total, n = 0.0, 0
            for x, y, _ in loaders["train"]:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x), y, cfg["label_setup"])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total, n = total + loss.item() * len(y), n + len(y)
            val, _ = evaluate(model, loaders["select"], cfg, device)
            rec = {"epoch": epoch, "train_loss": total / n, **{f"val_{k}": v for k, v in val.items()}}
            print(json.dumps(rec))
            log.write(json.dumps(rec) + "\n")
            if val["loss"] < best:
                best = val["loss"]
                torch.save(model.state_dict(), run_dir / "best.pt")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    for split in ("val", "test"):
        metrics, preds = evaluate(model, loaders[split], cfg, device)
        meta = loaders[split].dataset.df.iloc[preds["row"]].reset_index(drop=True)
        preds = pd.concat([meta, preds.drop(columns=["row", "target"])], axis=1)
        preds.to_csv(run_dir / f"predictions_{split}.csv", index=False)
        print(f"best checkpoint, {split}: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
