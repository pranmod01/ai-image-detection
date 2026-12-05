"""Shared dataset: reads pipeline metadata CSVs and turns rows into (image, target).

Images are already standardized on disk, so the only transform is to a float
tensor in [0, 1]. Each detector does its own input normalization (ImageNet
stats, DCT, CLIP preprocessing), so data loading is identical for every model.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from src.data.contract import CLASS_TO_IDX, CLASSES, METADATA_COLUMNS


def load_metadata(paths: list[str]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, dtype={"strength": float, "mask_area": float})
                    for p in paths], ignore_index=True)
    missing = set(METADATA_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"metadata is missing contract columns: {sorted(missing)}")
    unknown = set(df["class"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown classes in metadata: {sorted(unknown)}")
    if df["image_id"].duplicated().any():
        raise ValueError("duplicate image_id across metadata files")
    return df


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Drops rows according to the config's `filters` and reports what went.

    drop_failed_checks   images whose `params` say passed=false (IP2P results
                         that failed their LPIPS / direction check every attempt)
    require_all_classes  photos that lack an image of any class in the metadata
                         (e.g. no classical edit passed the classical filter), so
                         every remaining photo contributes to every class
    """
    if filters.get("drop_failed_checks"):
        def failed(p):
            obj = json.loads(p) if isinstance(p, str) and p else None
            return isinstance(obj, dict) and obj.get("passed") is False
        bad = df["params"].map(failed)
        print(f"filters: dropped {bad.sum()} images that failed their generation check")
        df = df[~bad]
    if filters.get("require_all_classes"):
        per_source = df.groupby("source_id")["class"].nunique()
        keep = per_source.index[per_source == df["class"].nunique()]
        print(f"filters: dropped {len(per_source) - len(keep)} photos without every class")
        df = df[df["source_id"].isin(keep)]
    return df.reset_index(drop=True)


def one_per_class(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A fixed subset with one image per (photo, class), chosen from `seed`."""
    rng = np.random.default_rng(seed)
    groups = df.groupby(["source_id", "class"], sort=True).indices.values()
    return df.iloc[sorted(g[rng.integers(len(g))] for g in groups)].reset_index(drop=True)


class OnePerClassSampler(Sampler):
    """Each epoch: one randomly chosen image per (photo, class), in random order.

    Some classes have several images per photo (light_ai: img2img and IP2P;
    heavy_ai: img2img and inpainting). Sampling one keeps the classes balanced
    while every image is still seen over the epochs.
    """

    def __init__(self, df: pd.DataFrame, seed: int):
        self.groups = list(df.reset_index(drop=True)
                           .groupby(["source_id", "class"], sort=True).indices.values())
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        picks = [int(g[self.rng.integers(len(g))]) for g in self.groups]
        self.rng.shuffle(picks)
        return iter(picks)


def add_targets(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Adds a `target` column for the configured label setup; drops rows without one."""
    df = df.copy()
    if cfg["label_setup"] == "ordinal":
        df["target"] = df["class"].map(CLASS_TO_IDX).astype(float)
        return df
    if cfg["label_setup"] == "regression":
        r = cfg["regression"]
        if r.get("target", "strength") == "lpips":
            # Edit magnitude measured against the source photo, the same way for
            # every class (scripts/compute_lpips.py).
            scores = pd.read_csv(r["lpips_file"]).set_index("image_id")["lpips"]
            df["target"] = df["image_id"].map(scores)
            if df["target"].isna().any():
                raise ValueError(f"{int(df['target'].isna().sum())} images have no LPIPS score; "
                                 "run scripts/compute_lpips.py")
            return df
        # Old placeholder: generation settings as the target. img2img strength and
        # mask area share one scale, and classical / IP2P images are dropped.
        cont = df["class"].isin(r["continuous_classes"])
        df["target"] = np.where(cont, df["strength"].fillna(df["mask_area"]), np.nan)
        fixed = df["class"].map(r["fixed_targets"])
        df["target"] = df["target"].fillna(fixed)
        return df.dropna(subset=["target"]).reset_index(drop=True)
    raise ValueError(f"unknown label_setup {cfg['label_setup']!r}")


class EditDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: str):
        self.df = df.reset_index(drop=True)
        self.root = Path(data_root)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = np.asarray(Image.open(self.root / r["path"]).convert("RGB"))
        x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
        return x, torch.tensor(r["target"], dtype=torch.float32), i
