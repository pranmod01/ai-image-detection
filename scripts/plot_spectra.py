"""Frequency spectra per class (Person B's analysis).

For every image of the filtered dataset: full-image 2D DCT of each colour
channel, log-magnitude, averaged over the channels (the same transform as
dct_resnet50). The class mean is compared with the mean of the real photos.
Every class covers the same photos, so the difference of the means is the mean
per-photo change.

Writes to results/figures/:
  spectrum_diff_2d.png            difference from real, per class, all coefficients
  spectrum_diff_radial.png        the same difference averaged over rings of equal frequency
  spectrum_means.npz              the class-mean spectra (cache; delete to recompute)
and prints how similar the classes' differences are (correlation over coefficients).

  python scripts/plot_spectra.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.contract import CLASSES                                  # noqa: E402
from src.data.dataset import EditDataset, add_targets, apply_filters, load_metadata  # noqa: E402
from src.models.dct_resnet50 import dct_matrix                         # noqa: E402

OUT = ROOT / "results" / "figures"
EDITED = [c for c in CLASSES if c != "real"]
NAMES = {"classical": "Classical edit", "vae_only": "VAE only",
         "light_ai": "Light AI edit", "heavy_ai": "Heavy AI edit"}
COLORS = {"classical": "#257de0", "vae_only": "#f47230", "light_ai": "#00b894", "heavy_ai": "#f2a600"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#0f4a96", "#efefef", "#dc3c3d"])


def class_means() -> dict:
    cache = OUT / "spectrum_means.npz"
    if cache.exists():
        return dict(np.load(cache))
    cfg = yaml.safe_load(open(ROOT / "configs" / "train.yaml"))
    df = apply_filters(load_metadata([ROOT / m for m in cfg["metadata"]]), cfg["filters"])
    df = add_targets(df, {"label_setup": "ordinal"}).reset_index(drop=True)
    data_root = ROOT / yaml.safe_load(open(ROOT / cfg["data_config"]))["data_root"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    D = dct_matrix(256).to(device)
    total = torch.zeros(len(CLASSES), 256, 256, dtype=torch.float64, device=device)
    count = torch.zeros(len(CLASSES), dtype=torch.float64, device=device)
    with torch.no_grad():
        for x, y, _ in DataLoader(EditDataset(df, data_root), batch_size=256, num_workers=16):
            z = torch.log((D @ (x.to(device) * 255) @ D.T).abs() + 1e-3).mean(1).double()
            y = y.long().to(device)
            total.index_add_(0, y, z)
            count += torch.bincount(y, minlength=len(CLASSES))
    means = {c: (total[i] / count[i]).cpu().numpy() for i, c in enumerate(CLASSES)}
    np.savez(cache, **means)
    return means


def radial_profile(a: np.ndarray, bins: int = 64):
    """Mean of `a` over rings of equal frequency; 1.0 = the highest frequency along one axis."""
    v, u = np.mgrid[0:256, 0:256]
    r = np.hypot(u, v) / 255
    idx = np.minimum((r * bins).astype(int), bins)          # bin `bins` = the corner beyond 1.0
    prof = np.bincount(idx.ravel(), a.ravel(), bins + 1) / np.bincount(idx.ravel(), minlength=bins + 1)
    return (np.arange(bins) + 0.5) / bins, prof[:bins]


def style(ax):
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    means = class_means()
    diff = {c: means[c] - means["real"] for c in EDITED}

    # 2D: difference from real for each class, one shared symmetric scale
    lim = np.percentile(np.abs(np.stack(list(diff.values()))), 99)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), constrained_layout=True)
    for ax, c in zip(axes, EDITED):
        im = ax.imshow(diff[c], cmap=DIVERGING, vmin=-lim, vmax=lim, extent=(0, 1, 1, 0),
                       interpolation="nearest")
        ax.set_title(NAMES[c], fontsize=9, color=INK)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1] if ax is axes[0] else [])
        ax.set_xlabel("Horizontal frequency", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("Vertical frequency", fontsize=8, color=INK2)
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("Log-magnitude minus real", fontsize=8, color=INK2)
    cb.ax.tick_params(colors=INK2, labelsize=8, length=0); cb.outline.set_visible(False)
    save(fig, "spectrum_diff_2d")

    # 1D: the same difference averaged over rings of equal frequency
    fig, ax = plt.subplots(figsize=(4.6, 3.0), constrained_layout=True)
    ax.axhline(0, color=AXIS, lw=1, zorder=1)
    for c in EDITED:
        f, p = radial_profile(diff[c])
        ax.plot(f, p, color=COLORS[c], lw=2, label=NAMES[c], solid_capstyle="round", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Spatial frequency (1 = highest along one axis)", fontsize=8, color=INK2)
    ax.set_ylabel("Log-magnitude minus real", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    leg = ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                    ncol=4, handlelength=1.4, columnspacing=1.2)
    for t in leg.get_texts():
        t.set_color(INK)
    style(ax)
    save(fig, "spectrum_diff_radial")

    print("Correlation between classes' differences from real (2D coefficients / radial profile):")
    for a in EDITED:
        for b in EDITED[EDITED.index(a) + 1:]:
            r2 = np.corrcoef(diff[a].ravel(), diff[b].ravel())[0, 1]
            r1 = np.corrcoef(radial_profile(diff[a])[1], radial_profile(diff[b])[1])[0, 1]
            print(f"  {a:9s} vs {b:9s}  {r2:.2f} / {r1:.2f}")
    print("Mean difference from real in the top half of the frequency range (radial 0.5-1.0):")
    for c in EDITED:
        f, p = radial_profile(diff[c])
        print(f"  {c:9s} {p[f >= 0.5].mean():+.3f}   (0-0.5: {p[f < 0.5].mean():+.3f})")


if __name__ == "__main__":
    main()
