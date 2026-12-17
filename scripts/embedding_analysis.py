"""Where in CLIP is the edit information? Looks at the frozen CLIP features of
test images at every transformer block and at the final embedding.

Takes N test photos with one image of each class, so every photo shows up in
all five classes. For each layer, using cosine nearest neighbours:

  same_photo   share of the 4 nearest neighbours that are other versions of the
               same photo (the features describe content)
  same_class   share of the k nearest neighbours from other photos with the same
               class (the features describe the edit; chance 0.2)
  same_group   same, for no edit / edit without AI / AI (chance 0.44)

Writes features.npz, per_layer.csv/.png and tsne.png to --out. The t-SNE compares
the final embedding with the block where same_class peaks, before and after
subtracting each photo's mean feature.

  python scripts/embedding_analysis.py
  python scripts/embedding_analysis.py --from-cache   # re-plot without rerunning CLIP
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.contract import CLASSES  # noqa: E402
from src.data.dataset import EditDataset, apply_filters, load_metadata, one_per_class  # noqa: E402
from src.eval.metrics import CLASS_TO_GROUP, GROUPS  # noqa: E402
from src.models.clip_probe import CLIPProbe  # noqa: E402

matplotlib.use("Agg")

COLORS = {"real": "#4C78A8", "classical": "#72B7B2", "vae_only": "#F2CF5B",
          "light_ai": "#F58518", "heavy_ai": "#B2182B"}
GROUP_COLORS = {"no_edit": "#4C78A8", "edit_no_ai": "#72B7B2", "ai": "#E45756"}


def sample(cfg: dict, n_photos: int, seed: int) -> pd.DataFrame:
    df = apply_filters(load_metadata([ROOT / p for p in cfg["metadata"]]), cfg["filters"])
    test = df[df["split"] == "test"]
    photos = np.random.default_rng(seed).choice(test["source_id"].unique(), n_photos, replace=False)
    return one_per_class(test[test["source_id"].isin(photos)], seed)


@torch.no_grad()
def extract(df, model_kwargs, device, batch_size, num_workers):
    """Class token of every block (B x n_blocks x width) and final embedding (B x D)."""
    probe = CLIPProbe(1, **model_kwargs).to(device).eval()
    enc = probe.encoder
    # hook every block, not only the probe's layers
    probe.layers = list(range(1, len(enc.transformer.resblocks) + 1))
    for i in probe.layers:
        enc.transformer.resblocks[i - 1].register_forward_hook(probe._save_class_token(i))
    blocks, final = [], []
    # EditDataset expects a target column
    loader = DataLoader(EditDataset(df.assign(target=0.0), ROOT / "data"), batch_size=batch_size,
                        num_workers=num_workers)
    for x, _, _ in loader:
        probe.embed(x.to(device))
        toks = torch.stack([probe._block_tokens[i].float() for i in probe.layers], dim=1)
        # final embedding = projected class token of the last block
        z = enc.ln_post(toks[:, -1]) @ enc.proj.float()
        blocks.append(toks.cpu())
        final.append(z.cpu())
    return torch.cat(blocks).numpy(), torch.cat(final).numpy()


def neighbour_rates(x: np.ndarray, photo: np.ndarray, label: np.ndarray, k: int) -> tuple:
    """(same_photo, same_label among other-photo neighbours), averaged over images."""
    x = F.normalize(torch.from_numpy(x).float(), dim=-1)
    sim = x @ x.T
    sim.fill_diagonal_(-np.inf)
    # one neighbour per other version of the photo
    n_versions = len(CLASSES) - 1
    nn_idx = sim.topk(n_versions, dim=1).indices.numpy()
    same_photo = (photo[nn_idx] == photo[:, None]).mean()
    # leave out the image's own photo, then count same-label neighbours
    sim[torch.from_numpy(photo[:, None] == photo[None, :])] = -np.inf
    other = sim.topk(k, dim=1).indices.numpy()
    same_label = (label[other] == label[:, None]).mean()
    return float(same_photo), float(same_label)


def tsne_panel(ax, xy, labels, colors, title):
    for name, c in colors.items():
        m = labels == name
        ax.scatter(xy[m, 0], xy[m, 1], s=5, c=c, label=name, alpha=0.75, linewidths=0)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/runs/clip_probe_layers_ordinal.yaml",
                    help="run config for the model settings and data")
    ap.add_argument("--n-photos", type=int, default=300, help="test photos (5 images each)")
    ap.add_argument("--k", type=int, default=10, help="nearest neighbours")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default="results/embeddings")
    ap.add_argument("--from-cache", action="store_true",
                    help="reuse <out>/features.npz instead of running CLIP")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    kw = dict(cfg["model_kwargs"])
    kw.pop("layers", None)
    kw.pop("input_mode", None)
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    meta_cols = ("image_id", "source_id", "class", "edit_type", "editor")
    if args.from_cache:
        z = np.load(out / "features.npz")
        blocks, final = z["blocks"], z["final"]
        df = pd.DataFrame({c: z[c] for c in meta_cols})
    else:
        df = sample(cfg, args.n_photos, args.seed)
        print(f"{len(df)} images from {df['source_id'].nunique()} test photos, on {args.device}")
        blocks, final = extract(df, kw, args.device, args.batch_size, args.num_workers)
        np.savez_compressed(out / "features.npz", blocks=blocks, final=final,
                            **{c: df[c].to_numpy().astype(str) for c in meta_cols})

    photo = df["source_id"].to_numpy()
    cls = df["class"].to_numpy()
    grp = df["class"].map(lambda c: GROUPS[CLASS_TO_GROUP[c]]).to_numpy()
    feats = {f"block {i + 1}": blocks[:, i] for i in range(blocks.shape[1])}
    feats["final"] = final
    rows = []
    for name, x in feats.items():
        sp, sc = neighbour_rates(x, photo, cls, args.k)
        _, sg = neighbour_rates(x, photo, grp, args.k)
        rows.append({"features": name, "same_photo": sp, "same_class": sc, "same_group": sg})
    rates = pd.DataFrame(rows)
    rates.to_csv(out / "per_layer.csv", index=False)
    print(rates.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 3.6))
    pos = np.arange(len(rates))
    for col, c in [("same_photo", "#555555"), ("same_class", "#E45756"), ("same_group", "#F58518")]:
        ax.plot(pos, rates[col], marker="o", ms=3, c=c, label=col.replace("_", " "))
    ax.axhline(1 / len(CLASSES), c="#E45756", ls=":", lw=0.8)   # chance, same class
    ax.axhline(0.2 ** 2 * 2 + 0.6 ** 2, c="#F58518", ls=":", lw=0.8)   # chance, same group
    ax.set_xticks(pos, [n.replace("block ", "") for n in rates["features"]], fontsize=7)
    ax.set_xlabel("CLIP block (final = projected embedding)")
    ax.set_ylabel("share of nearest neighbours")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Content (same photo) vs. edit (same class) in CLIP features", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "per_layer.png", dpi=150)
    plt.close(fig)

    peak = int(rates.iloc[:-1]["same_class"].to_numpy().argmax())   # 0-based block index
    sets = {"final embedding": final, f"block {peak + 1}": blocks[:, peak]}
    fig, axes = plt.subplots(3, 2, figsize=(9, 12.5))
    for j, (name, x) in enumerate(sets.items()):
        x = F.normalize(torch.from_numpy(x).float(), dim=-1).numpy()
        # subtract each photo's mean over its five versions
        centered = x - pd.DataFrame(x).groupby(photo).transform("mean").to_numpy()
        for row, (feat, what) in enumerate([(x, "raw"), (centered, "photo mean removed")]):
            xy = TSNE(n_components=2, perplexity=30, init="pca", metric="cosine",
                      random_state=args.seed).fit_transform(feat)
            tsne_panel(axes[row, j], xy, cls, COLORS, f"{name}, {what}: by class")
            if row == 1:
                tsne_panel(axes[2, j], xy, grp, GROUP_COLORS,
                           f"{name}, {what}: no edit / edit without AI / AI")
    for r in range(3):
        axes[r, 1].legend(fontsize=7, markerscale=3, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out / "tsne.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
