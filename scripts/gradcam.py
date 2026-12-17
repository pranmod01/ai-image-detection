"""Grad-CAM analysis for a trained RGB detector.

Grad-CAM (Selvaraju et al., 2017) shows which image regions drive a score: it
weights each channel of the last conv block by the average gradient of the
score with respect to that channel, sums them, and keeps the positive part.

For each group of images (by default class x edit_type, from the test split)
this script samples N images and computes their maps with the run's best.pt.

  python scripts/gradcam.py --run results/<run_name> \
      --metadata data/processed/metadata_real.csv data/processed/metadata_classical.csv \
      --name real_classical

Which score is explained (--target):
  edited  (default) out_0, the logit for "more than real", i.e. how edited the
          model thinks the image is. For a regression run, its only output.
  level   expected ordinal level, sum_k sigmoid(out_k): useful once the
          diffusion classes are in, to see what pushes an image up the scale.

Outputs in <run>/gradcam_<name>/:
  cam_stats.csv    one row per image: score, concentration, mask ratio (if any)
  group_stats.csv  the same averaged per group
  mean_maps.png    average Grad-CAM map per group (where the model looks on average)
  examples/        image | overlay pairs for a few images per group

Position check: --flip mirrors every image left-right before scoring. A hotspot
that moves to the other side follows the image content; one that stays put is
tied to the position in the network (e.g. a zero-padding border artifact).
top_left_ratio / top_right_ratio report map weight in each top corner cell
relative to chance (1 = average). For the report figures, --hide-border grays
out the border cells and rescales colors to the interior (stats unchanged).

Concentration = share of the map's total weight in its top 10% of pixels:
about 0.1 means the model looks everywhere evenly (a global cue), close to 1
means it focuses on a small region. concentration_inner is the same with the
outer border cells left out, so a border artifact can't dominate it.

If the metadata has a column with mask paths (relative to data_root, white =
edited), pass --mask-col <name> to also get mask_ratio: the share of map weight
inside the edited region, divided by the region's share of the image. 1 = no
more attention than chance, > 1 = the model looks at the edit.

Failure cases: scripts/show_examples.py writes cases.csv (every image of a run's
prediction file, labeled by case, e.g. ai_as_no_edit = an AI edit the model
called unedited). --cases <cases.csv> runs Grad-CAM on those images instead of a
sample by class, grouped by case; --case picks which cases. Pass the metadata of
the same set (e.g. metadata_heldout_sdxl.csv for --set heldout_sdxl), and --split
all for sets that are not split by train/val/test.

  python scripts/gradcam.py --run results/rgb_resnet50_ordinal \
      --metadata data/processed/metadata_real.csv data/processed/metadata_classical.csv \
      data/processed/metadata_diffusion.csv --name failures_test --mask-from-bbox --hide-border \
      --cases results/rgb_resnet50_ordinal/examples/test/cases.csv \
      --case ai_as_no_edit ai_as_edit_no_ai no_edit_as_ai edit_no_ai_as_ai

Rectangular inpainting masks can instead be rebuilt from `mask_bbox` in each
row's params JSON (fractions of the image) with --mask-from-bbox; rows without
it (every non-inpainting edit) get no mask_ratio. --bbox-order says how the four
numbers are ordered (default xyxy = left, top, right, bottom). Check it first:
--check-bbox N draws the box on N inpainted images and stops; the box should sit
on the region that was regenerated.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import load_metadata  # noqa: E402
from src.train.predict import load_run, pick_device  # noqa: E402

TOP_FRAC = 0.10


def target_layer(model):
    if hasattr(model, "gradcam_layer"):
        return model.gradcam_layer
    if hasattr(model, "backbone") and hasattr(model.backbone, "layer4"):
        return model.backbone.layer4[-1]
    raise ValueError("model has no gradcam_layer; Grad-CAM needs a conv backbone")


def load_batch(paths, data_root):
    imgs = [np.asarray(Image.open(data_root / p).convert("RGB")) for p in paths]
    x = torch.from_numpy(np.stack(imgs).copy()).permute(0, 3, 1, 2).float() / 255
    return x, imgs


def grad_cam(model, layer, x, target):
    """Returns (cams in [0, 1] at input size, scores). One map per image."""
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    try:
        model.zero_grad(set_to_none=True)
        out = model(x)
        score = out[:, 0] if target == "edited" else out.sigmoid().sum(1)
        score.sum().backward()       # images are independent, so one backward covers all
    finally:
        h1.remove()
        h2.remove()
    a, g = store["a"].detach(), store["g"].detach()
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo, hi = flat.min(1).values[:, None, None], flat.max(1).values[:, None, None]
    cam = (cam - lo) / (hi - lo).clamp_min(1e-8)
    return cam.cpu().numpy(), score.detach().cpu().numpy()


def concentration(cam):
    w = np.sort(cam.ravel())[::-1]
    total = w.sum()
    return float(w[: max(1, int(TOP_FRAC * w.size))].sum() / total) if total > 0 else np.nan


def corner_ratio(cam, corner: str) -> float:
    """Map weight in one corner cell (1/8 x 1/8 of the image, one cell of
    ResNet's final 8x8 feature map at 256px) relative to chance: 1 = average,
    much more than 1 = a corner hotspot."""
    c = cam.shape[0] // 8
    block = cam[:c, :c] if corner == "tl" else cam[:c, -c:]
    total = cam.sum()
    return float(block.sum() / total / (c * c / cam.size)) if total > 0 else np.nan


def inner_concentration(cam):
    """Concentration with the outer border cells (1/8 of the image on each
    side) left out, so a border or corner artifact can't dominate it."""
    c = cam.shape[0] // 8
    return concentration(cam[c:-c, c:-c])


def mask_from_file(mask_path, data_root, shape):
    img = Image.open(data_root / mask_path).convert("L").resize(shape[::-1])
    return np.asarray(img) > 127


def mask_from_bbox(params, shape, order="xyxy"):
    """Rectangle mask from params["mask_bbox"] (fractions of the image), or None."""
    try:
        box = json.loads(params)["mask_bbox"]
    except (TypeError, ValueError, KeyError):
        return None
    if order == "xyxy":
        x0, y0, x1, y1 = box
    else:  # yxyx
        y0, x0, y1, x1 = box
    h, w = shape
    m = np.zeros(shape, bool)
    m[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)] = True
    return m


def get_mask(r, args, data_root, shape):
    """The edit mask for a metadata row, in image coordinates, or None."""
    m = None
    if args.mask_col and isinstance(r.get(args.mask_col), str):
        m = mask_from_file(r[args.mask_col], data_root, shape)
    elif args.mask_from_bbox:
        m = mask_from_bbox(r.get("params"), shape, args.bbox_order)
    if m is not None and args.flip:
        m = m[:, ::-1]
    return m


def mask_ratio(cam, m):
    if m is None or not m.any() or cam.sum() == 0:
        return np.nan
    return float((cam[m].sum() / cam.sum()) / m.mean())


def check_bbox(df, args, data_root, out_dir):
    """Draw each mask_bbox on a few inpainted images, to confirm the box order."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = df[df["params"].fillna("").str.contains("mask_bbox")].head(args.check_bbox)
    if rows.empty:
        raise ValueError("no rows with mask_bbox in the given metadata/split")
    n = len(rows)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.3), squeeze=False)
    for ax, (_, r) in zip(axes[0], rows.iterrows()):
        img = np.asarray(Image.open(data_root / r["path"]).convert("RGB"))
        m = mask_from_bbox(r["params"], img.shape[:2], args.bbox_order)
        ax.imshow(img)
        ax.contour(m, levels=[0.5], colors="red", linewidths=2)
        ax.set_title(r["image_id"], fontsize=7)
        ax.axis("off")
    fig.suptitle(f"mask_bbox drawn as {args.bbox_order}: the red box should cover "
                 "the regenerated region", fontsize=10)
    fig.tight_layout()
    path = out_dir / f"bbox_check_{args.bbox_order}.png"
    fig.savefig(path, dpi=130)
    print(f"Wrote {path.relative_to(ROOT)}")


def border_px(cam) -> int:
    return int(cam.shape[0] // 8 * 1.5)


def hide_border(cam):
    """For figures only: blank the outer border (where ResNet's fixed corner
    response sits) and rescale the interior to [0, 1], so the color scale
    reflects the interior. Stats are unaffected. The margin is 1.5 feature-map
    cells, because upsampling the 8x8 map spreads each border cell's value
    about half a cell inward."""
    c = border_px(cam)
    inner = cam[c:-c, c:-c]
    lo, hi = inner.min(), inner.max()
    out = np.zeros_like(cam)
    out[c:-c, c:-c] = (inner - lo) / max(hi - lo, 1e-8)
    return out


def overlay(img, cam):
    import matplotlib.cm as cm
    heat = (cm.jet(cam)[..., :3] * 255).astype(np.float32)
    return (0.55 * img.astype(np.float32) + 0.45 * heat).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--metadata", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="output folder: gradcam_<name>")
    ap.add_argument("--split", default="test", help="split to use, or 'all'")
    ap.add_argument("--group-by", nargs="+", default=["class", "edit_type"])
    ap.add_argument("--per-group", type=int, default=40, help="images sampled per group")
    ap.add_argument("--examples", type=int, default=4, help="example overlays per group")
    ap.add_argument("--target", choices=["edited", "level"], default="edited")
    ap.add_argument("--mask-col", help="metadata column with edit-mask paths, if any")
    ap.add_argument("--mask-from-bbox", action="store_true",
                    help="rebuild rectangular masks from mask_bbox in params")
    ap.add_argument("--bbox-order", choices=["xyxy", "yxyx"], default="xyxy",
                    help="order of the mask_bbox numbers (default left, top, right, bottom)")
    ap.add_argument("--check-bbox", type=int, metavar="N",
                    help="only draw mask_bbox on N inpainted images, then stop")
    ap.add_argument("--hide-border", action="store_true",
                    help="figures only: gray out the border cells (ResNet's fixed "
                         "corner response) and rescale colors to the interior")
    ap.add_argument("--flip", action="store_true",
                    help="mirror images left-right first (checks whether a hotspot "
                         "follows the image content or stays at a fixed position)")
    ap.add_argument("--cases", help="cases.csv from scripts/show_examples.py: run on these images")
    ap.add_argument("--case", nargs="+", help="with --cases: only these cases (default: all)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_dir = ROOT / args.run
    device = pick_device()
    model, cfg, data_cfg = load_run(run_dir, device)
    layer = target_layer(model)
    data_root = ROOT / data_cfg["data_root"]
    if args.target == "level" and cfg["label_setup"] != "ordinal":
        raise ValueError("--target level only applies to ordinal runs")

    df = load_metadata([ROOT / p for p in args.metadata])
    if args.split != "all":
        df = df[df["split"] == args.split]
    group_by = args.group_by
    if args.cases:
        cases = pd.read_csv(ROOT / args.cases if not Path(args.cases).is_absolute() else args.cases)
        if args.case:
            missing = set(args.case) - set(cases["case"])
            if missing:
                raise ValueError(f"no such case(s) in {args.cases}: {sorted(missing)}")
            cases = cases[cases["case"].isin(args.case)]
        df = df.merge(cases[["image_id", "case"]].drop_duplicates("image_id"), on="image_id")
        if df.empty:
            raise ValueError("none of the case images are in the given metadata/split; "
                             "pass the metadata of the same set (and --split all if needed)")
        group_by = ["case"] + [c for c in args.group_by if c != "case"]
    # Random N per group: shuffle once (seeded), then take the first N of each group
    sample = (df.sample(frac=1, random_state=args.seed)
                .groupby(group_by, dropna=False).head(args.per_group)
                .sort_values(group_by).reset_index(drop=True))
    sample["group"] = sample[group_by].astype(str).agg(" / ".join, axis=1)
    print(f"Grad-CAM ({args.target}) on {len(sample)} images in "
          f"{sample['group'].nunique()} groups, {device}")

    out_dir = run_dir / f"gradcam_{args.name}"
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)
    if args.check_bbox:
        check_bbox(df, args, data_root, out_dir)
        return

    rows, mean_maps, examples = [], {}, {}
    for start in range(0, len(sample), args.batch_size):
        part = sample.iloc[start:start + args.batch_size]
        x, imgs = load_batch(part["path"], data_root)
        if args.flip:   # mirror left-right; maps are then in the mirrored frame
            x = x.flip(-1)
            imgs = [img[:, ::-1] for img in imgs]
        cams, scores = grad_cam(model, layer, x.to(device), args.target)
        for (_, r), img, cam, s in zip(part.iterrows(), imgs, cams, scores):
            row = {"image_id": r["image_id"], "source_id": r["source_id"],
                   "group": r["group"], "class": r["class"], "edit_type": r["edit_type"],
                   "score": float(s), "concentration": concentration(cam),
                   "concentration_inner": inner_concentration(cam),
                   "top_left_ratio": corner_ratio(cam, "tl"),
                   "top_right_ratio": corner_ratio(cam, "tr")}
            m = get_mask(r, args, data_root, cam.shape) \
                if (args.mask_col or args.mask_from_bbox) else None
            if m is not None:
                row["mask_ratio"] = mask_ratio(cam, m)
                row["mask_area"] = float(m.mean())
            rows.append(row)
            acc = mean_maps.setdefault(r["group"], [np.zeros_like(cam), 0])
            acc[0] += cam
            acc[1] += 1
            ex = examples.setdefault(r["group"], [])
            if len(ex) < args.examples:
                ex.append((img, cam, float(s), m))

    stats = pd.DataFrame(rows)
    stats.to_csv(out_dir / "cam_stats.csv", index=False)
    agg = {"n": ("score", "size"), "score": ("score", "mean"),
           "concentration": ("concentration", "mean"),
           "concentration_inner": ("concentration_inner", "mean"),
           "top_left_ratio": ("top_left_ratio", "mean"),
           "top_right_ratio": ("top_right_ratio", "mean")}
    if "mask_ratio" in stats:
        agg["mask_ratio"] = ("mask_ratio", "mean")
    group_stats = stats.groupby("group").agg(**agg).round(3)
    group_stats.to_csv(out_dir / "group_stats.csv")
    print(group_stats.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(mean_maps)
    cols = min(4, len(groups))
    rows_n = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3 * cols, 3.2 * rows_n), squeeze=False)
    for ax, gname in zip(axes.ravel(), groups):
        total, n = mean_maps[gname]
        m = total / n
        if args.hide_border:
            c = border_px(m)
            m = np.ma.masked_array(hide_border(m), mask=np.ones_like(m, bool))
            m.mask[c:-c, c:-c] = False      # masked border is drawn in gray
        ax.imshow(m, cmap=matplotlib.colormaps["jet"].with_extremes(bad="0.85"),
                  vmin=0, vmax=1)
        ax.set_title(f"{gname}\n(n={n})", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    notes = [args.target] + (["images flipped"] if args.flip else []) \
        + (["border hidden"] if args.hide_border else [])
    fig.suptitle(f"Mean Grad-CAM ({', '.join(notes)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "mean_maps.png", dpi=150)
    plt.close(fig)

    for gname, ex in examples.items():
        fig, axes = plt.subplots(2, len(ex), figsize=(2.6 * len(ex), 5.4), squeeze=False)
        for j, (img, cam, s, m) in enumerate(ex):
            axes[0, j].imshow(img)
            axes[0, j].set_title(f"score {s:.2f}", fontsize=8)
            axes[1, j].imshow(overlay(img, hide_border(cam) if args.hide_border else cam))
            if m is not None:   # outline the edited region
                axes[1, j].contour(m, levels=[0.5], colors="white", linewidths=1.5)
        for ax in axes.ravel():
            ax.axis("off")
        fig.suptitle(gname, fontsize=10)
        fig.tight_layout()
        safe = "".join(c if c.isalnum() else "_" for c in gname)
        fig.savefig(out_dir / "examples" / f"{safe}.png", dpi=120)
        plt.close(fig)

    print(f"Wrote {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()