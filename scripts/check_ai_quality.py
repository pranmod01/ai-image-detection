"""Quality check for the AI edits: are any of them obviously broken?

The AI-edit counterpart of check_classical_quality.py. For each edit kind of each
editor (SD 1.5 main set, SDXL held-out set) this draws original / edited pairs,
labeled with the settings (prompt or instruction, strength, mask) and LPIPS:

  random_<editor>_<kind>.png    random edits               (what a typical edit looks like)
  extreme_<editor>_<kind>.png   the highest-LPIPS edits    (the strongest ones: are any broken?)
  failed_sd15_ip2p.png          InstructPix2Pix edits that failed the generation-time check
  overview_<editor>.png         random photos, one row each: original and every edit of it
  faces_<editor>.png            photos with a detected face, cropped to the face, original
                                and every edit (garbled faces show up here)

Kinds: vae, img2img_light, img2img_heavy, inpaint (the mask is outlined), and for
SD 1.5 the four InstructPix2Pix instructions (ip2p_brighter / darker / warmer / cooler).

and measures the ways an edit can fail without anyone looking:

  blank          flat image, or near-black / near-white when the original is not
  vae_drift      VAE-only image that visibly differs from its original (LPIPS > --vae-max)
  light_too_strong   light img2img above --light-max LPIPS
  heavy_no_change    heavy img2img below --heavy-min LPIPS
  inpaint_no_change  inpainting that barely changed the masked region
  inpaint_leak       inpainting that changed the unmasked region by more than --leak-max
                     and more than --leak-ratio times what VAE-only changes on that photo
  ip2p_failed    InstructPix2Pix image that failed the generation-time check on every
                 attempt (LPIPS too high, or lighting moved the wrong way)

  stats.csv      per editor and kind: count, LPIPS (median / p95 / max), counts of each failure
  flagged.csv    the flagged edits with the reason, worst first (look at them)

Run from the repo root (CPU, a few minutes):
  python scripts/check_ai_quality.py
  python scripts/check_ai_quality.py --split test --n 8
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
matplotlib.use("Agg")

KINDS = ["vae", "img2img_light", "img2img_heavy", "inpaint",
         "ip2p_brighter", "ip2p_darker", "ip2p_warmer", "ip2p_cooler"]
IP2P_NAME = {("brightness", "up"): "ip2p_brighter", ("brightness", "down"): "ip2p_darker",
             ("white_balance", "up"): "ip2p_warmer", ("white_balance", "down"): "ip2p_cooler"}
REASONS = ["blank", "vae_drift", "light_too_strong", "heavy_no_change",
           "inpaint_no_change", "inpaint_leak", "ip2p_failed"]


def kind_of(r: pd.Series) -> str:
    if r["edit_type"] == "vae":
        return "vae"
    if r["edit_type"] == "inpaint":
        return "inpaint"
    if r["edit_type"] == "img2img":
        return "img2img_light" if r["class"] == "light_ai" else "img2img_heavy"
    return IP2P_NAME.get((r["edit_type"], r["p"].get("direction")), "ip2p")


def describe(r: pd.Series) -> str:
    """Short label: the settings that made this image."""
    p, k = r["p"], r["kind"]
    lp = "" if pd.isna(r["lpips"]) else f"LPIPS {r['lpips']:.3f}"
    if k == "vae":
        return f"VAE only\n{lp}"
    if k.startswith("img2img"):
        return f"strength {p['strength']:.2f}  \"{p['prompt']}\"\n{lp}"
    if k == "inpaint":
        return f"mask {r['mask_area'] * 100:.0f}%  \"{p['prompt']}\"\n{lp}"
    ok = "" if p.get("passed", True) else "  FAILED CHECK"
    return f"\"{p['instruction']}\"\n{lp}  shift {p.get('shift', float('nan')):+.0f}{ok}"


def measure(job: tuple) -> tuple:
    """(luminance mean, luminance std, the original's luminance mean, mean abs diff to
    the original over the whole image, inside the mask, outside the mask)."""
    path, orig, bbox = job
    lum = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    ref = np.asarray(Image.open(orig).convert("RGB"), dtype=np.float32)
    y = img @ lum
    diff = np.abs(img - ref).mean(-1)
    inside = outside = np.nan
    if bbox is not None:
        h, w = diff.shape
        x0, y0, x1, y1 = bbox
        m = np.zeros((h, w), bool)
        m[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)] = True
        inside, outside = float(diff[m].mean()), float(diff[~m].mean())
    return (float(y.mean()), float(y.std()), float((ref @ lum).mean()), float(diff.mean()),
            inside, outside)


def outline(ax, bbox, size: int):
    x0, y0, x1, y1 = bbox
    ax.add_patch(Rectangle((x0 * size, y0 * size), (x1 - x0) * size, (y1 - y0) * size,
                           fill=False, edgecolor="yellow", linewidth=0.9))


def pair_grid(rows: pd.DataFrame, title: str, data_root: Path, out: Path, pairs_per_row: int = 3):
    ncol = 2 * pairs_per_row
    nrow = int(np.ceil(len(rows) / pairs_per_row))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.4, nrow * 2.8), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for i, (_, r) in enumerate(rows.iterrows()):
        a = axes[i // pairs_per_row, 2 * (i % pairs_per_row)]
        b = axes[i // pairs_per_row, 2 * (i % pairs_per_row) + 1]
        o = Image.open(data_root / r["orig_path"]).convert("RGB")
        a.imshow(o)
        a.set_title("original", fontsize=6.5, loc="left")
        b.imshow(Image.open(data_root / r["path"]).convert("RGB"))
        b.set_title(describe(r), fontsize=6, loc="left")
        if r["kind"] == "inpaint":
            outline(a, r["p"]["mask_bbox"], o.width)
            outline(b, r["p"]["mask_bbox"], o.width)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def photo_grid(df: pd.DataFrame, sources: list, kinds: list, title: str, data_root: Path,
               out: Path, crops: dict | None = None):
    """One row per photo: original, then one column per edit kind. With `crops`
    (source_id -> pixel box) every image is cropped to that box."""
    by = df.set_index(["source_id", "kind"])
    fig, axes = plt.subplots(len(sources), len(kinds) + 1,
                             figsize=((len(kinds) + 1) * 1.9, len(sources) * 2.05), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    def show(ax, path, sid):
        img = Image.open(path).convert("RGB")
        ax.imshow(img.crop(crops[sid]) if crops else img)

    for i, sid in enumerate(sources):
        show(axes[i, 0], data_root / "processed/real" / f"{sid}.jpg", sid)
        if i == 0:
            axes[i, 0].set_title("original", fontsize=7)
        for j, k in enumerate(kinds, start=1):
            if (sid, k) not in by.index:
                continue
            r = by.loc[(sid, k)]
            show(axes[i, j], data_root / r["path"], sid)
            if k == "inpaint" and not crops:
                outline(axes[i, j], r["p"]["mask_bbox"], 256)
            head = f"{k}\n" if i == 0 else ""
            extra = f"s={r['p']['strength']:.2f} " if k.startswith("img2img") else ""
            axes[i, j].set_title(f"{head}{extra}LPIPS {r['lpips']:.2f}", fontsize=6.5)
    fig.suptitle(title, fontsize=9, y=1 - 0.12 / fig.get_figheight())
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.savefig(out, dpi=110)
    plt.close(fig)


YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


def find_faces(sources: list, data_root: Path, want: int, model: Path) -> dict:
    """source_id -> crop box around the largest face, for the `want` photos with the
    largest faces. Uses OpenCV's YuNet detector (a 230 KB model, downloaded once)."""
    try:
        import cv2
        if not model.exists():
            import urllib.request
            model.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, model)
        det = cv2.FaceDetectorYN.create(str(model), "", (256, 256), score_threshold=0.85)
    except Exception as e:  # no opencv, or no network for the model
        print(f"no face detector ({e}): skipping the faces grid")
        return {}
    found = []
    for sid in sources:
        img = np.asarray(Image.open(data_root / "processed/real" / f"{sid}.jpg").convert("RGB"))
        det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = det.detect(np.ascontiguousarray(img[:, :, ::-1]))
        if faces is None:
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4]
        if min(w, h) < 40:   # smaller faces are a few pixels across: nothing to judge
            continue
        pad = 0.45 * w
        box = (int(max(x - pad, 0)), int(max(y - pad, 0)),
               int(min(x + w + pad, img.shape[1])), int(min(y + h + pad, img.shape[0])))
        found.append((float(w * h), sid, box))
    found.sort(reverse=True)
    print(f"faces: {len(found)} of {len(sources)} photos have a face at least 40 px wide")
    # spread the sample over face sizes instead of only the very largest
    step = max(len(found) // want, 1)
    return {sid: box for _, sid, box in found[::step][:want]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", nargs="+",
                    default=["data/processed/metadata_diffusion.csv",
                             "data/processed/metadata_heldout_sdxl.csv"])
    ap.add_argument("--lpips", default="data/processed/lpips.csv")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split", default="all", help="train / val / test, or all (default)")
    ap.add_argument("--n", type=int, default=9, help="pairs per random / extreme grid")
    ap.add_argument("--rows", type=int, default=8, help="photos in the overview and faces grids")
    ap.add_argument("--vae-max", type=float, default=0.15)
    ap.add_argument("--light-max", type=float, default=0.30)
    ap.add_argument("--heavy-min", type=float, default=0.15)
    ap.add_argument("--inpaint-min", type=float, default=8.0,
                    help="flag inpainting whose masked region changed by less than this "
                         "(mean absolute difference, 0-255)")
    ap.add_argument("--leak-max", type=float, default=8.0,
                    help="flag inpainting whose unmasked region changed by more than this ...")
    ap.add_argument("--leak-ratio", type=float, default=2.0,
                    help="... and by more than this many times what VAE-only changes on that photo")
    ap.add_argument("--face-rows", type=int, default=12, help="photos in the faces grid")
    ap.add_argument("--face-model", default="checkpoints/face_detection_yunet_2023mar.onnx",
                    help="YuNet face detector for the faces grid (downloaded if missing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="results/quality/ai")
    args = ap.parse_args()

    data_root = ROOT / args.data_root
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    df = pd.concat([pd.read_csv(ROOT / m, low_memory=False) for m in args.metadata],
                   ignore_index=True)
    if args.split != "all":
        df = df[df["split"] == args.split]
    lp_file = ROOT / args.lpips
    df["lpips"] = np.nan
    if lp_file.exists():   # same LPIPS as the rest of the project
        df["lpips"] = df["image_id"].map(pd.read_csv(lp_file).set_index("image_id")["lpips"])
    df["p"] = df["params"].map(json.loads)
    df["kind"] = df.apply(kind_of, axis=1)
    df["orig_path"] = "processed/real/" + df["source_id"] + ".jpg"
    exists = np.array([(data_root / p).exists() and (data_root / o).exists()
                       for p, o in zip(df["path"], df["orig_path"])])
    print(f"{len(df)} AI edits in the metadata, {int((~exists).sum())} with a missing file")
    df = df[exists].reset_index(drop=True)

    print(f"Measuring {len(df)} images...")
    jobs = [(data_root / r.path, data_root / r.orig_path,
             r.p["mask_bbox"] if r.kind == "inpaint" else None) for r in df.itertuples()]
    with ProcessPoolExecutor(args.workers) as ex:
        m = np.array(list(ex.map(measure, jobs, chunksize=256)))
    (df["lum_mean"], df["lum_std"], df["lum_orig"], df["diff_all"], df["diff_inside"],
     df["diff_outside"]) = m.T
    # What the autoencoder alone changes on this photo: the floor for "unchanged" regions
    vae = df[df["kind"] == "vae"].set_index(["editor", "source_id"])["diff_all"]
    ed = df["editor"].where(df["editor"] != "ip2p", "sd15")
    df["diff_vae"] = [vae.get(key, np.nan) for key in zip(ed, df["source_id"])]

    k = df["kind"]
    flags = pd.DataFrame({
        "blank": (df["lum_std"] < 6) | ((df["lum_mean"] < 8) & (df["lum_orig"] > 24))
                 | ((df["lum_mean"] > 247) & (df["lum_orig"] < 231)),
        "vae_drift": (k == "vae") & (df["lpips"] > args.vae_max),
        "light_too_strong": (k == "img2img_light") & (df["lpips"] > args.light_max),
        "heavy_no_change": (k == "img2img_heavy") & (df["lpips"] < args.heavy_min),
        "inpaint_no_change": (k == "inpaint") & (df["diff_inside"] < args.inpaint_min),
        "inpaint_leak": (k == "inpaint") & (df["diff_outside"] > args.leak_max)
                        & (df["diff_outside"] > args.leak_ratio * df["diff_vae"]),
        "ip2p_failed": df["p"].map(lambda p: p.get("passed") is False),
    })[REASONS]
    df["reason"] = flags.apply(lambda r: "+".join(c for c in REASONS if r[c]), axis=1)

    g = df.groupby(["editor", "kind"])
    stats = pd.DataFrame({
        "n": g.size(),
        "lpips_median": g["lpips"].median(),
        "lpips_p95": g["lpips"].quantile(0.95),
        "lpips_max": g["lpips"].max(),
        "diff_inside_median": g["diff_inside"].median(),
        "diff_outside_median": g["diff_outside"].median(),
        "diff_vae_median": g["diff_vae"].median(),
    })
    for c in REASONS:
        stats[f"n_{c}"] = flags[c].groupby([df["editor"], df["kind"]]).sum()
    stats["n_flagged"] = (df["reason"] != "").groupby([df["editor"], df["kind"]]).sum()
    order = [(e, kk) for e in df["editor"].unique() for kk in KINDS if (e, kk) in stats.index]
    stats = stats.loc[order]
    stats.round(4).to_csv(out / "stats.csv")
    cols = ["image_id", "editor", "kind", "reason", "lpips", "strength", "mask_area",
            "diff_inside", "diff_outside", "diff_vae", "lum_mean", "lum_std", "lum_orig", "path"]
    df[df["reason"] != ""].sort_values(["reason", "lpips"], ascending=[True, False])[cols] \
        .round(4).to_csv(out / "flagged.csv", index=False)

    rng = np.random.default_rng(args.seed)
    for editor in df["editor"].unique():
        e = df[df["editor"].isin([editor, "ip2p"])] if editor == "sd15" else df[df["editor"] == editor]
        if editor == "ip2p":
            continue
        kinds = [kk for kk in KINDS if (e["kind"] == kk).any()]
        for kk in kinds:
            d = e[e["kind"] == kk]
            rand = d.iloc[np.sort(rng.choice(len(d), min(args.n, len(d)), replace=False))]
            ok = d[d["reason"].map(lambda x: "ip2p_failed" not in x)]
            ext = ok.sort_values("lpips", ascending=False).head(args.n)
            pair_grid(rand, f"{editor} / {kk}: random edits ({len(d)} total)", data_root,
                      out / f"random_{editor}_{kk}.png")
            note = " that passed the generation check" if kk.startswith("ip2p") else ""
            pair_grid(ext, f"{editor} / {kk}: highest-LPIPS edits{note}", data_root,
                      out / f"extreme_{editor}_{kk}.png")
        bad = e[flags.loc[e.index, "ip2p_failed"]]
        if len(bad):
            pair_grid(bad.iloc[np.sort(rng.choice(len(bad), min(args.n, len(bad)), replace=False))],
                      f"{editor} / ip2p: random edits that FAILED the generation check "
                      f"({len(bad)} total; dropped from training and evaluation)", data_root,
                      out / f"failed_{editor}_ip2p.png")
        # one IP2P image per photo in the main set: show it in a single "ip2p" column
        e = e.assign(kind=e["kind"].where(~e["kind"].str.startswith("ip2p"), "ip2p"))
        cols_k = [kk for kk in ["vae", "img2img_light", "ip2p", "img2img_heavy", "inpaint"]
                  if (e["kind"] == kk).any()]
        e = e.drop_duplicates(["source_id", "kind"])
        sources = sorted(e["source_id"].unique())
        pick = [sources[i] for i in np.sort(rng.choice(len(sources), min(args.rows, len(sources)),
                                                       replace=False))]
        photo_grid(e, pick, cols_k, f"{editor}: every edit of {len(pick)} random photos",
                   data_root, out / f"overview_{editor}.png")
        crops = find_faces(sources, data_root, args.face_rows, ROOT / args.face_model)
        if crops:
            photo_grid(e, list(crops), cols_k,
                       f"{editor}: photos with a face (>= 40 px), cropped to the face",
                       data_root, out / f"faces_{editor}.png", crops=crops)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(stats.round(3).to_string())
    print(f"\n{int((df['reason'] != '').sum())} of {len(df)} edits flagged (see flagged.csv)")
    print(f"Wrote {out.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
