"""UnivFD baseline (Ojha et al., CVPR 2023): frozen OpenAI CLIP ViT-L/14 with the
authors' released linear layer, trained to separate real images from fully
generated ones. It is used as is, without training on our data.

Preprocessing follows the authors' evaluation: center crop to 224 (our images
are 256x256, like their test sets) and CLIP normalization. Scores the same
images as the CLIP runs and writes predictions_<set>.csv with a `score` column
(the logit, > 0 means fake), which src/eval treats as a baseline.

  python scripts/run_univfd.py
  python -m src.eval.evaluate --runs results/baseline_univfd
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import EditDataset, apply_filters, load_metadata  # noqa: E402
from src.models.clip_probe import CLIPProbe  # noqa: E402
from src.train.predict import pick_device  # noqa: E402

WEIGHTS_URL = ("https://github.com/WisconsinAIVision/UniversalFakeDetect/raw/main/"
               "pretrained_weights/fc_weights.pth")
WEIGHTS_SHA256 = "477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847"

MATCHED = ["data/processed/metadata_matched_classical.csv",
           "data/processed/metadata_matched_ip2p.csv"]
HELDOUT = ["data/processed/metadata_heldout_sdxl.csv"]


def load_head_weights() -> dict:
    path = Path(torch.hub.get_dir()) / "checkpoints" / "univfd_fc_weights.pth"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS_URL, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"{path}: unexpected sha256 {digest}")
    return torch.load(path, map_location="cpu", weights_only=True)


def build_univfd(half: bool) -> CLIPProbe:
    model = CLIPProbe(1, arch="ViT-L-14", pretrained="openai", quick_gelu=True,
                      normalize=False, feature_scale=1.0, input_mode="crop", half=half)
    model.head.load_state_dict(load_head_weights())
    return model.eval()


def eval_sets(cfg: dict) -> dict[str, pd.DataFrame]:
    main = apply_filters(load_metadata([ROOT / p for p in cfg["metadata"]]), cfg["filters"])
    matched = load_metadata([ROOT / p for p in MATCHED])
    return {
        "test": main[main["split"] == "test"],
        "val": main[main["split"] == "val"],
        "heldout_sdxl": load_metadata([ROOT / p for p in HELDOUT]),
        "matched": matched[matched["split"] == "test"],
    }


@torch.no_grad()
def score(model, df, device, batch_size, num_workers) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    # EditDataset expects a target column
    loader = DataLoader(EditDataset(df.assign(target=0.0), ROOT / "data"),
                        batch_size=batch_size, shuffle=False, num_workers=num_workers)
    scores, idx = [], []
    for x, _, i in loader:
        scores.append(model(x.to(device)).float().cpu()[:, 0])
        idx.append(i)
    res = df.iloc[torch.cat(idx).numpy()].reset_index(drop=True)
    res["score"] = torch.cat(scores).numpy()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/runs/clip_probe_ordinal.yaml",
                    help="run config whose metadata and filters define the test/val sets")
    ap.add_argument("--out", default="results/baseline_univfd")
    ap.add_argument("--sets", nargs="+", default=["test", "val", "heldout_sdxl", "matched"])
    ap.add_argument("--half", action="store_true",
                    help="float16 on GPU (the original uses float32)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump({"train": {"model": "univfd", "label_setup": None},
                        "baseline": {"weights": WEIGHTS_URL, "sha256": WEIGHTS_SHA256,
                                     "encoder": "OpenAI CLIP ViT-L/14", "input": "center crop 224",
                                     "half": args.half, "sets_from": args.config}},
                       f, sort_keys=False)

    device = pick_device()
    model = build_univfd(args.half).to(device)
    sets = eval_sets(cfg)
    for name in args.sets:
        df = sets[name]
        print(f"{name}: scoring {len(df)} images on {device}")
        res = score(model, df, device, args.batch_size, args.num_workers)
        res.to_csv(out_dir / f"predictions_{name}.csv", index=False)
        g = res.groupby("class")["score"]
        summary = pd.DataFrame({"n": g.size(), "mean_score": g.mean(),
                                "flagged_fake": g.apply(lambda s: (s > 0).mean())}).round(3)
        print(summary.to_string())
        with open(out_dir / f"summary_{name}.json", "w") as f:
            json.dump(summary.reset_index().to_dict("records"), f, indent=1)
    print(f"Wrote {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
