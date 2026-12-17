"""Self-test for src/eval.

Builds fake run folders from the committed metadata CSVs, with prediction files
in exactly the format train.py / predict.py write, for detectors whose answers
are known in advance, then runs src.eval.evaluate on them and checks the numbers:

  perfect_ordinal   always predicts the true level  -> accuracy 1, AUROC 1,
                    every matched pair has IP2P above PIL
  random_ordinal    random logits                   -> balanced accuracy ~0.2, AUROC ~0.5
  noisy_regression  predicts LPIPS + noise          -> high Spearman with LPIPS
  baseline_score    score-only file (no out_k)      -> ranking / binary metrics only

  python scripts/eval_selftest.py            # temp folder, deleted afterwards
  python scripts/eval_selftest.py --keep out # keep the fake runs and eval output
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.contract import CLASS_TO_IDX, CLASSES

P = ROOT / "data/processed"
K = len(CLASSES) - 1


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        sys.exit(1)


def frames():
    main = pd.concat([pd.read_csv(P / f"metadata_{n}.csv") for n in ("real", "classical", "diffusion")],
                     ignore_index=True)
    held = pd.read_csv(P / "metadata_heldout_sdxl.csv")
    matched = pd.concat([pd.read_csv(P / f"metadata_matched_{n}.csv") for n in ("classical", "ip2p")],
                        ignore_index=True)
    lp = pd.read_csv(P / "lpips.csv").set_index("image_id")["lpips"]
    return {"test": main[main.split == "test"], "val": main[main.split == "val"],
            "heldout_sdxl": held, "matched": matched}, lp


def ordinal_preds(df, rng, perfect):
    lvl = df["class"].map(CLASS_TO_IDX).to_numpy()
    if perfect:
        logits = np.where(lvl[:, None] > np.arange(K), 5.0, -5.0)
    else:
        logits = rng.normal(0, 2, (len(df), K))
    out = df.assign(target=lvl.astype(float), pred=(logits > 0).sum(1).astype(float))
    for k in range(K):
        out[f"out_{k}"] = logits[:, k]
    return out


def write_run(root, name, label_setup, files):
    d = root / name
    d.mkdir(parents=True)
    if label_setup:
        yaml.safe_dump({"train": {"model": name, "label_setup": label_setup}}, open(d / "config.yaml", "w"))
    for split, df in files.items():
        df.to_csv(d / f"predictions_{split}.csv", index=False)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", help="write the fake runs here and keep them")
    args = ap.parse_args()

    tmp = None if args.keep else tempfile.TemporaryDirectory()
    root = Path(args.keep or tmp.name).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sets, lp = frames()

    write_run(root, "perfect_ordinal", "ordinal",
              {s: ordinal_preds(df, rng, True) for s, df in sets.items()})
    write_run(root, "random_ordinal", "ordinal",
              {s: ordinal_preds(df, rng, False) for s, df in sets.items()})
    reg = {}
    for s, df in sets.items():
        t = df["image_id"].map(lp)
        reg[s] = df.assign(target=t, pred=t + rng.normal(0, 0.02, len(df)))
        reg[s]["out_0"] = reg[s]["pred"]
    write_run(root, "noisy_regression", "regression", reg)
    base = {s: df.assign(score=df["class"].map(CLASS_TO_IDX) + rng.normal(0, 0.5, len(df)))
            for s, df in sets.items() if s != "matched"}
    write_run(root, "baseline_score", None, base)

    summary = root / "summary.csv"
    subprocess.run([sys.executable, "-m", "src.eval.evaluate", "--runs", str(root),
                    "--summary", str(summary)], cwd=ROOT, check=True)
    s = pd.read_csv(summary).set_index(["run", "set"])

    print("\nchecks")
    p = s.loc[("perfect_ordinal", "test")]
    check(p["acc"] == 1 and p["balanced_acc"] == 1, "perfect: accuracy and balanced accuracy 1")
    check(p["auroc_edited"] == 1, "perfect: real-vs-edited AUROC 1")
    check(p["spearman_level"] > 0.99, "perfect: Spearman with level ~1")
    check(p["acc3"] == 1 and p["balanced_acc3"] == 1 and p["frac_ai_missed"] == 0,
          "perfect: 3-way accuracy 1, no AI image missed")
    check(p["auroc_ai_vs_not"] == 1, "perfect: AI-vs-not AUROC 1")
    check(p["vae_flagged_edited_vae"] == 1 and p["vae_flagged_edited_real"] == 0,
          "perfect: VAE control flagged, real not")
    h = s.loc[("perfect_ordinal", "heldout_sdxl")]
    check(h["acc"] == 1 and h["auroc_edited"] == 1, "perfect: held-out (with real test photos) correct")
    check(abs(h["gap_balanced_acc"]) < 1e-9, "perfect: no held-out gap")
    m = s.loc[("perfect_ordinal", "matched")]
    check(m["matched_frac_ai_higher_level"] == 1, "perfect: IP2P above PIL in every matched pair")
    check(m["matched_n_pairs"] == len(sets["matched"].query("split == 'test'")) // 2,
          "matched: one pair per PIL/IP2P test image pair")
    r = s.loc[("random_ordinal", "test")]
    check(abs(r["auroc_edited"] - 0.5) < 0.05, f"random: AUROC ~0.5 ({r['auroc_edited']:.3f})")
    check(abs(r["balanced_acc"] - 0.2) < 0.05, f"random: balanced accuracy ~0.2 ({r['balanced_acc']:.3f})")
    check(abs(r["auroc_ai_vs_not"] - 0.5) < 0.05, f"random: AI-vs-not AUROC ~0.5 ({r['auroc_ai_vs_not']:.3f})")
    g = s.loc[("noisy_regression", "test")]
    check(g["spearman_target"] > 0.8 and g["mae"] < 0.03, "regression: tracks LPIPS")
    check(pd.isna(g.get("acc")), "regression: no class accuracy")
    b = s.loc[("baseline_score", "test")]
    check(b["auroc_edited"] > 0.9 and pd.isna(b.get("acc")), "baseline: binary/ranking metrics only")
    check(b["auroc_ai_vs_not"] > 0.9 and pd.isna(b.get("acc3")), "baseline: AI-vs-not AUROC, no 3-way accuracy")
    res = json.load(open(root / "perfect_ordinal/eval/test.json"))
    check(np.trace(np.array(res["confusion"])) == res["n"], "perfect: diagonal confusion matrix")
    check(np.trace(np.array(res["confusion3"])) == res["n"], "perfect: diagonal 3-way confusion matrix")
    check((root / "perfect_ordinal/eval/confusion_test.png").exists(), "confusion plot written")
    check((root / "perfect_ordinal/eval/confusion3_test.png").exists(), "3-way confusion plot written")
    print("\nAll eval checks passed." + (f" Output in {root}" if args.keep else ""))


if __name__ == "__main__":
    main()
