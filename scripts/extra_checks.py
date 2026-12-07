"""Extra checks on top of Person C's shared evaluation (src/eval), for Person B's runs.

Reads prediction files and <run>/eval/ outputs only (no GPU, no images). Run
`python -m src.eval.evaluate --runs results` first, then from the repo root:

  python scripts/extra_checks.py

Writes to results/extra_checks/:
  regression_check.csv      MAE / Pearson / Spearman of predicted vs. true LPIPS per run
                            and set, with the predict-the-mean baseline. "heldout no reals"
                            is the 2,960 SDXL images; "heldout + reals" adds the 740 real
                            test photos, as src/eval does.
  regression_by_class.csv   mean predicted and true LPIPS per class, test split
  matched_lpips_check.csv   matched pairs: is the IP2P edit still scored higher when the
                            two edits change the image by about the same LPIPS?
  matched_pred_dist.csv     predicted level for the classical and the IP2P side of the pairs
  ai_vs_not.csv             AI-touched (vae_only, light_ai, heavy_ai) vs. not (real,
                            classical), pred >= 2; src/eval's binary metric is real vs.
                            everything else, a different question
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "extra_checks"
LPIPS = ROOT / "data/processed/lpips.csv"
CLASSES = ["real", "classical", "vae_only", "light_ai", "heavy_ai"]
ORDINAL = "highpass_resnet50_aug_ordinal"
REGRESSION = ["highpass_resnet50_regression", "highpass_resnet50_regression_from_ordinal"]


def read(run, name):
    return pd.read_csv(RESULTS / run / f"predictions_{name}.csv", low_memory=False)


def score(run, method, name, pred, target):
    return {"run": run, "method": method, "set": name, "n": len(pred),
            "mae": np.abs(pred - target).mean(),
            "mae_predict_mean": np.abs(target - target.mean()).mean(),
            "pearson": pearsonr(pred, target)[0],
            "spearman": spearmanr(pred, target)[0]}


def sets(run):
    """The four evaluation sets of a run, as {name: frame}."""
    test, held, matched = read(run, "test"), read(run, "heldout_sdxl"), read(run, "matched")
    reals = test[(test["class"] == "real") & test["source_id"].isin(held["source_id"])]
    return {"test": test, "heldout no reals": held,
            "heldout + reals": pd.concat([reals, held], ignore_index=True), "matched": matched}


def expected_lpips(df, class_mean):
    """LPIPS estimate from an ordinal model: class probabilities x class mean LPIPS."""
    cum = 1 / (1 + np.exp(-df[["out_0", "out_1", "out_2", "out_3"]].to_numpy(float)))
    cum = np.minimum.accumulate(cum, axis=1)          # P(level > k), made non-increasing
    upper = np.c_[np.ones(len(df)), cum]
    lower = np.c_[cum, np.zeros(len(df))]
    return (upper - lower) @ class_mean


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lpips = pd.read_csv(LPIPS).set_index("image_id")["lpips"]
    rows, by_class = [], []

    for run in REGRESSION:
        for name, d in sets(run).items():
            rows.append(score(run, "regression output", name, d["pred"], d["target"]))
        t = read(run, "test")
        g = t.groupby("class")[["pred", "target"]].mean().reindex(CLASSES)
        by_class.append(g.rename(columns={"pred": "mean_pred_lpips", "target": "mean_true_lpips"})
                        .reset_index().assign(run=run))

    # the same numbers for the ordinal detector, without any regression training
    val = read(ORDINAL, "val")
    class_mean = val.assign(l=val["image_id"].map(lpips)).groupby("class")["l"].mean() \
        .reindex(CLASSES).to_numpy()
    for name, d in sets(ORDINAL).items():
        d = d.assign(true=d["image_id"].map(lpips)).dropna(subset=["true"])
        rows.append(score(ORDINAL, "class probabilities x class mean LPIPS (val)", name,
                          expected_lpips(d, class_mean), d["true"]))

    pd.DataFrame(rows).round(4).to_csv(OUT / "regression_check.csv", index=False)
    pd.concat(by_class)[["run", "class", "mean_pred_lpips", "mean_true_lpips"]].round(4) \
        .to_csv(OUT / "regression_by_class.csv", index=False)

    # matched pairs at about equal visible change
    p = pd.read_csv(RESULTS / ORDINAL / "eval/pairs_matched.csv")
    diff = p["lpips_ai"] - p["lpips_pil"]
    subsets = {"all pairs": p, "|LPIPS difference| < 0.02": p[diff.abs() < 0.02],
               "|LPIPS difference| < 0.01": p[diff.abs() < 0.01],
               "classical LPIPS >= IP2P LPIPS": p[diff <= 0]}
    pd.DataFrame([{"subset": k, "n_pairs": len(c),
                   "mean_lpips_classical": c["lpips_pil"].mean(),
                   "mean_lpips_ip2p": c["lpips_ai"].mean(),
                   "frac_ip2p_higher_level_score": (c["level_score_ai"] > c["level_score_pil"]).mean(),
                   "frac_ip2p_higher_pred": (c["pred_ai"] > c["pred_pil"]).mean()}
                  for k, c in subsets.items()]).round(4) \
        .to_csv(OUT / "matched_lpips_check.csv", index=False)
    pd.DataFrame({"classical": p["pred_pil"].value_counts(normalize=True),
                  "ip2p": p["pred_ai"].value_counts(normalize=True)}) \
        .reindex(range(5)).fillna(0).rename_axis("pred_level").round(4) \
        .to_csv(OUT / "matched_pred_dist.csv")

    # AI-touched vs. not, the definition used in the earlier session tables
    rows = []
    for name in ["val", "test"]:
        t = read(ORDINAL, name)
        ai = t["class"].isin(["vae_only", "light_ai", "heavy_ai"]).to_numpy()
        flag = (t["pred"] >= 2).to_numpy()
        rows.append({"run": ORDINAL, "set": name, "n": len(t), "acc": (ai == flag).mean(),
                     "balanced_acc": (flag[ai].mean() + (~flag[~ai]).mean()) / 2,
                     "ai_flagged": flag[ai].mean(), "not_ai_flagged": flag[~ai].mean()})
    pd.DataFrame(rows).round(4).to_csv(OUT / "ai_vs_not.csv", index=False)

    for f in sorted(OUT.glob("*.csv")):
        print(f"\n== {f.name}\n{pd.read_csv(f).to_string(index=False)}")


if __name__ == "__main__":
    main()
