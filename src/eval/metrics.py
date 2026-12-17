"""Core metrics on a predictions CSV.

Works on the files train.py and predict.py write (contract metadata columns +
`target` + `pred` + `out_0..out_{K-1}`), and on score-only files from
off-the-shelf baselines.

Every prediction file is first given three columns (`add_scores`):

  true_level   class index from contract.CLASSES (real=0 ... heavy_ai=4)
  edit_score   continuous "is it edited at all" score, real vs. everything else:
                 ordinal     out_0, the logit for "class > real"
                 regression  out_0, the predicted edit magnitude
                 score       the baseline's score
  level_score  continuous "how edited" score used for rankings and pairs:
                 ordinal     expected level, sum_k sigmoid(out_k), in [0, K]
                 regression  out_0
                 score       the baseline's score

Metrics by kind of run:
  ordinal     class metrics (accuracy, balanced accuracy, MAE in levels,
              off-by-one accuracy, confusion matrix) + 3-way + binary + ranking
  regression  regression metrics vs. `target` (LPIPS) + AI-vs-not AUROC + binary + ranking
  score       AI-vs-not AUROC + binary + ranking (a baseline has no 5-level output)

3-way groups: no edit (real), edit without AI (classical), and AI
(vae_only, light_ai, heavy_ai). VAE-only counts as AI: the image went through
the diffusion model's autoencoder even though nothing was asked to change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from src.data.contract import CLASS_TO_IDX, CLASSES

KINDS = ("ordinal", "regression", "score")

GROUPS = ["no_edit", "edit_no_ai", "ai"]
CLASS_TO_GROUP = {"real": 0, "classical": 1, "vae_only": 2, "light_ai": 2, "heavy_ai": 2}
# Group of each 5-level index, for predicted levels
LEVEL_TO_GROUP = [CLASS_TO_GROUP[c] for c in CLASSES]


def out_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("out_") and c[4:].isdigit()]
    return sorted(cols, key=lambda c: int(c[4:]))


def infer_kind(df: pd.DataFrame, label_setup: str | None = None) -> str:
    """The run's label setup if known (from its config.yaml), else from the columns."""
    if label_setup in ("ordinal", "regression"):
        return label_setup
    n = len(out_columns(df))
    if n == len(CLASSES) - 1:
        return "ordinal"
    if n == 1:
        return "regression"
    if "score" in df.columns:
        return "score"
    raise ValueError("cannot tell the kind of predictions: no out_k columns and no `score`")


def add_scores(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Adds true_level, edit_score and level_score."""
    df = df.copy()
    df["true_level"] = df["class"].map(CLASS_TO_IDX)
    if kind == "ordinal":
        logits = df[out_columns(df)].to_numpy(dtype=float)
        df["edit_score"] = logits[:, 0]
        df["level_score"] = (1 / (1 + np.exp(-logits))).sum(1)
    elif kind == "regression":
        df["edit_score"] = df["out_0"].astype(float)
        df["level_score"] = df["out_0"].astype(float)
    elif kind == "score":
        df["edit_score"] = df["score"].astype(float)
        df["level_score"] = df["score"].astype(float)
    else:
        raise ValueError(f"unknown kind {kind!r}")
    return df


def add_lpips(df: pd.DataFrame, lpips_file) -> pd.DataFrame:
    """Joins each image's LPIPS to its source photo (scripts/compute_lpips.py).

    Always replaces an existing `lpips` column: metadata_classical.csv carries
    one from the classical filter, filled for classical rows only.
    """
    if lpips_file is None:
        return df
    scores = pd.read_csv(lpips_file).set_index("image_id")["lpips"]
    return df.assign(lpips=df["image_id"].map(scores))


def _spearman(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return None
    return float(spearmanr(a[ok], b[ok]).statistic)


def _auc(is_pos, score) -> float | None:
    is_pos = np.asarray(is_pos, dtype=bool)
    if is_pos.all() or not is_pos.any():
        return None
    return float(roc_auc_score(is_pos, np.asarray(score, dtype=float)))


def ordinal_metrics(df: pd.DataFrame) -> dict:
    """5-level classification metrics. `pred` is the number of out_k > 0.5."""
    y, p = df["true_level"].to_numpy(), df["pred"].to_numpy().astype(int)
    labels = list(range(len(CLASSES)))
    return {
        "acc": float((p == y).mean()),
        # mean per-class recall over the classes present
        "balanced_acc": float(balanced_accuracy_score(y, p)),
        "mae_levels": float(np.abs(p - y).mean()),
        "off_by_one_acc": float((np.abs(p - y) <= 1).mean()),
        "confusion": confusion_matrix(y, p, labels=labels).tolist(),
    }


def binary_metrics(df: pd.DataFrame, kind: str) -> dict:
    """Real vs. edited (any non-real class)."""
    edited = (df["true_level"] > 0).to_numpy()
    out = {"auroc_edited": _auc(edited, df["edit_score"])}
    if kind == "ordinal":
        flagged = (df["pred"] >= 1).to_numpy()
        out["binary_acc"] = float((flagged == edited).mean())
        out["binary_balanced_acc"] = (float(balanced_accuracy_score(edited, flagged))
                                      if edited.any() and not edited.all() else None)
    return out


def group_metrics(df: pd.DataFrame, kind: str) -> dict:
    """No edit / edit without AI / AI. Every kind gets the AI-vs-not AUROC on
    level_score; ordinal runs also get 3-way accuracy and confusion matrix."""
    true_g = df["class"].map(CLASS_TO_GROUP).to_numpy()
    out = {"auroc_ai_vs_not": _auc(true_g == 2, df["level_score"])}
    if kind == "ordinal":
        pred_g = np.asarray(LEVEL_TO_GROUP)[df["pred"].to_numpy().astype(int)]
        present = [g for g in range(len(GROUPS)) if (true_g == g).any()]
        out["acc3"] = float((pred_g == true_g).mean())
        # mean per-group recall over the groups present (held-out has no classical)
        out["balanced_acc3"] = float(np.mean([(pred_g[true_g == g] == g).mean() for g in present]))
        out["confusion3"] = confusion_matrix(true_g, pred_g, labels=list(range(len(GROUPS)))).tolist()
        if (true_g == 2).any():
            # AI images predicted as no edit or as a non-AI edit
            out["frac_ai_missed"] = float((pred_g[true_g == 2] < 2).mean())
    return out


def ranking_metrics(df: pd.DataFrame) -> dict:
    """Does the score rise with how much the image was edited?"""
    out = {"spearman_level": _spearman(df["level_score"], df["true_level"])}
    if "lpips" in df.columns:
        out["spearman_lpips"] = _spearman(df["level_score"], df["lpips"])
        ed = df[df["true_level"] > 0]
        out["spearman_lpips_edited"] = _spearman(ed["level_score"], ed["lpips"])
    return out


def regression_metrics(df: pd.DataFrame) -> dict:
    """Predicted edit magnitude vs. the run's target."""
    d = df.dropna(subset=["target"]) if "target" in df.columns else df.iloc[0:0]
    if d.empty:
        return {}
    err = d["pred"].astype(float) - d["target"].astype(float)
    return {"mae": float(err.abs().mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "spearman_target": _spearman(d["pred"], d["target"])}


def per_group(df: pd.DataFrame, kind: str, by=("class", "edit_type", "editor")) -> pd.DataFrame:
    """One row per group: size, mean scores and, for ordinal runs, accuracy and
    how often the group is flagged as edited (pred >= 1)."""
    by = [c for c in by if c in df.columns]
    g = df.groupby(by, sort=False)
    out = pd.DataFrame({"n": g.size(),
                        "mean_level_score": g["level_score"].mean(),
                        "mean_edit_score": g["edit_score"].mean()})
    if kind == "ordinal":
        out["acc"] = g.apply(lambda d: (d["pred"] == d["true_level"]).mean(), include_groups=False)
        out["flagged_edited"] = g.apply(lambda d: (d["pred"] >= 1).mean(), include_groups=False)
        out["flagged_ai"] = g.apply(lambda d: (d["pred"] >= 2).mean(), include_groups=False)
        out["mean_pred_level"] = g["pred"].mean()
    if "lpips" in df.columns:
        out["mean_lpips"] = g["lpips"].mean()
    out = out.reset_index()
    out["_order"] = out["class"].map(CLASS_TO_IDX)
    return out.sort_values(["_order", *by[1:]]).drop(columns="_order").reset_index(drop=True)


def evaluate_predictions(df: pd.DataFrame, kind: str) -> dict:
    """All metrics that apply to this kind of run."""
    res = {"n": int(len(df)),
           "classes": {c: int(n) for c, n in df["class"].value_counts().items()}}
    if kind == "ordinal":
        res.update(ordinal_metrics(df))
    if kind == "regression":
        res.update(regression_metrics(df))
    res.update(group_metrics(df, kind))
    res.update(binary_metrics(df, kind))
    res.update(ranking_metrics(df))
    return res
