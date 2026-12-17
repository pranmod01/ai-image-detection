"""Analyses for the special evaluation sets.

  vae_control     Does the detector flag images that went through the SD
                  autoencoder but were not edited? If yes, it detects the AI
                  pipeline's fingerprint rather than how much the content changed.
  heldout         Does it generalize to an editor never seen in training (SDXL)?
                  Compares the held-out images with the matching in-distribution
                  (SD 1.5) test images of the same photos.
  matched_pairs   The same lighting change made with PIL (classical) and with
                  InstructPix2Pix (light_ai): does the AI version score higher?
                  The visible change is matched, so this isolates the editing tool.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.metrics import _auc, evaluate_predictions

# The edit types the SDXL held-out set covers, so the in-distribution comparison uses the same kinds of edit (no classical, no IP2P).
HELDOUT_EDIT_TYPES = {"none", "vae", "img2img", "inpaint"}


def vae_control(df: pd.DataFrame, kind: str) -> dict:
    """Real vs. VAE-only round trip, from a predictions frame holding both."""
    real, vae = df[df["class"] == "real"], df[df["class"] == "vae_only"]
    if real.empty or vae.empty:
        return {}
    out = {"n_real": int(len(real)), "n_vae": int(len(vae)),
           # can the detector tell an untouched photo from its VAE round trip?
           "auroc_real_vs_vae": _auc(np.r_[np.zeros(len(real)), np.ones(len(vae))],
                                     np.r_[real["edit_score"], vae["edit_score"]]),
           "mean_level_score_real": float(real["level_score"].mean()),
           "mean_level_score_vae": float(vae["level_score"].mean())}
    if kind == "ordinal":
        out["flagged_edited_real"] = float((real["pred"] >= 1).mean())   # false-positive rate
        out["flagged_edited_vae"] = float((vae["pred"] >= 1).mean())
        out["vae_pred_level_dist"] = {
            str(int(k)): float(v)
            for k, v in vae["pred"].value_counts(normalize=True).sort_index().items()}
    return out


def heldout(held: pd.DataFrame, test: pd.DataFrame | None, kind: str) -> dict:
    """Held-out editor vs. in-distribution on the same photos.

    The held-out set has no real images, so the real test photos of the same
    source_ids (from the run's predictions_test.csv) are added.
    """
    res = {}
    held_eval = held
    if test is not None:
        photos = set(held["source_id"])
        same = test[test["source_id"].isin(photos)]
        reals = same[same["class"] == "real"]
        held_eval = pd.concat([reals, held], ignore_index=True)
        in_dist = same[same["edit_type"].isin(HELDOUT_EDIT_TYPES)]
        if not in_dist.empty:
            res["in_distribution"] = evaluate_predictions(in_dist, kind)
    else:
        res["note"] = "no predictions_test.csv: real images missing from the held-out evaluation"
    res["heldout"] = evaluate_predictions(held_eval, kind)
    res["vae_control"] = vae_control(held_eval, kind)   # SDXL's autoencoder
    if "in_distribution" in res:
        res["gap"] = {k: res["in_distribution"][k] - res["heldout"][k]
                      for k in ("acc", "balanced_acc", "auroc_edited", "spearman_level",
                                "balanced_acc3", "auroc_ai_vs_not")
                      if isinstance(res["heldout"].get(k), float)
                      and isinstance(res["in_distribution"].get(k), float)}
    return res


def matched_pairs(df: pd.DataFrame, kind: str, splits=("test",)) -> tuple[dict, pd.DataFrame]:
    """Pairs each PIL lighting edit with the IP2P edit of the same photo, edit
    type and direction. Returns (summary, one row per pair).
    """
    if splits:
        df = df[df["split"].isin(splits)]
    key = ["source_id", "edit_type", "direction"]
    cols = key + ["image_id", "level_score", "edit_score"] + \
        [c for c in ("pred", "lpips") if c in df.columns]
    pil = df[df["editor"] == "pil"][cols]
    ai = df[df["editor"] == "ip2p"][cols]
    pairs = pil.merge(ai, on=key, suffixes=("_pil", "_ai"))
    if pairs.empty:
        return {"n_pairs": 0}, pairs

    def summary(p: pd.DataFrame) -> dict:
        d_level = p["level_score_ai"] - p["level_score_pil"]
        s = {"n_pairs": int(len(p)),
             # fraction of pairs where the AI edit gets the higher score (0.5 = can't tell)
             "frac_ai_higher_level": float((d_level > 0).mean()),
             "frac_ai_higher_edit": float((p["edit_score_ai"] > p["edit_score_pil"]).mean()),
             "mean_level_diff": float(d_level.mean()),
             # pooled: can one threshold separate AI from PIL edits?
             "auroc_ai_vs_pil": _auc(np.r_[np.zeros(len(p)), np.ones(len(p))],
                                     np.r_[p["level_score_pil"], p["level_score_ai"]])}
        if kind == "ordinal":
            s["frac_ai_higher_pred"] = float((p["pred_ai"] > p["pred_pil"]).mean())
            s["frac_same_pred"] = float((p["pred_ai"] == p["pred_pil"]).mean())
            s["mean_pred_pil"] = float(p["pred_pil"].mean())
            s["mean_pred_ai"] = float(p["pred_ai"].mean())
        if "lpips_pil" in p.columns:
            # the visible change should be comparable
            s["mean_lpips_pil"] = float(p["lpips_pil"].mean())
            s["mean_lpips_ai"] = float(p["lpips_ai"].mean())
        return s

    res = summary(pairs)
    res["by_edit"] = {f"{t}_{d}": summary(g) for (t, d), g in pairs.groupby(["edit_type", "direction"])}
    return res, pairs
