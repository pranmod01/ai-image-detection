# Light vs. Heavy AI Edit Detection

COMS 4776 course project. Can detectors tell **how much** an image's content was
changed, rather than **whether** AI touched it?

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Download the real images (everyone)

1. Accept the ImageNet terms on Hugging Face:
   https://huggingface.co/datasets/ILSVRC/imagenet-1k (approval is usually instant).
2. Log in with a read token from https://huggingface.co/settings/tokens:
   ```bash
   huggingface-cli login
   ```
3. Quick test, then the full download (5,000 images, about 650 MB):
   ```bash
   python scripts/download_imagenet.py --num 20
   python scripts/download_imagenet.py
   ```

The first person to run the full download commits `data/manifest_real.csv`.
After that, everyone's download is checked against it automatically. You can
also run `python scripts/download_imagenet.py --verify` at any time.

### CLIP linear probe (`clip_probe`)

Needs `open_clip_torch` (in `requirements.txt`). It is imported only when a
`clip_probe` model is built, so the other detectors work without it. The
pretrained weights (ViT-L-14/openai, ~900 MB) download on first use to the
Hugging Face cache; on Insomnia, set `HF_HOME` (or `model_kwargs.cache_dir`)
to group storage to stay under the home quota. Compute nodes may have no
internet, so run the smoke test once on a login node to cache the weights.

```bash
# wiring only, random weights, no download (CPU is fine)
python scripts/smoke_test_model.py --model clip_probe \
    --model-kwargs '{"arch": "ViT-B-32", "pretrained": null}' --trainable-prefix head
# real weights, as used for training
python scripts/smoke_test_model.py --model clip_probe --trainable-prefix head
# train
python -m src.train.train --config configs/runs/clip_probe_ordinal.yaml
python -m src.train.train --config configs/runs/clip_probe_regression.yaml
```

`scripts/smoke_test_model.py` works for any registered detector (e.g.
`--model dct_resnet50 --model-kwargs '{"pretrained": false}'`).

### Evaluation (`src/eval`)

Scores every run the same way from its prediction CSVs alone (no GPU, no
images; needs only pandas, scikit-learn, matplotlib). Put each run folder
(`config.yaml` + `predictions_*.csv`, as written by `train.py` / `predict.py`)
under `results/`, then:

```bash
python -m src.eval.evaluate --runs results/*      # or list run folders
python scripts/eval_selftest.py                   # checks the eval code on fake runs
```

How each prediction file is used, by name:

| File | Evaluated as |
|---|---|
| `predictions_test.csv`, `_val` | main metrics + VAE-only control + confusion matrix |
| `predictions_*heldout*.csv` | held-out editor vs. the same photos' SD 1.5 test images (reals come from `predictions_test.csv`) |
| `predictions_*matched*.csv` | PIL vs. IP2P lighting pairs, test split only |

Outputs: `<run>/eval/` (per-file JSON, per-class/edit-type CSV, confusion
plot, matched pairs) and `results/summary.csv` (one row per run and file, the
report's comparison table). Score the held-out and matched sets first with
`src/train/predict.py` (`--name heldout_sdxl`, `--name matched --split test`).
Off-the-shelf baselines write a `score` column (higher = more edited) instead of
`out_k` and get binary and ranking metrics only.

## Layout

```
configs/data.yaml            shared data settings (change only by team agreement)
scripts/download_imagenet.py real-image download + verification
src/data/contract.py         class names, metadata columns, split assignment
src/data/preprocess.py       shared resize + JPEG (apply to EVERY image, last)
src/models/                  detector registry; one file per detector
src/train/                   shared training script
src/eval/                    shared evaluation code
data/                        local only, not in git (except the manifest)
results/                     local only; log the runs you report in results.md
```

## Data rules

- **Never commit images.** Only `data/manifest_real.csv` goes in git.
- **Run `standardize()` from `preprocess.py` as the last step on every image**,
  real or edited, so the file format and size can't give away the class.
- **Splits come from `assign_split(source_id)`.** Every edit of a photo inherits
  its split.
- **Each pipeline writes a metadata CSV** with the columns in `contract.py`.

## Ownership

| Person | Detector | Pipeline piece | Analysis |
|---|---|---|---|
| A | RGB ResNet-50 (`rgb_resnet50`) | Classical edits, preprocessing | Grad-CAM |
| B | DCT ResNet-50 (`dct_resnet50`) | Diffusion edits, VAE control, held-out editor | Frequency spectra |
| C | CLIP probe (`clip_probe`), off-the-shelf baselines | Evaluation code | Feature embeddings |
