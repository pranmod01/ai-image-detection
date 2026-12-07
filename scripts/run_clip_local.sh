#!/usr/bin/env bash
# CLIP probe main runs on a local machine (Person C): train ordinal + regression,
# score the held-out SDXL and matched sets, then run the shared evaluation.
# Same steps as notebooks/clip_runs.ipynb, without Colab. Steps already done
# (their output exists) are skipped, so rerunning resumes after an interruption.
#
#   caffeinate -i bash scripts/run_clip_local.sh 2>&1 | tee results/clip_runs.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
RUNS=(clip_probe_ordinal clip_probe_regression)

for run in "${RUNS[@]}"; do
  if [ -f "results/$run/predictions_test.csv" ]; then
    echo "== $run: already trained, skipping"
  else
    echo "== $run: training ($(date))"
    $PY -m src.train.train --config "configs/runs/$run.yaml"
  fi
  if [ ! -f "results/$run/predictions_heldout_sdxl.csv" ]; then
    echo "== $run: scoring held-out SDXL ($(date))"
    $PY -m src.train.predict --run "results/$run" --name heldout_sdxl \
      --metadata data/processed/metadata_heldout_sdxl.csv
  fi
  if [ ! -f "results/$run/predictions_matched.csv" ]; then
    echo "== $run: scoring matched pairs, test split ($(date))"
    $PY -m src.train.predict --run "results/$run" --name matched --split test \
      --metadata data/processed/metadata_matched_classical.csv data/processed/metadata_matched_ip2p.csv
  fi
done

echo "== evaluation ($(date))"
$PY -m src.eval.evaluate --runs "${RUNS[@]/#/results/}" --summary results/summary_clip.csv
echo "== done ($(date))"
