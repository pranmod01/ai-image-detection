#!/usr/bin/env bash
# Trains the CLIP probe runs, scores the held-out SDXL and matched sets, and
# evaluates every clip_probe* run. Steps that are already done are skipped.
#
#   bash scripts/run_clip_local.sh                       # main ordinal + regression runs
#   bash scripts/run_clip_local.sh clip_probe_layers_ordinal   # runs by config name
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
if [ $# -gt 0 ]; then
  RUNS=("$@")
else
  RUNS=(clip_probe_ordinal clip_probe_regression)
fi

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
TRAINED=()
for d in results/clip_probe*/; do
  [ -f "$d/predictions_test.csv" ] && TRAINED+=("${d%/}")
done
$PY -m src.eval.evaluate --runs "${TRAINED[@]}" --summary results/summary_clip.csv
echo "== done ($(date))"
