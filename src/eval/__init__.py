"""Shared evaluation code.

  metrics.py   per-file metrics: accuracy, balanced accuracy, MAE in levels,
               confusion matrix, real-vs-edited AUROC, no edit / edit without AI / AI,
               Spearman with level / LPIPS
  analyses.py  VAE-only control, held-out editor (SDXL), matched PIL/IP2P pairs
  evaluate.py  CLI over run folders -> <run>/eval/ + results/summary.csv

  python -m src.eval.evaluate --runs results/*
"""
