# Store Sales Agent Workspace Guide

Context pointers for autonomous ML engineering on `store-sales-time-series-forecasting` (starting from champion `v19`, Public LB `0.36706`, Deadline `2026-12-31`).

## Pointers (Read Before Modifying Code)

- Research charter, promotion gates, and v17+ backlog: [autoresearch/program.md](./autoresearch/program.md)
- Distilled cognitive cache (confirmed wins + disproven dead ends): [autoresearch/memory.md](./autoresearch/memory.md)
- Experiment ledger (`results.tsv`): [autoresearch/results.tsv](./autoresearch/results.tsv)
- Immutable CV judge & canonical artifact schema: [src/cv_v11.py](./src/cv_v11.py)
- One-command gate & diversity evaluator: [autoresearch/judge_gate.py](./autoresearch/judge_gate.py)
- Installed skills: `kaggle-autoresearch` (`D:/skill/kaggle-autoresearch`) and `nvidia-kaggle-skill` (`D:/skill/nvidia-kaggle-skill`)

## Runtime Environments (RTX 4060 Laptop GPU, 8 GB VRAM)

- **Deep Learning / TSFM (`bupt_dl`)**: `D:\miniconda3\envs\bupt_dl\python.exe` — PyTorch CUDA, Chronos, TimesFM, TiRex, TabM, Panel NNs.
- **GBDT / Tabular / CLI (`store-sales`)**: `D:\miniconda3\envs\store-sales\python.exe` — LightGBM, XGBoost, CatBoost, Polars, Optuna, pytest, Kaggle CLI, `nvidia-kaggle-skill` scripts.

## Hard Rules

1. **Immutable judge**: Treat `src/cv_v11.py` and `autoresearch/judge_gate.py` as read-only during search. Score every model and ensemble strictly via `evaluate_oof_v11`.
2. **Non-destructive isolation**: Write new experiment artifacts to `data/processed/v20/` (never overwrite `v11..v19` `.npz` files). Current CV & LB champion clearing 9/9 gates is `v19` (`F4_all33=0.37067`, `All6o=0.37433`, `LB=0.36706`).
3. **Zero leakage & zero external data**: Official 6 tables only (`data/raw/`). Run `leakage_scan.py --timeseries` plus counterfactual `t >= cutoff` zero-leakage tests on all new features; never early-stop on outer validation folds or tune scalars on Public LB.
4. **Human confirmation for Kaggle uploads**: Require explicit approval before submitting to Kaggle.
