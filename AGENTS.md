# Store Sales Agent Workspace Guide

Context pointers for autonomous ML engineering on `store-sales-time-series-forecasting` (Public LB champion **`v20` `0.36679`**, CV champion **`v21` `F4_all33=0.37040` / `All6o=0.37416`**, Deadline **`2026-12-31`**).

## Control Plane (Read First)

- Research charter, promotion gates, and `v22` final sprint plan: [autoresearch/program.md](./autoresearch/program.md)
- Distilled cognitive cache (confirmed wins + disproven dead ends): [autoresearch/memory.md](./autoresearch/memory.md)
- Experiment ledger (`results.tsv`): [autoresearch/results.tsv](./autoresearch/results.tsv)
- Immutable CV judge & canonical artifact schema: [src/cv_v11.py](./src/cv_v11.py)
- One-command 9-gate & diversity evaluator: [autoresearch/judge_gate.py](./autoresearch/judge_gate.py)
- Installed skills: `kaggle-autoresearch` (`D:/skill/kaggle-autoresearch`) and `nvidia-kaggle-skill` (`D:/skill/nvidia-kaggle-skill`)

## Active File Whitelist (Context Fence — Token Hygiene!)

`src/` contains 95+ historical scripts (`v01..v21`) and `reports/` has 58+ files. **NEVER glob, grep, or read legacy `v01..v19` training scripts or `ensemble_v10..v19.py` outside this whitelist** (saves 70%+ input tokens and prevents copying stale patterns):

- **Core Judge & Submission (read-only)**: `src/cv_v11.py`, `src/make_submission.py`
- **Active Causal Features & Helpers (reuse, do NOT duplicate)**:
  - `src/features_basket_v20.py` (20-dim causal store basket promo PCA + traffic drivers — #1 lever)
  - `src/features_v18.py` (causal promo-transition & event features)
  - `src/open_prob_v19.py` (causal open probability)
  - `src/panel_data_v15.py` (panel NN tensor dataset builder)
- **Active Paradigm Templates (1 reference per paradigm)**:
  - Panel NN: `src/train_panel_nn_v21.py`
  - 33-Family Independent GBDT: `src/train_pf_lgb_ar_v20.py`, `src/train_pf_cat_ar_v21.py`
  - Zero-Gated `TimesFM-3.0` Residuals: `src/train_residual_cat_tfm3_v20.py`, `src/train_residual_tabm_tfm3_v20.py`
  - Modern-Window TabM: `src/train_mod14_tabm_v20.py`
  - TSFMs: `src/train_chronos3_large_store1k_v21.py`, `src/train_chronos3_large_ctx1k_v20.py`
  - Ensemble: **`src/ensemble_v20.py`** (supports `--extra-dirs v21,v22 --school-spec v22/school_spec_v22.npz --version v22` directly!) and `src/ensemble_v21.py` (**DO NOT copy-paste 600+ lines into a new `ensemble_v22.py`!**)

## Runtime Environments (RTX 4060 Laptop GPU, 8 GB VRAM)

- **Deep Learning / TSFM (`bupt_dl`)**: `D:\miniconda3\envs\bupt_dl\python.exe` — PyTorch CUDA, Chronos, TimesFM, TiRex, TabM, Panel NNs.
- **GBDT / Tabular / CLI (`store-sales`)**: `D:\miniconda3\envs\store-sales\python.exe` — LightGBM, XGBoost, CatBoost, Polars, Optuna, pytest, Kaggle CLI, `nvidia-kaggle-skill` scripts.

## Hard Rules

1. **Immutable judge**: Treat `src/cv_v11.py` and `autoresearch/judge_gate.py` as read-only during search. Score every model and ensemble strictly via `evaluate_oof_v11` / `judge_gate.py`.
2. **Non-destructive isolation**: Write all new `v22` model artifacts exclusively to `data/processed/v22/` (never overwrite `v11..v21` `.npz` files).
3. **Anti-bloat coding**: Prototype risky new ideas in a single disposable `src/exp_sandbox_v22.py` for fast F4 smoke tests; only create a clean `src/train_<paradigm>_v22.py` once smoke-verified. Reuse `src/ensemble_v20.py --extra-dirs v21,v22 --school-spec ... --version v22` directly.
4. **Zero leakage & zero external data**: Official 6 tables only (`data/raw/`). Run `leakage_scan.py --timeseries` plus dual counterfactual `t >= cutoff` zero-leakage tests (`max_abs_diff == 0.0`) on every new feature/model; never early-stop on outer validation folds or tune scalars on Public LB.
5. **Human confirmation for Kaggle uploads**: Require explicit approval before submitting to Kaggle.
