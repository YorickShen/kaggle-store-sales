# Store Sales Minimal Champion Workspace (`v24_l2_aniso` — Public LB `0.36656`)

This repository has been pruned to keep ONLY the exact minimal pipeline that reproduces our all-time best leak-free submission **`v24_l2_aniso`** (Public LB **`0.36656`**, ref `60692860`, Rank `#347 / 1,370`). Historical `v0.1–v23` trainers, notebooks, and intermediate reports remain recoverable via Git commit `10a8d9e`.

## Key Files

- **Immutable 6-fold CV judge**: `src/cv_v11.py` & `autoresearch/judge_gate.py`
- **Consolidated 4-stage Stacking engine**: `src/ensemble.py` (replaces legacy `ensemble_v11..v20.py` chain)
- **Deterministic SHA256-verified submission builder**: `src/make_submission.py`
- **Causal features & imputer**: `src/promo_imputer_v11.py`, `src/features_v12.py`, `src/features_v14.py`, `src/features_basket_v20.py`, `src/open_prob_v19.py`
- **Champion manifest & receipt**: `reports/ensemble_summary_v24_l2_aniso.json`, `reports/submission_receipt_v24_l2_aniso.json`
- **Summary charts generator**: `src/plot_final_summary.py` -> `figures/11_v01_to_v24_score_curve.png`, `figures/12_v24_champion_architecture.png`
- **Research log & cognitive cache**: `autoresearch/memory.md`, `autoresearch/results.tsv`

## Verify

- `D:\miniconda3\envs\store-sales\python.exe -m pytest tests/test_autoresearch_guards.py -v`
- `D:\miniconda3\envs\store-sales\python.exe -m src.make_submission --manifest reports/ensemble_summary_v24_l2_aniso.json --out submissions/sub_v24_l2_aniso.csv`
