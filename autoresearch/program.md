# Store Sales Autoresearch Program (`v17+`)

## 1. Objective & Champion Anchor (`v16`, commit `968bc51`)

Beat `v16` strictly out-of-fold across the locked 6-fold leak-free CV without external data or LB-tuned offsets, closing the gap toward Top 200 (`0.36217`, current gap `-0.00500`).

| Metric | `v16` Champion | Role |
| :--- | :---: | :--- |
| `F4_all33` | `0.37121` | Primary recent 4-fold RMSLE (all 33 families) |
| `F4_32f` | `0.36641` | Primary 32-family RMSLE (excluding `SCHOOL`) |
| `F4_SCH` | `0.50098` | Isolated `SCHOOL AND OFFICE SUPPLIES` RMSLE |
| `SeasO` | `0.38224` | Seasonal pseudo-test (`S15=0.39005`, `S16=0.37433`) |
| `All6o` | `0.37479` | Combined 6-fold warm-open RMSLE |
| `H 9-16` | `0.37832` | Long-horizon error slice |
| `Public LB` | `0.36717` (#356) | Reference only — never optimize directly |

## 2. Immutable Judge & Gate Commands

Canonical artifact layout: `log1p(sales)` `.npz` saved via `src.cv_v11.save_model_preds` with `oof: float32 (6, 16, 54, 33)` and `test: float32 (16, 54, 33)`.

1. **Static leakage scan** (mandatory before training):
   ```powershell
   D:\miniconda3\envs\store-sales\python.exe D:\skill\kaggle-autoresearch\scripts\leakage_scan.py src\<new_script>.py --timeseries
   ```
2. **Judge & diversity gate** (after training):
   ```powershell
   D:\miniconda3\envs\store-sales\python.exe autoresearch\judge_gate.py --npz data\processed\v17\<model>.npz --scan-script src\<new_script>.py
   ```
3. **Ledger check**:
   ```powershell
   D:\miniconda3\envs\store-sales\python.exe D:\skill\kaggle-autoresearch\scripts\ledger.py summary autoresearch\results.tsv --direction min
   ```

## 3. Compute & Promotion Discipline (RTX 4060 8 GB)

- **Smoke Gate (F4 only, max 10 min)**: Run Fold `F4` first. Promote to full 6-fold (`F1..F4 + S15 + S16 + TEST`) only if:
  - General single model: `F4_32f <= 0.3780`, **OR**
  - High-diversity specialist (`corr_vs_v16 < 0.955`): `F4_32f <= 0.3880`, **OR**
  - Targeted slice specialist: beats `v16` on `zero_mse_share (< 0.180)` or Top-3 worst families (`LINGERIE`, `GROCERY II`, `CELEBRATION`).
- **Ensemble Promotion Gate (`v17` beats `v16`)**: Strictly nested LOFO must improve **`F4_all33 < 0.37121` AND `All6o < 0.37479`**, with **`SeasO <= 0.38234`** (no seasonal regression).
- **Hardware hygiene**: Keep batch sizes within 8 GB VRAM, use AMP (`bf16`/`fp16`), checkpoint per fold (`_ckpt_*.npy`), and never leave GPU memory fragmented between folds.

## 4. `v17` High-Leverage Research Backlog (Prioritized by `v16` Error Diagnostics)

`v16` error concentration: Worst families are `LINGERIE (0.6121)`, `GROCERY II (0.5685)`, `CELEBRATION (0.5289)`, `HARDWARE (0.5225)`, `SCHOOL (0.5010)`, `AUTOMOTIVE (0.4924)`, `MAGAZINES (0.4862)`, `PLAYERS AND ELECTRONICS (0.4668)`. Zero rows represent `14.5%` of data but `18.87%` of total MSE (`zero_bias = +0.2267`, `pos_bias = -0.0407`). Zero-shot TSFMs already hold `32.29%` ensemble weight (`Chronos-3 ctx=1k` #1 at `28.25%`).

1. **H1 — Residual Hybrid Learning over TSFM Anchor (`y_log - y_hat_chronos3_ctx1k`)**: Train leak-free GBDT (`LightGBM`/`XGBoost`/`CatBoost`) or `TabM` to predict residuals on top of `tsfm_chronos3_base_ctx1k_v16` using origin-exact `v14` promo/payday/holiday/stage1-tx features. Captures TSFM's 2.8-year macro seasonality + tree precision on sharp holiday/promo spikes.
2. **H2 — Leak-Free Domain Fine-Tuning (LoRA) of Chronos-2/3 on Pre-Cutoff Folds**: Strictly train per-fold on `t < cutoff` with known-future covariates (`onpromotion`, payday, holiday flags, no `p_lead1` cliff) — tests whether fine-tuning beats zero-shot `F4_32f = 0.37235`.
3. **H3 — Orthogonal TSFM / Deep Architecture Expansion**: Evaluate Moirai-2 / Sundial / PatchTST / iTransformer or RealMLP with exact count/hurdle heads to add sub-`0.94` residual-correlation members.
4. **H4 — Intermittent & Low-Count Specialist (`zero_mse_share` & Worst-8 Families)**: Dedicated zero-inflated / hurdle / Tweedie-log / discrete-count specialist targeting the 8 worst families and reducing `zero_bias (+0.2267)` without hurting `pos_bias`.
5. **H5 — Nested Non-Linear / Horizon-Cluster Meta-Stacking & Exact RMSLE Post-Processing**: Test nested active-pruned Ridge vs. ElasticNet / GBDT-shallow meta-learner across horizon bands (`h1-3`, `h4-8`, `h9-16`) + CV-gated low-value zero-shrinkage calibration.
