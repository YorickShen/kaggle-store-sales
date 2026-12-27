# Store Sales Autoresearch Program (`v19` — Orthogonal Paradigm Breakthrough Charter)

## 1. Current Benchmarks & Goal

- **`v16` Best Public LB Anchor**: `0.36717` (`F4_all33=0.37121`, `All6o=0.37479`, `F4=0.37391`, `S16=0.37433`, `SCH=0.50098`, `z_mse=0.1887`, `TEST_logm=3.59170`).
- **`v18` Current 9/9-Gate CV Champion**: `F4_all33=0.37105`, `All6o=0.37462`, `F4=0.37372`, `S16=0.37436`, `SCH=0.50099`, `z_mse=0.1888`, `C3_w=0.274`, `TEST_logm=3.59320`, **Public LB `0.36720`** (`-0.00025` recovery vs `v17` `0.36745`).
- **`v19` Mission**: Break **`F4_all33 < 0.3702`**, **`All6o < 0.3738`**, and push strict leak-free Public LB cleanly **below `0.3665`** by introducing **genuinely missing orthogonal paradigms** (`corr32 < 0.960`) rather than repackaging the same global `feats_v13/v14` features or Amazon `Chronos-3` clones.

## 2. Hard 9-Gate Promotion Bar (Enforced by `autoresearch/judge_gate.py`)

All `v19` artifacts go into **`data/processed/v19/`** (never touch `v11..v18`). Every new script must pass `leakage_scan.py --timeseries` + dual counterfactual zero-leakage self-tests (at `F4` and interior origin `o=1576` for multi-origin models).

- **Ensemble Promotion**: Must beat `v18` (`F4_all33 < 0.37105` AND `All6o < 0.37462`) AND clear all 9 hardened gates in `judge_gate.py --mode ensemble --manifest ... --sub ...` (`F4 <= 0.37396`, `S16 <= 0.37438`, `F4_SCH <= 0.50148`, `z_mse <= 0.1897`, `C3_w <= 0.36`, `|TEST_logm - 3.59170| <= 0.0035`).
- **Pure TSFM Single-Model Gate Update**: `judge_gate.py` now checks `TEST_logm` drift on **`32f` (excluding `SCHOOL`)** for `tsfm_*` models, preventing zero-shot `SCHOOL` extrapolation from blocking orthogonal non-Amazon TSFMs.

## 3. `v19` High-Leverage Orthogonal Research Backlog

Empirically verified gaps against Kaggle's top-4 legitimate public kernels (`neibyr`, `rouaanaim`, `xiewenwei29`) and our own `v16`/`v18` ablations:

1. **H1 (HIGHEST NEW-PARADIGM LEVER) — 33-Family Dedicated Multi-Lag Autoregressive Suite (`pf_*_ar_v19`)**:
   - Zero models in `v11..v18` (except `SCHOOL`) train **33 independent per-family models**! Pooling `DAIRY (0.11)` with `GROCERY II (0.56)` and `LINGERIE (0.61)` forces shared split depth, regularization, and lag/promo elasticities across incompatible regimes.
   - **`v19_01` `pf_ridge_ar_v19` (Pure Linear AR — 0% linear base model in `v18`!)**: 33 per-family regularized Ridge/Huber autoregressive models over raw causal lags (`1..28, 35, 42, 49, 56, 63, 358..372`) + promo lags/leads (`-14..0`, `--no-lead1` safe) + payday/holiday/DOW + dual window (`2013+` & `2015+`) + `zero_fc_window=21` guard, recursive 1-step rollout. Expect ultra-low `corr32 < 0.94`, fast runtime (~2 min all 6 folds).
   - **`v19_02` `pf_lgb_ar_v19` & `v19_03` `pf_xgb_ar_v19`**: 33 per-family multi-scale recursive GBDTs averaging `lags={7, 63, 365}` + dual training window (`2013+` & `2015+`), strict inner-holdout early stopping per family (never outer fold!), targeting `GROCERY II`, `LINGERIE`, `CELEBRATION`, `HARDWARE`, `AUTOMOTIVE`, `MAGAZINES`.
2. **H2 (PROVEN IN `v18`) — Complete Zero-Gated Post-2016 `TimesFM-3.0` Residual Triad + Release `TimesFM-2.5`**:
   - **`v19_04` `res_lgb_tfm3_zgate_v19`** & **`v19_05` `res_tabm_tfm3_zgate_v19`**: Apply the proven `(1 - zr91)` Hurdle Law zero-gate + post-2016 zero-centered strict `< o` causal residuals over `tfm3_hist_anchor_v18.npz` (already cached on disk!). Zero `Chronos-3` weight!
   - **`v19_06` `tsfm_timesfm25_uni_v19`**: Re-run / evaluate `TimesFM-2.5-200M` (`corr32=0.9539, z_mse=0.1846, F4_bias=-0.0055`) under the fixed `32f` TSFM gate — plus explore 1 new non-Amazon covariate-aware TSFM (e.g., `Moirai-2` / `Toto`) if installable cleanly in `bupt_dl`.
3. **H3 (MISSING ARCHITECTURE FROM #1–#3 KERNELS) — `FamilyConditionedMLP` (`nn_direct_mlp_v19`) + Causal `predict_open_probability`**:
   - Implement direct multi-horizon `FamilyConditionedMLP` (multi-seed SWA on RTX 4060 `bupt_dl`), which took `15%–31%` weight on `BEVERAGES`, `CELEBRATION`, `EGGS`, `POULTRY`, `PERSONAL CARE` in the #3 public kernel (`rouaanaim`) and has never been built in `v11..v18`.
   - Test strictly causal `predict_open_probability(panel, cutoff, run_lengths=True)` multiplication across all 6 folds (`All6o` & `S15`/`S16`) as a CV-gated safety post-processor.
4. **H4 (SMART LEVEL-2 ENSEMBLING — AVOID 32-FAMILY OVERFIT!) — `src/ensemble_v19.py` with 3-Cluster Shrunk Simplex + Nested Meta-Ridge**:
   - **Verified dead end**: Unclustered 32-family Simplex over 35 models overfits (`+MR` degraded `0.37105 -> 0.37216`).
   - **Instead**, test **3 Economic Regime Clusters** (High-Volume Staples / Medium-Count & Bursty / Ultra-Sparse) with strong L2 shrinkage toward `w_global` + strict `C3_cap <= 0.35`, plus strictly nested `k1` payday-clock traffic micro-adjustment (`gamma in {0.0, 0.2, 0.35}`).
   - Always protect `SCHOOL` (`F4_SCH <= 0.5010`) and verify all 9 gates + double-SHA256 reproducibility before reporting to user.
