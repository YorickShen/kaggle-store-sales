# Store Sales Autoresearch Program (`v20` — 72-Hour Final Sprint to `2026-12-31`)

## 1. Current Champion Anchor (`v19`, commit `4983a98` — All-Time Best LB `0.36706`)

- **`v19_champ` (9/9 Hardened Gates Cleared)**:
  - `F4_all33 = 0.370675` (`F4_32f = 0.365856`, `F4_SCH = 0.500965`)
  - `All6o = 0.374330` | `SeasO = 0.381928` (`S15o = 0.389430`, `S16o = 0.374332`)
  - `Proximal F4 = 0.373263` | `H 9-16 = 0.377914` | `z_mse = 0.188528`
  - `C3_w = 26.4%` (`21.4% C3-base-1k + 4.9% C3-Large-512`) | `TEST_logm = 3.59319` (`32f = 3.64928`)
  - **Public LB = `0.36706`** (Rank #354 / 1,371; beats #1/#3 public Kaggle kernels `0.36968` / `0.36915` by `-0.0021..0.0026`).
- **`v20` Sprint Target (Deadline `2026-12-31`)**: Push strict 6-fold CV cleanly below **`F4_all33 < 0.3699` / `All6o < 0.3736`** and push Public LB into **`0.365x–0.366x`** with 100% leak-free, zero-external-data, hash-verified engineering.

## 2. Hard 9-Gate Promotion Bar (Anchored on `v19` in `autoresearch/judge_gate.py`)

All new artifacts go into **`data/processed/v20/`** (never overwrite `v11..v19`). Every script must pass `leakage_scan.py --timeseries` + dual counterfactual zero-leakage self-tests (`max_abs_diff == 0.0`).
- **Ensemble Promotion**: Must beat `v19` (`F4_all33 < 0.370675` AND `All6o < 0.374330`), keep `SeasO <= 0.38203`, `F4 <= 0.37331`, `S16 <= 0.37438`, `F4_SCH <= 0.50147`, `z_mse <= 0.1895`, `C3_w <= 0.36`, and `|TEST_logm - 3.59319| <= 0.0035`.
- **Single-Model Gate**: Requires genuine orthogonality vs `v19` (`corr32 < 0.975 & F4_32f <= 0.388`), OR clean standalone (`F4_32f <= 0.3760, z_mse <= 0.194, |F4_bias| <= 0.032`), OR zero-MSE specialist (`z_mse < 0.180`), OR Worst-3 breakthrough (`LINGERIE < 0.608`, `GROCERY II < 0.559`, `CELEBRATION < 0.523`).

## 3. High-ROI `v20` Sprint Tracks (72h Time-Boxed Priority Order)

1. **Track A (Highest Proven ROI — Expand `pf_*` 33-Family Independent Paradigm + Basket Halo Promos)**:
   - `pf_lgb_ar_v19` JUST won `5.21%` weight and broke the LB record despite `H9-16` recursive drift (`0.3860`).
   - Build **`src/features_basket_v20.py`**: Strictly causal (`< cutoff`) SVD/PCA (top 6 components) of the 33-family contemporaneous store `onpromotion` matrix + explicit store traffic-driver promo channels (`PRODUCE`, `BEVERAGES`, `GROCERY I`, `CLEANING`, `DAIRY` log-promos + deltas) — exploiting 100% known `test.csv` cross-family spillover signal currently absent from `v11..v19`!
   - **`v20_01` `pf_lgb_direct_v20`** & **`v20_02` `pf_cat_direct_v20`**: 33-family independent **Direct 4-bucket multi-horizon** LightGBM & CatBoost-GPU with `features_basket_v20` + dual windows (`2013+` & `2015+`), eliminating `H9-16` recursive drift while keeping `corr32 < 0.970`!
2. **Track B (Fix `v19`'s 4-Fold Consistent 2017 Trend Bias — 14-Month Modern Symmetric Window)**:
   - `v19` shows 4-fold consistent bias on trending 2017 families: `BEAUTY (-0.0477, 4/4 neg)`, `LADIESWEAR (+0.0435, 4/4 pos)`, `DAIRY (+0.0200, 4/4 pos)`, `GROCERY II (-0.0878, +0.685 YoY growth)`.
   - **`v20_03` `mod14_cat_v20`** & **`v20_04` `mod14_tabm_v20`**: Train strictly on the **most recent 14 months (`425` days) before each fold cutoff** (symmetric across all 6 folds: `>= 2016-05` for `F1..F4/TEST`; `[cutoff-425, cutoff)` for `S15/S16`) + `features_basket_v20`, eliminating 2013–2015 mean-reversion drag.
3. **Track C (Fast 45-min Rescue of Strong `v19` Models Blocked Only by `S16`)**:
   - **`v20_05` `res_lgb_tfm3_zgate_v20`**: Fix `S16`'s early stopping collapse (`best_it=60` on 5 origins) via fixed/floored iterations (`>= 200`) + stronger L2 (`reg_lambda=25, min_child_samples=300`) + `features_basket_v20` over cached `tfm3_hist_anchor_v18.npz`.
   - **`v20_06` `pf_xgb_ar_v20`**: Rescue `pf_xgb_ar_v19` (`z_mse=0.1728`, `corr32=0.9649`) by tightening `max_depth=5`, `reg_lambda=20`, `colsample_bytree=0.6`, and capping post-quake `S16` variance so `S16 <= 0.395`.
4. **Track D (GPU TSFM Scaling / Orthogonal TSFM in `bupt_dl`, Single-GPU Exclusive)**:
   - **`v20_07` `tsfm_chronos3_large_ctx1k_v20`**: Upgrade `Chronos-3-Large` from `ctx=512` (`4.9%` weight, best TSFM `SeasO=0.38978`) to **`ctx=1024`** with chunked per-family/store batching on RTX 4060 8 GB (`--no-lead1`, 19-quantile expectation). Remember `Chronos-3-base` dropped `-0.00427` from `512 -> 1024`! (Still stays under `C3 <= 35%` cap by replacing `C3-Large-512`!)
   - Optionally check if `Salesforce/moirai-2.0-R-small` or `pytabkit` (`RealMLP`) installs cleanly and beats smoke gate for extra non-Amazon orthogonality.
5. **Track E (Clean Ensembling `src/ensemble_v20.py` — Avoid Overfit Dead Ends)**:
   - Confirmed dead ends (do NOT retry): 32-family unclustered Simplex, non-linear Level-2 LightGBM stacker (`0.37067 -> 0.37176`), uncentered 2015 residuals, `TimesFM-2.5` (`+0.035` 32f drift), `PatchTST`, `Chronos-2` LoRA.
   - Keep proven `global_simplex (C3_cap <= 0.35)` + backward ablation + nested active-pruned `Meta-Ridge(v16)` + `payday_tx_cal` + `open_prob` + protected `SCHOOL` top6 + `sierra(0.6)` + `eb_cap_ha`.
   - Verify 9/9 gates via `judge_gate.py --mode ensemble --manifest ... --sub ...` and double-SHA256 `submissions/sub_v20.csv`.
