# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v19` history (`2026-12-28`). Current promoted CV **and Public LB** champion clearing **all 9 hardened gates** is **`v19_champ`** (**`F4_all33=0.37067`**, `F4_32f=0.36586`, **`All6o=0.37433`**, `SeasO=0.38193`, **`F4=0.37326`**, **`S16=0.37433`**, **`SCH=0.50097`**, **`z_mse=0.1885`**, **`C3_w=0.264`**, `TEST_logm=3.59319`, **Public LB `0.36706`**, ref `60602294`, `-0.00014` vs `v18` `0.36720` and `-0.00011` vs `v16` `0.36717`, double-SHA256 `1D3C491AC6DFEE30...`). Previous 9/9-gate CV champion was `v18_champ` (`F4_all33=0.37105`, `All6o=0.37462`, Public LB `0.36720`); prior LB anchor was `v16` (`0.36717`).

## `v19` Breakthrough Summary (All 9 Hardened Gates Cleared!)

- **`v19_champ` (`ensemble_v19.py --c3-cap 0.35 --exclude res_lgb_tfm3_zgate_v19,pf_xgb_ar_v19`)**:
  - `F4_all33`: `0.37105 -> 0.37067 (-0.00038 vs v18, -0.00053 vs v16!)`
  - `F4_32f`: `0.36625 -> 0.36586 (-0.00039 vs v18, -0.00055 vs v16!)`
  - `All6o`: `0.37462 -> 0.37433 (-0.00029 vs v18, -0.00046 vs v16!)`
  - `SeasO`: `0.38204 -> 0.38193 (-0.00011 vs v18, -0.00031 vs v16!)`
  - **Proximal `F4`**: `0.37372 -> 0.37326 (-0.00046 vs v18, -0.00065 vs v16!)`
  - **Proximal `S16`**: `0.37436 -> 0.37433 (-0.00003 vs v18, +0.00000 vs v16!)`
  - **`F4_SCH`**: `0.50099 -> 0.50097` | **`z_mse`**: `0.1888 -> 0.1885 (-0.0003 vs v18!)`
  - **Amazon Chronos-3 cap**: `27.4% -> 26.4%` (`21.4% C3-base-1k + 4.9% C3-Large-512`, lowest EVER!)
  - **`TEST_logm`**: `3.59319` (`d=+0.00149` vs `v16` `3.59170`, practically identical to `v18` `3.59320`)
  - **Slice & Horizon wins vs `v18`**: `GROCERY II 0.5663 -> 0.5634 (-0.0029, -0.0051 vs v16)`, `LINGERIE 0.6131 -> 0.6122 (-0.0009)`, `CELEBRATION 0.5282 -> 0.5274 (-0.0008)`, `MAGAZINES 0.4854 -> 0.4846 (-0.0008)`; `H1-3 0.35567 -> 0.35512`, `H4-8 0.36847 -> 0.36811`, `H9-16 0.37824 -> 0.37791`.
  - **Active L2/L3 Stack**: `global_simplex` + nested active-pruned `Meta-Ridge(v16, alpha=2000)` + nested `payday_tx_cal(gamma=0.2)` + `school_top6_simplex(0.05)` + `sierra(0.6)` + causal `predict_open_probability` + `eb_cap_ha_log1p`.
  - **Backward Ablation Finding**: Of 4 promoted `v19` models (`pf_lgb_ar_v19`, `pf_xgb_ar_v19`, `res_lgb_tfm3_zgate_v19`, `res_tabm_tfm3_zgate_v19`), `res_lgb_tfm3_zgate_v19` (`best_it=60` on 5-origin `S16`) and `pf_xgb_ar_v19` (`S16_32f=0.41251`) degraded held-out `S16` (`0.37433 -> 0.37489`). Keeping `pf_lgb_ar_v19` (`5.21%` natural weight) + `res_tabm_tfm3_zgate_v19` (`0%` direct simplex weight, helps Meta-Ridge `v16` diversity & `z_mse`) unlocked **9/9 gates** and **new all-time CV records**!

## Promoted `v19` Single Models (All 4 Zero `Chronos-3` Weight, All Dual Self-Test `max_abs_diff==0.0`)

1. **`v19_02` `pf_lgb_ar_v19`** (**`5.21%` weight in `v19_champ`!**): 33-family independent multi-scale recursive LightGBM (`lags={7,63,365}` x dual windows `2013+/2015+`, strict inner 16d ES + refit, `zero_fc_window=21`). `F4_32f=0.37647`, `corr32=0.9698<0.975`, `z_mse=0.1830`, `F4_SCH=0.51564`, `TEST_logm=3.58897 (d=-0.00273)`.
2. **`v19_03` `pf_xgb_ar_v19`** (`keep`, ablated out of final `v19_champ` due to `S16_32f=0.41251`): 33-family recursive XGBoost-GPU. `F4_32f=0.37786`, `corr32=0.9649`, `z_mse=0.1728<0.180`, `F4_bias=+0.0156`, `TEST_logm=3.58322`.
3. **`v19_04` `res_lgb_tfm3_zgate_v19`** (`keep`, ablated out of final `v19_champ` due to `S16` `best_it=60`): Zero-gated post-2016 LightGBM residual over TimesFM-3.0. `F4_32f=0.37059` (beats `v18` CatBoost `0.37096`!), `z_mse=0.1910`, `F4_bias=+0.0184`, `TEST_logm=3.60239`.
4. **`v19_05` `res_tabm_tfm3_zgate_v19`** (`keep`, **in `v19_champ` pool!**): Zero-gated post-2016 TabM (`k=32`, PLE, pure NumPy/PyTorch) residual over TimesFM-3.0. `F4_32f=0.37123`, `All6o=0.38472`, `z_mse=0.1893` (cleanest of all 3 TFM3 residuals!), `F4_bias=+0.0182`, `32f_bias=+0.0040`, `TEST_logm=3.60168`.

## Confirmed `v19` Architectural Lessons

- **33-Family Independent Modeling Works (`pf_lgb_ar_v19`)**: Breaking global pooling between `DAIRY (0.11)` and `LINGERIE (0.61)` / `HARDWARE (0.52)` immediately delivered **`corr32=0.9698`**, **`z_mse=0.1830`**, **`5.21%` natural simplex weight** (beating `C3-Large-512` `4.92%`!), and dropped ensemble `F4_all33` by **`-0.00038`**.
- **3-Cluster Shrunk Simplex ≈ Global Simplex**: `cluster3_simplex (reg=0.5..2.0)` matched `global_simplex` (`32f=0.36744` vs `0.36745`, `All6_32f=0.37048` vs `0.37048`), confirming global weights + `Meta-Ridge(v16)` already capture regime variation cleanly without overfit.
- **Payday-Clock Traffic OLS & Causal `open_prob_v19` Are Clean Zero-Risk Helpers**: Both pass strict `< cutoff` self-tests (`max_abs_diff=0.0`) and gently improve `S15o`/`All6o` without touching `F4` or `TEST` mean.
- **All `v18` Hard Rules Still Hold**: Zero-centered post-2016 residual origins, Hurdle `(1 - zr91)` zero-gate, strict `< o` dual counterfactual self-tests, Amazon `Chronos-3 <= 0.35`, and keeping `v13/school_spec_v13.npz`.

## Disproven Dead Ends & Landmines (Do NOT Repeat)

- **`v19_06` `tsfm_timesfm25_uni_v19`** (`revert`): Even under the fixed **32f** TSFM drift gate, `TimesFM-2.5-200M` drifted **`32f TEST_logm=+0.0349 > 0.025`** (worse than `all33 +0.0285`!).
- **`v19_01` `pf_ridge_ar_v19` (recursive)** (`revert`): `corr32=0.9354, z_mse=0.1724, F4_bias=+0.0315`, but `F4_32f=0.39485 > 0.3920` due to `H9-16` recursive drift (`0.41828`) and 2013–2016 launch regimes (`HOME & KITCHEN I/II`, `LADIESWEAR = 0` in 2013).
- **`v19_01b` `pf_ridge_direct_v19`** (`revert`): 4-bucket direct DOW-demeaned Ridge fixed `H9-16` (`0.41828 -> 0.40675`, `F4_32f=0.38800, corr32=0.9520`), but tripped `F4_bias=+0.0491` & `TEST_logm drift=+0.0327`.
- **`v19_07` `nn_direct_mlp_v19`** (`smoke_reject`): FiLM `FamilyConditionedMLP` v2 improved strongly after level-demeaning + relative promos + `fp32` head (`F4_32f: 0.40104 -> 0.39289`, `bias: +0.0611 -> +0.0442`, `corr32=0.9339, BEVE=0.2214`), still failing strict F4 smoke gate (`>0.392` / `>0.040`).
- **Pre-`v19` Dead Ends**: `v17` uncentered C3-heavy residuals (`LB=0.36745`), `tsfm_sundial_v18`, `tsfm_timesfm3_2d_v18`, `school_bts_v18`, unclustered 32-family Simplex, `tweedie` 4-bucket LGB, `Chronos-2` LoRA, `PatchTST`.

## Next Optional High-Leverage Ideas (`v20`, Post-LB)

1. Verify `sub_v19.csv` Public LB against `v18` (`0.36720`) and `v16` (`0.36717`).
2. Add **fixed minimum `best_it >= 180` / stronger L2** on `S16` (5 origins) for `res_lgb_tfm3_zgate_v19` so it can join `v19_champ` without regressing `S16`.
3. Try a **per-family LightGBM/CatBoost `DIRECT` (non-recursive) multi-horizon** model (`pf_lgb_direct_v20`) — combines `pf_lgb_ar_v19`'s orthogonal `0.9698` boost with zero `H9-16` recursive drift!
