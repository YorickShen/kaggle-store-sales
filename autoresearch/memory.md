# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v20` history (`2026-12-29`). Current promoted CV **and Public LB** champion clearing **all 9 hardened gates** is **`v20_champ`** (**`F4_all33=0.37046`**, `F4_32f=0.36563`, **`All6o=0.37421`**, `SeasO=0.38199`, **`F4=0.37257`**, **`S16=0.37421`**, **`SCH=0.50097`**, **`z_mse=0.1882`**, **`C3_w=0.2763`**, `TEST_logm=3.59485`, **Public LB `0.36679`**, ref `60649649`, `-0.00027` vs `v19` `0.36706`, `-0.00041` vs `v18` `0.36720`, `-0.00038` vs `v16` `0.36717`, double-SHA256 `A6AAD74AB918B0F1C8B0078938320B3A6562EDC2CF44932B60609A4459F2BF77`). Secondary 9/9-gate candidate is **`v20_a3500`** (`alpha=3500`: `F4_all33=0.37050`, `F4_32f=0.36568`, **`All6o=0.37419`**, **`SeasO=0.38186`**, `F4=0.37272`, `S16=0.37424`, `z_mse=0.1884`, `TEST_logm=3.59492`, SHA256 `E958B33F6CB82329...`, not yet submitted). Previous CV & Public LB champion was **`v19_champ`** (`F4_all33=0.37067`, `All6o=0.37433`, Public LB `0.36706`, ref `60602294`); prior champions: `v18_champ` (`F4_all33=0.37105`, LB `0.36720`), `v16_champ` (`F4_all33=0.37121`, LB `0.36717`).

## `v20` Breakthrough Summary (All 9 Hardened Gates Cleared!)

- **`v20_champ` (`src/ensemble_v20.py --meta-version v16 --exclude pf_xgb_ar_v20,res_lgb_tfm3_zgate_v20,pf_lgb_direct_v20,res_cat_tfm3_zgate_v18,pf_lgb_ar_v19,res_tabm_tfm3_zgate_v19`)**:
  - `F4_all33`: `0.37067 -> 0.37046 (-0.00021 vs v19, -0.00059 vs v18, -0.00075 vs v16)`
  - `F4_32f`: `0.36586 -> 0.36563 (-0.00022 vs v19)`
  - `All6o`: `0.37433 -> 0.37421 (-0.00012 vs v19)` | `SeasO`: `0.38193 -> 0.38199 (+0.00007)`
  - **Proximal `F4`**: `0.37326 -> 0.37257 (-0.00070 vs v19, -0.00115 vs v18, -0.00135 vs v16)`
  - **Proximal `S16`**: `0.37433 -> 0.37421 (-0.00012 vs v19)` | `S15o`: `0.38943 -> 0.38968`
  - **`F4_SCH`**: `0.50097` (`+0.00000`) | **`z_mse`**: `0.1885 -> 0.1882 (-0.0003 vs v19)`
  - **Amazon Chronos-3 cap**: `27.63% <= 0.35` (`16.64% C3-base-1k + 10.99% C3-Large-1k`)
  - **Horizon wins vs `v19`**: `H1-3 0.35512 -> 0.35489`, `H4-8 0.36811 -> 0.36792`, `H9-16 0.37791 -> 0.37769`
  - **Worst-8 highlights vs `v19`**: `LINGERIE 0.6122 -> 0.6119`, `HARDWARE 0.5230 -> 0.5228`, `AUTOMOTIVE 0.4923 -> 0.4919`, `PLAYERS 0.4664 -> 0.4663`, `GROCERY II 0.5634 -> 0.5639`, `CELEBRATION 0.5274 -> 0.5276`, `MAGAZINES 0.4846 -> 0.4849`
  - **`TEST_logm`**: `3.59485` (`d=+0.00166` vs `v19` `3.59319`, `mean=439.67`, `SCH7=449.45`)
  - **Active 36-model pool top global weights**: `tsfm_chronos3_base_ctx1k_v16` (`16.64%`), `res_cat_tfm3_basket_v20` (`13.93%` [NEW]), `tsfm_chronos3_large_ctx1k_v20` (`10.99%` [NEW]), `nn_hurdle_store_v13` (`9.89%`), `nn_count_hurdle_v15` (`9.14%`), `nn_hurdle_store_v12` (`8.01%`), `nn_hurdle_matched_v11` (`6.83%`), `nn_panel_factor_v11` (`6.81%`), `gbdt_xgb_recursive_v14` (`6.51%`), `pf_lgb_ar_basket_v20` (`4.59%` [NEW]), `nn_adaptive_cal_v12` (`4.50%`), `gbdt_xgb_hurdle_v11` (`1.57%`).
  - **Active L2/L3 Stack**: `global_simplex` + nested active-pruned `Meta-Ridge(v16, alpha=2000)` + nested `payday_tx_cal(gamma=0.2)` + `school_top6_simplex` + `sierra(0.6)` + causal `predict_open_probability` + `eb_cap_ha_log1p`.

## Confirmed `v20` Wins (All Leakage-Scanned & Counterfactual `max_abs_diff==0.0`)

1. **`src/features_basket_v20.py`** (`1efc336`): Strictly causal 20-dim cross-family basket promo spillover (6-dim `< cutoff` PCA + 5 traffic-driver families' log-promo & 14d delta + 4 store aggregates). Universal winner across CatBoost residual, TabM residual, and per-family LightGBM.
2. **`v20_07` `tsfm_chronos3_large_ctx1k_v20`** (`2af6479`, **`10.99%` weight**): `ctx=512 -> 1024` (`bs=54`, cross-learning, bf16, peak VRAM `3.71 GB / 8 GB`). `F4_all33: 0.38427 -> 0.38108 (-0.00319)`, `F4_32f: 0.37492 -> 0.37264 (-0.00228)`, `H9-16: 0.39214 -> 0.38783 (-0.00431)`.
3. **`v20_08` `res_cat_tfm3_basket_v20`** (`bb8ed4b`, **`13.93%` weight**): Best single model in repo (`F4_all33=0.37889`, `F4_32f=0.37072`, `F4=0.38936`, `All6o=0.38398`, `S16o=0.38685`, `z_mse=0.1903`). Beat `res_cat_tfm3_zgate_v18` across every key metric (`F4 -0.00373`).
4. **`v20_09` `pf_lgb_ar_basket_v20`** (`79b1350`, **`4.59%` weight**): Beat `pf_lgb_ar_v19` (`F4_all33=0.38117`, `F4_32f=0.37612`, `z_mse=0.1876`, `HOME & KITCHEN I -0.0141`, `S15o=0.39946`, `S16o=0.39612`).
5. **`v20_10` `res_tabm_tfm3_basket_v20`** (`1bff430`, **in `v20_champ` Meta-Ridge pool**): Beat `res_tabm_tfm3_zgate_v19` across the board (`F4_all33=0.37973`, `F4_32f=0.37070`, `S15o=0.39782`, `S16o=0.39000`, `SeasO=0.39392`, `All6o=0.38435`, `z_mse=0.1877`).
6. **`v20_04` `mod14_tabm_v20`** (`11d7a3b`, **in `v20_champ` Meta-Ridge pool**): Symmetric 425d modern window TabM + `basket_v20`. `S16o=0.37939`, `SeasO=0.39014`, `All6o=0.38401`, `F4_32f=0.37189`, `LINGERIE=0.6116`, `32f_bias=+0.0004`.
7. **Kept in stash, ablated out of final `v20_champ`**: `res_lgb_tfm3_zgate_v20` (`raw_es=1` hurt S16), `pf_lgb_direct_v20` (`F4 H9-16` dropped `0.40880 -> 0.39676`, slightly noisy in Meta-Ridge vs `pf_lgb_ar_basket_v20`), `pf_xgb_ar_v20` (`S15o=0.48833, S16o=0.42651`).
8. **Backward ablation & Meta-Ridge lesson**: Swapping out superseded ancestors (`res_cat_tfm3_zgate_v18`, `pf_lgb_ar_v19`, `res_tabm_tfm3_zgate_v19`) reduced collinearity and dropped `F4` by `-0.00070`; keeping `C3-Large-512` alongside `C3-Large-1k` slightly helped diversity. `meta_version=v16` (`0.36716`) beat `meta_version=v20` (`diff * basket_surge`, `0.36719`).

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

- **`v20_03` `mod14_cat_v20`** (`revert`): Symmetric 425d modern window CatBoost + `basket_v20` had strong `S16o=0.38635, corr32=0.9709, 32f_bias=+0.0002`, but failed `judge_gate.py` (`F4_32f=0.37696`, `TEST_logm=3.61952`, `d=+0.02633 > 0.025; 32f +0.03018`).
- **`v19_06` `tsfm_timesfm25_uni_v19`** (`revert`): Even under the fixed **32f** TSFM drift gate, `TimesFM-2.5-200M` drifted **`32f TEST_logm=+0.0349 > 0.025`** (worse than `all33 +0.0285`!).
- **`v19_01` `pf_ridge_ar_v19` (recursive)** (`revert`): `corr32=0.9354, z_mse=0.1724, F4_bias=+0.0315`, but `F4_32f=0.39485 > 0.3920` due to `H9-16` recursive drift (`0.41828`) and 2013–2016 launch regimes (`HOME & KITCHEN I/II`, `LADIESWEAR = 0` in 2013).
- **`v19_01b` `pf_ridge_direct_v19`** (`revert`): 4-bucket direct DOW-demeaned Ridge fixed `H9-16` (`0.41828 -> 0.40675`, `F4_32f=0.38800, corr32=0.9520`), but tripped `F4_bias=+0.0491` & `TEST_logm drift=+0.0327`.
- **`v19_07` `nn_direct_mlp_v19`** (`smoke_reject`): FiLM `FamilyConditionedMLP` v2 improved strongly after level-demeaning + relative promos + `fp32` head (`F4_32f: 0.40104 -> 0.39289`, `bias: +0.0611 -> +0.0442`, `corr32=0.9339, BEVE=0.2214`), still failing strict F4 smoke gate (`>0.392` / `>0.040`).
- **Pre-`v19` Dead Ends**: `v17` uncentered C3-heavy residuals (`LB=0.36745`), `tsfm_sundial_v18`, `tsfm_timesfm3_2d_v18`, `school_bts_v18`, unclustered 32-family Simplex, `tweedie` 4-bucket LGB, `Chronos-2` LoRA, `PatchTST`.

## Next Optional High-Leverage Ideas (Post-`v20` LB Verification)

1. Confirm human approval and submit `submissions/sub_v20.csv` (primary `v20_champ`, `alpha=2000`) and optionally `submissions/sub_v20_a3500.csv` (`alpha=3500`, stronger `SeasO`/`All6o`) to compare Public LB against `v19` (`0.36706`).
2. Stabilize `res_lgb_tfm3_zgate_v20` S16 early stopping (currently `raw_es=1` floored to `200`) or tune `pf_lgb_direct_v20` shrinkage if a `v21` sprint is pursued.
