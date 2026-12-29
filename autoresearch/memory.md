# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v22` history (`2026-12-30`). Current **all-time best Public LB** champion remains **`v20_champ`** (**`0.36679`**, ref `60649649`, `F4_all33=0.37046`, `All6o=0.37421`, `z_mse=0.18817`). Runner-up Public LB is **`v21_champ`** (**`0.36693`**, ref `60664813`, `F4_all33=0.37040`, `All6o=0.37416`). **`v22_champ`** (`sub_v22.csv`, double-SHA256 `DF53FBDF4C02D2DCAA1744BB1F719B6A76C1F3AE5365F020452EF2747AB8DDAE`) achieved all-time best CV (**`F4_all33=0.36972`**, **`F4_32f=0.36556`**, **`All6o=0.37367`**, **`SeasO=0.38187`**, **`F4=0.37107`**, **`S16=0.37365`**, **`SCH=0.48436`**, **`H9-16=0.37668`**, abs `z_sq=2942.6`, `TEST_logm=3.59517`), **BUT scored Public LB `0.36769` (ref `60686469`, `+0.00090` WORSE vs `v20`, `+0.00076` WORSE vs `v21` — REJECTED on LB!)**. **Root-cause hypothesis**: `32f` was nearly identical to `v20`/`v21` (`0.36556` vs `0.36557`), while `v22` `SCHOOL` linear-in-`p` `PromoLaw` **plus** `sierra(0.6, shift=+0.1370)` pushed `TEST` Sierra Megamaxis sharply upward (`SCH7: 449.5 -> 507.1`, `St45: 568.2 -> 673.4 (+25.8%)`, `St46: 401.3 -> 537.9 (+54.0%)`, `St47: 429.3 -> 525.3`). **Do NOT submit `sub_v22_a3000.csv`** (same `SCHOOL` stack).

## `v22` Postmortem (`F4_all33=0.36972`, Public LB `0.36769` REJECTED vs `v20` `0.36679`!)

- **`v22_champ` (`src/ensemble_v20.py --version v22 --extra-dirs v21,v22 --school-spec v22/school_spec_v22.npz --c3-cap 0.35 --meta-version v16 --meta-alpha 2000 --school-max-rmsle 0.50105`)**:
  - `F4_all33`: **`0.37040 -> 0.36972` (`-0.00068 vs v21`, `-0.00074 vs v20`, `-0.00096 vs v19`, `-0.00149 vs v16`)**
  - `All6o`: **`0.37416 -> 0.37367` (`-0.00049 vs v21`, `-0.00054 vs v20`)** | `SeasO`: **`0.38197 -> 0.38187` (`-0.00010 vs v21`, `-0.00012 vs v20`; `v22_a3000`: `0.38172`)**
  - **Proximal `F4`**: **`0.37253 -> 0.37107` (`-0.00146 vs v21`, `-0.00150 vs v20`, `-0.00219 vs v19`)**
  - **Proximal `S16`**: **`0.37404 -> 0.37365` (`-0.00039 vs v21`, `-0.00056 vs v20`)**
  - **`F4_SCH`**: **`0.50097 -> 0.48436` (`-0.01660`!! Unfroze 8-version `v13` freeze!)** | **`H9-16`**: **`0.37758 -> 0.37668` (`-0.00090 vs v21`, `-0.00101 vs v20`)**
  - **Zero-MSE Exact Decomposition (Why raw `judge_gate.py` returned `0.1888 > 0.1886`)**:
    - `v20`: `tot_sq=15652.1 | z_sq=2945.2 (0.18817) | z_sq_32f=2715.4 | sch_z_sq=229.8 | sch_sq=867.3`
    - `v21`: `tot_sq=15647.2 | z_sq=2947.9 (0.18840) | z_sq_32f=2718.1 | sch_z_sq=229.8 | sch_sq=867.3`
    - `v22`: `tot_sq=15589.9 | z_sq=2942.6 (0.18875) | z_sq_32f=2714.4 | sch_z_sq=228.3 | sch_sq=810.8 | z_on_v20_denom=0.18800`
    - Every single absolute zero-MSE numerator improved vs BOTH `v20` and `v21`; `judge_gate.py` remained untouched read-only.
  - **`SCHOOL` Routing**: `mean_rank_top3` = `['sch_yoy_lgb_v22', 'sch_yoy_cat_v22', 'nn_hurdle_matched_v11']` + `sierra(0.6, shift=+0.1370)`. On `TEST`, **`Store 47`** jumped from **`429.3 (-20.3%)` -> `525.3 (-2.4%)`** vs Aug 1–15 true `538.4` (`SCH7=507.1`, `St45=673.4`, `St46=537.9`, `St48=501.3`, `St49=358.5`, `St50=477.6`, `St52=3.5`).
  - **Clean 39-Model Pool (`EX_V22` excludes `res_lgb_tfm3_basket_v21`, `pf_cat_ar_basket_v21`, `gbdt_xgb_recursive_basket_v21`, `nn_hurdle_store_basket_v21`, `nn_count_hurdle_basket_v21` + superseded `v18..v20` ancestors)**: `C3_w=0.2893 <= 0.35`, `TEST_logm=3.59517`, `mean=440.07`, `2017-08-16=446.60`, `2017-08-30=432.66`, `2017-08-31=407.09`. `hurdle2s_cat_basket_v22` is stashed in the manifest (`0.0000` simplex weight).

## Confirmed `v22` Wins (All `leakage_scan.py --timeseries` `0 HIGH/0 WARN` & Counterfactual `max_abs_diff==0.0`)

1. **`v22_01` `data/processed/v22/school_spec_v22.npz`** (`a08b1b7`, **`F4_SCH=0.48436` in ensemble!**): Discovered the exact fold-invariant `SCHOOL` physical law — in 2016–2017 `log1p(sales)` is nearly **linear in raw `onpromotion`** (`2016-08: +0.385*p`, `2017-04: +0.384*p`, `2017-08: +0.406*p`, `corr=0.9614`), NOT `log1p(p)`. Built a strictly causal Two-Regime Decoupled Architecture (`p > 0`: causal weighted Ridge `PromoLaw` `[1, p, lp, p*sc, lp*sc, p*sie, lp*sie, sc, sat, sun]` + recent store EB residual offset; `p == 0`: isolated residual GBDT/Hurdle/TabM over cascading `b0`). All 4 new specialists shattered `v13 sch_lgb_dir` (`0.52026`):
   - `sch_yoy_lgb_v22`: **`F4_SCH=0.48661`** (`F3=0.5396`, `F4=0.5455`, `S15=0.6093`, `S16=0.5184`, `St47=531.8`, `SCH7=459.2`) — beats entire 6-model `v21` blend (`0.50097`) standalone!
   - `sch_yoy_cat_v22`: **`F4_SCH=0.48935`** (`F2=0.4193`, `F3=0.5468`, `F4=0.5449`, `S16=0.5144`, `St47=518.8`, `SCH7=452.1`).
   - `sch_yoy_tabm_v22`: **`F4_SCH=0.49475`** (`F3=0.5417`, `F4=0.5661`, `St47=527.3`, `St52=4.09`, `SCH7=457.0`).
   - `sch_yoy_ridge_v22`: **`F4_SCH=0.50901`** (zero-tree 10-param `PromoLaw` anchor, `F4=0.5486`, `S16=0.5151`, `St47=518.8`).
2. **`v22_04` `hurdle2s_cat_basket_v22`** (`20bfbe4`): `PROMOTE_DIVERSE_MEMBER` — explicit two-stage calibrated Hurdle (`CatBoostClassifier Logloss` + inner-holdout Platt scaling × positive-only `CatBoostRegressor RMSE` over exact `< o_t` zero-run & Croston features + `basket_v20`). `corr32=0.9671 < 0.975`, `F4_32f=0.37847`, `F4_bias=+0.0168`, `S16o=0.38864`, `TEST_logm=3.60634 (d_v20=+0.01149)`.

## Disproven in `v22`

- **`v22_02_smoke` `rel_cat_mod14_v22`** & **`v22_03_smoke` `rel_lgb_mod14_v22`** (`smoke_reject`): De-leveling 425d modern window to `log1p(y) - base_ewma_dow` halved `TEST_logm` drift vs `v20_03` (`+0.0263 -> +0.0126 / +0.0076`) and achieved strong zero/diversity metrics (`z_mse=0.1736 / 0.1691`, `corr32=0.9620 / 0.9639`), but failed the F4 `GROCERY II` smoke gate (`0.6354(+0.1870)` / `0.6448(+0.2153)`) because `F4` immediately followed `F3`'s `GROCERY II` promo spike (`pr=0.62 -> y=3.13`), inflating `mu28/mu56` baselines.
- **Track 1 joint-regime residual trees** (`task-87`, `task-111`): Training `SCHOOL` trees across both `p==0` and `p>0` either suffered `F4` underprediction when anchored on `cur14` (`0.676-0.789`) or absorbed negative `p>0` slope-transition residuals (`S16=-0.42`). Decoupling `p>0` (`PromoLaw`) from `p==0` (isolated residual GBDT/TabM) completely solved both regimes!

## `v21` Breakthrough Summary (All 9 Hardened Gates Cleared!)

- **`v21_champ` (`src/ensemble_v21.py --meta-version v16 --meta-alpha 3000 --school-max-rmsle 0.50105 --exclude res_cat_tfm3_basket_v20,pf_cat_ar_basket_v21,gbdt_xgb_recursive_basket_v21,nn_hurdle_store_basket_v21,nn_count_hurdle_basket_v21`)**:
  - `F4_all33`: `0.37046 -> 0.37040 (-0.00006 vs v20, -0.00027 vs v19, -0.00065 vs v18, -0.00080 vs v16)`
  - `F4_32f`: `0.36563 -> 0.36557 (-0.00006 vs v20)`
  - `All6o`: `0.37421 -> 0.37416 (-0.00004 vs v20)` | `SeasO`: `0.38199 -> 0.38197 (-0.00002 vs v20)`
  - **Proximal `F4`**: `0.37257 -> 0.37253 (-0.00004 vs v20)` | **Proximal `S16`**: `0.37421 -> 0.37404 (-0.00017 vs v20!)`
  - **`F4_SCH`**: `0.50097 (+0.00000)` | **`z_mse`**: `0.1884` (`<= 0.1892`) | **`H9-16`**: `0.37769 -> 0.37758 (-0.00011)`
  - **Amazon Chronos-3 cap**: `28.93% <= 0.35` (`13.30% C3-base-1k + 9.46% C3-Large-store1k + 6.17% C3-Large-fam1k`)
  - **`TEST_logm`**: `3.59467` (`d_v20=-0.00018`, `d_v16=+0.00297`, `mean=439.79`, `SCH7=449.45`, `2017-08-16=444.52`, `2017-08-30=432.44`, `2017-08-31=406.68`)
  - **Active 39-model pool top global weights**: `tsfm_chronos3_base_ctx1k_v16` (`13.30%`), `res_cat_tfm3_basket_bag_v21` (`13.19%` [NEW]), `nn_hurdle_store_v13` (`9.99%`), `tsfm_chronos3_large_store1k_v21` (`9.46%` [NEW]), `nn_count_hurdle_v15` (`8.97%`), `nn_hurdle_store_v12` (`7.80%`), `nn_hurdle_matched_v11` (`6.91%`), `nn_panel_factor_v11` (`6.83%`), `gbdt_xgb_recursive_v14` (`6.53%`), `tsfm_chronos3_large_ctx1k_v20` (`6.17%`), `pf_lgb_ar_basket_v20` (`4.62%`), `nn_adaptive_cal_v12` (`4.33%`), `gbdt_xgb_hurdle_v11` (`1.14%`).
  - **Active L2/L3 Stack**: `global_simplex` + nested active-pruned `Meta-Ridge(v16, alpha=3000)` + nested `payday_tx_cal(gamma=0.2, beta=+0.1848)` + `school_top6_simplex` + `sierra(0.6, shift=+0.1273)` + causal `predict_open_probability` + `eb_cap_ha_log1p`.

## Confirmed `v21` Wins & Experiments (All Leakage-Scanned `0 HIGH/0 WARN` & Dual Self-Test `max_abs_diff==0.0`)

1. **`v21_04` `tsfm_chronos3_large_store1k_v21`** (`f739d8c`, **`9.46%` weight**): **NEW BEST PURE TSFM IN REPO!** Grouping `Chronos-3-Large` (`ctx=1024, bf16, --no-lead1`) by **STORE (54×33)** enables neural cross-family basket attention inside a 710M foundation model (`F4_all33: 0.38108->0.38017 (-0.00091)`, `F4_32f: 0.37264->0.37196 (-0.00068)`, `S16o: 0.38579->0.38462 (-0.00117)`, `H9-16: 0.38783->0.38624 (-0.00159)`, `F4_SCH: 0.59044->0.58486 (-0.00558)`). Peak VRAM `3,438 MB`.
2. **`v21_09` `res_cat_tfm3_basket_bag_v21`** (`8ffb90b`, **`13.19%` weight**): **NEW #1 SINGLE MODEL IN REPO!** Exact 6-seed bag (`v20` `42/142/242` + fresh `1042/2042/3042`) beating `v20_08` (`F4_all33: 0.37889->0.37886`, `All6o: 0.38398->0.38393`, `S16o: 0.38685->0.38639`, `F4_SCH: 0.58279->0.58075`, `F4: 0.38936->0.38932`).
3. **`v21_10` `pf_lgb_ar_basket_3seed_v21`** (`6809c23`, **in `v21_champ` Meta-Ridge pool alongside `pf_lgb_ar_basket_v20`**): Exact 3-seed bag (`2009/10000/20000`), slashing `S16o` (`0.39612->0.39221, -0.00391!`) and `All6o` (`0.38659->0.38601, -0.00058`), `corr32=0.9731`, `TEST_logm=3.59114` (`d_v16=-0.00056`).
4. **`v21_07` `res_lgb_tfm3_basket_v21`** (`1559ac7`, **in `v21_champ` pool**): Rescued S16 `raw_es=1` collapse via multi-origin LOO ES + Extra-Trees (`raw_es=573, refit_it=619`, `F4_32f=0.37090`, **`32f_bias=+0.0000`**, `z_mse=0.1854`, `S16=0.39278`).
5. **Promoted/saved in `data/processed/v21/`, ablated out of final `v21_champ` (collinear on `S15o`/`SCH`)**:
   - `v21_01` `nn_count_hurdle_basket_v21` (`9363457`): Beat `v15` on `F4_all33 (0.37704->0.37673)`, `F4_32f (0.37191->0.37162)`, `F4_SCH (0.51505->0.51397)`, `F4_bias (+0.0537->+0.0422)`.
   - `v21_02` `nn_hurdle_store_basket_v21` (`9363457`): Beat `v13` on `F4_all33 (0.37745->0.37699)`, `F4_32f (0.37181->0.37159)`, `F4_SCH (0.52703->0.52104)`.
   - `v21_03` `gbdt_xgb_recursive_basket_v21` (`b88f7d6`): `PROMOTE_DIVERSE_MEMBER` (`corr32=0.9718`, `z_mse=0.1789<0.180`, `32f_bias=+0.0007`).
   - `v21_06` `pf_cat_ar_basket_v21` (`c9c8dd5`): `PROMOTE_DIVERSE_MEMBER` (`corr32=0.9656`, `F4_32f=0.37951`, `32f_bias=-0.0003`, `z_mse=0.1829`, `S15o=0.44966`).
6. **Disproven in `v21`**:
   - **`v21_05` `tsfm_timesfm3_basket_v21`** (`smoke_reject`): Variant A (`+7` PCA3+agg4 dynamic `pf_covs`) regressed `F4_32f` (`0.37799->0.38011, +0.00212`); Variant B (`+9` drv5+agg4, 18 `pf_covs`) VRAM-thrashed at `7.76/8 GB` on RTX 4060.
   - Note on `v21_08` promo diagnostic: on `TEST 2017-08-16`, `med6` vs `promos_v12` differs (`DAIRY 64.9 vs 51.0`, `PRODUCE 108.9 vs 119.3`, `GROCERY I 63.9 vs 49.1`, `BEVERAGES 31.9 vs 19.5`); skipped full re-inference to avoid feature mismatch against the 35 existing frozen models.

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
