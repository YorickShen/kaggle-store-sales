# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v16` history (`README.md` & `reports/ensemble_summary_v16.json`). Update every 5 iterations; never paste raw logs here.

## Confirmed Wins (Keep & Build Upon)

- **`v17` Direction A — Residual Hybrid Learning over `Chronos-3-base ctx=1k` (4/4 promoted, ALL broke project single-model `F4_32f` record `0.37117`!)**:
  - Built 7 strictly causal historical `Chronos-3-base ctx=1024 --no-lead1` origins (`c3_hist_anchor_v17.npz`: `909, 925, 941, 1275, 1307, 1576, 1608`) + 6 existing fold origins (`13` total, `o + 16 <= cutoff`). Dropping high-card `series_id` prevented memorizing 5-window biases and remapping intra-horizon `dw` eliminated `dw=0` skew.
  - `res_tabm_c3_v17`: **`F4_32f=0.36888`** (ALL-TIME record, `-0.00347` vs `c3_1k`, `+0.00247` from full `v16`!), `All6o=0.38059`, `SeasO=0.38891`, `H1-3=0.35799`, `SCHOOL=0.57033`, `GROCERY II=0.5631`.
  - `res_xgb_c3_v17`: **`F4_32f=0.36932`**, `GROCERY II=0.5613`, `SeasO=0.39176`, `All6o=0.38327` (`3.5 min`).
  - `res_lgb_c3_v17`: **`F4_32f=0.36994`**, `GROCERY II=0.5659`, `SeasO=0.39375`, `All6o=0.38405` (`4.0 min`).
  - `res_cat_c3_v17`: **`F4_32f=0.37056`**, **`GROCERY II=0.5572`** (`-0.0113` vs `v16`!), `SeasO=0.39188`, `S15o=0.39999` (`4.9 min`).
- **`v17` Direction B — Discrete-Count Distributional TabM**:
  - `nn_tabm_count_v17` (K=8 exact discrete-count + continuous tail, no `softplus` floor, +7 causal intermittency feats): `F4_32f=0.37402`, `LINGERIE=0.6148`, `S16o=0.38028`, `zero_mse_share=0.1893` (down from `nn_tabm_big_v15`'s `0.196`), `corr_32f=0.9793`.
  - `nn_zinb_panel_v17` (exact ZINB PMF `c=0..24` + smooth tail joint-panel NN): `F4_all33=0.37723`, `F4_32f=0.37225`, **`SCHOOL=0.51163`** (strongest single-model `SCH` in `v11..v17`), **`CELEBRATION=0.5278`** (beats `v16` `0.5289`), `LINGERIE=0.6147`, `SeasO=0.38860`, `All6o=0.38092`.
  - `gbdt_lgb_hurdle_v17` (unified multi-horizon 2-stage Platt-calibrated Hurdle LightGBM + Croston-SBA & zero-streak): **`F4_32f=0.37294`** (strongest LightGBM ever), **`LINGERIE=0.6135`**, `32f_bias=-0.0029`, `zero_mse_share=0.1905`, `corr_32f=0.9809`.
- **`v17` Direction C — Foundation Scaling**:
  - `tsfm_chronos3_large_ctx512_v17` (`amazon/chronos-3-large`, `ctx=512`, `--no-lead1`): `F4_32f=0.37492`, **`SeasO=0.38978`** (best TSFM seasonal score in project history; `S15o=0.39514`), `All6o=0.38605` (beats `c3_1k` despite half context), `corr_32f=0.9778`.
- **Strict 6-fold leak-free CV (`src/cv_v11.py`)**: `F1–F4` (recent contiguous 16d) + `S15/S16` (Aug 16–31 seasonal pseudo-tests with warm-open store masks) tracks Public LB direction reliably (`v11 0.36815 → v12 0.36803 → v13 0.36755 → v14 0.36725 → v16 0.36717`).
- **Causal promo repair (`v11/v12`)**: Repairing the `2017-08-16` promo anomaly (`17.137 → 9.017`) and isolated blanks (`with_blanks` beat `whole_only` by `-0.02429` on flagged store-days) while preserving genuine `2017-08-30` spike (`12.060`) is foundational.
- **Long-context cross-institution zero-shot TSFMs (`v15/v16`)**:
  - `Chronos-3-base ctx=1024` (`--no-lead1`, 19-quantile expectation integration, family cross-learning) achieved `F4_32f = 0.37235`, `GROCERY II = 0.5659`, and #1 weight `28.25%`.
  - `Google TimesFM-3.0` (`past_only + past_future` covariates) achieved `F4_32f = 0.37622`, `corr = 0.9457`, weight `4.04%`.
  - `NX-AI TiRex` achieved lowest `zero_mse_share = 0.165` and `corr = 0.9037`.
- **Heterogeneous neural + tree core**: `CountHurdleNetV15` (6 discrete count buckets + continuous tail: `10.17%` weight, strong `SCH` & `GROCERY II`), `nn_hurdle_store_v13` (`10.27%`), `gbdt_xgb_recursive_v14` (`8.67%`, strong zero calibration), `TabM` (`3.48%`).
- **Nested active-pruned Meta-Ridge (`v16`)**: Pruning dead weights (`wg_tr > 0.002`) per fold before `alpha=2000` Ridge cut 29 noisy models to 12 active models across 5 paradigms, pushing `All6_32f` below `0.370` (`0.36964`).
- **Isolated `SCHOOL` routing**: Keeping pure zero-shot TSFMs out of the `SCHOOL` rank pool + `school_top6_simplex + sierra_cal(0.6)` preserves `F4_SCH = 0.50098`.

## Disproven Dead Ends & Known Landmines (Do NOT Repeat)

- **Right-boundary `promo_lead1` cliff**: Padding `p_lead1[-1] = 0.0` caused `+0.06..0.08` RMSLE cliff at `h=16` (`2017-08-31` payday). Always use `--no-lead1` or symmetric backward-only promo dynamics.
- **Uncentered `log_tx` & raw `time_idx`**: Caused extrapolation drift across years/folds; removed in `v11`/`v13`. Always center/residualize Stage-1 `transactions` causally per origin.
- **Early-stopping on outer validation fold**: Causes severe optimistic CV bias (`v10` bug fixed in `v11`). Use fixed schedules/SWA or strict inner holdout + refit.
- **Macro GBDT soft reconciliation (`v14`)**: Rejected automatically (`lam=(0,0)`) by nested CV gate.
- **`AxialPanelNetV16` (3-axis spacetime transformer)**: Failed F4 smoke gate (`F4_32f = 0.39601 > 0.378`); do not revive without fundamentally stronger inductive bias or pretraining.
- **Unpruned 29-model Ridge**: Adds noise columns from zero-weight models; always prune strictly inside each training fold.
- **Manual Public LB scalar shifts**: Overfits a single 16-day window; strictly forbidden since `v11`.
- **`series_id` in residual GBDTs over few anchor origins (`v17`)**: Memorized per-series mean residual bias over 5–13 windows (`10×` higher gain than any real feature), exploding `GROCERY II` from `0.56` to `0.613`. Always drop `series_id` in low-origin residual trees.
- **Windows WDDM `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + concurrent heavy CPU/GPU jobs (`v17`)**: Caused `CUBLAS_STATUS_EXECUTION_FAILED` on `Chronos-3`; run one heavy job at a time and use fresh per-origin subprocesses with per-family `empty_cache()`.
- **4-bucket LightGBM over >1.2M rows/bucket (`v17`)**: Slower than 8-bucket (~25 min/fold CPU); use `--unified` multi-horizon mode (`~2-6 min/fold`).
- **Per-fold `Chronos-2` LoRA fine-tuning on `ctx=512` (`v17_09`)**: Catastrophic forgetting degraded `F4_32f` from zero-shot `0.38211` to `0.39421` (`F3=0.42474`, `F4=0.42000`), despite `corr_32f=0.9341`. Rejected and removed.
- **Weekly-patched `PatchTST` trained from scratch (`v17_10`)**: Missed member gates (`F4_32f=0.37957`, `corr_32f=0.9641`, weak seasonal `SeasO=0.41378`). Rejected and removed.

## `v17` Active Ensemble Profile (`v17_champ`: 13 Active Models, `40.03%` New `v17` Weight!)

- **`v17` beats `v16` strictly out-of-fold across all primary gates**: `F4_all33=0.37080` (`-0.00041`), `F4_32f=0.36585` (`-0.00056`), `SeasO=0.38139` (`-0.00085`), `All6o=0.37423` (`-0.00056`), `H 1-3=0.35562`, `H 4-8=0.36825`, `H 9-16=0.37789`.
- **Top active weights**: `res_tabm_c3_v17` (**23.17% #1!**), `nn_hurdle_store_v12` (9.05%), `tsfm_chronos3_base_ctx1k_v16` (8.51%), `tsfm_chronos3_large_ctx512_v17` (**8.38% #4!**), `nn_count_hurdle_v15` (7.41%), `nn_hurdle_matched_v11` (6.99%), `nn_hurdle_store_v13` (6.51%), `res_xgb_c3_v17` (**6.41%**), `nn_adaptive_cal_v12` (6.26%), `gbdt_xgb_recursive_v14` (6.14%), `tsfm_timesfm3_cov_v16` (4.89%), `nn_panel_factor_v11` (4.22%), `nn_zinb_panel_v17` (**2.07% global + 29.33% in `SCHOOL`**).
- **Routing & Post-proc**: Nested active-pruned conditional Meta-Ridge (`v13`, `alpha=2000`, `min_weight=0.002`, 13 active models) + `school_top6_simplex` (`nn_hurdle_matched_v11` 44.6%, `nn_zinb_panel_v17` 29.3%, `sch_lgb_dir` 26.0%) + `sierra_cal(0.6)` + `eb_cap_ha_log1p`.
- **Submission**: `submissions/sub_v17.csv` (28,512 rows, double-SHA256 `a2c8026817ed2078191bb9722c28d7e001997ce783ec164404b4f0db6d9dc09f`, `mean=437.12`, `SCH7=440.8`, `08-16=443.64`, `08-30=428.91`, `08-31=399.38`).
- **Remaining error hotspots (`v17`)**: `LINGERIE=0.6142`, `GROCERY II=0.5621` (`-0.0064` vs `v16`), `CELEBRATION=0.5274` (`-0.0015`), `HARDWARE=0.5227`, `SCHOOL=0.5040`, `zero_mse_share=0.1929`, `zero_bias=+0.2304`, `H 9-16=0.37789`.

## Next High-Leverage Hypothesis Pool (`v18`)

1. Multi-anchor residual stacking: train `TabM` / `XGBoost` residuals over `Chronos-3-Large (ctx=512)` and `TimesFM-3.0` (not just `Chronos-3-base ctx=1k`).
2. `Chronos-3-Large` with `ctx=1024` (on higher-VRAM GPU or split-fold overnight run) + `res_tabm_c3_v17` scaled to 4 seeds & 18 epochs.
3. Dedicated `LINGERIE` / `SCHOOL` / `zero_bias` post-calibration: `v17` improved `GROCERY II (-0.0064)` & `CELEBRATION (-0.0015)` while `LINGERIE` rose slightly (`0.6121 -> 0.6142`); explore zero-inflated hurdle meta-routing specifically for `zrate_91 > 0.2`.
4. Additional non-Amazon zero-shot TSFM families (e.g., Moirai-2, Sundial) with `--no-lead1` quantile-expectation integration.
