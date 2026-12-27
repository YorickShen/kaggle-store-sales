# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v16` history (`README.md` & `reports/ensemble_summary_v16.json`). Update every 5 iterations; never paste raw logs here.

## Confirmed Wins (Keep & Build Upon)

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

## `v16` Active Ensemble Profile (12 Active Models, 5 Paradigms)

- Top weights: `tsfm_chronos3_base_ctx1k_v16` (28.25%), `nn_hurdle_store_v13` (10.27%), `nn_count_hurdle_v15` (10.17%), `nn_hurdle_store_v12` (8.84%), `gbdt_xgb_recursive_v14` (8.67%), `nn_panel_factor_v11` (7.63%), `nn_hurdle_matched_v11` (6.99%), `nn_adaptive_cal_v12` (6.32%), `gbdt_xgb_hurdle_v11` (4.76%), `tsfm_timesfm3_cov_v16` (4.04%), `nn_tabm_big_v15` (3.48%), `nn_hurdle_matched_v15` (0.57%).
- Remaining error hotspots: `LINGERIE=0.6121`, `GROCERY II=0.5685`, `CELEBRATION=0.5289`, `HARDWARE=0.5225`, `SCH=0.5010`, `zero_mse_share=0.1887`, `zero_bias=+0.2267`, `H 9-16=0.37832`.

## Next High-Leverage Hypothesis Pool (`v17`)

1. Residual GBDT / TabM predicting `y_log - y_hat_chronos3_ctx1k` with origin-exact promo/holiday/payday features.
2. Per-fold causal LoRA fine-tuning of Chronos-2/3 (strictly `t < cutoff`, no `p_lead1` cliff).
3. Intermittent/low-count zero-inflated specialist targeting the 8 worst families & `zero_bias (+0.2267)`.
4. Orthogonal TSFM / tabular NN family (e.g. Moirai-2, RealMLP, PatchTST) with `corr < 0.94`.
5. Nested horizon-banded Meta-Ridge + CV-gated zero-threshold / variance shrinkage post-processing.
