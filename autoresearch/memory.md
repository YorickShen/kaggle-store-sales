# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v17` history + `v16` deep error-slice autopsy (`2026-12-27`). True champion anchor is **`v16` (Public LB `0.36717`)**. Update every 5 iterations; never paste raw logs here.

## `v17` Public LB Postmortem (`0.36717 -> 0.36745`, `+0.00028` REGRESSION — DO NOT REPEAT!)

`v17` beat `v16` on aggregate 6-fold CV (`F4_all33: 0.37121 -> 0.37080`, `All6o: 0.37479 -> 0.37423`) yet **regressed on Kaggle Public LB (`0.36745`)** due to 4 proven root causes:
1. **Toxic 2015 Anchor Bias in `res_*_c3_v17`**: The 3 historical 2015 origins (`o=909:+0.085`, `o=925:+0.038`, `o=941:+0.096`) had massive Chronos-3 under-prediction. Training `res_tabm_c3_v17` (`23.2% #1`) and `res_xgb_c3_v17` (`6.4%`) over those origins boosted `S15` (`-0.00180`) while teaching a **systematic upward shift** onto `F4` (predicted `+0.033` when true residual was `-0.007`, `F4_bias=+0.040`) and `TEST` (`res_xgb TEST_logm=3.6169`, `res_tabm=3.6057`).
2. **Sub-origin feature lookahead (`o < par_cut`)**: `train_residual_gbdt_v17.py` and `train_residual_tabm_v17.py` reused `feats_<par>` (fitted at `par_cut > o`) and `fs.cutoff` `te_mean` for historical origins `o`, escaping the outer `t >= fs.cutoff` self-test.
3. **Amazon Chronos-3 Over-Concentration (`28.2% -> 46.5%`) & `TEST_logm` Drift (`+0.00521`)**: Putting `46.5%` total weight on Chronos-3 + its residual clones squeezed Pure GBDT (`13.4% -> 6.1%`) and Pure NN (`54.3% -> 42.5%`), breaking `v16`'s cross-paradigm bias cancellation (`3.59170 -> 3.59691`, peaking `+0.0086` in late August).
4. **Proximal Folds, `SCHOOL`, and `zero_mse_share` ALL Regressed**: `F4` degraded `+0.00048` (`0.37391 -> 0.37439`), `S16` degraded `+0.00012` (`0.37433 -> 0.37445`), `F4_SCH` degraded `+0.00300` (`0.50098 -> 0.50398`, `ZINB` lost all 4 2017 folds `F1..F4` and pulled `SCH7` down `-8.7`), and `zero_mse_share` worsened `0.1887 -> 0.1929` (residual models pushed `y=0` predictions upward).
5. **Lack of True Orthogonality**: All 8 promoted `v17` models had `corr_f4_32f = 0.978..0.986` (reusing `feats_v13/v14` or `Chronos-3`).

## `v16` Deep Error-Slice Autopsy (Where Reducible MSE Actually Lives!)

- **Myth debunked — structural zeros are already solved**: `nz_ever==0` (`0.0%` MSE) and `zr91==1.0` (`0.1%` MSE) have almost zero remaining error.
- **51.4% of ALL MSE is in medium-count occasional-zero series (`0 < zr91 < 0.40`, only `21.7%` of rows!)**:
  - `0.10 <= zr91 < 0.40` (`7.9%` rows → `19.4%` MSE, `RMSLE=0.5819`, systematic under-prediction `bias=-0.0193`).
  - `0 < zr91 < 0.10` (`13.8%` rows → `32.0%` MSE, `RMSLE=0.5645`).
- **7 Families = 43.5% of ALL MSE**: `LINGERIE (8.2%, RMSLE=0.612)`, `GROCERY II (7.1%, pos_bias=-0.124!)`, `CELEBRATION (6.2%)`, `HARDWARE (6.0%, pos_bias=-0.311)`, `SCHOOL (5.5%, pos_bias=-0.274)`, `AUTOMOTIVE (5.3%)`, `MAGAZINES (5.2%)`.
- **Top Worst `store × family` pairs**:
  - `S45 × SCHOOL` (**#1 worst series: `RMSLE=1.273, bias=-0.539, y=176 vs p=116`**), `S47 × SCHOOL` (`y=134 vs p=40`), `S50 × SCHOOL` (`y=99 vs p=32`) — Sierra BTS ramp-up is heavily under-predicted on top stores!
  - **6 of top 13 worst pairs are `GROCERY II`** (`S19 bias=-0.315`, `S14 -0.203`, `S26 -0.256`, `S10 -0.160`, `S16 -0.218`) — bulk-order upward bursts systematically under-predicted!
- **Promo-transition asymmetry**: `promo started (0 -> >0)` under-predicted (`bias = -0.0179`); `promo ended (>0 -> 0)` over-predicted (`bias = +0.0076`); heavy promo (`>=10`) under-predicted (`bias = -0.0104`).
- **Calendar & store nuances**: Store 52 (opened `2017-04-20`, Manta) is under-predicted (`bias=-0.0325`); `S16 h=1 2016-08-16` post-payday had `bias=-0.0641`; the **only** holiday in `TEST` (`2017-08-16..31`) is `2017-08-24` local Ambato (`Fundacion de Ambato`, also in `S15`/`S16`).

## Confirmed Wins (Keep & Build Upon)

- **`v16` Champion (`LB 0.36717`, commit `968bc51`)**: Balanced 5-paradigm mix (`Chronos-3 28.2%`, `TimesFM-3.0 4.0%`, `Pure NN 54.3%`, `Pure GBDT 13.4%`) + nested active-pruned Meta-Ridge (`v13`, `alpha=2000`) + non-TSFM `SCHOOL` top6 + `sierra_cal(0.6)` + `eb_cap_ha_log1p` (`TEST_logm=3.59170`).
- **Clean reusable `v17` asset**: `tsfm_chronos3_large_ctx512_v17` (`SeasO=0.38978` best TSFM seasonal; solo addition to `v16` improved `F4: 0.37409 -> 0.37394` and `S15: 0.39000 -> 0.38971` while keeping `S16=0.37432` and `C3_w=0.31`).
- **True orthogonal paradigms win LB**: `TimesFM-3.0 (corr=0.9457)` and `TiRex (corr=0.9037, z_mse=0.165)` drove `v16`'s LB record; causal promo repair (`2017-08-16: 17.137 -> 9.017`) and `--no-lead1` remain mandatory.

## Disproven Dead Ends & Landmines (Do NOT Repeat)

- Uncentered residual models trained on 2015 anchor origins (`o=909..941`) or with `o < par_cut` borrowed features (`v17` LB regression).
- Letting Amazon `Chronos-3` + residual clones exceed `36%` total weight (`v17` `46.5%` broke `TEST_logm` balance).
- Replacing `v16` `SCHOOL` router with a model that loses on `F1..F4` (`nn_zinb_panel_v17` lost all 4 2017 folds).
- Right-boundary `promo_lead1` cliff, uncentered `log_tx`, raw `time_idx`, early-stopping on outer val folds, manual Public LB scalar shifts, `series_id` in low-origin residual trees, `Chronos-2` LoRA (`v17_09`), scratch `PatchTST` (`v17_10`), `AxialPanelNetV16`.

## Next High-Leverage Hypothesis Pool (`v18`)

1. **Non-Amazon orthogonal TSFM (`corr_f4_32f < 0.95`)**: Moirai-2 / Sundial / Toto / store-grouped TimesFM-3.0.
2. **Debiased post-2016 origin-centered residual model** (strict `< o` causality, drop 2015 origins, anchored on `TimesFM-3.0` or zero-centered over TSFM) capturing `GROCERY II` & promo spikes without shifting `F4`/`TEST` mean.
3. **Promo-transition & medium-count (`0 < zr91 < 0.40`) specialist** explicitly fixing `promo started (-0.0179)` / `promo ended (+0.0076)` and `GROCERY II (-0.124)` / `Store 52 (-0.0325)`.
4. **Per-store Sierra `SCHOOL` BTS amplitude specialist** targeting `S45/S47/S50` under-prediction while strictly improving `F1..F4` `F4_SCH < 0.50098`.
5. **Backbone-capped (`C3 <= 35%`) `ensemble_v18.py`** validated end-to-end by hardened 9-gate `judge_gate.py --mode ensemble`.
