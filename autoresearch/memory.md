# Store Sales Tier-3 Cognitive Cache (`memory.md`)

Distilled from `v0.1`–`v18` history (`2026-12-27`). Current promoted CV champion clearing **all 9 hardened gates** is **`v18_champ`** (`F4_all33=0.37105`, `All6o=0.37462`, `F4=0.37372`, `S16=0.37436`, `SCH=0.50099`, `z_mse=0.1888`, `C3_w=0.274`, `TEST_logm=3.59320`, **Public LB `0.36720`**, ref `60557301`, `-0.00025` recovery vs `v17` `0.36745`, double-SHA256 `4EEC29334630F234...`). Best Public LB anchor remains **`v16` (`0.36717`, within `0.00003` noise)**.

## `v18` Breakthrough Summary (All 9 Hardened Gates Cleared!)

- **`v18_champ` (`ensemble_v18.py --c3-cap 0.35`)**:
  - `F4_all33`: `0.37121 -> 0.37105 (-0.00015)` | `32f`: `0.36641 -> 0.36625 (-0.00016)`
  - `All6o`: `0.37479 -> 0.37462 (-0.00017)` | `SeasO`: `0.38224 -> 0.38204 (-0.00020)`
  - **Proximal `F4`**: `0.37391 -> 0.37372 (-0.00020)` | **Proximal `S16`**: `0.37433 -> 0.37436 (+0.00003)`
  - **`F4_SCH`**: `0.50098 -> 0.50099 (+0.00000)` | **`z_mse`**: `0.18865 -> 0.1888 (+0.00015)`
  - **Amazon Chronos-3 cap**: `28.2% -> 27.4%` (`22.2% C3-base-1k + 5.2% C3-Large-512`, WAY under `36%`!)
  - **`TEST_logm`**: `3.59170 -> 3.59320 (+0.00150)`, `|delta| <= 0.0035`, `32f_bias = -0.0003`, `F4_bias = +0.0189`
  - **Slice & Horizon wins**: `GROCERY II 0.5685 -> 0.5663 (-0.0022)`, `CELEBRATION 0.5289 -> 0.5282`, `MAGAZINES 0.4862 -> 0.4854`, `PLAYERS 0.4668 -> 0.4665`; `H1-3 0.35603 -> 0.35567`, `H4-8 0.36862 -> 0.36847`, `H9-16 0.37832 -> 0.37824`.
- **Top `v18` Promoted Single Models**:
  1. **`v18_04b` `res_cat_tfm3_zgate_v18`** (**`15.14%` #2 weight in `v18_champ`!**): Zero-centered post-2016 strict-`<o` CatBoost-GPU residual over **Google `TimesFM-3.0`** + Hurdle Law causal zero-gate `(1 - zr91)` on positive residuals. Set **all-time best single-model `All6o = 0.38437`** (`F4_32f = 0.37096`, `GROCERY II = 0.5654` beating `v16` 29-model ensemble!, `z_mse: 0.1954 -> 0.1914`, `F4_bias = +0.0173`, `TEST_logm = 3.60276`). Zero Chronos-3 weight!
  2. **`v18_06` `gbdt_lgb_promo_et_v18`** (`keep`): 4-bucket Extra-Trees LightGBM with `features_v18` (promo transitions, med-count, bursty skew, store ramp, Croston-SBA). `F4_32f = 0.37576`, `32f_bias = +0.0007`, `z_mse = 0.1923`, `S15o = 0.40456`, `S16o = 0.38255`. Zero Chronos-3 weight!
  3. **Clean reused `v17` asset**: `tsfm_chronos3_large_ctx512_v17` (`5.20%` weight; `SeasO = 0.38978`).

## Confirmed Findings & Proven Root Causes

- **2015 Anchor Bias Proven Cross-Architecture**: Every 2015 pre-S15 origin on `TimesFM-3.0` (`893:-0.0362, 909:-0.0712, 925:-0.0395, 941:-0.0781`, mean `-0.0563`) carried severe negative bias — just like `Chronos-3` in `v17` — whereas post-quake 2016–2017 origins (`1243..1608`) balanced cleanly around `-0.01` (`+0.0307, +0.0284, -0.0150, +0.0351, -0.0161, -0.0607, -0.0611, +0.0116, -0.0330, -0.0172, -0.0101`).
- **Hurdle Law Zero-Gating Fixes Residual `y=0` Inflation**: Multiplying positive residual shifts `r_hat > 0` by strictly causal `(1 - zr91)` dropped `res_cat_tfm3_v18` `z_mse` from `0.1954 -> 0.1914` (`zero_bias +0.2444 -> +0.2318`, `F4_bias +0.0211 -> +0.0173`, `TEST_logm 3.60538 -> 3.60276`) with zero tuned hyperparameters.
- **Strict `< o` Dual Counterfactual Self-Tests**: Every `v18` feature/model script (`features_v18`, `build_tfm3_anchor_cache_v18`, `train_residual_tfm3_v18`, `train_promo_lgb_v18`) verified `max_abs_diff = 0.0` at both `F4` and interior training origin `o = 1576`, closing `v17`'s `o < par_cut` bug permanently.
- **Balanced Paradigm Mix (`v18_champ`)**: Chronos-3 `27.4%` (`C3-base-1k 22.2% + C3-Large-512 5.2%`), TimesFM-3.0+CatBoost residual `15.1%`, Pure NN `47.8%`, Pure GBDT `9.6%`.

## Disproven Dead Ends & Landmines (Do NOT Repeat)

- **`v17` LB Regression (`0.36717 -> 0.36745`)**: Uncentered residuals trained on 2015 origins, `o < par_cut` borrowed features, `C3` > `36%`, `ZINB` `SCHOOL` router losing `F1..F4`.
- **`v18_01` `tsfm_sundial_v18`** (`smoke_reject`): Univariate `thuml/sundial-base-128m` scored `F4_32f=0.45078, bias=-0.05732` (lacks promo/DOW covs; also requires bypassing `DynamicCache.seen_tokens` on `transformers 5.20.2`).
- **`v18_02` `tsfm_timesfm3_2d_v18`** (`revert`): 2D peer-store grouping averaged store promos, diluting zero-day signals (`S15o=0.40199` great, but `z_mse=0.2014`, `TEST_logm=3.61957`).
- **`v18_02b` `tsfm_timesfm25_uni_v18`** (`revert`): `corr32=0.9539, z_mse=0.1846, F4_bias=-0.0055`, rejected by single-model `TEST_logm=+0.0285` red flag (XReg failed due to missing `jax` and sparse binary leverage).
- **`v18_03` `res_lgb_tfm3_v18`** (`revert`): Ungated residual had `z_mse=0.1957 > 0.1940` (`0.0017` over) before zero-gating was introduced (`F4_32f=0.37050, All6o=0.38466`).
- **`v18_07` `school_bts_v18`** (`revert`): Explicit YoY BTS amplitude ratio features degraded `F4_SCH` (`LGB=0.5230, XGB=0.5352, Cat=0.5427` vs `v16=0.5010`, `F4 S45_bias=-1.007`). Keep `v13/school_spec_v13.npz`.
- **Slow objectives**: `tweedie` 4-bucket LightGBM (`B1 it=507`, >2× slower than `log1p` `regression`); 8-bucket 263-col CPU LightGBM; standalone `CatBoost` GPU smoke (`gbdt_cat_promo_v18`) cancelled after `v18_champ` cleared all 9 gates.

## Next High-Leverage Ideas (`v19`, Optional Post-LB)

1. Apply `(1 - zr91)` Hurdle Law zero-gating to `res_lgb_tfm3_v18` (20-min rerun) to add a LightGBM residual twin alongside `res_cat_tfm3_zgate_v18`.
2. Re-evaluate `tsfm_timesfm25_uni_v18` / `tsfm_timesfm3_2d_v18` with **zero-centered or SCHOOL-replaced** single-model drift check (their raw `TEST_logm=+0.028` came from zero-shot `SCHOOL` extrapolation, while `TimesFM-3.0` itself in `v16` has `+0.022`).
3. Target `LINGERIE` (`0.6131`, #1 worst family) & `promo_started` asymmetry with a dedicated low-volume cross-store neural/quantile specialist.
