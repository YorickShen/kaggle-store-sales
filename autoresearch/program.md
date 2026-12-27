# Store Sales Autoresearch Program (`v18` — Post-`v17` Hardened Breakthrough Charter)

## 1. True Champion Anchor (`v16`, commit `968bc51` — Public LB `0.36717`)

`v17` lowered aggregate 6-fold CV (`0.37121 -> 0.37080`) but **degraded Public LB (`0.36717 -> 0.36745`, `+0.00028`)** because its gains came from 2015 `S15` bias correction while regressing on **`F4` (`+0.00048`)**, **`S16` (`+0.00012`)**, **`F4_SCH` (`+0.00300`)**, and **`zero_mse_share` (`0.1887 -> 0.1929`)**, while pushing Amazon `Chronos-3` weight to **`46.5%`** and shifting `TEST_logm` upward by **`+0.00521`**.

All `v18` work starts cleanly from **`v16`** (non-destructive isolation in `data/processed/v18/`), selectively retaining only clean `v17` assets that pass `v18` proximal & diversity gates (such as `tsfm_chronos3_large_ctx512_v17`, which improved `F4` and `S15` without hurting `S16` or `TEST_logm`).

| Metric | `v16` Champion Anchor | Hard `v18` Ensemble Promotion Bar |
| :--- | :---: | :--- |
| `F4_all33` | `0.37121` | **Strict `< 0.37121`** |
| `All6o` | `0.37479` | **Strict `< 0.37479`** |
| `SeasO` | `0.38224` | `<= 0.38234` |
| **Proximal `F4` (2017-07-31..08-15)** | `0.37391` | **Hard `<= 0.37396` (no regression!)** |
| **Proximal `S16` (2016-08-16..31)** | `0.37433` | **Hard `<= 0.37438` (no regression!)** |
| **`F4_SCH`** | `0.50098` | **Hard `<= 0.50148` (protect 2017 `SCHOOL`!)** |
| **`zero_mse_share`** | `0.18865` | **Hard `<= 0.18965`** |
| **Chronos-3 Family Weight Cap** | `28.2%` | **Hard `<= 36.0%` (`chronos3` + `_c3_`)** |
| **`TEST_logm` Balance** | `3.59170` | **Hard `|delta| <= 0.0035`** |

## 2. Immutable Judge & Hardened Gate Commands

Canonical artifact layout: `log1p(sales)` `.npz` saved via `src.cv_v11.save_model_preds` (`oof: (6,16,54,33)`, `test: (16,54,33)`).

1. **Static leakage scan** (mandatory before training):
   ```powershell
   D:\miniconda3\envs\store-sales\python.exe D:\skill\kaggle-autoresearch\scripts\leakage_scan.py src\<new_script>.py --timeseries
   ```
2. **Hardened single-model gate**:
   ```powershell
   D:\miniconda3\envs\store-sales\python.exe autoresearch\judge_gate.py --npz data\processed\v18\<model>.npz --scan-script src\<new_script>.py --log --exp-id v18_XX --parent v16_champ --family <fam> --hypothesis "<hyp>"
   ```
3. **Hardened ensemble gate** (checks all 9 rules including `F4`/`S16`/`SCH`/`z_mse`/Chronos-3 cap/`TEST_logm` drift):
   ```powershell
   D:\miniconda3\envs\store-sales\python.exe autoresearch\judge_gate.py --oof-npy data\processed\v18\oof_ensemble_v18.npy --mode ensemble --manifest reports\ensemble_summary_v18.json --sub submissions\sub_v18.csv
   ```

## 3. Compute & Search Discipline (RTX 4060 8 GB)

- **No more high-correlation clones**: Do NOT build another model over `feats_v13/v14` or `Chronos-3` that lands at `corr_f4_32f >= 0.975` vs `v16` ensemble unless it is cleanly unbiased. Single models must earn entry via **true orthogonality (`corr_f4_32f < 0.975` vs `v16` ensemble)**, **clean proximal accuracy (`F4_32f <= 0.3760`, `|F4_bias| <= 0.032`, `z_mse <= 0.194`)**, or **decisive Worst-3 / zero-MSE specialist gain**.
- **Strict sub-origin causality**: Any multi-origin training (`o < fs.cutoff`) MUST compute target encodings, rolling stats, and auxiliary features strictly `< o`, never borrowed from `par_cut > o` or `fs.cutoff`.
- **Single-GPU exclusivity**: Run one `bupt_dl` CUDA job at a time (AMP `bf16`, per-fold checkpoints, `empty_cache()`). Keep `src/cv_v11.py`, `autoresearch/judge_gate.py`, and `data/processed/v11..v17/` untouched.

## 4. `v18` Autopsy-Driven Research Backlog (Targeting Verified `v16` Error Goldmines)

Autopsy of `v16` (`F1..F4`, `N=114,048`) pinpointed where reducible MSE actually lives:
- **Medium-count occasional-zero band (`0 < zr91 < 0.40`, only `21.7%` of rows) = `51.4%` of ALL MSE** (`0.10 <= zr91 < 0.40` has systematic under-prediction `bias = -0.0193`), whereas structural zeros (`zr91 == 1.0`) are already `0.1%` MSE!
- **Top 7 families = `43.5%` of ALL MSE**: `LINGERIE (8.2%)`, `GROCERY II (7.1%, pos_bias=-0.124!)`, `CELEBRATION (6.2%)`, `HARDWARE (6.0%)`, `SCHOOL (5.5%, S45/S47/S50 BTS under-predicted!)`, `AUTOMOTIVE (5.3%)`, `MAGAZINES (5.2%)`.
- **Promo-transition asymmetry**: `promo started (0 -> >0)` is systematically under-predicted (**`bias = -0.0179`**); `promo ended (>0 -> 0)` is systematically over-predicted (**`bias = +0.0076`**); heavy promos (`>=10`) are under-predicted (**`bias = -0.0104`**).
- **Store 52 cold-start ramp-up (`opened 2017-04-20`, `bias = -0.0325`)** & **post-payday Aug 16 surge (`S16 h=1 bias = -0.0641`)** & **sole TEST holiday `2017-08-24` (Ambato local)**.

### Prioritized `v18` Hypotheses
1. **H1 — Truly Orthogonal Non-Amazon Pretrained TSFM (`corr_f4_32f < 0.95`)**: Add cross-institution TSFM(s) not built on Amazon Chronos — e.g. **Moirai-2 / Sundial / Toto / TimesFM-3.0 extended context or dual-axis store-grouped** — targeting `corr < 0.945` and `H 9-16` reduction (replicating why `TimesFM-3.0` won LB in `v16`).
2. **H2 — Debiased, Post-2016 Origin-Centered Residual Learning (Fixing `v17`'s Fatal Flaw)**: Retrain residual models ONLY on post-quake 2016–2017 origins (DROP toxic 2015 `o=909..941` origins with `+0.04..+0.10` bias!), enforce strict `< o` feature causality, **zero-center per-origin residuals (`r - mean_o(r)`)** so zero global shift can leak into `F4`/`TEST`, and anchor on **`TimesFM-3.0` or blended TSFM** instead of stacking more weight onto `Chronos-3` alone!
3. **H3 — Promo-Transition & Medium-Count (`0 < zr91 < 0.40`) / `GROCERY II`+`LINGERIE` Specialist**: Engineer explicit causal promo-transition features (`promo_started`, `promo_ended`, `delta_log_promo`, `promo_streak_len`, `store_family_promo_elasticity`) + bursty/right-skewed `GROCERY II` bulk-order regime & Store 52 short-horizon ramp features; train an orthogonal model (e.g. Tweedie / Poisson / Quantile-Huber GBDT or RealMLP/CatBoost) targeting `bias=-0.0179` promo starts and `GROCERY II (-0.124)` under-prediction.
4. **H4 — Per-Store Sierra `SCHOOL` BTS Amplitude Model (Fixing `S45`/`S47`/`S50` `-0.54` Under-Prediction)**: Model `SCHOOL AND OFFICE SUPPLIES` specifically with store-level historical BTS ramp-up ratios (strictly pre-cutoff 2014–2016 aligned to `days_to_sierra_start`) without hurting `F1..F4`; enforce `F4_SCH <= 0.50098` before replacing `v16`'s `SCHOOL` router.
5. **H5 — Backbone-Capped (`C3 <= 35%`) + Proximal-Protected `src/ensemble_v18.py`**: Optimize Simplex with explicit linear cap `sum(w_chronos3_family) <= 0.35`, require `SCHOOL` selector to improve `F1..F4` (not just `S15`), audit `TEST_logm` vs `3.59170`, and validate all 9 gates in `judge_gate.py --mode ensemble`.
