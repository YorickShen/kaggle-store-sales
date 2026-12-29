# Store Sales Autoresearch Program (`v22` — Final 24-Hour High-Leverage Sprint to `2026-12-31`)

## 1. Current Champions & Forensic Diagnosis (Why `v22` Targets Structural Bottlenecks Only!)

- **Public LB Champion (`v20_champ`)**: `F4_all33=0.370461`, `F4_32f=0.365633`, `All6o=0.374208`, `F4=0.372568`, `S16=0.374211`, **`z_mse=0.188166`**, `C3_w=27.63%`, `TEST_logm=3.594854`, **Public LB `0.36679`** (ref `60649649`, Rank `#348/1,371`).
- **CV Champion (`v21_champ`)**: `F4_all33=0.370403` (`-0.00006`), `F4_32f=0.365570`, `All6o=0.374163`, `F4=0.372531`, `S16=0.374042`, `z_mse=0.18840` (`+0.00023`), `C3_w=28.93%`, `TEST_logm=3.59467`, **Public LB `0.36693`** (ref `60664813`, `+0.00014` vs `v20`).
- **Forensic Postmortem & Residual X-Ray (`2026-12-29` night)**:
  1. **Irreducible Poisson Shot-Noise Floor = `0.25315` (`46.7%` of all MSE)**, and `v20`/`v21` 32f calibration is already near Bayes-optimal (`[4,12]` pred `6.0813` vs true `6.0817`). Reshuffling the existing 39 models on 32f only moves `F4_32f` by `-0.00002` (`0.36557 -> 0.36555` via adding `nn_count_hurdle_basket_v21` & dropping `res_lgb_tfm3_basket_v21`) — smaller than 1-fortnight LB noise (`±0.00015`)!
  2. **UNTOUCHED GOLDMINE #1 (`+0.00483` single-family drag!) — `SCHOOL AND OFFICE SUPPLIES` has been frozen since `v13` (`8 versions`, `max_abs_diff(v21, v20) == 0.000000`!)**:
     - `v13/school_spec_v13.npz`'s best model (`sch_lgb_dir`) has **`F4_SCH=0.52026`, `F4=0.61820`, `S15=0.66173`, `S16=0.52881`**, and `v20/v21` overall `SCHOOL` still suffers **`F4=0.56709 (bias=-0.0763)`**, **`S15=0.58750 (bias=-0.1314)`**!
     - On `TEST (2017-08-16..31)`, **Store 47** (Ecuador's #1 `SCHOOL` store in Aug 1–15, mean `538.4`) is predicted to **DROP `-20.3%` (`429.3`)** while every other Quito Megamaxi (`St44/45/46/48/49/50`) rises `+6%..+21%` — classic tree leaf capping! Cutting `F4_SCH` by `-0.020` (`0.501 -> 0.481`) alone cuts overall 33-family RMSLE by **`-0.00080`** (13x larger than all of `v21`)!
  3. **UNTOUCHED GOLDMINE #2 (`74.3%` reducible excess MSE) — `GROCERY II` & 2017 Trending Families**:
     - `GROCERY II` (`+68.5%` YoY in 2017) has a **`-0.063 to -0.106` underprediction bias on EVERY SINGLE DAY OF THE WEEK (Mon–Sun)** because 53.8% of global weight sits on `v11–v15` long-history models that mean-revert toward 2013–2016 levels.
  4. **UNTOUCHED GOLDMINE #3 (`60.0%` of ALL MSE is `y <= 10`; `18.8%` is `y == 0`)**:
     - Almost all `v18–v21` models train single-stage L2 on `log1p(y)`. An explicit calibrated two-stage Hurdle (`P(y>0)` binary LogLoss with zero-run features × `E[log1p(y)|y>0]` positive regressor) directly targets `z_mse < 0.178` (`HARDWARE`, `LINGERIE`, `MAGAZINES`, `PET SUPPLIES`, `SEAFOOD`, `LADIESWEAR`).

## 2. Hard 9-Gate Promotion Bar (Hybrid `v21_cv + v20_lb` Anchor in `autoresearch/judge_gate.py`)

Write ALL new artifacts strictly to **`data/processed/v22/`** (never overwrite `v11..v21`). Read ONLY files in `AGENTS.md` Active File Whitelist. Every new script must pass `leakage_scan.py --timeseries` + dual counterfactual `< cutoff` zero-leakage self-tests (`max_abs_diff == 0.0`).
- **Ensemble Promotion**: Must beat `v21` CV (`F4_all33 < 0.370403` AND `All6o < 0.374163`), keep `SeasO <= 0.38207`, `F4 <= 0.37258`, `S16 <= 0.37409`, `F4_SCH <= 0.50147`, **tighter `z_mse <= 0.18857`** (anchored on `v20` `0.18817`!), `C3_w <= 0.36`, `|TEST_logm - 3.594854| <= 0.0025`, AND cumulative `|TEST_logm - 3.591700| <= 0.0048` (`TEST_logm <= 3.59650`).
- **Worth-Submitting Bar**: Only recommend submitting `sub_v22.csv` to beat `v20 (0.36679)` if `v22` achieves a **decisive CV jump (`F4_all33 <= 0.37010` OR `All6o <= 0.37385`, i.e., >= `-0.00030` vs `v20`!)** AND `z_mse <= 0.1883`!

## 3. High-Leverage `v22` Sprint Tracks (Strict Priority Order — Stop Early Once Decisive Gain Achieved!)

1. **Track 1 (HIGHEST ROI — Unfreeze & Overhaul `SCHOOL AND OFFICE SUPPLIES` Specialist: `src/train_school_v22.py`)**:
   - Build **`data/processed/v22/school_spec_v22.npz`** with the exact canonical schema `oof_models (K, 6, 16, 54)`, `test_models (K, 16, 54)`, `model_names (K,)` (include `v13`'s `sch_lgb_dir` as baseline member #0 alongside 3–4 genuinely new causal models!).
   - **Key Domain Physics (100% Causal `< cutoff`, Zero Tree Leaf Cap!)**:
     - Instead of predicting raw `log1p(y)` directly with trees (which cap `Store 47` at its 2016 ceiling!), build a **strictly causal YoY-Scaled Anchor** per `(fold, store, h)`:
       - Exact same calendar day-of-year (DOW-aligned `-364d` & `-728d`) `SCHOOL` trajectory × **Empirical-Bayes-shrunk trailing 14d/28d YoY ramp ratio** (how fast this store's `SCHOOL` is ramping relative to last year right BEFORE `cutoff`!) + **store cluster/Sierra-type peer ramp** (handles brand-new 2017 `Store 52` with zero 2016 history!).
     - Train **3–4 orthogonal `SCHOOL` specialists** predicting `log1p(y) - anchor` (or direct unbounded neural/linear):
       1. `sch_yoy_cat_v22`: CatBoost-GPU residual over causal YoY-scaled anchor + `onpromotion` ratio (`promo / promo_yoy`, `promo / promo_trailing14`) + `features_basket_v20` store traffic + Sierra/Costa calendar phase (`days_to_sep1`, `days_to_may1`, `is_sierra`).
       2. `sch_yoy_lgb_v22`: LightGBM Extra-Trees residual + explicit Hurdle `P(y > 0)` gate (kills false positives on non-Sierra dormant stores!).
       3. `sch_yoy_tabm_v22`: TabM (`k=32`, PLE, `bupt_dl` GPU) — completely unbounded smooth extrapolation!
       4. `sch_yoy_ridge_v22`: Regularized Ridge/Huber on `anchor + promo_surge + dow + sierra_phase` — zero variance anchor!
   - **Strict Acceptance Check**: Must beat `v20/v21`'s `SCHOOL` blend across **`F4_SCH` (`< 0.490`, stretch `< 0.482`), `F4` fold (`< 0.545`), `S15` (`< 0.565`), AND `S16` (`<= 0.502`)** simultaneously, AND verify `Store 47` & `Store 52` on `TEST` show sane, non-capped Back-to-School trajectories!
   - Plug directly into `src/ensemble_v20.py --extra-dirs v21,v22 --school-spec v22/school_spec_v22.npz --version v22` (`make_submission.py` already reads `school_spec_rel_path` automatically!).

2. **Track 2 (Fix `GROCERY II` `-0.09` Daily Bias & 2017 Trending Families — De-Leveled Relative-Trend Modern Models)**:
   - **`v22_02` `rel_cat_mod14_v22`** & **`v22_03` `rel_lgb_mod14_v22`**:
     - Target: **`y_rel = log1p(y) - base_ewma_dow`**, where `base_ewma_dow` is a strictly causal (`< cutoff`) multi-scale `28d/56d` DOW-adjusted EWMA baseline per `(store, family)` — **completely removes 2013–2016 level drag AND removes tree leaf capping!**
     - Train strictly on the **425-day symmetric modern window** + `features_basket_v20` + `features_v18` + `promo_ratio_vs_28d`.
     - **Mandatory F4 smoke test first** (`src/exp_sandbox_v22.py`): verify `GROCERY II < 0.550`, `|F4_bias| <= 0.030`, `|TEST_logm_delta| <= 0.020`, `corr32 < 0.978` before running all 6 folds!

3. **Track 3 (Direct Attack on `y <= 10` = 60% MSE & `y == 0` = 18.8% MSE — Explicit Two-Stage Calibrated Hurdle)**:
   - **`v22_04` `hurdle2s_cat_basket_v22`** (and optionally `hurdle2s_lgb_basket_v22`):
     - Stage A: Calibrated binary `LogLoss` classifier predicting `p_pos = P(y > 0 | < cutoff)` using explicit intermittent zero-run features (`days_since_last_nonzero`, `days_since_last_zero`, `ewma_nonzero_{7,14,28,56}`, `dow_nonzero_rate`, `promo > 0`, `basket_v20`, `open_prob_v19`).
     - Stage B: Positive-only regressor (`y > 0` rows only!) predicting `mu_pos = E[log1p(y) | y > 0]`.
     - Combined prediction: `p_pos * mu_pos` (exact mathematical identity for `E[log1p(y)]` since `log1p(0) == 0`!!).
     - Target: **`z_mse < 0.178`** and strong gains on `HARDWARE`, `LINGERIE`, `MAGAZINES`, `PET SUPPLIES`, `SEAFOOD`, `LADIESWEAR`, with low correlation (`corr32 < 0.975`)!

4. **Track 4 (`v22` Clean Ensemble & Dec 30 Freeze — Zero File Duplication)**:
   - Run `src/ensemble_v20.py --extra-dirs v21,v22 --school-spec v22/school_spec_v22.npz --version v22 --meta-version v16 ...` (do NOT create a 600-line copy!).
   - Apply our `v21_clean` CPU ablation findings right from the start:
     - **Exclude `res_lgb_tfm3_basket_v21`** (`F4=0.40192` degraded Meta-Ridge!).
     - **Keep `nn_count_hurdle_basket_v21`** (proven to hit new record `F4_32f=0.36555` & `S16=0.37400` & `z_mse=0.1882` once `SCHOOL` isn't blocked by `--school-max-rmsle`!).
     - Sweep `c3-cap` (`0.27, 0.30, 0.35`) and `meta-alpha` (`2000, 2500, 3000, 3500`) + backward ablation on superseded ancestors.
   - Verify **9/9 hardened gates** via `judge_gate.py --mode ensemble --manifest ... --sub ...`, generate double-SHA256 receipt for `submissions/sub_v22.csv` (and optional `sub_v22_a3500.csv`), update `autoresearch/memory.md` & `results.tsv`, commit cleanly, and **STOP for human approval before Kaggle submission**.
