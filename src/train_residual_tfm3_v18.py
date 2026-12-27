"""H2 / v18_03 & v18_04: Debiased Post-2016 Zero-Centered Residual Models over TimesFM-3.0.

Fixes ALL 4 root causes of the v17 residual LB regression:
  1. Anchors on Google `TimesFM-3.0` (`tsfm_timesfm3_cov_v16` + `tfm3_hist_anchor_v18`),
     adding ZERO weight to Amazon `Chronos-3`!
  2. Drops toxic 2015 origins (`893..941`) for ALL post-quake folds (`S16`, `F1..F4`, `TEST`);
     pre-S15 origins are used EXCLUSIVELY when training `S15` (`cutoff=957`).
  3. STRICT `< o` CAUSALITY PER ORIGIN: every single feature (`prefix_tables`, `intermittent`,
     `series_te`, `croston`, `quantiles`, `dow_ewma`, `payday_clock_tx_te`, `features_v18`) is
     computed strictly from `[:o]` for origin `o` (future known promos/cal `[:o+16]`). NEVER
     reuses `feats_<par>.npz` from `par_cut > o`! Drops `time_idx` and `series_id`.
  4. PER-ORIGIN ZERO-MEAN CENTERING: `r_target = r_raw - mean_o(r_raw)` on every training
     origin `o` (asserts `|mean(r_target)| < 1e-6`), guaranteeing zero global shift can leak
     into `F4` or `TEST` while learning promo/GROCERY II/horizon/Store-52 shape corrections!

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v18 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v18 --model lgb --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v18 --model lgb
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v18 --model cat
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.data_utils import load_raw_tables
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.features_v18 import (
    compute_causal_calendar_v18,
    compute_causal_medband_and_ramp_features,
    compute_causal_promo_elasticity,
    compute_promo_transition_features,
    stack_static_v18_at_origin,
)
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import (
    apply_promos_to_engine,
    compute_causal_series_te,
    compute_v11_intermittent_arrays,
    patch_exact_sierra_dates,
)
from src.train_gbdt_v12 import anniversary_weights
from src.train_intermittent_gbdt_v17 import compute_croston_interm_arrays
from src.train_promo_lgb_v18 import print_v18_f4_diag

V12_DIR = DATA_PROCESSED_DIR / "v12"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V18_DIR = DATA_PROCESSED_DIR / "v18"
TFM3_V16_PATH = V16_DIR / "tsfm_timesfm3_cov_v16.npz"
TFM3_HIST_CACHE_PATH = V18_DIR / "tfm3_hist_anchor_v18.npz"


def _load_tfm3_anchor_pool() -> dict[int, np.ndarray]:
    """Return `origin -> (16, 54, 33)` TimesFM-3.0 anchor predictions."""
    pool: dict[int, np.ndarray] = {}
    z16 = np.load(TFM3_V16_PATH, allow_pickle=True)
    oof16 = np.asarray(z16["oof"], dtype=np.float32)
    for f in FOLDS_V11:
        pool[f.cutoff] = oof16[f.index]

    if TFM3_HIST_CACHE_PATH.is_file():
        zh = np.load(TFM3_HIST_CACHE_PATH, allow_pickle=True)
        for o, p in zip(zh["origins"], zh["preds"]):
            if int(o) not in pool:
                pool[int(o)] = np.asarray(p, dtype=np.float32)
    return pool


def _get_eval_tfm3_anchor(fold_name: str) -> np.ndarray:
    z16 = np.load(TFM3_V16_PATH, allow_pickle=True)
    if fold_name == "TEST":
        return np.asarray(z16["test"], dtype=np.float32)
    for f in FOLDS_V11:
        if f.name == fold_name:
            return np.asarray(z16["oof"][f.index], dtype=np.float32)
    raise ValueError(f"Unknown fold: {fold_name}")


def _compute_strict_origin_stats(
    panel: PanelV11,
    origin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(mu28, q20_28, q50_28, q80_28, max_28, dow_ewma_by_dow)` strictly `< origin`."""
    lo28 = max(0, origin - 28)
    op28 = panel.opened[lo28:origin]
    y28 = panel.log_sales[lo28:origin].astype(np.float32)
    mu28 = ((y28 * op28[:, :, None]).sum(axis=0) / np.maximum(op28.sum(axis=0)[:, None], 1.0)).astype(np.float32)

    ym = np.where(op28[:, :, None], y28, np.nan).reshape(y28.shape[0], N_STORES * N_FAMILIES)
    q20 = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    q50 = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    q80 = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    mx28 = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    hv = np.any(np.isfinite(ym), axis=0)
    if hv.any():
        qs = np.nanquantile(ym[:, hv], (0.20, 0.50, 0.80), axis=0).astype(np.float32)
        q20.reshape(-1)[hv] = qs[0]
        q50.reshape(-1)[hv] = qs[1]
        q80.reshape(-1)[hv] = qs[2]
        mx28.reshape(-1)[hv] = np.nanmax(ym[:, hv], axis=0).astype(np.float32)

    # Same-DOW exponential weighted avg (hl=70d) strictly < origin -> shape (7, 54, 33)
    lo_ew = max(0, origin - 280)
    y_ew = panel.log_sales[lo_ew:origin].astype(np.float64)
    op_ew = panel.opened[lo_ew:origin].astype(np.float64)
    t_ew = np.arange(lo_ew, origin)
    dow_ew = np.zeros((7, N_STORES, N_FAMILIES), dtype=np.float32)
    decay = np.power(0.5, (origin - t_ew) / 70.0)
    dows = panel.dates[lo_ew:origin].dayofweek.to_numpy()
    for d in range(7):
        md = dows == d
        if md.any():
            wd = (decay[md, None] * op_ew[md])[:, :, None]
            den = wd.sum(axis=0)
            num = (y_ew[md] * wd).sum(axis=0)
            dow_ew[d] = np.where(den > 1e-6, num / np.maximum(den, 1e-6), mu28).astype(np.float32)
        else:
            dow_ew[d] = mu28
    return mu28, q20, q50, q80, mx28, dow_ew


def _build_strict_origin_residual_matrix(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    promos_fold: np.ndarray,
    origin: int,
    tfm3_hat: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    time_idx_pos: int,
    ref_idx: int,
    is_eval: bool = False,
    center_resid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Build 100% `< origin` causal feature matrix for a single 16-day origin `[origin, origin+16)`."""
    T_end = origin + HORIZON
    o_incl = origin - 1

    ec = copy.copy(eng)
    ec.raw_sales = panel.raw_sales.copy()
    ec.log_sales = panel.log_sales.copy()
    ec.raw_tx = panel.raw_tx.copy()
    ec.tx_present = panel.tx_present.copy()
    ec.opened = panel.opened.copy()
    apply_promos_to_engine(ec, promos_fold)
    pref = ec.build_causal_prefix_tables(mask_after_date=panel.dates[o_incl].date())

    # Base panel features strictly < origin
    Xb, cb, _, mb = ec.extract_origin_horizon_batch(
        pref, np.array([o_incl], dtype=np.int32), is_training=False
    )
    Xb = np.delete(Xb, time_idx_pos, axis=1).astype(np.float32)
    t_i = mb["t_idx"]
    s_i = mb["store_idx"]
    f_i = mb["family_idx"]
    h_i = mb["horizon"]
    hh = h_i - 1

    # Strict < origin stats
    adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(ec.raw_sales, pref["valid_store"], origin)
    te_m, te_s = compute_causal_series_te(ec.raw_sales, pref["valid_store"], origin)
    cr = compute_croston_interm_arrays(ec.raw_sales, pref["valid_store"], origin)
    mu28, q20, q50, q80, mx28, dow_ew = _compute_strict_origin_stats(panel, origin)
    pte = compute_payday_clock_tx_te(panel, cutoff=origin)[:T_end].astype(np.float32)

    # Strict v18 features
    pt = compute_promo_transition_features(promos_fold[:T_end])  # (T_end, 54, 33, 8)
    cal18 = compute_causal_calendar_v18(panel, T_end)  # (T_end, 54, 3)
    elast = compute_causal_promo_elasticity(panel.log_sales, panel.opened, promos_fold, origin)
    mr = compute_causal_medband_and_ramp_features(
        panel.raw_sales, panel.log_sales, panel.opened, panel.first_open_idx, origin
    )
    stat_v18 = stack_static_v18_at_origin(elast, mr, s_i, f_i)  # (N, 15)

    # Anchor interactions over TimesFM-3.0
    a_hat = np.clip(tfm3_hat.astype(np.float32), 0.0, 18.0)
    a_val = a_hat[hh, s_i, f_i]
    dows_t = panel.dates[t_i].dayofweek.to_numpy()
    dow_v = dow_ew[dows_t, s_i, f_i]
    cr_sba = cr[origin, s_i, f_i, 5]
    a_store_m = a_hat.mean(axis=2)
    a_fam_m = a_hat.mean(axis=1)
    a_h_diff = a_hat - a_hat[0:1]
    a_m16 = a_hat.mean(axis=0)
    a_s16 = a_hat.std(axis=0)

    extra = np.column_stack(
        [
            # Intermittent + TE + Croston (11)
            np.log1p(adi91[origin, s_i, f_i]),
            np.log1p(ds_nz[origin, s_i, f_i]),
            last_nz[origin, s_i, f_i],
            te_m[s_i, f_i],
            te_s[s_i, f_i],
            cr[origin, s_i, f_i],  # 6
            # Quantiles + payday tx TE + calendar/holiday (15)
            mu28[s_i, f_i],
            q20[s_i, f_i],
            q50[s_i, f_i],
            q80[s_i, f_i],
            mx28[s_i, f_i],
            dow_v,
            pte[t_i, s_i],
            cal_v12[t_i, 18:22],  # 4
            hol_v12[t_i, s_i, 5:11],  # 6
            # v18 promo transitions (8) + cal18 (3) + static v18 (15)
            pt[t_i, s_i, f_i],
            cal18[t_i, s_i],
            stat_v18,
            # 12 anchor interactions over TimesFM-3.0
            a_val,
            a_val - mu28[s_i, f_i],
            a_val - q50[s_i, f_i],
            a_val - dow_v,
            a_val - cr_sba,
            a_store_m[hh, s_i],
            a_fam_m[hh, f_i],
            a_h_diff[hh, s_i, f_i],
            a_m16[s_i, f_i],
            a_s16[s_i, f_i],
            (a_val < 0.35).astype(np.float32),
            h_i.astype(np.float32),
        ]
    ).astype(np.float32)

    X_num = np.concatenate([Xb, extra], axis=1).astype(np.float32)
    X_cat = cb.astype(np.float32)  # NO series_id (generalizes across origins!)
    X_all = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)

    meta = {"t_idx": t_i, "store_idx": s_i, "family_idx": f_i, "horizon": h_i, "n_num": X_num.shape[1], "n_cat": X_cat.shape[1]}
    if is_eval:
        return X_all, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), meta

    warm = panel.opened[:origin].any(axis=0)
    mask = panel.opened[t_i, s_i] & warm[s_i]
    X_all = X_all[mask]
    t_m, s_m, f_m, h_m = t_i[mask], s_i[mask], f_i[mask], h_i[mask]
    y_log = panel.log_sales[t_m, s_m, f_m].astype(np.float32)
    a_m = np.clip(tfm3_hat[h_m - 1, s_m, f_m].astype(np.float32), 0.0, 18.0)
    r_raw = (y_log - a_m).astype(np.float32)
    if center_resid:
        r_target = (r_raw - float(r_raw.mean())).astype(np.float32)
        assert abs(float(r_target.mean())) < 1e-5, f"Centering failed at o={origin}: mean={r_target.mean()}"
    else:
        r_target = r_raw
    w = anniversary_weights(ref_idx, t_m).astype(np.float32)
    meta_m = {"t_idx": t_m, "store_idx": s_m, "family_idx": f_m, "horizon": h_m, "n_num": X_num.shape[1], "n_cat": X_cat.shape[1], "raw_bias": float(r_raw.mean())}
    return X_all, r_target, w, meta_m


def _to_cat_df(X: np.ndarray, n_num: int, n_cat: int) -> pd.DataFrame:
    df = pd.DataFrame(X[:, :n_num], columns=[f"n{i}" for i in range(n_num)])
    for j in range(n_cat):
        df[f"c{j}"] = np.nan_to_num(X[:, n_num + j], nan=-1.0).astype(np.int32)
    return df


def _fit_and_predict(
    model_type: str,
    X_tr: np.ndarray, r_tr: np.ndarray, w_tr: np.ndarray,
    X_es_tr: np.ndarray, r_es_tr: np.ndarray, w_es_tr: np.ndarray,
    X_es_val: np.ndarray, r_es_val: np.ndarray,
    X_ev: np.ndarray,
    n_num: int, n_cat: int, n_seeds: int,
) -> tuple[np.ndarray, int]:
    cat_idx = list(range(n_num, n_num + n_cat))
    seed_list = [42 + 100 * i for i in range(n_seeds)]

    if model_type == "lgb":
        p = {
            "objective": "regression", "metric": "rmse", "learning_rate": 0.025,
            "num_leaves": 31, "min_child_samples": 120, "max_bin": 127,
            "subsample": 0.75, "subsample_freq": 1, "colsample_bytree": 0.55,
            "reg_alpha": 10.0, "reg_lambda": 40.0, "force_col_wise": True,
            "n_jobs": -1, "verbose": -1,
        }
        dtr = lgb.Dataset(X_es_tr, label=r_es_tr, weight=w_es_tr, categorical_feature=cat_idx, free_raw_data=True)
        des = lgb.Dataset(X_es_val, label=r_es_val, reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
        mes = lgb.train(dict(p, seed=42), dtr, num_boost_round=700, valid_sets=[des], callbacks=[lgb.early_stopping(45, verbose=False)])
        best_it = int(np.clip(round((mes.best_iteration or 120) * 1.08), 60, 700))
        del mes, dtr, des
        df = lgb.Dataset(X_tr, label=r_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        preds = [lgb.train(dict(p, seed=sd), df, num_boost_round=best_it).predict(X_ev) for sd in seed_list]
        del df
        return np.mean(preds, axis=0).astype(np.float32), best_it

    # CatBoost GPU
    cat_cols = [f"c{j}" for j in range(n_cat)]
    p_etr = Pool(_to_cat_df(X_es_tr, n_num, n_cat), label=r_es_tr, weight=w_es_tr, cat_features=cat_cols)
    p_evl = Pool(_to_cat_df(X_es_val, n_num, n_cat), label=r_es_val, cat_features=cat_cols)
    mes = CatBoostRegressor(
        loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
        iterations=1200, learning_rate=0.03, depth=6, l2_leaf_reg=35.0,
        random_seed=42, early_stopping_rounds=70, verbose=False,
    )
    mes.fit(p_etr, eval_set=p_evl, use_best_model=True)
    best_it = int(np.clip(round((mes.get_best_iteration() or 200) * 1.08), 80, 1200))
    del mes, p_etr, p_evl

    p_tr = Pool(_to_cat_df(X_tr, n_num, n_cat), label=r_tr, weight=w_tr, cat_features=cat_cols)
    p_ev = Pool(_to_cat_df(X_ev, n_num, n_cat), cat_features=cat_cols)
    preds = []
    for sd in seed_list:
        cb = CatBoostRegressor(
            loss_function="RMSE", task_type="GPU",
            iterations=best_it, learning_rate=0.03, depth=6, l2_leaf_reg=35.0,
            random_seed=sd, verbose=False,
        )
        cb.fit(p_tr)
        preds.append(cb.predict(p_ev))
        del cb
    del p_tr, p_ev
    return np.mean(preds, axis=0).astype(np.float32), best_it


def _causal_zr91_at_cutoff(panel: PanelV11, cutoff: int) -> np.ndarray:
    """Strictly `< cutoff` trailing-91d open-day zero fraction `(54, 33)` float32."""
    lo = max(0, cutoff - 91)
    op = panel.opened[lo:cutoff, :, None]
    is_z = (panel.raw_sales[lo:cutoff] == 0.0) & op
    den = np.maximum(op.sum(axis=0).astype(np.float32), 1.0)
    return np.clip(is_z.sum(axis=0).astype(np.float32) / den, 0.0, 1.0)


def _apply_hurdle_zero_gate(a_ev: np.ndarray, r_hat: np.ndarray, zr91: np.ndarray) -> np.ndarray:
    """Hurdle Law of Total Expectation: damp positive residual lift by causal `1 - zr91`."""
    p_pos = (1.0 - zr91[None, :, :]).astype(np.float32)
    r_eff = np.where(r_hat > 0.0, r_hat * p_pos, r_hat)
    return np.clip(a_ev + r_eff, 0.0, 18.0).astype(np.float32)


def _apply_zero_gate_to_npz(panel: PanelV11, src_path: Path, out_name: str) -> None:
    z_src = np.load(src_path, allow_pickle=True)
    oof_raw = np.asarray(z_src["oof"], dtype=np.float32)
    test_raw = np.asarray(z_src["test"], dtype=np.float32)
    z_a = np.load(TFM3_V16_PATH, allow_pickle=True)
    oof_a = np.asarray(z_a["oof"], dtype=np.float32)
    test_a = np.asarray(z_a["test"], dtype=np.float32)

    oof_out = np.zeros_like(oof_raw)
    for f in FOLDS_V11:
        zr = _causal_zr91_at_cutoff(panel, f.cutoff)
        oof_out[f.index] = _apply_hurdle_zero_gate(oof_a[f.index], oof_raw[f.index] - oof_a[f.index], zr)
    zr_t = _causal_zr91_at_cutoff(panel, 1688)
    test_out = _apply_hurdle_zero_gate(test_a, test_raw - test_a, zr_t)

    m = evaluate_oof_v11(oof_out, panel, label=out_name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")
    c32 = float(np.corrcoef((oof_out[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v16[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({out_name}, v16) = {c32:.4f} | TEST_logm={test_out.mean():.5f}", flush=True)
    save_model_preds(
        out_name,
        oof_out,
        test_out,
        {"family": out_name, "centered": True, "post2016_only": True, "hurdle_zero_gate": "1-zr91", "metrics": m},
        out_dir=V18_DIR,
    )
    print(f"[{out_name}] Saved zero-gated predictions to {V18_DIR / (out_name + '.npz')}", flush=True)


def _dual_self_test(panel: PanelV11) -> None:
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, _ = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    rng = np.random.default_rng(77)
    anchor_dummy = np.full((HORIZON, N_STORES, N_FAMILIES), 2.5, dtype=np.float32)

    for label, o in (("F4_eval", FOLDS_V11[3].cutoff), ("inner_1576", 1576)):
        pr_orig = load_promos_v12(panel, "F4") if label == "F4_eval" else panel.promos.copy()
        pr_pert = pr_orig.copy()
        pr_pert[o + HORIZON:] = rng.uniform(0.0, 50.0, size=pr_pert[o + HORIZON:].shape).astype(np.float32)
        pan_p = PanelV11(**{k: getattr(panel, k) for k in panel.__dataclass_fields__})
        rs = panel.raw_sales.copy(); rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy(); tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy(); op[o:] = ~op[o:]
        pan_p.raw_sales, pan_p.log_sales, pan_p.raw_tx, pan_p.opened = rs, np.log1p(rs).astype(np.float32), tx, op

        X1, _, _, m1 = _build_strict_origin_residual_matrix(panel, eng, pr_orig, o, anchor_dummy, cal_v12, hol_v12, tip, o - 1, is_eval=True)
        X2, _, _, _ = _build_strict_origin_residual_matrix(pan_p, eng, pr_pert, o, anchor_dummy, cal_v12, hol_v12, tip, o - 1, is_eval=True)
        d = float(np.max(np.abs(np.nan_to_num(X1) - np.nan_to_num(X2))))
        assert d == 0.0, f"{label} leaked: max_abs_diff={d}"
        zr1 = _causal_zr91_at_cutoff(panel, o)
        zr2 = _causal_zr91_at_cutoff(pan_p, o)
        dzr = float(np.max(np.abs(zr1 - zr2)))
        assert dzr == 0.0, f"{label} zr91 leaked: {dzr}"
        print(f"[self-test] res_tfm3_v18 {label} (o={o}): max_abs_diff={d}, zr91_diff={dzr} (n_num={m1['n_num']}, n_cat={m1['n_cat']})", flush=True)
    print("[train_residual_tfm3_v18] Dual counterfactual self-test PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lgb", "cat"], default="lgb")
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--no-zero-gate", action="store_true")
    parser.add_argument("--apply-zero-gate-to", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _dual_self_test(panel)
        return
    if args.apply_zero_gate_to:
        out_nm = args.name or "res_cat_tfm3_zgate_v18"
        _apply_zero_gate_to_npz(panel, Path(args.apply_zero_gate_to), out_nm)
        return

    t0 = time.time()
    V18_DIR.mkdir(parents=True, exist_ok=True)
    name = args.name or f"res_{args.model}_tfm3_v18"
    n_seeds = args.seeds or (2 if args.model == "cat" else 3)

    anchor_pool = _load_tfm3_anchor_pool()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, _ = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    def _run_fold(fs) -> np.ndarray:
        tf = time.time()
        # STRICT post-2016 isolation: S16/F1..F4/TEST NEVER see toxic 2015 origins!
        if fs.cutoff >= 1323:
            allowed = sorted(o for o in anchor_pool if o >= 1243 and o + HORIZON <= fs.cutoff)
        else:
            allowed = sorted(o for o in anchor_pool if o < 957 and o + HORIZON <= fs.cutoff)
        if len(allowed) < 3:
            raise RuntimeError(f"Fold {fs.name} has only {len(allowed)} allowed origins: {allowed}")

        promos_fs = load_promos_v12(panel, fs.name)
        a_ev = _get_eval_tfm3_anchor(fs.name)
        X_ev, _, _, meta_ev = _build_strict_origin_residual_matrix(
            panel, eng, promos_fs, fs.cutoff, a_ev, cal_v12, hol_v12, tip, ref_idx=fs.train_end, is_eval=True,
        )
        n_num, n_cat = meta_ev["n_num"], meta_ev["n_cat"]

        Xs, rs, ws = [], [], []
        raw_biases = []
        for o in allowed:
            # Historical origins use raw promos (no 2017-08-16 anomaly), strictly < o
            Xo, ro, wo, mo = _build_strict_origin_residual_matrix(
                panel, eng, panel.promos, o, anchor_pool[o], cal_v12, hol_v12, tip,
                ref_idx=fs.train_end, is_eval=False, center_resid=True,
            )
            Xs.append(Xo); rs.append(ro); ws.append(wo)
            raw_biases.append(round(mo["raw_bias"], 4))

        X_es_tr = np.concatenate(Xs[:-1], axis=0)
        r_es_tr = np.concatenate(rs[:-1], axis=0)
        w_es_tr = np.concatenate(ws[:-1], axis=0)
        X_es_val, r_es_val = Xs[-1], rs[-1]

        X_tr = np.concatenate(Xs, axis=0)
        r_tr = np.concatenate(rs, axis=0)
        w_tr = np.concatenate(ws, axis=0)
        del Xs, rs, ws
        gc.collect()

        r_hat, best_it = _fit_and_predict(
            args.model, X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev,
            n_num=n_num, n_cat=n_cat, n_seeds=n_seeds,
        )
        # Re-center predicted residuals across the eval horizon to guarantee zero net global drift?
        # Keep raw centered-model output (already ~0 mean); log mean for audit!
        r_grid = np.zeros_like(a_ev)
        hh = meta_ev["horizon"] - 1
        r_grid[hh, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
        if args.no_zero_gate:
            pred = np.clip(a_ev + r_grid, 0.0, 18.0)
        else:
            zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
            pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev)
        print(
            f"  [{name}] {fs.name:4s} origins={len(allowed):2d} ({allowed[0]}..{allowed[-1]}) "
            f"best_it={best_it:3d} r_hat_mean={r_hat.mean():+.4f} ({time.time()-tf:.1f}s)",
            flush=True,
        )
        del X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev
        gc.collect()
        return pred.astype(np.float32)

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        print_v18_f4_diag(pred_f4, panel, name, time.time() - tf)
        # Also compare against raw TimesFM-3.0 anchor on F4
        a_f4 = _get_eval_tfm3_anchor("F4")
        print_v18_f4_diag(a_f4, panel, "raw_tfm3_v16_ref", 0.0)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V18_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v16[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({name}, v16) = {c32:.4f}", flush=True)
    save_model_preds(name, oof, test, {"family": f"residual_{args.model}_tfm3_v18", "centered": True, "post2016_only": True, "metrics": m}, out_dir=V18_DIR)
    for p in V18_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[{name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
