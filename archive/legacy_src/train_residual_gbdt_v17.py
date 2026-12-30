"""Direction A / Round 1-3 (v17): Residual Hybrid GBDTs over Chronos-3-base ctx=1k anchor.

Trains LightGBM, XGBoost (GPU), or CatBoost (GPU) to predict the residual:
    r = log1p(sales) - y_hat_chronos3_base_ctx1k
using strictly causal origin-exact v14 features + 11 anchor interaction features + horizon.

Anchor design (zero leakage, exact parity with `tsfm_chronos3_base_ctx1k_v16.npz`):
  - Existing fold origins from `data/processed/v16/tsfm_chronos3_base_ctx1k_v16.npz`:
    S15 (957), S16 (1323), F1 (1624), F2 (1640), F3 (1656), F4 (1672), TEST (1688).
  - Optional extra historical origins from `data/processed/v17/c3_hist_anchor_v17.npz`
    (produced by `src/build_c3_anchor_cache_v17.py`).
  - For ANY target fold `fs`, training origins MUST satisfy `o + 16 <= fs.cutoff`.
  - Inner early-stopping uses ONLY the latest training origin `o_last` (`o_last + 16 <= fs.cutoff`),
    then refits on ALL allowed training origins with `best_it * 1.08` (clipped `[80, 900]`).
  - Never early-stops on the outer validation fold.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_gbdt_v17 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_gbdt_v17 --model lgb --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_gbdt_v17 --model lgb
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
import xgboost as xgb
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
from src.features_v14 import compute_promo_lead_v14
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import (
    apply_promos_to_engine,
    compute_causal_series_te,
    compute_v11_intermittent_arrays,
    patch_exact_sierra_dates,
)
from src.train_gbdt_v12 import _build_cat_df, anniversary_weights
from src.train_gbdt_v14 import _extract_v14_matrix

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V17_DIR = DATA_PROCESSED_DIR / "v17"
C3_V16_PATH = V16_DIR / "tsfm_chronos3_base_ctx1k_v16.npz"
C3_HIST_CACHE_PATH = V17_DIR / "c3_hist_anchor_v17.npz"

ANCHOR_EXTRA_NAMES = [
    "c3_hat",
    "c3_minus_mu28",
    "c3_minus_q50_28",
    "c3_minus_dow_ewma70",
    "c3_minus_ets",
    "c3_store_mean",
    "c3_fam_mean",
    "c3_h_diff",
    "c3_mean_16",
    "c3_std_16",
    "c3_is_low",
    "horizon_f",
]


def _compute_causal_mu28(panel: PanelV11, cutoff: int) -> np.ndarray:
    """Strictly causal trailing-28d open-day mean log1p(sales) at exclusive origin `cutoff`."""
    lo = max(0, cutoff - 28)
    op = panel.opened[lo:cutoff].astype(np.float64)
    y = panel.log_sales[lo:cutoff].astype(np.float64)
    num = (y * op[:, :, None]).sum(axis=0)
    den = np.maximum(op.sum(axis=0)[:, None], 1.0)
    return (num / den).astype(np.float32)


def _compute_anchor_features(
    c3_hat: np.ndarray,
    panel: PanelV11,
    origin: int,
    feats_13: dict[str, np.ndarray],
    feats_14: dict[str, np.ndarray],
    t_idx: np.ndarray,
    s_idx: np.ndarray,
    f_idx: np.ndarray,
    h_idx: np.ndarray,
) -> np.ndarray:
    """Build 12 anchor interaction features aligned to `(t_idx, s_idx, f_idx, h_idx)`."""
    c3 = np.clip(c3_hat.astype(np.float32), 0.0, 18.0)  # (16, 54, 33)
    hh = h_idx - 1
    c3_val = c3[hh, s_idx, f_idx]

    mu28 = _compute_causal_mu28(panel, origin)
    q50 = feats_13["q50_28"][origin].astype(np.float32)
    ets = feats_13["ets_level"][origin].astype(np.float32)
    # Same-DOW EWMA strictly < origin
    t_obs = t_idx - 7 * (1 + np.maximum(t_idx - origin, 0) // 7)
    t_obs = np.clip(t_obs, 0, feats_14["dow_ewma"].shape[0] - 1)
    dow_ew70 = feats_14["dow_ewma"][t_obs, s_idx, f_idx, 0].astype(np.float32)

    c3_store_mean = c3.mean(axis=2)  # (16, 54)
    c3_fam_mean = c3.mean(axis=1)  # (16, 33)
    c3_h_diff = c3 - c3[0:1]  # (16, 54, 33)
    c3_mean_16 = c3.mean(axis=0)  # (54, 33)
    c3_std_16 = c3.std(axis=0)  # (54, 33)

    return np.column_stack(
        [
            c3_val,
            c3_val - mu28[s_idx, f_idx],
            c3_val - q50[s_idx, f_idx],
            c3_val - dow_ew70,
            c3_val - ets[s_idx, f_idx],
            c3_store_mean[hh, s_idx],
            c3_fam_mean[hh, f_idx],
            c3_h_diff[hh, s_idx, f_idx],
            c3_mean_16[s_idx, f_idx],
            c3_std_16[s_idx, f_idx],
            (c3_val < 0.35).astype(np.float32),
            h_idx.astype(np.float32),
        ]
    ).astype(np.float32)


def _load_anchor_pool(include_hist_cache: bool = True) -> dict[int, tuple[np.ndarray, str]]:
    """Return mapping `origin -> (pred_16x54x33, parent_fold_name)` for all available C3 anchors."""
    pool: dict[int, tuple[np.ndarray, str]] = {}
    z16 = np.load(C3_V16_PATH, allow_pickle=True)
    oof16 = np.asarray(z16["oof"], dtype=np.float32)
    for f in FOLDS_V11:
        pool[f.cutoff] = (oof16[f.index], f.name)

    if include_hist_cache and C3_HIST_CACHE_PATH.is_file():
        zh = np.load(C3_HIST_CACHE_PATH, allow_pickle=True)
        origins = np.asarray(zh["origins"], dtype=np.int64)
        preds = np.asarray(zh["preds"], dtype=np.float32)
        parents = [str(x) for x in zh["parents"]] if "parents" in zh else ["F1"] * len(origins)
        for o, p, par in zip(origins, preds, parents):
            if int(o) not in pool:
                pool[int(o)] = (p, par)
    return pool


def _get_eval_anchor(fold_name: str) -> np.ndarray:
    z16 = np.load(C3_V16_PATH, allow_pickle=True)
    if fold_name == "TEST":
        return np.asarray(z16["test"], dtype=np.float32)
    for f in FOLDS_V11:
        if f.name == fold_name:
            return np.asarray(z16["oof"][f.index], dtype=np.float32)
    raise ValueError(f"Unknown fold: {fold_name}")


def _build_origin_matrix(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    pref_fold: dict[str, np.ndarray],
    promos_fold: np.ndarray,
    origin: int,
    c3_hat: np.ndarray,
    adi91: np.ndarray,
    ds_nz: np.ndarray,
    last_nz: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    feats_13: dict[str, np.ndarray],
    feats_14_base: dict[str, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    time_idx_pos: int,
    tx_dow4_after_drop: int,
    n_cat: int,
    ref_idx: int,
    l13_col: int | None = None,
    l39_col: int | None = None,
    is_eval: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Build strictly causal matrix for a single 16-day origin `[origin, origin+16)`."""
    # Recompute promo_lead truncated symmetrically at `origin + HORIZON - 1` (zero cliff mismatch!)
    f14 = {
        "payday_clock_tx_te": feats_14_base["payday_clock_tx_te"],
        "cond_promo_v14": feats_14_base["cond_promo_v14"],
        "dow_ewma": feats_14_base["dow_ewma"],
        "promo_lead_v14": compute_promo_lead_v14(promos_fold, origin + HORIZON - 1),
    }
    o_incl = origin - 1
    X14, _, _, meta = _extract_v14_matrix(
        eng,
        pref_fold,
        np.array([o_incl], dtype=np.int32),
        1,
        HORIZON,
        time_idx_pos,
        tx_dow4_after_drop,
        adi91,
        ds_nz,
        last_nz,
        te_mean,
        te_std,
        feats_13,
        f14,
        cal_v12,
        hol_v12,
        ref_idx=ref_idx,
        cutoff_inclusive=o_incl,
        n_cat=n_cat,
        is_training=False,
    )
    t_i = meta["t_idx"]
    s_i = meta["store_idx"]
    f_i = meta["family_idx"]
    h_i = meta["horizon"]
    if not is_eval and l13_col is not None and l39_col is not None:
        # Overwrite local_13w / local_39w with strictly `< origin` weekly coefs (eliminates intra-horizon dw=0 skew!)
        dw = np.clip((t_i // 7) - (origin // 7), 0, 3)
        t_tx = np.clip(t_i, 0, feats_13["local_13w_dw"].shape[0] - 1)
        X14[:, l13_col] = feats_13["local_13w_dw"][t_tx, s_i, f_i, dw].astype(np.float32)
        X14[:, l39_col] = feats_13["local_39w_dw"][t_tx, s_i, f_i, dw].astype(np.float32)
    anch = _compute_anchor_features(c3_hat, panel, origin, feats_13, f14, t_i, s_i, f_i, h_i)
    # Insert anchor + horizon features immediately BEFORE categorical columns
    X_num = np.concatenate([X14[:, :-n_cat], anch], axis=1)
    X_cat = X14[:, -n_cat:]
    X_all = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)

    if is_eval:
        return X_all, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), meta

    warm = panel.opened[:origin].any(axis=0)
    mask = panel.opened[t_i, s_i] & warm[s_i]
    X_all = X_all[mask]
    t_m, s_m, f_m, h_m = t_i[mask], s_i[mask], f_i[mask], h_i[mask]
    y_log = panel.log_sales[t_m, s_m, f_m].astype(np.float32)
    c3_m = np.clip(c3_hat[h_m - 1, s_m, f_m].astype(np.float32), 0.0, 18.0)
    resid = y_log - c3_m
    w = anniversary_weights(ref_idx, t_m).astype(np.float32)
    meta_m = {"t_idx": t_m, "store_idx": s_m, "family_idx": f_m, "horizon": h_m}
    return X_all, resid, w, c3_m, meta_m


def _feature_schema() -> tuple[CausalPanelEngineV3, list[str], list[str], int, int, int, list[int], list[str]]:
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, orig_cat = eng.get_feature_names()
    time_idx_pos = orig_num.index("time_idx")
    tx_dow4_col = orig_num.index("tx_dow4")
    tx_dow4_after_drop = tx_dow4_col - (1 if time_idx_pos < tx_dow4_col else 0)
    extra_13 = [
        "log_adi91", "log_ds_nz", "last_nz_log", "series_te_mean", "series_te_std",
        "pred_log_tx", "pred_tx_shock", "tx_conv_ratio",
        "local_13w", "local_39w", "beta_promo", "eb_vel_7_28", "ets_level",
        "q50_14", "q50_28", "q20_28", "q80_28", "q50_91", "q80_91", "max_28",
        "q50_14_minus_91", "q_iqr_28",
        "p_run_len", "p_just_start", "p_dip1", "p_dip2", "p_rel7",
        "is_eff_payday", "d_since_eff_pd", "d_to_eff_pd", "is_quake_v12",
        "loc_lead1", "loc_lag1", "loc_lead2", "loc_lag2", "comm_event", "major_event",
    ]
    extra_14 = [
        "payday_clock_tx_te",
        "p_lead1", "p_lead2", "p_lead3", "p_next3", "p_next7", "p_prev3", "days_to_next_p", "days_since_last_p",
        "mp_180", "mnp_180", "pfrac_180", "plift_eb",
        "dow_ewma70", "dow_ewma88",
    ]
    num_names = [n for i, n in enumerate(orig_num) if i != time_idx_pos] + extra_13 + extra_14 + ANCHOR_EXTRA_NAMES
    cat_names = orig_cat + ["series_id"]
    n_cat = len(cat_names)
    cat_idx = list(range(len(num_names), len(num_names) + n_cat))
    ft = ["q"] * len(num_names) + ["c"] * n_cat
    return eng, num_names, cat_names, time_idx_pos, tx_dow4_after_drop, n_cat, cat_idx, ft


def _run_zero_leakage_self_test(panel: PanelV11) -> None:
    """Mutate raw_sales/log_sales/raw_tx at t >= cutoff on F4 and verify max_abs_diff == 0.0."""
    eng, _, _, time_idx_pos, tx_dow4_after_drop, n_cat, _, _ = _feature_schema()
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    fs = FOLDS_V11[3]  # F4 (cutoff=1672)
    cut = fs.cutoff
    promos_f = load_promos_v12(panel, fs.name)
    f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
    c3_ev = _get_eval_anchor(fs.name)

    def _build(pan: PanelV11) -> np.ndarray:
        eng_c = copy.copy(eng)
        eng_c.raw_sales = pan.raw_sales.copy()
        eng_c.log_sales = pan.log_sales.copy()
        eng_c.raw_tx = pan.raw_tx.copy()
        eng_c.tx_present = pan.tx_present.copy()
        eng_c.opened = pan.opened.copy()
        apply_promos_to_engine(eng_c, promos_f)
        pref = eng_c.build_causal_prefix_tables(mask_after_date=pan.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng_c.raw_sales, pref["valid_store"], cut)
        te_mean, te_std = compute_causal_series_te(eng_c.raw_sales, pref["valid_store"], cut)
        X_ev, _, _, _, _ = _build_origin_matrix(
            pan, eng_c, pref, promos_f, cut, c3_ev,
            adi91, ds_nz, last_nz, te_mean, te_std,
            f13, f14, cal_v12, hol_v12,
            time_idx_pos, tx_dow4_after_drop, n_cat, ref_idx=fs.train_end, is_eval=True,
        )
        return X_ev

    X_clean = _build(panel)
    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.tx_present = panel.tx_present.copy()
    mut.opened = panel.opened.copy()
    mut.raw_sales[cut:] = 1e6
    mut.log_sales[cut:] = np.log1p(1e6)
    mut.raw_tx[cut:] = 1e6
    mut.tx_present[cut:] = True
    mut.opened[cut:] = True
    X_mut = _build(mut)

    diff = float(np.max(np.abs(X_clean.astype(np.float64) - X_mut.astype(np.float64))))
    assert np.isfinite(X_clean).all(), "Non-finite values in residual GBDT eval matrix!"
    assert diff == 0.0, f"LEAKAGE DETECTED in train_residual_gbdt_v17: max_abs_diff={diff}"
    print(f"[residual_gbdt_v17] Zero-leakage counterfactual self-test PASSED (shape={X_clean.shape}, max_abs_diff={diff:.1f})")


def _fit_and_predict_model(
    model_kind: str,
    X_tr: np.ndarray,
    r_tr: np.ndarray,
    w_tr: np.ndarray,
    X_es_tr: np.ndarray,
    r_es_tr: np.ndarray,
    w_es_tr: np.ndarray,
    X_es_val: np.ndarray,
    r_es_val: np.ndarray,
    X_ev: np.ndarray,
    num_names: list[str],
    cat_names: list[str],
    cat_idx: list[int],
    ft: list[str],
    n_seeds: int,
) -> tuple[np.ndarray, int]:
    """Fit inner-ES residual model and refit across `n_seeds` on full training origins."""
    seeds = (42, 137, 271, 509)[:n_seeds]

    if model_kind == "lgb":
        params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.025,
            "num_leaves": 31,
            "min_child_samples": 200,
            "max_bin": 127,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.45,
            "reg_alpha": 5.0,
            "reg_lambda": 40.0,
            "force_col_wise": True,
            "n_jobs": -1,
            "verbose": -1,
        }
        d_etr = lgb.Dataset(X_es_tr, label=r_es_tr, weight=w_es_tr, categorical_feature=cat_idx, free_raw_data=True)
        d_eva = lgb.Dataset(X_es_val, label=r_es_val, reference=d_etr, categorical_feature=cat_idx, free_raw_data=True)
        m_es = lgb.train(
            dict(params, seed=42), d_etr, num_boost_round=800, valid_sets=[d_eva],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_it = int(np.clip(round((m_es.best_iteration or 100) * 1.05), 40, 800))
        del m_es, d_etr, d_eva
        d_full = lgb.Dataset(X_tr, label=r_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        preds = [lgb.train(dict(params, seed=s), d_full, num_boost_round=best_it).predict(X_ev) for s in seeds]
        del d_full
        return np.mean(preds, axis=0).astype(np.float32), best_it

    if model_kind == "xgb":
        params = {
            "tree_method": "hist",
            "device": "cuda",
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "learning_rate": 0.025,
            "max_depth": 6,
            "min_child_weight": 120,
            "subsample": 0.8,
            "colsample_bytree": 0.45,
            "reg_alpha": 5.0,
            "reg_lambda": 40.0,
        }
        d_etr = xgb.QuantileDMatrix(X_es_tr, label=r_es_tr, weight=w_es_tr, enable_categorical=True, feature_types=ft, max_bin=256)
        d_eva = xgb.QuantileDMatrix(X_es_val, label=r_es_val, ref=d_etr, enable_categorical=True, feature_types=ft)
        m_es = xgb.train(
            dict(params, seed=42), d_etr, num_boost_round=800, evals=[(d_eva, "v")],
            early_stopping_rounds=50, verbose_eval=False,
        )
        best_it = int(np.clip(round((m_es.best_iteration + 1) * 1.05), 40, 800))
        del m_es, d_etr, d_eva
        d_full = xgb.QuantileDMatrix(X_tr, label=r_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
        d_ev = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
        preds = [
            xgb.train(dict(params, seed=s), d_full, num_boost_round=best_it, verbose_eval=False).predict(d_ev)
            for s in seeds
        ]
        del d_full, d_ev
        return np.mean(preds, axis=0).astype(np.float32), best_it

    # CatBoost GPU oblivious trees
    df_etr = _build_cat_df(X_es_tr, num_names, cat_names)
    df_eva = _build_cat_df(X_es_val, num_names, cat_names)
    p_etr = Pool(df_etr, label=r_es_tr, weight=w_es_tr, cat_features=cat_names)
    p_eva = Pool(df_eva, label=r_es_val, cat_features=cat_names)
    m_es = CatBoostRegressor(
        iterations=1000, learning_rate=0.035, depth=6, l2_leaf_reg=25.0,
        max_ctr_complexity=2, random_seed=42, task_type="GPU", verbose=False,
    )
    m_es.fit(p_etr, eval_set=p_eva, early_stopping_rounds=60, verbose=False)
    best_it = int(np.clip(round((int(m_es.get_best_iteration()) + 1) * 1.05), 40, 1000))
    del m_es, p_etr, p_eva, df_etr, df_eva

    df_full = _build_cat_df(X_tr, num_names, cat_names)
    df_ev = _build_cat_df(X_ev, num_names, cat_names)
    p_full = Pool(df_full, label=r_tr, weight=w_tr, cat_features=cat_names)
    p_ev = Pool(df_ev, cat_features=cat_names)
    preds = []
    for s in seeds:
        cb = CatBoostRegressor(
            iterations=best_it, learning_rate=0.035, depth=6, l2_leaf_reg=25.0,
            max_ctr_complexity=2, random_seed=s, task_type="GPU", verbose=False,
        )
        cb.fit(p_full, verbose=False)
        preds.append(cb.predict(p_ev))
        del cb
    del p_full, p_ev, df_full, df_ev
    return np.mean(preds, axis=0).astype(np.float32), best_it


def _print_f4_smoke_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16_f4 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    c3_f4 = np.load(C3_V16_PATH, allow_pickle=True)["oof"][3]

    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
    r_c3 = float(np.sqrt(np.mean((c3_f4[:, :, m32] - yt[:, :, m32]) ** 2)))
    z_m = yraw == 0.0
    z_mse = float(sq[z_m].sum() / (sq.sum() + 1e-12))
    z_bias = float(err[z_m].mean())
    corr32 = float(np.corrcoef(err[:, :, m32].ravel(), (v16_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])

    w3 = ["LINGERIE", "GROCERY II", "CELEBRATION"]
    w3_str = " ".join(
        f"{k[:4]}={np.sqrt(np.mean(sq[:,:,panel.family_to_idx[k]])):.4f}"
        f"(v16={np.sqrt(np.mean(((v16_f4-yt)**2)[:,:,panel.family_to_idx[k]])):.4f})"
        for k in w3
    )
    print(
        f"[smoke-test] {name} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} (v16=0.37391, c3=0.39551) | F4_32f={r_32:.5f} (c3={r_c3:.5f}, v16=0.36624)\n"
        f"  corr_f4_32f_vs_v16={corr32:.4f} | z_mse={z_mse:.4f} | z_bias={z_bias:+.4f} | bias={err.mean():+.4f}\n"
        f"  Worst3: {w3_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lgb", "xgb", "cat"], default="lgb")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--no-hist-cache", action="store_true")
    parser.add_argument("--keep-series-id", action="store_true", help="Keep high-card series_id categorical (default drops it to prevent memorizing window offsets)")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _run_zero_leakage_self_test(panel)
        return

    t0 = time.time()
    V17_DIR.mkdir(parents=True, exist_ok=True)
    name = args.name or f"res_{args.model}_c3_v17"
    n_seeds = args.seeds or (2 if args.model == "cat" else 3)

    anchor_pool = _load_anchor_pool(include_hist_cache=not args.no_hist_cache)
    print(
        f"[{name}] Loaded {len(anchor_pool)} anchor origins: {sorted(anchor_pool.keys())} "
        f"(seeds={n_seeds}, drop_series_id={not args.keep_series_id})",
        flush=True,
    )

    eng, num_names, cat_names, time_idx_pos, tx_dow4_after_drop, n_cat, cat_idx, ft = _feature_schema()
    l13_col = num_names.index("local_13w")
    l39_col = num_names.index("local_39w")
    use_cat_names = cat_names if args.keep_series_id else cat_names[:-1]
    use_cat_idx = cat_idx if args.keep_series_id else cat_idx[:-1]
    use_ft = ft if args.keep_series_id else ft[:-1]
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    # Cache prefix/features per fold parent name to avoid duplicate work across origins
    fold_ctx_cache: dict[str, tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, dict]] = {}

    def _get_parent_ctx(par_name: str, max_cutoff: int):
        key = f"{par_name}_{max_cutoff}"
        if key in fold_ctx_cache:
            return fold_ctx_cache[key]
        promos_p = load_promos_v12(panel, par_name)
        apply_promos_to_engine(eng, promos_p)
        pref_p = eng.build_causal_prefix_tables(mask_after_date=panel.dates[max_cutoff - 1].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref_p["valid_store"], max_cutoff)
        f13 = dict(np.load(V13_DIR / f"feats_{par_name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{par_name}.npz"))
        # Clear older cache entries if growing large
        if len(fold_ctx_cache) > 4:
            fold_ctx_cache.clear()
        fold_ctx_cache[key] = (pref_p, promos_p, adi91, ds_nz, last_nz, f13, f14)
        return fold_ctx_cache[key]

    def _run_fold(fs) -> np.ndarray:
        tf = time.time()
        allowed_origins = sorted(o for o in anchor_pool if o + HORIZON <= fs.cutoff)
        if len(allowed_origins) < 2:
            raise RuntimeError(f"Fold {fs.name} only has {len(allowed_origins)} allowed anchor origins (need >=2)!")

        # Target-fold series TE strictly < fs.cutoff
        promos_fs = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_fs)
        pref_fs = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref_fs["valid_store"], fs.cutoff)
        adi_fs, ds_fs, lnz_fs = compute_v11_intermittent_arrays(eng.raw_sales, pref_fs["valid_store"], fs.cutoff)
        f13_fs = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14_fs = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

        c3_ev = _get_eval_anchor(fs.name)
        X_ev, _, _, _, meta_ev = _build_origin_matrix(
            panel, eng, pref_fs, promos_fs, fs.cutoff, c3_ev,
            adi_fs, ds_fs, lnz_fs, te_mean, te_std,
            f13_fs, f14_fs, cal_v12, hol_v12,
            time_idx_pos, tx_dow4_after_drop, n_cat, ref_idx=fs.train_end, is_eval=True,
        )

        Xs, rs, ws = [], [], []
        for o in allowed_origins:
            c3_o, par_name = anchor_pool[o]
            # Find parent cutoff (for existing folds par_name cutoff == o; for hist origins parent cutoff > o)
            par_cut = max(o, next((f.cutoff for f in ALL_FOLDS_AND_TEST if f.name == par_name), o))
            pref_p, promos_p, adi_p, ds_p, lnz_p, f13_p, f14_p = _get_parent_ctx(par_name, par_cut)
            apply_promos_to_engine(eng, promos_p)
            Xo, ro, wo, _, _ = _build_origin_matrix(
                panel, eng, pref_p, promos_p, o, c3_o,
                adi_p, ds_p, lnz_p, te_mean, te_std,
                f13_p, f14_p, cal_v12, hol_v12,
                time_idx_pos, tx_dow4_after_drop, n_cat, ref_idx=fs.train_end,
                l13_col=l13_col, l39_col=l39_col, is_eval=False,
            )
            Xs.append(Xo)
            rs.append(ro)
            ws.append(wo)

        X_es_tr = np.concatenate(Xs[:-1], axis=0)
        r_es_tr = np.concatenate(rs[:-1], axis=0)
        w_es_tr = np.concatenate(ws[:-1], axis=0)
        X_es_val = Xs[-1]
        r_es_val = rs[-1]

        X_tr = np.concatenate(Xs, axis=0)
        r_tr = np.concatenate(rs, axis=0)
        w_tr = np.concatenate(ws, axis=0)
        del Xs, rs, ws
        gc.collect()

        if not args.keep_series_id:
            # Drop trailing `series_id` column so residual trees generalize instead of memorizing window biases
            X_tr = X_tr[:, :-1]
            X_es_tr = X_es_tr[:, :-1]
            X_es_val = X_es_val[:, :-1]
            X_ev = X_ev[:, :-1]

        r_hat, best_it = _fit_and_predict_model(
            args.model, X_tr, r_tr, w_tr,
            X_es_tr, r_es_tr, w_es_tr,
            X_es_val, r_es_val, X_ev,
            num_names, use_cat_names, use_cat_idx, use_ft, n_seeds=n_seeds,
        )
        del X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev
        gc.collect()

        pred = c3_ev.copy()
        hh = meta_ev["horizon"] - 1
        ss = meta_ev["store_idx"]
        ff = meta_ev["family_idx"]
        pred[hh, ss, ff] = np.clip(c3_ev[hh, ss, ff] + r_hat, 0.0, 18.0)

        print(
            f"  [{name}] {fs.name:4s} origins={len(allowed_origins):2d} es_orig={allowed_origins[-1]} "
            f"best_it={best_it:3d} ({time.time()-tf:.1f}s)",
            flush=True,
        )
        return pred.astype(np.float32)

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        _print_f4_smoke_diag(pred_f4, panel, name, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V17_DIR / f"_ckpt_{name}_{fs.name}.npy"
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
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[op]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST mean={test.mean():.4f}", flush=True)

    metrics = evaluate_oof_v11(oof, panel, label=name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_c3 = (np.load(C3_V16_PATH, allow_pickle=True)["oof"][:4] - y_log[:4]).ravel()
    e_v16 = (np.load(V16_DIR / "oof_ensemble_v16.npy")[:4] - y_log[:4]).ravel()
    print(f"  corr({name}, c3_1k)={np.corrcoef(e_new, e_c3)[0,1]:.4f} | corr({name}, v16)={np.corrcoef(e_new, e_v16)[0,1]:.4f}")

    save_model_preds(
        name, oof, test,
        {"family": f"residual_{args.model}_c3", "anchor": "tsfm_chronos3_base_ctx1k_v16", "n_origins": len(anchor_pool), "seeds": n_seeds, "metrics": metrics},
        out_dir=V17_DIR,
    )
    for p in V17_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[{name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
