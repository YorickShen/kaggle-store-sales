"""Step 4 (v14): Recursive 1-step rollout GBDTs (M5 1st) + Enriched 8-bucket Direct GBDTs.

Modes:
  - `--mode recursive`:
      Trains single-step (h=1) LightGBM and XGBoost models on daily stride=1 origins
      over last ~420 days + prior-year August anniversary windows. At inference, rolls
      forward day-by-day for h=1..16, writing predicted log1p(sales) back into the
      lag buffer (structurally distinct autoregressive error profile vs Direct models!).
      Saves `gbdt_lgb_recursive_v14.npz` and `gbdt_xgb_recursive_v14.npz`.
  - `--mode direct`:
      Extends `extract_v13_matrix` with all 15 new zero-leakage v14 features:
        * `payday_clock_tx_te` (1)
        * `promo_lead_v14` (8: lead1..3, next3/7_sum, prev3_sum, days_to_next, days_since_last)
        * `cond_promo_v14` (4: mean_promo_180, mean_nopromo_180, promo_frac_180, promo_lift_eb)
        * `dow_ewma` (2: origin-exact same-DOW EWMA alpha=0.70 and 0.88)
      Saves `gbdt_xgb_hurdle_8b_v14.npz`, `gbdt_lgb_dir_8b_v14.npz`, `gbdt_cat_dir_8b_v14.npz`.

Run with:
  D:\\miniconda3\\envs\\store-sales\\python.exe -m src.train_gbdt_v14 --mode recursive
  D:\\miniconda3\\envs\\store-sales\\python.exe -m src.train_gbdt_v14 --mode direct
"""

from __future__ import annotations

import argparse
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
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import (
    apply_promos_to_engine,
    compute_causal_series_te,
    compute_v11_intermittent_arrays,
    patch_exact_sierra_dates,
)
from src.train_gbdt_v12 import _build_cat_df, anniversary_weights
from src.train_gbdt_v13 import (
    ES_PAIR_MAP,
    HORIZON_BUCKETS_V13,
    build_bucket_origins_v13,
    extract_v13_matrix,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"

REC_LAGS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 28, 35, 56, 84, 357, 364, 371)


def _rec_day_matrix(
    t: int,
    y_buf: np.ndarray,
    op_buf: np.ndarray,
    lpromos: np.ndarray,
    promo_life: np.ndarray,
    promo_lead: np.ndarray,
    cond_p_t: np.ndarray,     # (54, 33, 4) strictly < origin
    dow_ew_t: np.ndarray,     # (54, 33, 2) strictly < origin
    pte_t: np.ndarray,        # (54,)
    tx_t: np.ndarray,         # (54,)
    cal_t: np.ndarray,        # (22,)
    hol_t: np.ndarray,        # (54, 13)
    oil_t: np.ndarray,        # (4,)
    s_grid: np.ndarray,       # (1782,)
    f_grid: np.ndarray,       # (1782,)
    meta_static: np.ndarray,  # (1782, 4) [type, cluster, city, state]
    ser_grid: np.ndarray,     # (1782,)
) -> np.ndarray:
    """Build exact (1782, F) float32 feature matrix for day t using mutable lag buffer `y_buf`."""
    n = N_STORES * N_FAMILIES
    cols = []
    # 1. Raw autoregressive lags
    for lag in REC_LAGS:
        ti = max(0, t - lag)
        cols.append(y_buf[ti].ravel())

    # 2. Rolling stats over last 7, 14, 28 days (including predicted days during rollout!)
    for w in (7, 14, 28):
        lo = max(0, t - w)
        sl = y_buf[lo:t]  # (w, 54, 33)
        cols.append(sl.mean(axis=0).ravel())
        cols.append(sl.std(axis=0).ravel())
        if w in (7, 28):
            cols.append(np.median(sl, axis=0).ravel())
    # Same-DOW 4-week mean & min/max 28d
    sd_idx = np.clip(np.array([t - 7, t - 14, t - 21, t - 28]), 0, max(0, t - 1))
    cols.append(y_buf[sd_idx].mean(axis=0).ravel())
    cols.append(y_buf[sd_idx].std(axis=0).ravel())
    # Recent trend ratios
    m7 = y_buf[max(0, t - 7) : t].mean(axis=0).ravel()
    m28 = y_buf[max(0, t - 28) : t].mean(axis=0).ravel()
    cols.append(m7 - m28)

    # Zero-rate trailing 28d & 14d
    cols.append((y_buf[max(0, t - 14) : t] <= 0.0).mean(axis=0).ravel())
    cols.append((y_buf[max(0, t - 28) : t] <= 0.0).mean(axis=0).ravel())

    # Cross-sectional family mean & store mean of lag_1 & lag_7
    y1 = y_buf[max(0, t - 1)]
    y7 = y_buf[max(0, t - 7)]
    op1 = op_buf[max(0, t - 1)]
    fm1 = np.where(op1[:, None], y1, 0.0).sum(axis=0) / max(float(op1.sum()), 1.0)
    sm1 = y1.mean(axis=1)
    fm7 = y7.mean(axis=0)
    sm7 = y7.mean(axis=1)
    cols.append(fm1[f_grid])
    cols.append(sm1[s_grid])
    cols.append(fm7[f_grid])
    cols.append(sm7[s_grid])

    # Promo at t, lifecycle, lead/lag
    lp_t = lpromos[t].ravel()
    lp_28 = lpromos[max(0, t - 28) : t].mean(axis=0).ravel()
    cols.append(lp_t)
    cols.append(lp_t - lp_28)
    for c in range(promo_life.shape[-1]):
        cols.append(promo_life[t, :, :, c].ravel().astype(np.float32))
    for c in range(promo_lead.shape[-1]):
        cols.append(promo_lead[t, :, :, c].ravel().astype(np.float32))

    # Strictly causal origin-fixed features
    for c in range(cond_p_t.shape[-1]):
        cols.append(cond_p_t[:, :, c].ravel().astype(np.float32))
    for c in range(dow_ew_t.shape[-1]):
        cols.append(dow_ew_t[:, :, c].ravel().astype(np.float32))

    # Store-level tx & payday clock TE
    cols.append(pte_t[s_grid].astype(np.float32))
    cols.append(tx_t[s_grid].astype(np.float32))

    # Calendar (22), holidays (13), oil (4)
    for c in range(len(cal_t)):
        cols.append(np.full(n, cal_t[c], dtype=np.float32))
    for c in range(hol_t.shape[1]):
        cols.append(hol_t[s_grid, c].astype(np.float32))
    for c in range(len(oil_t)):
        cols.append(np.full(n, oil_t[c], dtype=np.float32))

    # Static categoricals at the END
    cols.append(s_grid.astype(np.float32))
    cols.append(f_grid.astype(np.float32))
    for c in range(4):
        cols.append(meta_static[:, c].astype(np.float32))
    cols.append(ser_grid.astype(np.float32))

    return np.column_stack(cols).astype(np.float32)


def run_recursive_mode(panel: PanelV11, sel_folds: set[str]) -> None:
    t0 = time.time()
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    s_grid = np.repeat(np.arange(N_STORES, dtype=np.int32), N_FAMILIES)
    f_grid = np.tile(np.arange(N_FAMILIES, dtype=np.int32), N_STORES)
    ser_grid = s_grid * N_FAMILIES + f_grid
    sm = panel.store_meta
    mc = np.column_stack([
        pd.Categorical(sm["type"]).codes,
        pd.Categorical(sm["cluster"]).codes,
        pd.Categorical(sm["city"]).codes,
        pd.Categorical(sm["state"]).codes,
    ]).astype(np.int32)
    meta_static = mc[s_grid]

    names = ["gbdt_lgb_recursive_v14", "gbdt_xgb_recursive_v14"]
    oofs = {nm: np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for nm in names}
    tests = {nm: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for nm in names}

    for fs in ALL_FOLDS_AND_TEST:
        if fs.name not in sel_folds:
            continue
        tf = time.time()
        cutoff = fs.cutoff
        T_end = cutoff + HORIZON

        promos = load_promos_v12(panel, fs.name)[:T_end].astype(np.float32)
        lpromos = np.log1p(np.clip(promos, 0.0, None))
        z13 = np.load(V13_DIR / f"feats_{fs.name}.npz")
        z14 = np.load(V14_DIR / f"feats_{fs.name}.npz")
        promo_life = z13["promo_life"][:T_end]
        pred_tx_3b = z13["pred_log_tx_3b"][:T_end]
        promo_lead = z14["promo_lead_v14"][:T_end]
        cond_p = z14["cond_promo_v14"][: cutoff + 1]
        dow_ew = z14["dow_ewma"][:cutoff]
        pte = z14["payday_clock_tx_te"][:T_end]

        y_buf = np.zeros((T_end, N_STORES, N_FAMILIES), dtype=np.float32)
        y_buf[:cutoff] = panel.log_sales[:cutoff]
        op_buf = np.ones((T_end, N_STORES), dtype=bool)
        op_buf[:cutoff] = panel.opened[:cutoff]

        # Build training days: last 320d stride=1 + prior August anniversary windows + sparse mid
        parts = []
        r_a = max(90, cutoff - 320)
        parts.append(np.arange(r_a, cutoff, 1, dtype=np.int32))
        m_a = max(90, cutoff - 740)
        if r_a > m_a:
            parts.append(np.arange(m_a, r_a, 4, dtype=np.int32))
        for lag in (365, 730):
            ya = max(90, cutoff - lag - 28)
            yb = min(cutoff, cutoff - lag + 24)
            if yb > ya:
                parts.append(np.arange(ya, yb, 1, dtype=np.int32))
        t_days = np.unique(np.concatenate(parts))
        t_days = t_days[t_days < cutoff]

        Xs, ys, ws = [], [], []
        for ti in t_days:
            # For training target day ti, origin is strictly ti - 1 (excl = ti)
            om = op_buf[ti]
            if not om.any():
                continue
            X_d = _rec_day_matrix(
                int(ti), y_buf, op_buf, lpromos, promo_life, promo_lead,
                cond_p[ti], dow_ew[ti], pte[ti], pred_tx_3b[ti, :, 0],
                cal_v12[ti], hol_v12[ti], oil_f[ti],
                s_grid, f_grid, meta_static, ser_grid,
            )
            y_d = y_buf[ti].ravel()
            m_flat = np.repeat(om, N_FAMILIES)
            Xs.append(X_d[m_flat])
            ys.append(y_d[m_flat])
            w_val = float(anniversary_weights(cutoff, np.array([ti]))[0])
            ws.append(np.full(int(m_flat.sum()), w_val, dtype=np.float32))

        X_tr = np.concatenate(Xs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        w_tr = np.concatenate(ws, axis=0)
        del Xs, ys, ws
        gc.collect()

        n_feat = X_tr.shape[1]
        cat_idx = list(range(n_feat - 7, n_feat))
        ft = ["q"] * (n_feat - 7) + ["c"] * 7

        # Train LightGBM (2 seeds, fixed rounds -> zero val-fold ES leakage!)
        lgb_p = {
            "objective": "regression", "metric": "rmse", "learning_rate": 0.045,
            "num_leaves": 63, "min_child_samples": 50, "max_bin": 127,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.6,
            "reg_alpha": 2.0, "reg_lambda": 10.0, "force_col_wise": True, "n_jobs": -1, "verbose": -1,
        }
        dl_tr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        m_lgbs = [lgb.train(dict(lgb_p, seed=s), dl_tr, num_boost_round=520) for s in (42, 2024)]
        del dl_tr

        # Train XGBoost GPU (2 seeds, fixed rounds)
        xgb_p = {
            "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror",
            "learning_rate": 0.032, "max_depth": 8, "min_child_weight": 30,
            "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0,
        }
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
        m_xgbs = [xgb.train(dict(xgb_p, seed=s), dtr, num_boost_round=520, verbose_eval=False) for s in (42, 2024)]
        del dtr, X_tr, y_tr, w_tr
        gc.collect()

        # Autoregressive rollout h = 1..16 (separate buffers for LGB and XGB!)
        def _rollout(predict_fn) -> np.ndarray:
            yb = y_buf.copy()
            preds = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
            for h in range(HORIZON):
                ti = cutoff + h
                t_obs = ti - 7 * (1 + (ti - cutoff) // 7)
                t_obs = max(0, min(cutoff - 1, t_obs))
                tx_ch = 0 if h < 4 else (1 if h < 10 else 2)
                Xd = _rec_day_matrix(
                    ti, yb, op_buf, lpromos, promo_life, promo_lead,
                    cond_p[cutoff], dow_ew[t_obs], pte[ti], pred_tx_3b[ti, :, tx_ch],
                    cal_v12[ti], hol_v12[ti], oil_f[ti],
                    s_grid, f_grid, meta_static, ser_grid,
                )
                pd_h = np.clip(predict_fn(Xd), 0.0, 18.0).reshape(N_STORES, N_FAMILIES).astype(np.float32)
                yb[ti] = pd_h
                preds[h] = pd_h
            return preds

        p_lgb = _rollout(lambda Xd: np.mean([m.predict(Xd) for m in m_lgbs], axis=0))
        p_xgb = _rollout(lambda Xd: np.mean([m.predict(xgb.DMatrix(Xd, enable_categorical=True, feature_types=ft)) for m in m_xgbs], axis=0))
        del m_lgbs, m_xgbs
        gc.collect()

        if fs.index >= 0:
            oofs["gbdt_lgb_recursive_v14"][fs.index] = p_lgb
            oofs["gbdt_xgb_recursive_v14"][fs.index] = p_xgb
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[:cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            rl = float(np.sqrt(np.mean((p_lgb[op] - yt[op]) ** 2)))
            rx = float(np.sqrt(np.mean((p_xgb[op] - yt[op]) ** 2)))
            print(f"  [recursive] {fs.name:4s} days={len(t_days)} lgb={rl:.5f} xgb={rx:.5f} ({time.time()-tf:.1f}s)", flush=True)
        else:
            tests["gbdt_lgb_recursive_v14"] = p_lgb
            tests["gbdt_xgb_recursive_v14"] = p_xgb
            print(f"  [recursive] TEST lgb_mean={p_lgb.mean():.4f} xgb_mean={p_xgb.mean():.4f} ({time.time()-tf:.1f}s)", flush=True)

    y_log, _, _ = get_fold_ground_truth(panel)
    e_ref_x = (np.load(V13_DIR / "gbdt_xgb_hurdle_8b_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    e_ref_n = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    for nm in names:
        m = evaluate_oof_v11(oofs[nm], panel, label=nm, verbose=True)
        en = (oofs[nm][:4] - y_log[:4]).ravel()
        print(f"    corr({nm}, xgb_8b_v13)={np.corrcoef(en, e_ref_x)[0,1]:.4f} | corr({nm}, nn_matched_v13)={np.corrcoef(en, e_ref_n)[0,1]:.4f}")
        save_model_preds(nm, oofs[nm], tests[nm], {"family": "gbdt_recursive_v14", "metrics": m}, out_dir=V14_DIR)
    print(f"[recursive] Done in {(time.time()-t0)/60:.2f} min.")


def _extract_v14_matrix(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    h_min: int,
    h_max: int,
    time_idx_pos: int,
    tx_dow4_after_drop: int,
    adi91: np.ndarray,
    ds_nz: np.ndarray,
    last_nz: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    feats_13: dict[str, np.ndarray],
    feats_14: dict[str, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    ref_idx: int,
    cutoff_inclusive: int,
    n_cat: int,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extend extract_v13_matrix by inserting 15 zero-leakage v14 numeric features before categoricals."""
    X13, y, w, _, meta = extract_v13_matrix(
        eng, pref, origins, h_min, h_max, time_idx_pos, tx_dow4_after_drop,
        adi91, ds_nz, last_nz, te_mean, te_std, feats_13, cal_v12, hol_v12,
        ref_idx=ref_idx, cutoff_inclusive=cutoff_inclusive, is_training=is_training,
    )
    t_i = meta["t_idx"]
    s_i = meta["store_idx"]
    f_i = meta["family_idx"]
    h_i = meta["horizon"]
    o_excl = t_i - h_i + 1
    o_e = np.clip(o_excl, 0, feats_14["cond_promo_v14"].shape[0] - 1)
    T_p = feats_14["promo_lead_v14"].shape[0]
    t_p = np.clip(t_i, 0, T_p - 1)
    # Origin-exact same-DOW EWMA index strictly < o_excl
    t_obs = t_i - 7 * (1 + np.maximum(t_i - o_excl, 0) // 7)
    t_obs = np.clip(t_obs, 0, feats_14["dow_ewma"].shape[0] - 1)

    extra14 = np.concatenate([
        feats_14["payday_clock_tx_te"][t_p, s_i][:, None].astype(np.float32),
        feats_14["promo_lead_v14"][t_p, s_i, f_i].astype(np.float32),
        feats_14["cond_promo_v14"][o_e, s_i, f_i].astype(np.float32),
        feats_14["dow_ewma"][t_obs, s_i, f_i].astype(np.float32),
    ], axis=1)

    X_num = np.concatenate([X13[:, :-n_cat], extra14], axis=1)
    X_cat = X13[:, -n_cat:]
    X14 = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)
    del X13, X_num, X_cat, extra14
    return X14, y, w, meta


def run_direct_mode(panel: PanelV11, sel_folds: set[str], sel_mods: set[str]) -> None:
    t0 = time.time()
    key_to_name = {
        "xgb_hur": "gbdt_xgb_hurdle_8b_v14",
        "lgb_dir": "gbdt_lgb_dir_8b_v14",
        "cat_dir": "gbdt_cat_dir_8b_v14",
    }
    active_keys = [k for k in ("xgb_hur", "lgb_dir", "cat_dir") if k in sel_mods]
    names = [key_to_name[k] for k in active_keys]

    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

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
    num_names = [n for i, n in enumerate(orig_num) if i != time_idx_pos] + extra_13 + extra_14
    cat_names = orig_cat + ["series_id"]
    n_cat = len(cat_names)
    cat_idx = list(range(len(num_names), len(num_names) + n_cat))
    ft = ["q"] * len(num_names) + ["c"] * n_cat

    xgb_clf_p = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.0, "reg_lambda": 5.0,
    }
    xgb_pos_p = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.032, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    lgb_p = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.055,
        "num_leaves": 63, "min_child_samples": 45, "max_bin": 127,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
        "reg_alpha": 2.0, "reg_lambda": 10.0, "force_col_wise": True, "n_jobs": -1, "verbose": -1,
    }

    oofs = {nm: np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for nm in names}
    tests = {nm: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for nm in names}

    for fs in ALL_FOLDS_AND_TEST:
        if fs.name not in sel_folds:
            continue
        ft0 = time.time()
        print(f"\n=== Direct v14 Fold {fs.name} ===", flush=True)
        promos_f = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)
        pref = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref["valid_store"], fs.cutoff)
        feats_13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        feats_14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        fold_grids = {n: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}
        es_cache: dict[str, dict[str, int]] = {}

        for bname, h_lo, h_hi, rec_d, mid_s, yoy_s in HORIZON_BUCKETS_V13:
            if bname in ES_PAIR_MAP and ES_PAIR_MAP[bname] in es_cache:
                its = es_cache[ES_PAIR_MAP[bname]]
            else:
                o_in = build_bucket_origins_v13(inner_origin, h_lo, max(45, rec_d // 2), mid_s * 2, yoy_s * 2, inner_origin)
                X_itr, y_itr, w_itr, _ = _extract_v14_matrix(
                    eng, pref, o_in, h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                    adi91, ds_nz, last_nz, te_mean, te_std, feats_13, feats_14, cal_v12, hol_v12,
                    ref_idx=inner_origin, cutoff_inclusive=inner_origin, n_cat=n_cat, is_training=True,
                )
                X_ies, y_ies, _, _ = _extract_v14_matrix(
                    eng, pref, np.array([inner_origin], dtype=np.int32), h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                    adi91, ds_nz, last_nz, te_mean, te_std, feats_13, feats_14, cal_v12, hol_v12,
                    ref_idx=tr_end, cutoff_inclusive=tr_end, n_cat=n_cat, is_training=True,
                )
                z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
                z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)
                p_itr = (y_itr > 0.0).astype(np.float32)
                p_ies = (y_ies > 0.0).astype(np.float32)
                mp_itr = y_itr > 0.0
                mp_ies = y_ies > 0.0

                its = {}
                if "xgb_hur" in sel_mods:
                    dtr = xgb.QuantileDMatrix(X_itr, label=p_itr, weight=w_itr, enable_categorical=True, feature_types=ft, max_bin=256)
                    des = xgb.QuantileDMatrix(X_ies, label=p_ies, ref=dtr, enable_categorical=True, feature_types=ft)
                    bc = xgb.train(dict(xgb_clf_p, seed=42), dtr, num_boost_round=750, evals=[(des, "v")], early_stopping_rounds=40, verbose_eval=False)
                    its["xc"] = int(np.clip(round((bc.best_iteration + 1) * 1.05), 140, 750))
                    del bc, dtr, des

                    dtr = xgb.QuantileDMatrix(X_itr[mp_itr], label=z_itr[mp_itr], weight=w_itr[mp_itr], enable_categorical=True, feature_types=ft, max_bin=256)
                    des = xgb.QuantileDMatrix(X_ies[mp_ies], label=z_ies[mp_ies], ref=dtr, enable_categorical=True, feature_types=ft)
                    bp = xgb.train(dict(xgb_pos_p, seed=42), dtr, num_boost_round=950, evals=[(des, "v")], early_stopping_rounds=45, verbose_eval=False)
                    its["xp"] = int(np.clip(round((bp.best_iteration + 1) * 1.05), 160, 950))
                    del bp, dtr, des

                if "lgb_dir" in sel_mods:
                    dl_tr = lgb.Dataset(X_itr, label=z_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
                    dl_es = lgb.Dataset(X_ies, label=z_ies, reference=dl_tr, categorical_feature=cat_idx, free_raw_data=True)
                    ml_es = lgb.train(dict(lgb_p, seed=42), dl_tr, num_boost_round=600, valid_sets=[dl_es], callbacks=[lgb.early_stopping(40, verbose=False)])
                    its["lgb"] = int(np.clip(round((ml_es.best_iteration or 260) * 1.05), 150, 600))
                    del ml_es, dl_tr, dl_es

                if "cat_dir" in sel_mods:
                    df_itr = _build_cat_df(X_itr, num_names, cat_names)
                    df_ies = _build_cat_df(X_ies, num_names, cat_names)
                    pc_tr = Pool(df_itr, label=z_itr, weight=w_itr, cat_features=cat_names)
                    pc_es = Pool(df_ies, label=z_ies, cat_features=cat_names)
                    mc_es = CatBoostRegressor(iterations=850, learning_rate=0.06, depth=7, l2_leaf_reg=8.0, max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False)
                    mc_es.fit(pc_tr, eval_set=pc_es, early_stopping_rounds=45, verbose=False)
                    its["cat"] = int(np.clip(round((int(mc_es.get_best_iteration()) + 1) * 1.05), 180, 850))
                    del mc_es, pc_tr, pc_es, df_itr, df_ies

                es_cache[bname] = its
                del X_itr, y_itr, w_itr, X_ies, y_ies
                gc.collect()

            o_full = build_bucket_origins_v13(tr_end, h_lo, rec_d, mid_s, yoy_s, tr_end)
            X_tr, y_tr, w_tr, meta_tr = _extract_v14_matrix(
                eng, pref, o_full, h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                adi91, ds_nz, last_nz, te_mean, te_std, feats_13, feats_14, cal_v12, hol_v12,
                ref_idx=tr_end, cutoff_inclusive=tr_end, n_cat=n_cat, is_training=True,
            )
            X_ev, _, _, meta_ev = _extract_v14_matrix(
                eng, pref, np.array([tr_end], dtype=np.int32), h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                adi91, ds_nz, last_nz, te_mean, te_std, feats_13, feats_14, cal_v12, hol_v12,
                ref_idx=tr_end, cutoff_inclusive=tr_end, n_cat=n_cat, is_training=False,
            )
            z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
            p_tr = (y_tr > 0.0).astype(np.float32)
            mp_tr = y_tr > 0.0
            preds_map = {}

            if "xgb_hur" in sel_mods:
                dev = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
                dtr_c = xgb.QuantileDMatrix(X_tr, label=p_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
                pc = np.mean([xgb.train(dict(xgb_clf_p, seed=s), dtr_c, num_boost_round=its["xc"], verbose_eval=False).predict(dev) for s in (42, 2024)], axis=0)
                del dtr_c
                dtr_p = xgb.QuantileDMatrix(X_tr[mp_tr], label=z_tr[mp_tr], weight=w_tr[mp_tr], enable_categorical=True, feature_types=ft, max_bin=256)
                pm = np.mean([np.clip(xgb.train(dict(xgb_pos_p, seed=s), dtr_p, num_boost_round=its["xp"], verbose_eval=False).predict(dev), 0.0, None) for s in (142, 2124)], axis=0)
                del dtr_p, dev
                preds_map["gbdt_xgb_hurdle_8b_v14"] = np.clip(pc * pm, 0.0, 18.0)

            if "lgb_dir" in sel_mods:
                dl_tr = lgb.Dataset(X_tr, label=z_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
                p_lgb = np.mean([lgb.train(dict(lgb_p, seed=s), dl_tr, num_boost_round=its["lgb"]).predict(X_ev) for s in (42, 2024)], axis=0)
                del dl_tr
                preds_map["gbdt_lgb_dir_8b_v14"] = np.clip(p_lgb, 0.0, 18.0)

            if "cat_dir" in sel_mods:
                df_tr = _build_cat_df(X_tr, num_names, cat_names)
                df_ev = _build_cat_df(X_ev, num_names, cat_names)
                pc_tr = Pool(df_tr, label=z_tr, weight=w_tr, cat_features=cat_names)
                pc_ev = Pool(df_ev, cat_features=cat_names)
                p_cat = CatBoostRegressor(
                    iterations=its["cat"], learning_rate=0.06, depth=7, l2_leaf_reg=8.0,
                    max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False,
                ).fit(pc_tr, verbose=False).predict(pc_ev)
                del pc_tr, pc_ev, df_tr, df_ev
                preds_map["gbdt_cat_dir_8b_v14"] = np.clip(p_cat, 0.0, 18.0)

            del X_tr, y_tr, w_tr, X_ev
            gc.collect()
            hh = meta_ev["horizon"] - 1
            ss = meta_ev["store_idx"]
            ff_i = meta_ev["family_idx"]
            for nm in names:
                fold_grids[nm][hh, ss, ff_i] = preds_map[nm].astype(np.float32)
            print(f"    [{bname} h={h_lo}..{h_hi}] origins={len(o_full)} rows={len(z_tr):,} it={its}", flush=True)

        if fs.index >= 0:
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            parts = []
            for nm in names:
                oofs[nm][fs.index] = fold_grids[nm]
                parts.append(f"{nm.replace('gbdt_','').replace('_v14','')}={np.sqrt(np.mean((fold_grids[nm][op]-yt[op])**2)):.5f}")
            print(f"  {fs.name} ({time.time()-ft0:.1f}s): " + " ".join(parts), flush=True)
        else:
            for nm in names:
                tests[nm] = fold_grids[nm]
            print(f"  TEST ({time.time()-ft0:.1f}s): " + " ".join(f"{nm}={fold_grids[nm].mean():.4f}" for nm in names), flush=True)
        del feats_13, feats_14
        gc.collect()

    for nm in names:
        m = evaluate_oof_v11(oofs[nm], panel, label=nm, verbose=True)
        save_model_preds(nm, oofs[nm], tests[nm], {"family": "gbdt_direct_v14", "metrics": m}, out_dir=V14_DIR)
    print(f"[direct v14] Done in {(time.time()-t0)/60:.2f} min.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["recursive", "direct", "both"], required=True)
    parser.add_argument("--folds", type=str, default="F1,F2,F3,F4,S15,S16,TEST")
    parser.add_argument("--models", type=str, default="xgb_hur,lgb_dir,cat_dir")
    args = parser.parse_args()
    sel_folds = {x.strip() for x in args.folds.split(",") if x.strip()}
    sel_mods = {x.strip() for x in args.models.split(",") if x.strip()}

    V14_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    if args.mode in ("recursive", "both"):
        run_recursive_mode(panel, sel_folds)
    if args.mode in ("direct", "both"):
        run_direct_mode(panel, sel_folds, sel_mods)


if __name__ == "__main__":
    main()
