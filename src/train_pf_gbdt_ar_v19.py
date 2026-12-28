"""H1 / v19_02 & v19_03: 33-Family Independent Multi-Scale Recursive GBDTs (LightGBM & XGBoost).

Fills the 0% per-family tree gap in v18! Pooling DAIRY (0.11) with GROCERY II (0.56) and
LINGERIE (0.61) forces shared split depth, regularization, and lag/promo elasticities across
incompatible regimes. Here every family gets 4 independent recursive sub-models:
  1. (lag7,   recent): lags 1..7, roll 7/14, same-DOW 7/14, window max(28, cutoff-730) [420 for S15]
  2. (lag63,  recent): adds lags 8..14,21..63, roll 28/63, med28, same-DOW 4w, window max(70, cutoff-730)
  3. (lag63,  long)  : same lag63 features on full 2013+ window [70, cutoff)
  4. (lag365, long)  : adds YoY lags 358,364,365,366,371 + YoY 7d mean on full 2013+ window [372, cutoff)

Strict causality & zero outer-fold ES leakage:
  - Per family & sub-model, inner ES uses `[start, cutoff-16)` -> `[cutoff-16, cutoff)` (strictly `< cutoff`).
  - Then refits on full `[start, cutoff)` with `best_it = clip(round(es * 1.06), 40, 600)`.
  - 1-step recursive rollout over h=0..15 with causal zero_fc_window=21 guard.
  - NO lead1 promo cliff!

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_gbdt_ar_v19 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_gbdt_ar_v19 --model lgb --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_gbdt_ar_v19 --model lgb
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_gbdt_ar_v19 --model xgb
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
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.train_gbdt_v12 import anniversary_weights

V12_DIR = DATA_PROCESSED_DIR / "v12"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V19_DIR = DATA_PROCESSED_DIR / "v19"

SUBMODELS = (
    ("lag7", "recent"),
    ("lag63", "recent"),
    ("lag63", "long"),
    ("lag365", "long"),
)
LAGS_7 = (1, 2, 3, 4, 5, 6, 7)
LAGS_63_EXTRA = (8, 9, 10, 11, 12, 13, 14, 21, 28, 35, 42, 49, 56, 63)
LAGS_365_EXTRA = (358, 364, 365, 366, 371)
HOL_IDX = (0, 1, 2, 3, 4, 5, 6, 9, 10, 12)


def _scale_min_start(scale: str) -> int:
    if scale == "lag7":
        return 28
    if scale == "lag63":
        return 70
    return 372


def _window_start(scale: str, win: str, cutoff: int) -> int:
    ms = _scale_min_start(scale)
    if win == "long":
        return ms
    wlen = 420 if cutoff <= 1000 else 730
    return max(ms, cutoff - wlen)


def _build_store_meta_codes(panel: PanelV11) -> np.ndarray:
    """Return `(54, 5)` int32 [store_idx, type, cluster, city, state]."""
    sm = panel.store_meta
    return np.column_stack(
        [
            np.arange(N_STORES, dtype=np.int32),
            pd.Categorical(sm["type"]).codes.astype(np.int32),
            pd.Categorical(sm["cluster"]).codes.astype(np.int32),
            pd.Categorical(sm["city"]).codes.astype(np.int32),
            pd.Categorical(sm["state"]).codes.astype(np.int32),
        ]
    ).astype(np.float32)


def _build_static_day_store(
    panel: PanelV11,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    pte: np.ndarray,
    cutoff: int,
    T_end: int,
) -> np.ndarray:
    """Build `(T_end, 54, 21)` exogenous day-store tensor strictly causal (< cutoff for oil/pte)."""
    dates = panel.dates[:T_end]
    dows = dates.dayofweek.to_numpy().astype(np.float32)
    months = dates.month.to_numpy().astype(np.float32)
    days = dates.day.to_numpy().astype(np.float32)
    dims = dates.days_in_month.to_numpy().astype(np.float32)
    m_ang = 2.0 * np.pi * (months - 1.0) / 12.0

    # Strictly causal oil forward-filled using only [:cutoff]
    oil_c = np.empty(T_end, dtype=np.float32)
    oil_c[:cutoff] = panel.oil[:cutoff]
    oil_c[cutoff:] = panel.oil[cutoff - 1]

    cal_d = np.column_stack(
        [
            dows,
            (dows >= 5).astype(np.float32),
            months,
            np.sin(m_ang),
            np.cos(m_ang),
            days,
            cal_v12[:T_end, 18].astype(np.float32),  # is_eff_pd
            ((days == 15) | (days == dims)).astype(np.float32),
            (days == 1).astype(np.float32),
            oil_c,
        ]
    ).astype(np.float32)  # 10

    out = np.empty((T_end, N_STORES, 21), dtype=np.float32)
    out[:, :, :10] = cal_d[:, None, :]
    out[:, :, 10:20] = hol_v12[:T_end][:, :, HOL_IDX].astype(np.float32)
    out[:, :, 20] = pte[:T_end].astype(np.float32)
    return out


def _build_promo_family(lpromos_f: np.ndarray, T_end: int) -> np.ndarray:
    """Build `(T_end, 54, 10)` promo lag features (NO lead1 cliff!)."""
    lp = lpromos_f[:T_end].astype(np.float32)
    pf = np.zeros((T_end, N_STORES, 10), dtype=np.float32)
    pf[:, :, 0] = lp
    if T_end > 1:
        pf[1:, :, 1] = lp[:-1]
    if T_end > 2:
        pf[2:, :, 2] = lp[:-2]
    if T_end > 7:
        pf[7:, :, 3] = lp[:-7]
    if T_end > 14:
        pf[14:, :, 4] = lp[:-14]

    cs = np.zeros((T_end + 1, N_STORES), dtype=np.float64)
    cs[1:] = np.cumsum(lp, axis=0)
    idx = np.arange(T_end)
    lo7 = np.maximum(0, idx - 7)
    lo14 = np.maximum(0, idx - 14)
    m7 = ((cs[idx] - cs[lo7]) / np.maximum(idx - lo7, 1)[:, None]).astype(np.float32)
    m14 = ((cs[idx] - cs[lo14]) / np.maximum(idx - lo14, 1)[:, None]).astype(np.float32)
    pf[:, :, 5] = m7
    pf[:, :, 6] = m14
    pf[:, :, 7] = lp - m14
    if T_end > 1:
        pf[1:, :, 8] = ((lp[1:] > 0.0) & (lp[:-1] <= 0.0)).astype(np.float32)  # promo_started
        pf[1:, :, 9] = ((lp[1:] <= 0.0) & (lp[:-1] > 0.0)).astype(np.float32)  # promo_ended
    return pf


def _n_feats(scale: str) -> int:
    # base: 7 lags + 6 roll(7,14) + 2 same_dow(7,14) + 2 fam_mean(1,7) + 10 promo + 21 exog + 5 store_meta = 53
    n = 53
    if scale in ("lag63", "lag365"):
        # 14 extra lags + 7 roll(28,63 + med28) + 2 sd4w(mean,std) + 1 m7-m28 = 24
        n += 24
    if scale == "lag365":
        # 5 YoY lags + 1 YoY 7d mean = 6
        n += 6
    return n


def _build_train_matrix(
    scale: str,
    y_buf: np.ndarray,
    op_mask: np.ndarray,
    promo_f: np.ndarray,
    exog: np.ndarray,
    store_meta: np.ndarray,
    t_start: int,
    t_end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `(N_open, F)` matrix plus target `y` and `t_idx` for `[t_start, t_end)`."""
    D = t_end - t_start
    F = _n_feats(scale)
    X = np.empty((D, N_STORES, F), dtype=np.float32)
    ts = np.arange(t_start, t_end)
    col = 0

    for lag in LAGS_7:
        X[:, :, col] = y_buf[ts - lag]; col += 1

    cs = np.zeros((t_end + 1, N_STORES), dtype=np.float64)
    cs[1:] = np.cumsum(y_buf[:t_end], axis=0)
    cs2 = np.zeros((t_end + 1, N_STORES), dtype=np.float64)
    cs2[1:] = np.cumsum(y_buf[:t_end].astype(np.float64) ** 2, axis=0)
    cs_z = np.zeros((t_end + 1, N_STORES), dtype=np.float64)
    cs_z[1:] = np.cumsum((y_buf[:t_end] <= 0.0).astype(np.float64), axis=0)

    def _roll_stats(w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = (cs[ts] - cs[ts - w]) / w
        var = np.maximum((cs2[ts] - cs2[ts - w]) / w - mu * mu, 0.0)
        zr = (cs_z[ts] - cs_z[ts - w]) / w
        return mu.astype(np.float32), np.sqrt(var).astype(np.float32), zr.astype(np.float32)

    m7, s7, z7 = _roll_stats(7)
    m14, s14, z14 = _roll_stats(14)
    X[:, :, col] = m7; col += 1
    X[:, :, col] = s7; col += 1
    X[:, :, col] = z7; col += 1
    X[:, :, col] = m14; col += 1
    X[:, :, col] = s14; col += 1
    X[:, :, col] = z14; col += 1

    # same-DOW 7, 14
    X[:, :, col] = (y_buf[ts - 7] + y_buf[ts - 14]) * 0.5; col += 1
    X[:, :, col] = np.abs(y_buf[ts - 7] - y_buf[ts - 14]); col += 1

    op1 = op_mask[ts - 1]
    fm1 = ((y_buf[ts - 1] * op1).sum(axis=1) / np.maximum(op1.sum(axis=1), 1.0)).astype(np.float32)
    op7 = op_mask[ts - 7]
    fm7 = ((y_buf[ts - 7] * op7).sum(axis=1) / np.maximum(op7.sum(axis=1), 1.0)).astype(np.float32)
    X[:, :, col] = fm1[:, None]; col += 1
    X[:, :, col] = fm7[:, None]; col += 1

    if scale in ("lag63", "lag365"):
        for lag in LAGS_63_EXTRA:
            X[:, :, col] = y_buf[ts - lag]; col += 1
        m28, s28, z28 = _roll_stats(28)
        m63, s63, z63 = _roll_stats(63)
        # Fast rolling 28d median via sliding_window_view
        sw28 = np.lib.stride_tricks.sliding_window_view(y_buf[t_start - 28 : t_end - 1], 28, axis=0)
        med28 = np.median(sw28, axis=-1).astype(np.float32)
        X[:, :, col] = m28; col += 1
        X[:, :, col] = s28; col += 1
        X[:, :, col] = z28; col += 1
        X[:, :, col] = med28; col += 1
        X[:, :, col] = m63; col += 1
        X[:, :, col] = s63; col += 1
        X[:, :, col] = z63; col += 1
        sd4 = np.stack([y_buf[ts - 7], y_buf[ts - 14], y_buf[ts - 21], y_buf[ts - 28]], axis=0)
        X[:, :, col] = sd4.mean(axis=0).astype(np.float32); col += 1
        X[:, :, col] = sd4.std(axis=0).astype(np.float32); col += 1
        X[:, :, col] = m7 - m28; col += 1

    if scale == "lag365":
        for lag in LAGS_365_EXTRA:
            X[:, :, col] = y_buf[ts - lag]; col += 1
        # YoY 7-day window mean [t-368 .. t-362]
        yoy7 = ((cs[ts - 361] - cs[ts - 368]) / 7.0).astype(np.float32)
        X[:, :, col] = yoy7; col += 1

    X[:, :, col : col + 10] = promo_f[t_start:t_end]; col += 10
    X[:, :, col : col + 21] = exog[t_start:t_end]; col += 21
    X[:, :, col : col + 5] = store_meta[None, :, :]

    valid = op_mask[t_start:t_end]
    t_grid = np.broadcast_to(ts[:, None], (D, N_STORES))
    return X[valid], y_buf[t_start:t_end][valid].astype(np.float32), t_grid[valid].astype(np.int32)


def _build_day_row(
    scale: str,
    y_buf: np.ndarray,
    op_mask: np.ndarray,
    promo_f: np.ndarray,
    exog: np.ndarray,
    store_meta: np.ndarray,
    t: int,
) -> np.ndarray:
    """Build `(54, F)` matrix for single day `t` during recursive rollout."""
    F = _n_feats(scale)
    X = np.empty((N_STORES, F), dtype=np.float32)
    col = 0
    for lag in LAGS_7:
        X[:, col] = y_buf[t - lag]; col += 1

    s7_sl = y_buf[t - 7 : t]
    s14_sl = y_buf[t - 14 : t]
    m7 = s7_sl.mean(axis=0)
    X[:, col] = m7; col += 1
    X[:, col] = s7_sl.std(axis=0); col += 1
    X[:, col] = (s7_sl <= 0.0).mean(axis=0); col += 1
    X[:, col] = s14_sl.mean(axis=0); col += 1
    X[:, col] = s14_sl.std(axis=0); col += 1
    X[:, col] = (s14_sl <= 0.0).mean(axis=0); col += 1

    X[:, col] = (y_buf[t - 7] + y_buf[t - 14]) * 0.5; col += 1
    X[:, col] = np.abs(y_buf[t - 7] - y_buf[t - 14]); col += 1

    op1 = op_mask[t - 1]
    X[:, col] = float((y_buf[t - 1] * op1).sum() / max(float(op1.sum()), 1.0)); col += 1
    op7 = op_mask[t - 7]
    X[:, col] = float((y_buf[t - 7] * op7).sum() / max(float(op7.sum()), 1.0)); col += 1

    if scale in ("lag63", "lag365"):
        for lag in LAGS_63_EXTRA:
            X[:, col] = y_buf[t - lag]; col += 1
        s28_sl = y_buf[t - 28 : t]
        s63_sl = y_buf[t - 63 : t]
        m28 = s28_sl.mean(axis=0)
        X[:, col] = m28; col += 1
        X[:, col] = s28_sl.std(axis=0); col += 1
        X[:, col] = (s28_sl <= 0.0).mean(axis=0); col += 1
        X[:, col] = np.median(s28_sl, axis=0); col += 1
        X[:, col] = s63_sl.mean(axis=0); col += 1
        X[:, col] = s63_sl.std(axis=0); col += 1
        X[:, col] = (s63_sl <= 0.0).mean(axis=0); col += 1
        sd4 = np.stack([y_buf[t - 7], y_buf[t - 14], y_buf[t - 21], y_buf[t - 28]], axis=0)
        X[:, col] = sd4.mean(axis=0); col += 1
        X[:, col] = sd4.std(axis=0); col += 1
        X[:, col] = m7 - m28; col += 1

    if scale == "lag365":
        for lag in LAGS_365_EXTRA:
            X[:, col] = y_buf[t - lag]; col += 1
        X[:, col] = y_buf[t - 368 : t - 361].mean(axis=0); col += 1

    X[:, col : col + 10] = promo_f[t]; col += 10
    X[:, col : col + 21] = exog[t]; col += 21
    X[:, col : col + 5] = store_meta
    return X


def _detect_xgb_device() -> str:
    try:
        X = np.random.randn(64, 4).astype(np.float32)
        y = np.random.randn(64).astype(np.float32)
        d = xgb.DMatrix(X, label=y)
        xgb.train({"tree_method": "hist", "device": "cuda", "max_depth": 2}, d, num_boost_round=1)
        return "cuda"
    except Exception:
        return "cpu"


def _fit_and_rollout(
    model_type: str,
    scale: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    t_tr: np.ndarray,
    y_init: np.ndarray,
    op_eval: np.ndarray,
    promo_f: np.ndarray,
    exog: np.ndarray,
    store_meta: np.ndarray,
    cutoff: int,
    hist_cap: float,
    seed: int,
    xgb_device: str,
) -> np.ndarray:
    """Strict inner-16d holdout ES -> full refit -> 16-step recursive rollout."""
    es_cut = cutoff - HORIZON
    m_etr = t_tr < es_cut
    m_evl = t_tr >= es_cut
    n_f = X_tr.shape[1]
    cat_idx = list(range(n_f - 5, n_f))

    if model_type == "lgb":
        p = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.035,
            "num_leaves": 31,
            "min_child_samples": 40,
            "max_bin": 127,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 2.0,
            "reg_lambda": 10.0,
            "force_col_wise": True,
            "n_jobs": -1,
            "verbose": -1,
            "seed": seed,
        }
        d_etr = lgb.Dataset(X_tr[m_etr], label=y_tr[m_etr], weight=w_tr[m_etr], categorical_feature=cat_idx, free_raw_data=True)
        d_evl = lgb.Dataset(X_tr[m_evl], label=y_tr[m_evl], reference=d_etr, categorical_feature=cat_idx, free_raw_data=True)
        mes = lgb.train(p, d_etr, num_boost_round=600, valid_sets=[d_evl], callbacks=[lgb.early_stopping(40, verbose=False)])
        best_it = int(np.clip(round((mes.best_iteration or 120) * 1.06), 40, 600))
        del mes, d_etr, d_evl

        d_full = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        mdl = lgb.train(p, d_full, num_boost_round=best_it)
        del d_full

        def _pred_fn(row: np.ndarray) -> np.ndarray:
            return mdl.predict(row)

    else:
        p = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": xgb_device,
            "learning_rate": 0.035,
            "max_depth": 6,
            "min_child_weight": 25.0,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 2.0,
            "reg_lambda": 15.0,
            "max_bin": 128,
            "seed": seed,
        }
        d_etr = xgb.DMatrix(X_tr[m_etr], label=y_tr[m_etr], weight=w_tr[m_etr])
        d_evl = xgb.DMatrix(X_tr[m_evl], label=y_tr[m_evl])
        mes = xgb.train(p, d_etr, num_boost_round=600, evals=[(d_evl, "v")], early_stopping_rounds=40, verbose_eval=False)
        bi = getattr(mes, "best_iteration", None)
        best_it = int(np.clip(round(((bi + 1) if bi is not None else 120) * 1.06), 40, 600))
        del mes, d_etr, d_evl

        d_full = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
        mdl = xgb.train(p, d_full, num_boost_round=best_it)
        del d_full

        def _pred_fn(row: np.ndarray) -> np.ndarray:
            return mdl.predict(xgb.DMatrix(row))

    y_buf = y_init.copy()
    preds = np.zeros((HORIZON, N_STORES), dtype=np.float32)
    for h in range(HORIZON):
        t = cutoff + h
        row = _build_day_row(scale, y_buf, op_eval, promo_f, exog, store_meta, t)
        pr = np.clip(np.asarray(_pred_fn(row), dtype=np.float32), 0.0, hist_cap)
        y_buf[t] = pr
        preds[h] = pr
    return preds


def _predict_fold(
    panel: PanelV11,
    model_type: str,
    cutoff: int,
    promos_fold: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    store_meta: np.ndarray,
    xgb_device: str,
    fam_subset: list[int] | None = None,
) -> np.ndarray:
    T_end = cutoff + HORIZON
    pte = compute_payday_clock_tx_te(panel, cutoff=cutoff)[:T_end]
    exog = _build_static_day_store(panel, cal_v12, hol_v12, pte, cutoff, T_end)
    lpromos = np.log1p(np.clip(promos_fold[:T_end], 0.0, None))

    op_train = panel.opened[:cutoff] & (~panel.is_quake_acute[:cutoff, None])
    op_eval = np.ones((T_end, N_STORES), dtype=bool)
    op_eval[:cutoff] = panel.opened[:cutoff]

    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    fams = fam_subset if fam_subset is not None else list(range(N_FAMILIES))
    for fi in fams:
        pf = _build_promo_family(lpromos[:, :, fi], T_end)
        y_init = np.zeros((T_end, N_STORES), dtype=np.float32)
        y_init[:cutoff] = panel.log_sales[:cutoff, :, fi]
        hist_cap = float(min(18.0, float(np.max(y_init[:cutoff])) + 1.5))

        sub_preds = []
        for si, (scale, win) in enumerate(SUBMODELS):
            wstart = _window_start(scale, win, cutoff)
            if cutoff - wstart < 60:
                continue
            X_tr, y_tr, t_tr = _build_train_matrix(
                scale, y_init[:cutoff], op_train, pf[:cutoff], exog[:cutoff], store_meta, wstart, cutoff
            )
            w_tr = anniversary_weights(cutoff - 1, t_tr).astype(np.float32)
            pr = _fit_and_rollout(
                model_type, scale, X_tr, y_tr, w_tr, t_tr,
                y_init, op_eval, pf, exog, store_meta,
                cutoff=cutoff, hist_cap=hist_cap,
                seed=42 + fi * 13 + si * 101,
                xgb_device=xgb_device,
            )
            sub_preds.append(pr)
        pred_f = np.mean(sub_preds, axis=0).astype(np.float32)

        # Causal zero_fc_window=21 guard
        z21 = panel.raw_sales[max(0, cutoff - 21) : cutoff, :, fi].sum(axis=0) == 0.0
        no_p = pf[cutoff:T_end, :, 0] <= 0.0
        pred_f[no_p & z21[None, :]] = 0.0
        out[:, :, fi] = np.clip(np.nan_to_num(pred_f, nan=0.0, posinf=18.0, neginf=0.0), 0.0, 18.0)
        if (fams.index(fi) + 1) % 11 == 0 or (fams.index(fi) + 1) == len(fams):
            print(f"    [{model_type}] family {fams.index(fi) + 1:2d}/{len(fams)} done", flush=True)
    return out


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, store_meta: np.ndarray) -> None:
    rng = np.random.default_rng(1902)
    fams = [0, 12, 20]
    for label, o, fname in (("F4_eval", FOLDS_V11[3].cutoff, "F4"), ("inner_1576", 1576, "F4")):
        pr_orig = load_promos_v12(panel, fname) if label == "F4_eval" else panel.promos.copy()
        pr_pert = pr_orig.copy()
        pr_pert[o + HORIZON :] = rng.uniform(0.0, 50.0, size=pr_pert[o + HORIZON :].shape).astype(np.float32)
        pan_p = copy.copy(panel)
        rs = panel.raw_sales.copy()
        rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy()
        tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy()
        op[o:] = ~op[o:]
        pan_p.raw_sales = rs
        pan_p.log_sales = np.log1p(rs).astype(np.float32)
        pan_p.raw_tx = tx
        pan_p.opened = op

        def _mats(pan: PanelV11, pr: np.ndarray) -> list[np.ndarray]:
            T_end = o + HORIZON
            pte = compute_payday_clock_tx_te(pan, cutoff=o)[:T_end]
            exog = _build_static_day_store(pan, cal_v12, hol_v12, pte, o, T_end)
            lp = np.log1p(np.clip(pr[:T_end], 0.0, None))
            op_tr = pan.opened[:o] & (~pan.is_quake_acute[:o, None])
            res = []
            for fi in fams:
                pf = _build_promo_family(lp[:, :, fi], T_end)
                yi = np.zeros((T_end, N_STORES), dtype=np.float32)
                yi[:o] = pan.log_sales[:o, :, fi]
                for scale, win in SUBMODELS:
                    ws = _window_start(scale, win, o)
                    X, y, _ = _build_train_matrix(scale, yi[:o], op_tr, pf[:o], exog[:o], store_meta, ws, o)
                    res.append(X)
                    res.append(y)
                    res.append(_build_day_row(scale, yi, op_tr, pf, exog, store_meta, o))
            return res

        m1 = _mats(panel, pr_orig)
        m2 = _mats(pan_p, pr_pert)
        d = max(float(np.max(np.abs(a - b))) for a, b in zip(m1, m2))
        assert d == 0.0, f"{label} leaked: max_abs_diff={d}"
        assert all(np.isfinite(a).all() for a in m1)
        print(f"[self-test] pf_gbdt_ar_v19 {label} (o={o}): max_abs_diff={d:.1f} (fams={fams}, 4 submodels)", flush=True)
    print("[pf_gbdt_ar_v19] Dual counterfactual self-test PASSED.", flush=True)


def _print_f4_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16_f4 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
    z_m = yraw == 0.0
    z_mse = float(sq[z_m].sum() / (sq.sum() + 1e-12))
    corr32 = float(np.corrcoef(err[:, :, m32].ravel(), (v16_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
    w3 = ["LINGERIE", "GROCERY II", "CELEBRATION", "HARDWARE", "AUTOMOTIVE"]
    w3_str = " ".join(f"{k[:4]}={np.sqrt(np.mean(sq[:, :, panel.family_to_idx[k]])):.4f}" for k in w3)
    print(
        f"[smoke-test] {name} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} | F4_32f={r_32:.5f} | corr32={corr32:.4f} | z_mse={z_mse:.4f} | "
        f"bias={err.mean():+.4f} | 32f_bias={err[:, :, m32].mean():+.4f}\n"
        f"  Targets: {w3_str}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lgb", "xgb"], default="lgb")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]
    store_meta = _build_store_meta_codes(panel)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, store_meta)
        return

    t0 = time.time()
    V19_DIR.mkdir(parents=True, exist_ok=True)
    name = f"pf_{args.model}_ar_v19"
    xgb_device = _detect_xgb_device() if args.model == "xgb" else "cpu"
    print(f"[{name}] Starting (xgb_device={xgb_device}, 4 submodels x 33 families)", flush=True)

    if args.smoke_test:
        fs4 = FOLDS_V11[3]
        pr4 = load_promos_v12(panel, "F4")
        p4 = _predict_fold(panel, args.model, fs4.cutoff, pr4, cal_v12, hol_v12, store_meta, xgb_device)
        _print_f4_diag(p4, panel, name, time.time() - t0)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V19_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            tf = time.time()
            pr = load_promos_v12(panel, fs.name)
            pred = _predict_fold(panel, args.model, fs.cutoff, pr, cal_v12, hol_v12, store_meta, xgb_device)
            np.save(ckpt, pred)
            print(f"  [{name}] {fs.name:4s} done ({time.time() - tf:.1f}s)", flush=True)

        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)
        gc.collect()

    m = evaluate_oof_v11(oof, panel, label=name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")
    c32 = float(
        np.corrcoef(
            (oof[:4][..., m32] - y_log[:4][..., m32]).ravel(),
            (v16[:4][..., m32] - y_log[:4][..., m32]).ravel(),
        )[0, 1]
    )
    print(f"  corr32({name}, v16) = {c32:.4f}", flush=True)
    save_model_preds(
        name,
        oof,
        test,
        {
            "family": name,
            "submodels": [list(s) for s in SUBMODELS],
            "zero_fc_window": 21,
            "inner_es_days": HORIZON,
            "corr32_vs_v16": c32,
            "metrics": m,
        },
        out_dir=V19_DIR,
    )
    for p in V19_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[{name}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
