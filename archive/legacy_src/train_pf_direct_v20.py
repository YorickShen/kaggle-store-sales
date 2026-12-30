"""Track A (v20_01 & v20_02): 33-Family Independent Direct 4-Bucket GBDTs (LightGBM & CatBoost-GPU).

Eliminates H9-16 recursive drift seen in `pf_lgb_ar_v19` (0.3919 -> target much lower) while
preserving per-family orthogonal diversity (`corr32 < 0.975`) and injecting the 20 new strictly
causal cross-family basket promo spillover features (`src/features_basket_v20.py`).

Architecture per family (33 independent) x 4 horizon buckets:
  - B1: h in [0, 1]   (1-based 1..2)
  - B2: h in [2, 4]   (1-based 3..5)
  - B3: h in [5, 9]   (1-based 6..10)
  - B4: h in [10, 15] (1-based 11..16)
Dual windows (default `--windows dual`):
  - `long`  : 2013+ (o >= 372), includes YoY lags (364, 365, 371, YoY-7d mean)
  - `recent`: trailing 730d (420d for S15 cutoff <= 1000)
Strict zero-leakage causality:
  - All sales lags, rolling stats, target-DOW-matched lags, family means, zr91, and days_since_nz
    use strictly `< o` (exclusive origin).
  - Inner ES holds out `o_val = cutoff - 16` (`t in [cutoff-16, cutoff)`); inner train keeps only
    origins where `o + h_hi < cutoff - 16` (zero overlap with inner val targets!).
  - Full refit uses all sampled origins with `t < cutoff` and `best_it = clip(round(es*1.06), ...)`.
  - Causal `zero_fc_window=21` guard on output.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_direct_v20 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_direct_v20 --model lgb --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_direct_v20 --model lgb
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_direct_v20 --model cat --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_direct_v20 --model cat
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
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.train_gbdt_v12 import anniversary_weights
from src.train_pf_gbdt_ar_v19 import (
    _build_promo_family,
    _build_static_day_store,
    _build_store_meta_codes,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"

BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("B1", 0, 1),
    ("B2", 2, 4),
    ("B3", 5, 9),
    ("B4", 10, 15),
)

ORIG_LAGS = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28)
BASE_NUM_DIM = 10 + 15 + 7 + 3 + 2  # 37 origin-sales features
YOY_DIM = 4
KNOWN_NUM_DIM = 1 + 10 + 20 + 21  # h1 + promo_f + basket_v20 + exog = 52
CAT_DIM = 5


def _n_features(include_yoy: bool) -> int:
    return BASE_NUM_DIM + (YOY_DIM if include_yoy else 0) + KNOWN_NUM_DIM + CAT_DIM


def _sample_origins(win: str, cutoff: int, max_target_excl: int, h_lo: int) -> np.ndarray:
    """Return sorted unique exclusive origins `o` with `o + h_lo < max_target_excl`."""
    hi_excl = max_target_excl - h_lo
    if win == "long":
        lo = 372
        if hi_excl <= lo:
            return np.empty(0, dtype=np.int32)
        parts = []
        # Dense stride=1 recent 180d
        r_a = max(lo, cutoff - 180)
        if hi_excl > r_a:
            parts.append(np.arange(r_a, hi_excl, 1, dtype=np.int32))
        # Mid [cutoff-730, cutoff-180) stride=2
        m_a = max(lo, cutoff - 730)
        m_b = min(hi_excl, r_a)
        if m_b > m_a:
            parts.append(np.arange(m_a, m_b, 2, dtype=np.int32))
        # Far [372, cutoff-730) stride=3
        f_b = min(hi_excl, m_a)
        if f_b > lo:
            parts.append(np.arange(lo, f_b, 3, dtype=np.int32))
        # Dense YoY anniversary windows
        for lag in (365, 730):
            y_a = max(lo, cutoff - lag - 28)
            y_b = min(hi_excl, cutoff - lag + 28)
            if y_b > y_a:
                parts.append(np.arange(y_a, y_b, 1, dtype=np.int32))
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int32)

    # recent window
    wlen = 420 if cutoff <= 1000 else 730
    lo = max(70, cutoff - wlen)
    if hi_excl <= lo:
        return np.empty(0, dtype=np.int32)
    parts = []
    r_a = max(lo, cutoff - 240)
    if hi_excl > r_a:
        parts.append(np.arange(r_a, hi_excl, 1, dtype=np.int32))
    m_b = min(hi_excl, r_a)
    if m_b > lo:
        parts.append(np.arange(lo, m_b, 2, dtype=np.int32))
    y_a = max(lo, cutoff - 365 - 28)
    y_b = min(hi_excl, cutoff - 365 + 28)
    if y_b > y_a:
        parts.append(np.arange(y_a, y_b, 1, dtype=np.int32))
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int32)


def _precompute_family_origin_cache(
    y_log_f: np.ndarray,
    raw_f: np.ndarray,
    opened: np.ndarray,
    cutoff: int,
) -> dict[str, np.ndarray]:
    """Precompute strictly `< o` rolling/recency/chain-mean arrays indexed by exclusive origin `o in [0..cutoff]`."""
    y = y_log_f[:cutoff].astype(np.float64)
    op = opened[:cutoff].astype(np.float64)
    r = raw_f[:cutoff].astype(np.float32)

    cs_y = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_y2 = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_z = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_o = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_y[1:] = np.cumsum(y, axis=0)
    cs_y2[1:] = np.cumsum(y * y, axis=0)
    cs_z[1:] = np.cumsum(((r <= 0.0) & (op > 0.5)).astype(np.float64), axis=0)
    cs_o[1:] = np.cumsum(op, axis=0)

    o_idx = np.arange(cutoff + 1)

    def _roll(w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo = np.maximum(0, o_idx - w)
        cnt = np.maximum((o_idx - lo).astype(np.float64)[:, None], 1.0)
        mu = (cs_y[o_idx] - cs_y[lo]) / cnt
        var = np.maximum((cs_y2[o_idx] - cs_y2[lo]) / cnt - mu * mu, 0.0)
        oc = np.maximum(cs_o[o_idx] - cs_o[lo], 1.0)
        zr = np.clip((cs_z[o_idx] - cs_z[lo]) / oc, 0.0, 1.0)
        return mu.astype(np.float32), np.sqrt(var).astype(np.float32), zr.astype(np.float32)

    m7, s7, z7 = _roll(7)
    m14, s14, z14 = _roll(14)
    m28, s28, z28 = _roll(28)
    m63, s63, z63 = _roll(63)
    _, _, zr91 = _roll(91)

    # Exact rolling 28-day median strictly < o
    med28 = np.zeros((cutoff + 1, N_STORES), dtype=np.float32)
    if cutoff >= 28:
        sw28 = np.lib.stride_tricks.sliding_window_view(y_log_f[:cutoff], 28, axis=0)  # (cutoff-27, 54, 28)
        med28[28:] = np.median(sw28, axis=-1).astype(np.float32)

    # Strictly causal family chain open mean per day d < cutoff
    fm = ((y * op).sum(axis=1) / np.maximum(op.sum(axis=1), 1.0)).astype(np.float32)
    cs_fm = np.zeros(cutoff + 1, dtype=np.float64)
    cs_fm[1:] = np.cumsum(fm.astype(np.float64))
    lo7 = np.maximum(0, o_idx - 7)
    fm_m7 = ((cs_fm[o_idx] - cs_fm[lo7]) / np.maximum((o_idx - lo7).astype(np.float64), 1.0)).astype(np.float32)

    # Strictly causal log1p(days_since_nz) at exclusive origin o (using days < o)
    ds_nz = np.zeros((cutoff + 1, N_STORES), dtype=np.float32)
    last_nz = np.full(N_STORES, -1, dtype=np.int32)
    for o in range(1, cutoff + 1):
        d = o - 1
        hit = (r[d] > 0.0) & (op[d] > 0.5)
        last_nz[hit] = d
        ds_val = np.where(last_nz >= 0, o - 1 - last_nz, o)
        ds_nz[o] = np.log1p(np.clip(ds_val, 0, None)).astype(np.float32)

    return {
        "y": y_log_f[:cutoff].astype(np.float32),
        "cs_y": cs_y,
        "m7": m7, "s7": s7, "z7": z7,
        "m14": m14, "s14": s14, "z14": z14,
        "m28": m28, "s28": s28, "z28": z28,
        "med28": med28,
        "m63": m63, "s63": s63, "z63": z63,
        "zr91": zr91,
        "ds_nz": ds_nz,
        "fm": fm,
        "fm_m7": fm_m7,
    }


def _build_direct_matrix(
    fcache: dict[str, np.ndarray],
    origins: np.ndarray,
    h_lo: int,
    h_hi: int,
    include_yoy: bool,
    pf: np.ndarray,
    basket: np.ndarray,
    exog: np.ndarray,
    store_meta: np.ndarray,
    op_mask: np.ndarray | None,
    y_target: np.ndarray | None,
    max_t_excl: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build flattened `(N, F)` matrix for `(o, h)` pairs with `o in origins`, `h in [h_lo..h_hi]`, `o+h < max_t_excl`."""
    F = _n_features(include_yoy)
    y_hist = fcache["y"]
    cs_y = fcache["cs_y"]
    fm = fcache["fm"]

    # Build (o, h) pair arrays strictly honoring o + h < max_t_excl
    os_list, hs_list = [], []
    for h in range(h_lo, h_hi + 1):
        om = origins[origins + h < max_t_excl]
        if len(om) == 0:
            continue
        os_list.append(om)
        hs_list.append(np.full(len(om), h, dtype=np.int32))
    if not os_list:
        return (
            np.empty((0, F), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
        )
    o_all = np.concatenate(os_list)
    h_all = np.concatenate(hs_list)
    t_all = o_all + h_all
    P = len(o_all)

    X = np.empty((P, N_STORES, F), dtype=np.float32)
    col = 0

    # 1. Origin sales lags strictly < o (10)
    for lag in ORIG_LAGS:
        X[:, :, col] = y_hist[o_all - lag]; col += 1

    # 2. Rolling stats strictly < o (15)
    m7 = fcache["m7"][o_all]
    m14 = fcache["m14"][o_all]
    m28 = fcache["m28"][o_all]
    m63 = fcache["m63"][o_all]
    X[:, :, col] = m7; col += 1
    X[:, :, col] = fcache["s7"][o_all]; col += 1
    X[:, :, col] = fcache["z7"][o_all]; col += 1
    X[:, :, col] = m14; col += 1
    X[:, :, col] = fcache["s14"][o_all]; col += 1
    X[:, :, col] = fcache["z14"][o_all]; col += 1
    X[:, :, col] = m28; col += 1
    X[:, :, col] = fcache["s28"][o_all]; col += 1
    X[:, :, col] = fcache["z28"][o_all]; col += 1
    X[:, :, col] = fcache["med28"][o_all]; col += 1
    X[:, :, col] = m63; col += 1
    X[:, :, col] = fcache["s63"][o_all]; col += 1
    X[:, :, col] = fcache["z63"][o_all]; col += 1
    X[:, :, col] = m7 - m28; col += 1
    X[:, :, col] = m14 - m63; col += 1

    # 3. Target-DOW-matched lags strictly < o (7)
    k = (h_all // 7) + 1
    td1 = t_all - 7 * k  # guaranteed in [o-7, o-1]
    td2 = td1 - 7
    td3 = td1 - 14
    td4 = td1 - 21
    yd1 = y_hist[td1]
    yd2 = y_hist[td2]
    yd3 = y_hist[td3]
    yd4 = y_hist[td4]
    d4_mean = (yd1 + yd2 + yd3 + yd4) * 0.25
    d4_var = ((yd1 - d4_mean) ** 2 + (yd2 - d4_mean) ** 2 + (yd3 - d4_mean) ** 2 + (yd4 - d4_mean) ** 2) * 0.25
    X[:, :, col] = yd1; col += 1
    X[:, :, col] = yd2; col += 1
    X[:, :, col] = yd3; col += 1
    X[:, :, col] = yd4; col += 1
    X[:, :, col] = d4_mean; col += 1
    X[:, :, col] = np.sqrt(d4_var); col += 1
    X[:, :, col] = yd1 - yd2; col += 1

    # 4. Family chain open mean strictly < o (3)
    X[:, :, col] = fm[o_all - 1][:, None]; col += 1
    X[:, :, col] = fcache["fm_m7"][o_all][:, None]; col += 1
    X[:, :, col] = fm[td1][:, None]; col += 1

    # 5. Recency/zero rate strictly < o (2)
    X[:, :, col] = fcache["zr91"][o_all]; col += 1
    X[:, :, col] = fcache["ds_nz"][o_all]; col += 1

    # 6. YoY lags (4, long window only)
    if include_yoy:
        X[:, :, col] = y_hist[t_all - 364]; col += 1
        X[:, :, col] = y_hist[t_all - 365]; col += 1
        X[:, :, col] = y_hist[t_all - 371]; col += 1
        X[:, :, col] = ((cs_y[t_all - 361] - cs_y[t_all - 368]) / 7.0).astype(np.float32); col += 1

    # 7. Known target features at t = o + h (1 + 10 + 20 + 21 + 5 = 57)
    X[:, :, col] = (h_all + 1).astype(np.float32)[:, None]; col += 1
    X[:, :, col : col + 10] = pf[t_all]; col += 10
    X[:, :, col : col + 20] = basket[t_all]; col += 20
    X[:, :, col : col + 21] = exog[t_all]; col += 21
    X[:, :, col : col + 5] = store_meta[None, :, :]; col += 5
    assert col == F, f"Feature dim mismatch: {col} != {F}"

    if op_mask is None or y_target is None:
        t_grid = np.broadcast_to(t_all[:, None], (P, N_STORES))
        return X.reshape(P * N_STORES, F), np.empty(0, dtype=np.float32), t_grid.reshape(P * N_STORES).astype(np.int32)

    valid = op_mask[t_all]
    t_grid = np.broadcast_to(t_all[:, None], (P, N_STORES))
    return X[valid], y_target[t_all][valid].astype(np.float32), t_grid[valid].astype(np.int32)


def _to_cat_df(X: np.ndarray, n_num: int) -> tuple[pd.DataFrame, list[str]]:
    cat_cols = [f"c{j}" for j in range(CAT_DIM)]
    cols = [f"n{i}" for i in range(n_num)]
    df = pd.DataFrame(X[:, :n_num], columns=cols)
    for j, cname in enumerate(cat_cols):
        df[cname] = np.nan_to_num(X[:, n_num + j], nan=-1.0).astype(np.int32)
    return df, cat_cols


def _fit_predict_bucket_window(
    model_type: str,
    X_itr: np.ndarray, y_itr: np.ndarray, w_itr: np.ndarray,
    X_ivl: np.ndarray, y_ivl: np.ndarray,
    X_full: np.ndarray, y_full: np.ndarray, w_full: np.ndarray,
    X_ev: np.ndarray,
    hist_cap: float,
    seed: int,
    n_jobs: int = -1,
) -> np.ndarray:
    n_f = X_full.shape[1]
    n_num = n_f - CAT_DIM
    cat_idx = list(range(n_num, n_f))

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
            "colsample_bytree": 0.65,
            "reg_alpha": 2.0,
            "reg_lambda": 12.0,
            "force_col_wise": True,
            "n_jobs": n_jobs,
            "verbose": -1,
            "seed": seed,
        }
        d_itr = lgb.Dataset(X_itr, label=y_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
        d_ivl = lgb.Dataset(X_ivl, label=y_ivl, reference=d_itr, categorical_feature=cat_idx, free_raw_data=True)
        mes = lgb.train(
            p, d_itr, num_boost_round=650, valid_sets=[d_ivl],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        best_it = int(np.clip(round((mes.best_iteration or 120) * 1.06), 40, 650))
        del mes, d_itr, d_ivl

        d_full = lgb.Dataset(X_full, label=y_full, weight=w_full, categorical_feature=cat_idx, free_raw_data=True)
        mdl = lgb.train(p, d_full, num_boost_round=best_it)
        pr = np.clip(np.asarray(mdl.predict(X_ev), dtype=np.float32), 0.0, hist_cap)
        del mdl, d_full
        return pr

    # CatBoost-GPU
    df_itr, cat_cols = _to_cat_df(X_itr, n_num)
    df_ivl, _ = _to_cat_df(X_ivl, n_num)
    p_itr = Pool(df_itr, label=y_itr, weight=w_itr, cat_features=cat_cols)
    p_ivl = Pool(df_ivl, label=y_ivl, cat_features=cat_cols)
    mes = CatBoostRegressor(
        loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
        iterations=900, learning_rate=0.045, depth=6, l2_leaf_reg=15.0,
        border_count=128, random_seed=seed, early_stopping_rounds=50, verbose=False,
    )
    mes.fit(p_itr, eval_set=p_ivl, use_best_model=True)
    best_it = int(np.clip(round((mes.get_best_iteration() or 180) * 1.06), 60, 900))
    del mes, p_itr, p_ivl, df_itr, df_ivl

    df_full, _ = _to_cat_df(X_full, n_num)
    df_ev, _ = _to_cat_df(X_ev, n_num)
    p_full = Pool(df_full, label=y_full, weight=w_full, cat_features=cat_cols)
    p_ev = Pool(df_ev, cat_features=cat_cols)
    mdl = CatBoostRegressor(
        loss_function="RMSE", task_type="GPU",
        iterations=best_it, learning_rate=0.045, depth=6, l2_leaf_reg=15.0,
        border_count=128, random_seed=seed, verbose=False,
    )
    mdl.fit(p_full)
    pr = np.clip(np.asarray(mdl.predict(p_ev), dtype=np.float32), 0.0, hist_cap)
    del mdl, p_full, p_ev, df_full, df_ev
    return pr


def _predict_fold(
    panel: PanelV11,
    model_type: str,
    windows: str,
    cutoff: int,
    promos_fold: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    store_meta: np.ndarray,
    seeds: int = 1,
    n_jobs: int = -1,
) -> np.ndarray:
    T_end = cutoff + HORIZON
    pte = compute_payday_clock_tx_te(panel, cutoff=cutoff)[:T_end]
    exog = _build_static_day_store(panel, cal_v12, hol_v12, pte, cutoff, T_end)
    basket = compute_causal_basket_promos(panel, promos_fold, cutoff=cutoff)
    lpromos = np.log1p(np.clip(promos_fold[:T_end], 0.0, None)).astype(np.float32)

    op_train = panel.opened[:cutoff] & (~panel.is_quake_acute[:cutoff, None])
    win_list = ("long", "recent") if windows == "dual" else ("long",)
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    o_val = cutoff - HORIZON
    o_val_arr = np.array([o_val], dtype=np.int32)
    o_ev_arr = np.array([cutoff], dtype=np.int32)

    for fi in range(N_FAMILIES):
        pf = _build_promo_family(lpromos[:, :, fi], T_end)
        y_f = panel.log_sales[:cutoff, :, fi]
        r_f = panel.raw_sales[:cutoff, :, fi]
        hist_cap = float(min(18.0, float(np.max(y_f)) + 1.5))
        fcache = _precompute_family_origin_cache(y_f, r_f, panel.opened, cutoff)

        pred_f = np.zeros((HORIZON, N_STORES), dtype=np.float32)
        for bi, (bname, h_lo, h_hi) in enumerate(BUCKETS):
            b_len = h_hi - h_lo + 1
            b_preds = []
            for wi, win in enumerate(win_list):
                include_yoy = win == "long"
                o_full = _sample_origins(win, cutoff, cutoff, h_lo)
                if len(o_full) < 40:
                    continue
                # Strict non-overlapping inner train origins: every target t <= o + h_hi < cutoff - HORIZON
                o_itr = o_full[o_full + h_hi < o_val]
                if len(o_itr) < 30:
                    o_itr = o_full[o_full < o_val]

                X_itr, y_itr, t_itr = _build_direct_matrix(
                    fcache, o_itr, h_lo, h_hi, include_yoy, pf, basket, exog, store_meta, op_train, y_f, o_val
                )
                X_ivl, y_ivl, _ = _build_direct_matrix(
                    fcache, o_val_arr, h_lo, h_hi, include_yoy, pf, basket, exog, store_meta, op_train, y_f, cutoff
                )
                X_full, y_full, t_full = _build_direct_matrix(
                    fcache, o_full, h_lo, h_hi, include_yoy, pf, basket, exog, store_meta, op_train, y_f, cutoff
                )
                X_ev, _, _ = _build_direct_matrix(
                    fcache, o_ev_arr, h_lo, h_hi, include_yoy, pf, basket, exog, store_meta, None, None, T_end
                )
                if len(X_itr) < 50 or len(X_ivl) < 20 or len(X_full) < 50:
                    continue

                w_itr = anniversary_weights(o_val - 1, t_itr).astype(np.float32)
                w_full = anniversary_weights(cutoff - 1, t_full).astype(np.float32)
                seed_preds = []
                for si in range(seeds):
                    pr = _fit_predict_bucket_window(
                        model_type, X_itr, y_itr, w_itr, X_ivl, y_ivl, X_full, y_full, w_full, X_ev,
                        hist_cap=hist_cap, seed=2020 + fi * 17 + bi * 101 + wi * 313 + si * 701, n_jobs=n_jobs,
                    )
                    seed_preds.append(pr.reshape(b_len, N_STORES))
                b_preds.append(np.mean(seed_preds, axis=0).astype(np.float32))
                del X_itr, y_itr, w_itr, X_ivl, y_ivl, X_full, y_full, w_full, X_ev

            if b_preds:
                pred_f[h_lo : h_hi + 1] = np.mean(b_preds, axis=0).astype(np.float32)

        # Causal zero_fc_window=21 guard
        z21 = panel.raw_sales[max(0, cutoff - 21) : cutoff, :, fi].sum(axis=0) == 0.0
        no_p = pf[cutoff:T_end, :, 0] <= 0.0
        pred_f[no_p & z21[None, :]] = 0.0
        out[:, :, fi] = np.clip(np.nan_to_num(pred_f, nan=0.0, posinf=18.0, neginf=0.0), 0.0, 18.0)

        if (fi + 1) % 11 == 0 or (fi + 1) == N_FAMILIES:
            print(f"    [{model_type}] family {fi + 1:2d}/{N_FAMILIES} done", flush=True)
            gc.collect()
    return out


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, store_meta: np.ndarray) -> None:
    rng = np.random.default_rng(2001)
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
            basket = compute_causal_basket_promos(pan, pr, cutoff=o)
            lp = np.log1p(np.clip(pr[:T_end], 0.0, None)).astype(np.float32)
            op_tr = pan.opened[:o] & (~pan.is_quake_acute[:o, None])
            res = []
            for fi in fams:
                pf = _build_promo_family(lp[:, :, fi], T_end)
                yf = pan.log_sales[:o, :, fi]
                rf = pan.raw_sales[:o, :, fi]
                fcache = _precompute_family_origin_cache(yf, rf, pan.opened, o)
                for _, h_lo, h_hi in BUCKETS:
                    for win in ("long", "recent"):
                        inc_yoy = win == "long"
                        o_full = _sample_origins(win, o, o, h_lo)
                        X_tr, y_tr, _ = _build_direct_matrix(
                            fcache, o_full, h_lo, h_hi, inc_yoy, pf, basket, exog, store_meta, op_tr, yf, o
                        )
                        X_ev, _, _ = _build_direct_matrix(
                            fcache, np.array([o], dtype=np.int32), h_lo, h_hi, inc_yoy, pf, basket, exog, store_meta, None, None, T_end
                        )
                        res.extend([X_tr, y_tr, X_ev])
            return res

        m1 = _mats(panel, pr_orig)
        m2 = _mats(pan_p, pr_pert)
        d = max(float(np.max(np.abs(a - b))) for a, b in zip(m1, m2))
        assert d == 0.0, f"LEAKAGE in pf_direct_v20 at {label} (o={o}): max_abs_diff={d}"
        assert all(np.isfinite(a).all() for a in m1)
        print(f"[self-test] pf_direct_v20 {label:10s} (o={o}): max_abs_diff={d:.1f} (fams={fams}, 4 buckets x 2 wins)", flush=True)
    print("[pf_direct_v20] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def _print_f4_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v19_f4 = np.load(V19_DIR / "oof_ensemble_v19.npy")[3]
    pf19_f4 = np.load(V19_DIR / "pf_lgb_ar_v19.npz", allow_pickle=True)["oof"][3]
    err = pred - yt
    sq = err ** 2
    sq_ar = (pf19_f4 - yt) ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
    z_m = yraw == 0.0
    z_mse = float(sq[z_m].sum() / (sq.sum() + 1e-12))
    corr32 = float(np.corrcoef(err[:, :, m32].ravel(), (v19_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
    h1_3 = float(np.sqrt(np.mean(sq[:3])))
    h4_8 = float(np.sqrt(np.mean(sq[3:8])))
    h9_16 = float(np.sqrt(np.mean(sq[8:])))
    h9_16_ar = float(np.sqrt(np.mean(sq_ar[8:])))
    w3 = ["LINGERIE", "GROCERY II", "CELEBRATION", "BEAUTY", "LADIESWEAR"]
    w3_str = " ".join(f"{k[:4]}={np.sqrt(np.mean(sq[:, :, panel.family_to_idx[k]])):.4f}" for k in w3)
    print(
        f"[smoke-test] {name} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} | F4_32f={r_32:.5f} | corr32_vs_v19={corr32:.4f} | z_mse={z_mse:.4f} | "
        f"bias={err.mean():+.4f} | 32f_bias={err[:, :, m32].mean():+.4f}\n"
        f"  H: 1-3={h1_3:.5f} 4-8={h4_8:.5f} 9-16={h9_16:.5f} (pf_lgb_ar_v19 H9-16={h9_16_ar:.5f})\n"
        f"  Slices: {w3_str}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lgb", "cat"], default="lgb")
    parser.add_argument("--windows", choices=["dual", "single"], default="dual")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--n-jobs", type=int, default=-1)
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
    V20_DIR.mkdir(parents=True, exist_ok=True)
    name = f"pf_{args.model}_direct_v20"
    print(f"[{name}] Starting (windows={args.windows}, seeds={args.seeds}, 4 buckets x 33 families)", flush=True)

    if args.smoke_test:
        fs4 = FOLDS_V11[3]
        pr4 = load_promos_v12(panel, "F4")
        p4 = _predict_fold(panel, args.model, args.windows, fs4.cutoff, pr4, cal_v12, hol_v12, store_meta, seeds=args.seeds, n_jobs=args.n_jobs)
        _print_f4_diag(p4, panel, name, time.time() - t0)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V20_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            tf = time.time()
            pr = load_promos_v12(panel, fs.name)
            pred = _predict_fold(panel, args.model, args.windows, fs.cutoff, pr, cal_v12, hol_v12, store_meta, seeds=args.seeds, n_jobs=args.n_jobs)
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
    v19 = np.load(V19_DIR / "oof_ensemble_v19.npy")
    c32 = float(
        np.corrcoef(
            (oof[:4][..., m32] - y_log[:4][..., m32]).ravel(),
            (v19[:4][..., m32] - y_log[:4][..., m32]).ravel(),
        )[0, 1]
    )
    print(f"  corr32({name}, v19) = {c32:.4f}", flush=True)
    save_model_preds(
        name,
        oof,
        test,
        {
            "family": name,
            "windows": args.windows,
            "seeds": args.seeds,
            "buckets": [list(b) for b in BUCKETS],
            "basket_features_dim": 20,
            "zero_fc_window": 21,
            "inner_es_days": HORIZON,
            "corr32_vs_v19": c32,
            "metrics": m,
        },
        out_dir=V20_DIR,
    )
    for p in V20_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[{name}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
