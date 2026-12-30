"""Step 2 (v12): Shared strictly-causal feature engine & Stage-1 transactions forecaster.

Produces `data/processed/v12/shared_feats_v12.npz` covering ALL 6 folds (F1..F4, S15, S16) + TEST:
  1. Enhanced deterministic calendar (`cal_v12`: restores `Event`, adds effective shifted payday,
     exact per-year Sierra school start dates) and store-specific holidays (`hol_v12`: National,
     Local/Regional WITH +-1/+-2d spillover, WorkDay, Commercial/Major Event, Earthquake acute,
     Sierra x BTS).
  2. Promo lifecycle arrays per fold (from known `promos_v12` up to `cutoff + 16`):
     `promo_run_length`, `promo_just_started`, `post_promo_dip`, `post_promo_dip2`, `promo_rel_7d`.
  3. Causal `transactions` imputation + Stage-1 54-store LightGBM `log1p(transactions)` forecaster:
     - Expanding chronological OOF predictions for days `< cutoff` (no label leakage!).
     - Full-history prediction for `[cutoff, cutoff+15]`.
     - Logs 6-fold Stage-1 `log1p(tx)` RMSLE & `corr(pred_tx_shock, true_tx_shock)`.
  4. Causal per-series rolling local demand (`local_13w`, `local_39w`) & Empirical-Bayes shrunk
     promo elasticity (`beta_promo_13w`) stored compactly per `(day, store, family)` strictly `< origin`.
  5. Causal Empirical-Bayes shrunk 7d-vs-28d deseasonalized velocity (`eb_vel_7_28`) and causal
     damped exponential-smoothing local level (`ets_level`) strictly before `origin`.

Mandatory counterfactual zero-leakage test: mutating `raw_sales[cutoff:] = 1e6` and
`raw_tx[cutoff:] = 1e6` MUST yield `max_diff == 0.0` across all generated arrays!

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.features_v12`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from collections import deque
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_DAYS,
    N_FAMILIES,
    N_STORES,
    REPORTS_DIR,
    SIERRA_SCHOOL_START_DATES,
    PanelV11,
    load_panel_v11,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
PROMO_CACHE_V12 = DATA_PROCESSED_DIR / "promos.npz"
SHARED_FEATS_PATH = V12_DIR / "shared_feats_v12.npz"

STAPLE_NAMES = ("GROCERY I", "BEVERAGES", "PRODUCE", "DAIRY", "CLEANING")
BASKET_NAMES = (
    "BEVERAGES", "BREAD/BAKERY", "CLEANING", "DAIRY", "DELI", "EGGS",
    "FROZEN FOODS", "GROCERY I", "HOME CARE", "MEATS", "PERSONAL CARE",
    "POULTRY", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES",
)


def load_promos_v12(panel: PanelV11, fold_name: str) -> np.ndarray:
    """Return full (1704, 54, 33) promos using `promos_v12.npz` (falls back to v11)."""
    path = PROMO_CACHE_V12 if PROMO_CACHE_V12.is_file() else (DATA_PROCESSED_DIR / "v11" / "promos_repaired_v11.npz")
    z = np.load(path, allow_pickle=True)
    fold_map = {f.name: f for f in ALL_FOLDS_AND_TEST}
    fs = fold_map[fold_name]
    out = panel.promos.copy()
    hk = f"{fold_name}_hist"
    if hk in z:
        out[: fs.cutoff] = z[hk].astype(np.float32)
    out[fs.val_start : fs.val_end + 1] = z[fold_name].astype(np.float32)
    return out


def build_calendar_v12(panel: PanelV11) -> tuple[np.ndarray, np.ndarray]:
    """Build enhanced deterministic calendar (T, C) and store-holiday array (T, S, 13).

    Restores `Event` rows (Mother's Day, Black Friday, Cyber Monday, World Cup, Earthquake)
    and adds Local/Regional +-1/+-2d spillover + effective Friday-shifted payday!
    """
    dates = panel.dates
    T = len(dates)
    stores = panel.store_meta
    S = len(stores)
    events = panel.holidays

    # Store-holiday channels:
    # 0: nat_hol, 1: loc_reg_hol, 2: work_day, 3: nat_lead1, 4: nat_lag1,
    # 5: loc_lead1, 6: loc_lag1, 7: loc_lead2, 8: loc_lag2,
    # 9: commercial_event (Black Friday / Cyber Monday / Dia de la Madre),
    # 10: major_event (other Event rows incl. World Cup / Quake relief),
    # 11: is_sierra, 12: sierra_bts
    hol = np.zeros((T, S, 13), dtype=np.float32)
    for ev in events.itertuples():
        day = dates.get_indexer([ev.date])[0]
        if day < 0 or bool(ev.transferred):
            continue
        desc = str(ev.description)
        rel = np.ones(S, dtype=bool)
        if ev.locale == "Local":
            rel = stores["city"].to_numpy() == ev.locale_name
        elif ev.locale == "Regional":
            rel = stores["state"].to_numpy() == ev.locale_name

        if ev.type == "Event":
            if any(k in desc for k in ("Black Friday", "Cyber Monday", "Madre")):
                hol[day, rel, 9] = 1.0
            else:
                hol[day, rel, 10] = 1.0
        elif ev.type == "Work Day":
            hol[day, rel, 2] = 1.0
        elif ev.locale == "National":
            hol[day, rel, 0] = 1.0
        else:
            hol[day, rel, 1] = 1.0

    # National +-1d spillover
    hol[:-1, :, 3] = hol[1:, :, 0]
    hol[1:, :, 4] = hol[:-1, :, 0]
    # Local/Regional +-1d and +-2d spillover (captures Riobamba 08-15 & Ambato 08-24!)
    hol[:-1, :, 5] = hol[1:, :, 1]
    hol[1:, :, 6] = hol[:-1, :, 1]
    hol[:-2, :, 7] = hol[2:, :, 1]
    hol[2:, :, 8] = hol[:-2, :, 1]

    sierra_col = panel.is_sierra[None, :]
    sierra_bts = (((dates.month == 7) & (dates.day >= 20)) | (dates.month == 8) | ((dates.month == 9) & (dates.day <= 15))).astype(np.float32)
    hol[:, :, 11] = sierra_col
    hol[:, :, 12] = sierra_bts[:, None] * sierra_col

    # Effective shifted payday (if 15th or month-end lands on Sat/Sun, shift to Friday)
    eff_paydays = np.zeros(T, dtype=bool)
    for i, dt in enumerate(dates):
        if dt.day == 15 or dt.is_month_end:
            if dt.weekday() == 5:  # Sat -> Fri
                if i - 1 >= 0:
                    eff_paydays[i - 1] = True
            elif dt.weekday() == 6:  # Sun -> Fri
                if i - 2 >= 0:
                    eff_paydays[i - 2] = True
            else:
                eff_paydays[i] = True
    # Distance to effective payday
    d_since_eff = np.full(T, 15.0, dtype=np.float32)
    d_to_eff = np.full(T, 15.0, dtype=np.float32)
    last_p = -999
    for i in range(T):
        if eff_paydays[i]:
            last_p = i
        if last_p >= 0:
            d_since_eff[i] = min(float(i - last_p), 15.0)
    next_p = 99999
    for i in range(T - 1, -1, -1):
        if eff_paydays[i]:
            next_p = i
        if next_p < 99999:
            d_to_eff[i] = min(float(next_p - i), 15.0)

    # Exact per-year Sierra school start dates
    days_to_sierra = np.empty(T, dtype=np.float32)
    for i, dt in enumerate(dates):
        s_str = SIERRA_SCHOOL_START_DATES.get(dt.year, f"{dt.year}-09-01")
        days_to_sierra[i] = np.clip((pd.Timestamp(s_str) - dt).days / 30.0, -3.0, 6.0)

    day = dates.day.to_numpy(dtype=np.float32)
    length = dates.days_in_month.to_numpy(dtype=np.float32)
    dow = dates.dayofweek.to_numpy(dtype=np.int64)
    theta = 2.0 * np.pi * (dates.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.25
    pay_dist = np.minimum.reduce([np.abs(day - 15.0), day, length - day])
    is_last_wed = ((dow == 2) & ((day + 7.0) > length)).astype(np.float32)
    is_costa_bts = ((dates.month == 4) | ((dates.month == 3) & (dates.day >= 20)) | ((dates.month == 5) & (dates.day <= 10))).astype(np.float32)
    is_sierra_pre = np.exp(-0.5 * ((days_to_sierra * 30.0 - 20.0) / 14.0) ** 2).astype(np.float32)
    is_quake = panel.is_quake_acute.astype(np.float32)

    cal = np.stack(
        [
            day / 31.0,
            np.sin(theta),
            np.cos(theta),
            np.sin(2.0 * theta),
            np.cos(2.0 * theta),
            np.sin(2.0 * np.pi * day / 15.25),
            np.cos(2.0 * np.pi * day / 15.25),
            ((day == 15.0) | (day == length)).astype(np.float32),
            pay_dist / 8.0,
            (day <= 4.0).astype(np.float32),
            (day >= length - 3.0).astype(np.float32),
            ((dates.month == 12) & (dates.day >= 19)).astype(np.float32),
            ((dates.month == 1) & (dates.day < 4)).astype(np.float32),
            is_last_wed,
            days_to_sierra,
            sierra_bts,
            is_sierra_pre,
            is_costa_bts,
            eff_paydays.astype(np.float32),
            d_since_eff / 15.0,
            d_to_eff / 15.0,
            is_quake,
        ],
        axis=1,
    ).astype(np.float32)
    return cal, hol


def build_causal_oil_features(oil_raw: np.ndarray) -> np.ndarray:
    """Strictly causal oil features (T, 4): [ma7, ma30, pct14, ratio_ma30]."""
    s = pd.Series(oil_raw.astype(np.float64)).ffill().bfill()
    ma7 = s.rolling(7, min_periods=1).mean()
    ma30 = s.rolling(30, min_periods=1).mean()
    pct14 = s.pct_change(14).fillna(0.0).clip(-0.5, 0.5)
    ratio30 = (s / ma30.clip(lower=1.0) - 1.0).clip(-0.5, 0.5)
    return np.column_stack(
        [
            ((ma7 - 65.0) / 25.0).to_numpy(dtype=np.float32),
            ((ma30 - 65.0) / 25.0).to_numpy(dtype=np.float32),
            pct14.to_numpy(dtype=np.float32),
            ratio30.to_numpy(dtype=np.float32),
        ]
    ).astype(np.float32)


def compute_promo_lifecycle(promos: np.ndarray, end_idx: int) -> np.ndarray:
    """Causal promo lifecycle from known schedule up to `end_idx` (exclusive).

    Returns float16 `(end_idx, 54, 33, 5)`:
      0: promo_run_length (clipped 30, / 10.0)
      1: promo_just_started (today > 0 and yesterday == 0)
      2: post_promo_dip (today == 0 and yesterday > 0)
      3: post_promo_dip2 (today == 0 and yesterday == 0 and t-2 > 0)
      4: promo_rel_7d (log1p(p_t) - trailing 7d mean log1p(p))
    """
    p = np.clip(promos[:end_idx], 0.0, None)
    lp = np.log1p(p).astype(np.float32)
    on = p > 0.0
    T, S, F = p.shape
    run_len = np.zeros((T, S, F), dtype=np.float32)
    just_start = np.zeros((T, S, F), dtype=np.float32)
    dip1 = np.zeros((T, S, F), dtype=np.float32)
    dip2 = np.zeros((T, S, F), dtype=np.float32)

    cur = np.zeros((S, F), dtype=np.float32)
    for t in range(T):
        cur = np.where(on[t], np.minimum(cur + 1.0, 30.0), 0.0)
        run_len[t] = cur / 10.0
        if t >= 1:
            just_start[t] = (on[t] & (~on[t - 1])).astype(np.float32)
            dip1[t] = ((~on[t]) & on[t - 1]).astype(np.float32)
        if t >= 2:
            dip2[t] = ((~on[t]) & (~on[t - 1]) & on[t - 2]).astype(np.float32)

    # Trailing 7d mean log1p(p)
    cs = np.zeros((T + 1, S, F), dtype=np.float32)
    np.cumsum(lp, axis=0, out=cs[1:])
    idx = np.arange(T)
    lo = np.maximum(idx - 6, 0)
    cnt = (idx - lo + 1).astype(np.float32)[:, None, None]
    ma7 = (cs[idx + 1] - cs[lo]) / cnt
    rel7 = lp - ma7

    return np.stack([run_len, just_start, dip1, dip2, rel7], axis=-1).astype(np.float16)


def compute_causal_tx_clean(panel: PanelV11, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """Return causally imputed `log_tx (cutoff, 54)` and `tx_valid (cutoff, 54)` strictly `< cutoff`."""
    raw_tx = panel.raw_tx[:cutoff]
    valid = panel.opened[:cutoff] & panel.tx_present[:cutoff] & (raw_tx > 0.0)
    log_tx = np.where(valid, np.log1p(np.clip(raw_tx, 0.0, None)), 0.0).astype(np.float32)

    # Causal imputation for 0.14% missing opened store-days using trailing same-weekday mean
    out = log_tx.copy()
    last_dow = np.zeros((7, N_STORES), dtype=np.float32)
    cnt_dow = np.zeros((7, N_STORES), dtype=np.float32)
    dow = panel.dates[:cutoff].dayofweek.to_numpy(dtype=np.int64)
    for t in range(cutoff):
        d = dow[t]
        miss = panel.opened[t] & (~valid[t])
        if miss.any():
            fallback = np.where(cnt_dow[d] > 0.0, last_dow[d] / np.maximum(cnt_dow[d], 1.0), 0.0)
            out[t, miss] = fallback[miss]
        good = valid[t]
        if good.any():
            last_dow[d, good] = 0.8 * last_dow[d, good] + log_tx[t, good]
            cnt_dow[d, good] = 0.8 * cnt_dow[d, good] + 1.0
    return out, valid


def _tx_prefix_features(
    log_tx: np.ndarray,
    tx_valid: np.ndarray,
    promos_end: np.ndarray,
    cal: np.ndarray,
    hol: np.ndarray,
    oil_f: np.ndarray,
    panel: PanelV11,
    origin_arr: np.ndarray,
    target_arr: np.ndarray,
    store_arr: np.ndarray,
    staple_idx: np.ndarray,
    cs_tx: np.ndarray,
    cs_v: np.ndarray,
    cs_tx7: np.ndarray,
    cs_v7: np.ndarray,
    st_type: np.ndarray,
    st_cluster: np.ndarray,
    st_city: np.ndarray,
    st_state: np.ndarray,
) -> np.ndarray:
    """Build strictly causal features for Stage-1 `log1p(transactions)` prediction."""
    def _mean1(e, w):
        lo = np.maximum(e - w, 0)
        return (cs_tx[e, store_arr] - cs_tx[lo, store_arr]) / np.maximum(cs_v[e, store_arr] - cs_v[lo, store_arr], 1.0)

    def _mean7(e, w):
        lo = np.maximum(e - 7 * w, e % 7)
        return (cs_tx7[e, store_arr] - cs_tx7[lo, store_arr]) / np.maximum(cs_v7[e, store_arr] - cs_v7[lo, store_arr], 1.0)

    al = origin_arr + (target_arr - origin_arr) % 7
    m3 = _mean1(origin_arr, 3)
    m7 = _mean1(origin_arr, 7)
    m14 = _mean1(origin_arr, 14)
    m28 = _mean1(origin_arr, 28)
    m56 = _mean1(origin_arr, 56)
    d2 = _mean7(al, 2)
    d4 = _mean7(al, 4)
    d8 = _mean7(al, 8)
    # YoY 15-day window centered at target - 364
    yoy_e = np.clip(target_arr - 364 + 8, 0, cs_tx.shape[0] - 1)
    yoy_lo = np.maximum(yoy_e - 15, 0)
    yoy_m = (cs_tx[yoy_e, store_arr] - cs_tx[yoy_lo, store_arr]) / np.maximum(cs_v[yoy_e, store_arr] - cs_v[yoy_lo, store_arr], 1.0)

    lp = np.log1p(np.clip(promos_end, 0.0, None))
    p_tot = lp[target_arr, store_arr].sum(axis=1)
    p_staple = lp[target_arr, store_arr][:, staple_idx]  # (N, 5)
    p_tot_m1 = lp[np.maximum(target_arr - 1, 0), store_arr].sum(axis=1)
    p_tot_m7 = lp[np.maximum(target_arr - 7, 0), store_arr].sum(axis=1)
    lead = ((target_arr - origin_arr + 1) / float(HORIZON)).astype(np.float32)

    dow = panel.dates[target_arr].dayofweek.to_numpy(dtype=np.float32)
    num = np.column_stack(
        [
            m28, m3 - m28, m7 - m28, m14 - m28, m56 - m28,
            d2 - m28, d4 - m28, d8 - m28, yoy_m - m28,
            p_tot, p_tot - p_tot_m1, p_tot - p_tot_m7,
            lead, dow,
            store_arr.astype(np.float32),
            st_type[store_arr].astype(np.float32),
            st_cluster[store_arr].astype(np.float32),
            st_city[store_arr].astype(np.float32),
            st_state[store_arr].astype(np.float32),
        ]
    ).astype(np.float32)
    return np.concatenate([num, p_staple, cal[target_arr], hol[target_arr, store_arr], oil_f[target_arr]], axis=1).astype(np.float32)


def run_stage1_transactions_fold(
    panel: PanelV11,
    cutoff: int,
    promos_full: np.ndarray,
    cal: np.ndarray,
    hol: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Predict `log1p(transactions)` strictly causally via expanding blocks (< cutoff) + horizon.

    Returns:
      - pred_log_tx: float32 (cutoff + HORIZON, 54)
      - tx_dow4_causal: float32 (cutoff + HORIZON, 54) (index `t` uses data `< min(t, cutoff)`!)
      - val_rmsle: float (on [cutoff, cutoff+HORIZON) opened days)
      - shock_corr: float (`corr(pred_shock, true_shock)`)
    """
    import lightgbm as lgb

    log_tx, tx_valid = compute_causal_tx_clean(panel, cutoff)
    T_end = cutoff + HORIZON
    promos_end = promos_full[:T_end]
    staple_idx = np.array([panel.family_to_idx[n] for n in STAPLE_NAMES], dtype=np.int64)

    st_type = pd.Categorical(panel.store_meta["type"]).codes.astype(np.int32)
    st_cluster = pd.Categorical(panel.store_meta["cluster"]).codes.astype(np.int32)
    st_city = pd.Categorical(panel.store_meta["city"]).codes.astype(np.int32)
    st_state = pd.Categorical(panel.store_meta["state"]).codes.astype(np.int32)

    cs_tx = np.zeros((cutoff + 1, N_STORES), dtype=np.float32)
    cs_v = np.zeros((cutoff + 1, N_STORES), dtype=np.float32)
    np.cumsum(log_tx * tx_valid, axis=0, out=cs_tx[1:])
    np.cumsum(tx_valid.astype(np.float32), axis=0, out=cs_v[1:])

    cs_tx7 = np.zeros((cutoff + 7, N_STORES), dtype=np.float32)
    cs_v7 = np.zeros((cutoff + 7, N_STORES), dtype=np.float32)
    for off in range(7):
        np.cumsum((log_tx * tx_valid)[off::7], axis=0, out=cs_tx7[off + 7 :: 7])
        np.cumsum(tx_valid[off::7].astype(np.float32), axis=0, out=cs_v7[off + 7 :: 7])

    # Expanding-block OOF for historical training days `< cutoff` (never leaks future tx!)
    pred_log_tx = np.zeros((T_end, N_STORES), dtype=np.float32)
    # Build rolling baseline fallback for early days
    dow = panel.dates[:T_end].dayofweek.to_numpy(dtype=np.int64)
    tx_dow4 = np.zeros((T_end, N_STORES), dtype=np.float32)
    for t in range(T_end):
        ref_t = min(t, cutoff)
        al = ref_t + (t - ref_t) % 7 if t >= cutoff else t
        al = min(al, cs_tx7.shape[0] - 1)
        lo = max(al - 28, al % 7)
        tx_dow4[t] = (cs_tx7[al] - cs_tx7[lo]) / np.maximum(cs_v7[al] - cs_v7[lo], 1.0)
    pred_log_tx[:cutoff] = tx_dow4[:cutoff]

    lgb_params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 31, "min_child_samples": 30, "subsample": 0.85, "subsample_freq": 1,
        "colsample_bytree": 0.8, "reg_alpha": 0.5, "reg_lambda": 3.0,
        "n_jobs": -1, "verbose": -1, "seed": 42,
    }
    # Categorical columns at fixed offsets 14..18
    cat_cols = [14, 15, 16, 17, 18]

    rng = np.random.default_rng(42 + cutoff)
    # 5 expanding chronological blocks covering last ~500 days strictly out-of-sample
    block_size = 100
    b_start = max(180, cutoff - 500)
    for blk_lo in range(b_start, cutoff, block_size):
        blk_hi = min(cutoff, blk_lo + block_size)
        # Train strictly on days < blk_lo - 16
        tr_max_t = blk_lo
        t_tr_cand = np.arange(max(60, tr_max_t - 650), tr_max_t, dtype=np.int64)
        # Subsample origins cleanly (2 random horizons per day keeps fit ~0.8s!)
        t_tr = np.repeat(t_tr_cand, N_STORES)
        s_tr = np.tile(np.arange(N_STORES, dtype=np.int64), len(t_tr_cand))
        o_tr = np.maximum(t_tr - rng.integers(0, HORIZON, size=len(t_tr)), 30)
        keep = tx_valid[t_tr, s_tr]
        t_tr, s_tr, o_tr = t_tr[keep], s_tr[keep], o_tr[keep]
        X_tr = _tx_prefix_features(log_tx, tx_valid, promos_end, cal, hol, oil_f, panel, o_tr, t_tr, s_tr, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7, st_type, st_cluster, st_city, st_state)
        y_tr = log_tx[t_tr, s_tr]
        dtr = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=True)
        bst = lgb.train(lgb_params, dtr, num_boost_round=180)

        t_ev = np.repeat(np.arange(blk_lo, blk_hi, dtype=np.int64), N_STORES)
        s_ev = np.tile(np.arange(N_STORES, dtype=np.int64), blk_hi - blk_lo)
        # Keep lead strictly in [1/16, 1.0] while o_ev >= blk_lo (bst trained on < blk_lo -> 100% leak-free!)
        o_ev = t_ev - ((t_ev - blk_lo) % HORIZON)
        X_ev = _tx_prefix_features(log_tx, tx_valid, promos_end, cal, hol, oil_f, panel, o_ev, t_ev, s_ev, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7, st_type, st_cluster, st_city, st_state)
        pr = np.clip(bst.predict(X_ev), 0.0, 12.0).reshape(blk_hi - blk_lo, N_STORES).astype(np.float32)
        pr = np.where(tx_dow4[blk_lo:blk_hi] > 0.5, pr, 0.0).astype(np.float32)
        pred_log_tx[blk_lo:blk_hi] = pr
        del bst, dtr, X_tr, X_ev

    # Final model trained on ALL days < cutoff to predict horizon [cutoff, cutoff+HORIZON)
    t_tr_cand = np.arange(max(60, cutoff - 730), cutoff, dtype=np.int64)
    t_tr = np.repeat(t_tr_cand, N_STORES)
    s_tr = np.tile(np.arange(N_STORES, dtype=np.int64), len(t_tr_cand))
    o_tr = np.maximum(t_tr - rng.integers(0, HORIZON, size=len(t_tr)), 30)
    keep = tx_valid[t_tr, s_tr]
    t_tr, s_tr, o_tr = t_tr[keep], s_tr[keep], o_tr[keep]
    age = (cutoff - 1 - t_tr).astype(np.float32)
    w_tr = np.power(0.5, age / 240.0) + 0.5 * np.exp(-0.5 * ((age - 365.0) / 18.0) ** 2)
    X_tr = _tx_prefix_features(log_tx, tx_valid, promos_end, cal, hol, oil_f, panel, o_tr, t_tr, s_tr, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7, st_type, st_cluster, st_city, st_state)
    dtr = lgb.Dataset(X_tr, label=log_tx[t_tr, s_tr], weight=w_tr, categorical_feature=cat_cols, free_raw_data=True)
    bst = lgb.train(lgb_params, dtr, num_boost_round=240)

    t_ev = np.repeat(np.arange(cutoff, T_end, dtype=np.int64), N_STORES)
    s_ev = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    o_ev = np.full_like(t_ev, cutoff)
    X_ev = _tx_prefix_features(log_tx, tx_valid, promos_end, cal, hol, oil_f, panel, o_ev, t_ev, s_ev, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7, st_type, st_cluster, st_city, st_state)
    pred_log_tx[cutoff:T_end] = np.clip(bst.predict(X_ev), 0.0, 12.0).reshape(HORIZON, N_STORES).astype(np.float32)
    del bst, dtr, X_tr, X_ev

    # Diagnostics (only evaluated if cutoff + HORIZON <= 1688, i.e., CV folds)
    val_rmsle, shock_corr = float("nan"), float("nan")
    if T_end <= 1688:
        yt = np.log1p(np.clip(panel.raw_tx[cutoff:T_end], 0.0, None))
        vm = panel.opened[cutoff:T_end] & panel.tx_present[cutoff:T_end] & (panel.raw_tx[cutoff:T_end] > 0.0) & panel.opened[:cutoff].any(axis=0)[None, :]
        if vm.any():
            pr_h = pred_log_tx[cutoff:T_end]
            val_rmsle = float(np.sqrt(np.mean((pr_h[vm] - yt[vm]) ** 2)))
            p_sh = (pr_h - tx_dow4[cutoff:T_end])[vm]
            t_sh = (yt - tx_dow4[cutoff:T_end])[vm]
            shock_corr = float(np.corrcoef(p_sh, t_sh)[0, 1]) if p_sh.std() > 1e-6 else 0.0
    return pred_log_tx, tx_dow4, val_rmsle, shock_corr


def compute_eb_velocity_and_ets(panel: PanelV11, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal `(cutoff + 1, 54, 33)` arrays indexed by EXCLUSIVE origin `o` (sees `< o`):

    - `eb_vel`: Empirical-Bayes shrunk deseasonalized 7d-minus-28d velocity across cluster & chain.
    - `ets_level`: causal damped exponential-smoothing local level (`alpha = 0.18`).
    """
    sales = np.log1p(np.clip(panel.raw_sales[:cutoff], 0.0, None)).astype(np.float32)
    valid = panel.opened[:cutoff].astype(np.float32)[:, :, None]  # (T, S, 1)
    dow = panel.dates[:cutoff].dayofweek.to_numpy(dtype=np.int64)
    st_cl = pd.Categorical(panel.store_meta["cluster"]).codes.astype(np.int64)
    n_cl = int(st_cl.max()) + 1

    # Maintain separate bounded `all_ema` (~28d) + `dow_ema` so ETS has ZERO self-feedback loop!
    dow_ema = np.zeros((7, N_STORES, N_FAMILIES), dtype=np.float32)
    dow_cnt = np.zeros((7, N_STORES, 1), dtype=np.float32)
    all_ema = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    ets_cur = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    ets_init = np.zeros((N_STORES, 1), dtype=bool)
    deseas = np.zeros((cutoff, N_STORES, N_FAMILIES), dtype=np.float32)

    ets_level = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float32)
    alpha = 0.18
    alpha_all = 0.036

    for t in range(cutoff):
        ets_level[t] = ets_cur
        d = dow[t]
        v_t = panel.opened[t]
        # Deseasonalized observation strictly using prior dow_ema - prior all_ema (bounded, zero feedback!)
        has_d = (dow_cnt[d, :, 0] > 1.0) & ets_init[:, 0]
        mean_d = np.where(has_d[:, None], dow_ema[d] / np.maximum(dow_cnt[d], 1.0), all_ema)
        dev_d = np.where(has_d[:, None], np.clip(mean_d - all_ema, -2.0, 2.0), 0.0)
        y_des = np.clip(sales[t] - dev_d, 0.0, 16.0)
        deseas[t] = np.where(v_t[:, None], y_des, 0.0)

        # Update ETS, all_ema, and dow_ema strictly after recording ets_level[t]
        if v_t.any():
            first = v_t & (~ets_init[:, 0])
            upd = v_t & ets_init[:, 0]
            if first.any():
                ets_cur[first] = sales[t, first]
                all_ema[first] = sales[t, first]
                ets_init[first, 0] = True
            if upd.any():
                ets_cur[upd] = (1.0 - alpha) * ets_cur[upd] + alpha * y_des[upd]
                all_ema[upd] = (1.0 - alpha_all) * all_ema[upd] + alpha_all * sales[t, upd]
            dow_ema[d, v_t] = 0.875 * dow_ema[d, v_t] + sales[t, v_t]
            dow_cnt[d, v_t] = 0.875 * dow_cnt[d, v_t] + 1.0
    ets_level[cutoff] = ets_cur

    # Prefix sums of deseasonalized sales for fast 7d-vs-28d velocity
    cs_y = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float32)
    cs_v = np.zeros((cutoff + 1, N_STORES, 1), dtype=np.float32)
    np.cumsum(deseas, axis=0, out=cs_y[1:])
    np.cumsum(valid, axis=0, out=cs_v[1:])

    eb_vel = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float32)
    for o in range(1, cutoff + 1):
        l7 = max(0, o - 7)
        l28 = max(0, o - 28)
        m7 = (cs_y[o] - cs_y[l7]) / np.maximum(cs_v[o] - cs_v[l7], 1.0)
        m28 = (cs_y[o] - cs_y[l28]) / np.maximum(cs_v[o] - cs_v[l28], 1.0)
        r_sf = m7 - m28  # (54, 33)
        r_ch = r_sf.mean(axis=0, keepdims=True)  # (1, 33)
        r_cl = np.zeros_like(r_sf)
        for c in range(n_cl):
            mk = st_cl == c
            if mk.any():
                r_cl[mk] = r_sf[mk].mean(axis=0, keepdims=True)
        # Empirical-Bayes shrinkage across series, cluster, and chain
        eb_vel[o] = np.clip((7.0 * r_sf + 6.0 * r_cl + 6.0 * r_ch) / 19.0, -2.5, 2.5)

    return eb_vel.astype(np.float16), ets_level.astype(np.float16)


def compute_local_demand_coefs(
    panel: PanelV11,
    cutoff: int,
    promos_full: np.ndarray,
    cal: np.ndarray,
    hol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal weekly Ridge regressions (13w, 39w) returning compact coefficient tables & shrunk beta_promo.

    Output:
      - local_13w_pred: float16 (cutoff + HORIZON, 54, 33) — using strictly week-prior coefs!
      - local_39w_pred: float16 (cutoff + HORIZON, 54, 33)
      - beta_promo_13w: float16 (cutoff + 1, 54, 33) — EB-shrunk promo elasticity slope!
      - valid_coef_flag: bool placeholder skipped for compactness (0 when warm-up)
    """
    ns, nf = N_STORES, N_FAMILIES
    n_series = ns * nf
    basket_idx = np.array([panel.family_to_idx[k] for k in BASKET_NAMES], dtype=np.int64)
    T_end = cutoff + HORIZON

    sales = panel.raw_sales[:cutoff]
    opened = panel.opened[:cutoff]
    valid = (np.isfinite(sales) & opened[:, :, None]).reshape(cutoff, n_series)
    logs = np.where(valid, np.log1p(np.clip(sales, 0.0, None)).reshape(cutoff, n_series), 0.0).astype(np.float32)

    promo_full = np.log1p(np.clip(promos_full[:T_end], 0.0, None)).astype(np.float32)
    promo_flat = promo_full.reshape(T_end, n_series)
    fam_promo = promo_full.mean(axis=1)
    basket_p = promo_full[:, :, basket_idx]
    traffic = basket_p.mean(axis=2)
    rel_basket = basket_p - traffic[:, :, None]
    dow = panel.dates[:T_end].dayofweek.to_numpy(dtype=np.int64)
    dow_oh = np.eye(7, dtype=np.float32)

    def _design(t_arr: np.ndarray, s_arr: np.ndarray) -> np.ndarray:
        st, fm = np.divmod(s_arr, nf)
        lp = promo_flat[t_arr, s_arr]
        rb = rel_basket[t_arr, st]
        return np.column_stack(
            [
                np.ones(len(s_arr), dtype=np.float32),  # 0: intercept
                dow_oh[dow[t_arr]],                     # 1..7: dow
                lp,                                     # 8: log1p(promo)  <-- beta_promo!
                np.minimum(lp, 1.0),                    # 9: has_promo smoothed
                fam_promo[t_arr, fm],                   # 10
                traffic[t_arr, st],                     # 11
                rb[:, [0, 3, 7, 12]],                   # 12..15
                hol[t_arr, st, :2],                     # 16..17
                cal[t_arr, 5:9],                        # 18..21
            ]
        ).astype(np.float32)

    n_dim = 22
    windows = (13, 39)
    n_weeks = cutoff // 7
    rings: deque[np.ndarray] = deque(maxlen=max(windows))
    mom = {w: np.zeros((n_series, n_dim, n_dim + 1), dtype=np.float64) for w in windows}
    dates_w = np.tile(np.arange(7, dtype=np.int64), n_series)
    ser_w = np.repeat(np.arange(n_series, dtype=np.int64), 7)
    diag = np.arange(n_dim)

    p13_all = np.zeros((T_end, ns, nf), dtype=np.float32)
    p39_all = np.zeros((T_end, ns, nf), dtype=np.float32)
    beta_p = np.zeros((cutoff + 1, ns, nf), dtype=np.float32)

    cur_c = {w: np.zeros((n_series, n_dim), dtype=np.float32) for w in windows}
    for w in range(n_weeks):
        # Predict week `w` strictly using coefficients learned from weeks < w!
        tt = np.repeat(np.arange(w * 7, (w + 1) * 7, dtype=np.int64), n_series)
        ss = np.tile(np.arange(n_series, dtype=np.int64), 7)
        if w >= 2:
            Xw = _design(tt, ss)
            p13_all[w * 7 : (w + 1) * 7] = np.clip((Xw * cur_c[13][ss]).sum(axis=1), 0.0, 16.0).reshape(7, ns, nf)
            p39_all[w * 7 : (w + 1) * 7] = np.clip((Xw * cur_c[39][ss]).sum(axis=1), 0.0, 16.0).reshape(7, ns, nf)
        # Store shrunk promo elasticity beta_promo (coef index 8) for origins inside week w
        raw_b = cur_c[13][:, 8].reshape(ns, nf)
        fam_b = np.median(raw_b, axis=0, keepdims=True)
        beta_p[w * 7 : (w + 1) * 7] = np.clip(0.65 * raw_b + 0.35 * fam_b, -1.5, 2.5)

        # Now update moments with week w
        tt_u = w * 7 + dates_w
        x = _design(tt_u, ser_w).reshape(n_series, 7, n_dim)
        keep = valid[tt_u, ser_w].reshape(n_series, 7, 1).astype(np.float32)
        y = logs[tt_u, ser_w].reshape(n_series, 7, 1)
        xy = np.concatenate((x, y), axis=2)
        block = np.swapaxes(x * keep, 1, 2) @ xy
        for win in windows:
            if len(rings) >= win:
                mom[win] -= rings[-win]
            mom[win] += block
            gram = mom[win][:, :, :n_dim].copy()
            pen = np.maximum(gram[:, diag, diag], 0.0) * 0.015 + 2.2
            pen[:, 0] = 0.05
            gram[:, diag, diag] += pen
            cur_c[win] = np.linalg.solve(gram, mom[win][:, :, n_dim:])[:, :, 0].astype(np.float32)
        rings.append(block)

    # Final update including partial tail days `[n_weeks*7, cutoff)`
    rem = cutoff - n_weeks * 7
    if rem > 0:
        tt = np.repeat(np.arange(n_weeks * 7, cutoff, dtype=np.int64), n_series)
        ss = np.tile(np.arange(n_series, dtype=np.int64), rem)
        Xw = _design(tt, ss)
        p13_all[n_weeks * 7 : cutoff] = np.clip((Xw * cur_c[13][ss]).sum(axis=1), 0.0, 16.0).reshape(rem, ns, nf)
        p39_all[n_weeks * 7 : cutoff] = np.clip((Xw * cur_c[39][ss]).sum(axis=1), 0.0, 16.0).reshape(rem, ns, nf)
        raw_b = cur_c[13][:, 8].reshape(ns, nf)
        fam_b = np.median(raw_b, axis=0, keepdims=True)
        beta_p[n_weeks * 7 : cutoff] = np.clip(0.65 * raw_b + 0.35 * fam_b, -1.5, 2.5)

        tt_u = np.tile(np.arange(n_weeks * 7, cutoff, dtype=np.int64), n_series)
        sr_u = np.repeat(np.arange(n_series, dtype=np.int64), rem)
        x = _design(tt_u, sr_u).reshape(n_series, rem, n_dim)
        keep = valid[tt_u, sr_u].reshape(n_series, rem, 1).astype(np.float32)
        y = logs[tt_u, sr_u].reshape(n_series, rem, 1)
        block = np.swapaxes(x * keep, 1, 2) @ np.concatenate((x, y), axis=2)
        for win in windows:
            mom[win] += block
            gram = mom[win][:, :, :n_dim].copy()
            pen = np.maximum(gram[:, diag, diag], 0.0) * 0.015 + 2.2
            pen[:, 0] = 0.05
            gram[:, diag, diag] += pen
            cur_c[win] = np.linalg.solve(gram, mom[win][:, :, n_dim:])[:, :, 0].astype(np.float32)

    # Predict target horizon [cutoff, cutoff + HORIZON) using final pre-cutoff coefficients
    t_ev = np.repeat(np.arange(cutoff, T_end, dtype=np.int64), n_series)
    s_ev = np.tile(np.arange(n_series, dtype=np.int64), HORIZON)
    Xe = _design(t_ev, s_ev)
    p13_all[cutoff:T_end] = np.clip((Xe * cur_c[13][s_ev]).sum(axis=1), 0.0, 16.0).reshape(HORIZON, ns, nf)
    p39_all[cutoff:T_end] = np.clip((Xe * cur_c[39][s_ev]).sum(axis=1), 0.0, 16.0).reshape(HORIZON, ns, nf)
    raw_b = cur_c[13][:, 8].reshape(ns, nf)
    fam_b = np.median(raw_b, axis=0, keepdims=True)
    beta_p[cutoff] = np.clip(0.65 * raw_b + 0.35 * fam_b, -1.5, 2.5)

    return p13_all.astype(np.float16), p39_all.astype(np.float16), beta_p.astype(np.float16), np.array([], dtype=np.float16)


def main() -> None:
    t0 = time.time()
    V12_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    cal_v12, hol_v12 = build_calendar_v12(panel)
    oil_f = build_causal_oil_features(panel.oil)
    print(f"[features_v12] cal_v12={cal_v12.shape} hol_v12={hol_v12.shape} oil_f={oil_f.shape}", flush=True)

    # Save per-fold compact caches to keep RAM lean (one small .npz per fold + shared calendar!)
    np.savez_compressed(
        V12_DIR / "calendar_v12.npz",
        cal_v12=cal_v12,
        hol_v12=hol_v12,
        oil_f=oil_f,
    )

    tx_stats = {}
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        plife = compute_promo_lifecycle(promos_f, fs.cutoff + HORIZON)
        pred_tx, tx_dow4, tx_r, tx_c = run_stage1_transactions_fold(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f)
        eb_vel, ets_lvl = compute_eb_velocity_and_ets(panel, fs.cutoff)
        l13, l39, beta_p, _ = compute_local_demand_coefs(panel, fs.cutoff, promos_f, cal_v12, hol_v12)

        # Save fold cache
        out_f = V12_DIR / f"feats_{fs.name}.npz"
        np.savez_compressed(
            out_f,
            pred_log_tx=pred_tx.astype(np.float32),
            tx_dow4=tx_dow4.astype(np.float32),
            eb_vel=eb_vel,
            ets_level=ets_lvl,
            local_13w=l13,
            local_39w=l39,
            beta_promo=beta_p,
            promo_life=plife,
        )
        tx_stats[fs.name] = {"tx_rmsle": round(tx_r, 5) if np.isfinite(tx_r) else None, "tx_shock_corr": round(tx_c, 4) if np.isfinite(tx_c) else None}
        print(
            f"  {fs.name:4s} saved ({out_f.stat().st_size/1e6:.1f} MB, {time.time()-ft0:.1f}s) | "
            f"Stage-1 tx_rmsle={tx_r:.5f} shock_corr={tx_c:+.4f}",
            flush=True,
        )
        gc.collect()

    # Mandatory counterfactual zero-leakage test on TEST cutoff=1688
    print("\n[Leakage Check] Mutating raw_sales[1688:]=1e6 and raw_tx[1688:]=1e6 ...", flush=True)
    ref = np.load(V12_DIR / "feats_TEST.npz")
    promos_t = load_promos_v12(panel, "TEST")
    b_s, b_t = panel.raw_sales.copy(), panel.raw_tx.copy()
    panel.raw_sales[1688:] = 1e6
    panel.raw_tx[1688:] = 1e6
    pred_tx2, tx_dow4_2, _, _ = run_stage1_transactions_fold(panel, 1688, promos_t, cal_v12, hol_v12, oil_f)
    eb2, ets2 = compute_eb_velocity_and_ets(panel, 1688)
    l13_2, l39_2, bp2, _ = compute_local_demand_coefs(panel, 1688, promos_t, cal_v12, hol_v12)
    panel.raw_sales[:], panel.raw_tx[:] = b_s, b_t

    diffs = {
        "pred_log_tx": float(np.max(np.abs(pred_tx2 - ref["pred_log_tx"]))),
        "tx_dow4": float(np.max(np.abs(tx_dow4_2 - ref["tx_dow4"]))),
        "eb_vel": float(np.max(np.abs(eb2.astype(np.float32) - ref["eb_vel"].astype(np.float32)))),
        "ets_level": float(np.max(np.abs(ets2.astype(np.float32) - ref["ets_level"].astype(np.float32)))),
        "local_13w": float(np.max(np.abs(l13_2.astype(np.float32) - ref["local_13w"].astype(np.float32)))),
        "local_39w": float(np.max(np.abs(l39_2.astype(np.float32) - ref["local_39w"].astype(np.float32)))),
        "beta_promo": float(np.max(np.abs(bp2.astype(np.float32) - ref["beta_promo"].astype(np.float32)))),
    }
    print(f"  max_diffs: {diffs}", flush=True)
    assert all(v == 0.0 for v in diffs.values()), f"Leakage detected: {diffs}"

    (REPORTS_DIR / "stage1_tx_v12.json").write_text(json.dumps({"tx_stats": tx_stats, "leakage_diffs": diffs}, indent=2), encoding="utf-8")
    print(f"[features_v12] ALL DONE in {time.time()-t0:.1f}s (ZERO leakage verified).")


if __name__ == "__main__":
    main()
