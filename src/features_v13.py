"""Step 1 (v13): Origin-exact strictly-causal feature engine + rolling quantiles.

Fixes intra-training horizon leakage found in v12:
  1. Stage-1 `transactions` forecaster (`pred_log_tx_3b`):
     - Shape `(cutoff + HORIZON, 54, 3)` float32 with 3 horizon-matched OOF channels:
       * ch 0 (`h in 1..4`)  : historical OOF uses `o_ev = max(t - 3, 30)`
       * ch 1 (`h in 5..10`) : historical OOF uses `o_ev = max(t - 9, 30)`
       * ch 2 (`h in 11..16`): historical OOF uses `o_ev = max(t - 15, 30)`
     - Expanding chronological blocks start at `max(180, cutoff - 820)` (covers k=1 AND k=2
       anniversary windows so `tx_shock` is NOT zeroed out in prior-year Augusts!).
     - Does NOT store a 1-D `tx_dow4[t]` array; downstream consumers compute `tx_dow4`
       dynamically from prefix sums at `origin_excl + (target - origin_excl) % 7`.
  2. Origin-exact `local_13w_dw` & `local_39w_dw`:
     - Shape `(cutoff + HORIZON, 54, 33, 4)` float16, where slot `dw in {0,1,2,3}` for day `t`
       in week `w = t // 7` uses Ridge coefficients learned strictly from weeks `< w - dw`
       (days `< 7 * (w - dw)`). For `t >= cutoff`, all 4 slots use final pre-cutoff coefs.
     - Downstream looks up `dw = clip((target // 7) - (origin_excl // 7), 0, 3)` (0 for test),
       guaranteeing 100% causality relative to EVERY `origin_excl`!
  3. Causal robust rolling quantiles (`q50_14`, `q50_28`, `q20_28`, `q80_28`, `q50_91`,
     `q80_91`, `max_28`), shape `(cutoff + 1, 54, 33)` float16, closed store-days masked as NaN,
     indexed by exclusive origin `o` (observes strictly days `< o`).
  4. Reuses `eb_vel`, `ets_level`, `promo_life`, `promos_v12.npz`, and `calendar_v12.npz`.

Double zero-leakage verification:
  - Test A (cutoff counterfactual on TEST, cutoff=1688)
  - Test B (interior origin causality on TEST, o_excl=1658, target=1672, h=15)

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.features_v13`.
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

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    REPORTS_DIR,
    PanelV11,
    load_panel_v11,
)
from src.features_v12 import (
    BASKET_NAMES,
    STAPLE_NAMES,
    V12_DIR,
    _tx_prefix_features,
    compute_causal_tx_clean,
    compute_eb_velocity_and_ets,
    compute_promo_lifecycle,
    load_promos_v12,
)

V13_DIR = DATA_PROCESSED_DIR / "v13"
TX_CHANNEL_LAGS: tuple[int, int, int] = (3, 9, 15)


def run_stage1_transactions_fold_v13(
    panel: PanelV11,
    cutoff: int,
    promos_full: np.ndarray,
    cal: np.ndarray,
    hol: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Predict `log1p(transactions)` with 3 horizon-matched strictly-causal OOF channels.

    Returns:
      - pred_log_tx_3b: float32 (cutoff + HORIZON, 54, 3)
      - val_rmsle: float (on [cutoff, cutoff+HORIZON) warm-opened days)
      - shock_corr: float (`corr(pred_shock, true_shock)` using causal tx_dow4 at cutoff)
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

    def _causal_dow4_at(o_arr: np.ndarray, t_arr: np.ndarray, s_arr: np.ndarray) -> np.ndarray:
        al = o_arr + (t_arr - o_arr) % 7
        al = np.clip(al, 0, cs_tx7.shape[0] - 1)
        lo = np.maximum(al - 28, al % 7)
        return (cs_tx7[al, s_arr] - cs_tx7[lo, s_arr]) / np.maximum(cs_v7[al, s_arr] - cs_v7[lo, s_arr], 1.0)

    pred_3b = np.zeros((T_end, N_STORES, 3), dtype=np.float32)
    # Causal fallback for early days < b_start using lag-matched dow4
    b_start = max(180, cutoff - 820)
    t_early = np.repeat(np.arange(0, b_start, dtype=np.int64), N_STORES)
    s_early = np.tile(np.arange(N_STORES, dtype=np.int64), b_start)
    for ch, lag_b in enumerate(TX_CHANNEL_LAGS):
        o_early = np.maximum(t_early - lag_b, 0)
        pred_3b[:b_start, :, ch] = _causal_dow4_at(o_early, t_early, s_early).reshape(b_start, N_STORES)

    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42,
    }
    cat_cols = [14, 15, 16, 17, 18]
    rng = np.random.default_rng(42 + cutoff)

    # Expanding chronological blocks covering ~820 days (incl. k=1 and k=2 Augusts!)
    block_size = 90
    for blk_lo in range(b_start, cutoff, block_size):
        blk_hi = min(cutoff, blk_lo + block_size)
        t_tr_cand = np.arange(max(60, blk_lo - 650), blk_lo, dtype=np.int64)
        t_tr = np.repeat(t_tr_cand, N_STORES)
        s_tr = np.tile(np.arange(N_STORES, dtype=np.int64), len(t_tr_cand))
        o_tr = np.maximum(t_tr - rng.integers(0, HORIZON, size=len(t_tr)), 30)
        keep = tx_valid[t_tr, s_tr]
        t_tr, s_tr, o_tr = t_tr[keep], s_tr[keep], o_tr[keep]
        X_tr = _tx_prefix_features(
            log_tx, tx_valid, promos_end, cal, hol, oil_f, panel,
            o_tr, t_tr, s_tr, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7,
            st_type, st_cluster, st_city, st_state,
        )
        dtr = lgb.Dataset(X_tr, label=log_tx[t_tr, s_tr], categorical_feature=cat_cols, free_raw_data=True)
        bst = lgb.train(lgb_params, dtr, num_boost_round=200)

        t_ev = np.repeat(np.arange(blk_lo, blk_hi, dtype=np.int64), N_STORES)
        s_ev = np.tile(np.arange(N_STORES, dtype=np.int64), blk_hi - blk_lo)
        for ch, lag_b in enumerate(TX_CHANNEL_LAGS):
            o_ev = np.maximum(t_ev - lag_b, 30)
            X_ev = _tx_prefix_features(
                log_tx, tx_valid, promos_end, cal, hol, oil_f, panel,
                o_ev, t_ev, s_ev, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7,
                st_type, st_cluster, st_city, st_state,
            )
            pr = np.clip(bst.predict(X_ev), 0.0, 12.0).reshape(blk_hi - blk_lo, N_STORES).astype(np.float32)
            # Zero out stores with zero prior history (cold-start)
            d4 = _causal_dow4_at(o_ev, t_ev, s_ev).reshape(blk_hi - blk_lo, N_STORES)
            pred_3b[blk_lo:blk_hi, :, ch] = np.where(d4 > 0.5, pr, 0.0).astype(np.float32)
            del X_ev
        del bst, dtr, X_tr

    # Final model trained on ALL days < cutoff with anniversary weights
    t_tr_cand = np.arange(max(60, cutoff - 760), cutoff, dtype=np.int64)
    t_tr = np.repeat(t_tr_cand, N_STORES)
    s_tr = np.tile(np.arange(N_STORES, dtype=np.int64), len(t_tr_cand))
    o_tr = np.maximum(t_tr - rng.integers(0, HORIZON, size=len(t_tr)), 30)
    keep = tx_valid[t_tr, s_tr]
    t_tr, s_tr, o_tr = t_tr[keep], s_tr[keep], o_tr[keep]
    age = (cutoff - 1 - t_tr).astype(np.float32)
    w_tr = np.power(0.5, age / 240.0) + 0.5 * np.exp(-0.5 * ((age - 365.0) / 18.0) ** 2)
    X_tr = _tx_prefix_features(
        log_tx, tx_valid, promos_end, cal, hol, oil_f, panel,
        o_tr, t_tr, s_tr, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7,
        st_type, st_cluster, st_city, st_state,
    )
    dtr = lgb.Dataset(X_tr, label=log_tx[t_tr, s_tr], weight=w_tr, categorical_feature=cat_cols, free_raw_data=True)
    bst = lgb.train(lgb_params, dtr, num_boost_round=240)

    t_ev = np.repeat(np.arange(cutoff, T_end, dtype=np.int64), N_STORES)
    s_ev = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    o_ev = np.full_like(t_ev, cutoff)
    X_ev = _tx_prefix_features(
        log_tx, tx_valid, promos_end, cal, hol, oil_f, panel,
        o_ev, t_ev, s_ev, staple_idx, cs_tx, cs_v, cs_tx7, cs_v7,
        st_type, st_cluster, st_city, st_state,
    )
    pr_h = np.clip(bst.predict(X_ev), 0.0, 12.0).reshape(HORIZON, N_STORES).astype(np.float32)
    for ch in range(3):
        pred_3b[cutoff:T_end, :, ch] = pr_h
    del bst, dtr, X_tr, X_ev

    # Diagnostics on CV folds (cutoff + HORIZON <= 1688)
    val_rmsle, shock_corr = float("nan"), float("nan")
    if T_end <= 1688:
        yt = np.log1p(np.clip(panel.raw_tx[cutoff:T_end], 0.0, None))
        vm = (
            panel.opened[cutoff:T_end]
            & panel.tx_present[cutoff:T_end]
            & (panel.raw_tx[cutoff:T_end] > 0.0)
            & panel.opened[:cutoff].any(axis=0)[None, :]
        )
        if vm.any():
            d4_h = _causal_dow4_at(o_ev, t_ev, s_ev).reshape(HORIZON, N_STORES)
            val_rmsle = float(np.sqrt(np.mean((pr_h[vm] - yt[vm]) ** 2)))
            p_sh = (pr_h - d4_h)[vm]
            t_sh = (yt - d4_h)[vm]
            shock_corr = float(np.corrcoef(p_sh, t_sh)[0, 1]) if p_sh.std() > 1e-6 else 0.0
    return pred_3b, val_rmsle, shock_corr


def compute_local_demand_coefs_v13(
    panel: PanelV11,
    cutoff: int,
    promos_full: np.ndarray,
    cal: np.ndarray,
    hol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Origin-exact causal weekly Ridge predictions (13w, 39w) with 4 week-lag slots `dw in {0,1,2,3}`.

    For any day `t` in week `w = t // 7` and slot `dw`:
      - uses Ridge coefficients learned strictly from weeks `< w - dw` (i.e. days `< 7 * (w - dw)`).
    For `t >= cutoff`, all 4 `dw` slots store predictions from final pre-cutoff coefficients.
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
                np.ones(len(s_arr), dtype=np.float32),
                dow_oh[dow[t_arr]],
                lp,
                np.minimum(lp, 1.0),
                fam_promo[t_arr, fm],
                traffic[t_arr, st],
                rb[:, [0, 3, 7, 12]],
                hol[t_arr, st, :2],
                cal[t_arr, 5:9],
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

    p13_dw = np.zeros((T_end, ns, nf, 4), dtype=np.float16)
    p39_dw = np.zeros((T_end, ns, nf, 4), dtype=np.float16)
    beta_p = np.zeros((cutoff + 1, ns, nf), dtype=np.float16)

    # Ring of the 4 most recent `coefs_before_week` states:
    # coef_ring[0] = before week w, coef_ring[1] = before week w-1, ...
    zero_c = np.zeros((n_series, n_dim), dtype=np.float32)
    cur_c = {w: zero_c.copy() for w in windows}
    hist_c: dict[int, deque[np.ndarray]] = {
        w: deque([zero_c.copy() for _ in range(4)], maxlen=4) for w in windows
    }

    for w in range(n_weeks):
        # Record `coefs_before_week[w]` strictly before incorporating week w
        for win in windows:
            hist_c[win].appendleft(cur_c[win].copy())

        # Predict week `w` days using coefs strictly before week `w - dw`
        tt = np.repeat(np.arange(w * 7, (w + 1) * 7, dtype=np.int64), n_series)
        ss = np.tile(np.arange(n_series, dtype=np.int64), 7)
        Xw = _design(tt, ss)
        for dw in range(4):
            if w - dw >= 2:
                c13 = hist_c[13][dw]
                c39 = hist_c[39][dw]
                p13_dw[w * 7 : (w + 1) * 7, :, :, dw] = np.clip(
                    (Xw * c13[ss]).sum(axis=1), 0.0, 16.0
                ).reshape(7, ns, nf).astype(np.float16)
                p39_dw[w * 7 : (w + 1) * 7, :, :, dw] = np.clip(
                    (Xw * c39[ss]).sum(axis=1), 0.0, 16.0
                ).reshape(7, ns, nf).astype(np.float16)

        # Store shrunk promo elasticity beta_promo from weeks < w (strictly <= o for all o in week w)
        raw_b = cur_c[13][:, 8].reshape(ns, nf)
        fam_b = np.median(raw_b, axis=0, keepdims=True)
        beta_p[w * 7 : (w + 1) * 7] = np.clip(0.65 * raw_b + 0.35 * fam_b, -1.5, 2.5).astype(np.float16)

        # Update moments with week w
        tt_u = w * 7 + dates_w
        x = _design(tt_u, ser_w).reshape(n_series, 7, n_dim)
        keep = valid[tt_u, ser_w].reshape(n_series, 7, 1).astype(np.float32)
        y = logs[tt_u, ser_w].reshape(n_series, 7, 1)
        block = np.swapaxes(x * keep, 1, 2) @ np.concatenate((x, y), axis=2)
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

    # Partial tail week [n_weeks * 7, cutoff)
    rem = cutoff - n_weeks * 7
    if rem > 0:
        for win in windows:
            hist_c[win].appendleft(cur_c[win].copy())
        tt = np.repeat(np.arange(n_weeks * 7, cutoff, dtype=np.int64), n_series)
        ss = np.tile(np.arange(n_series, dtype=np.int64), rem)
        Xw = _design(tt, ss)
        for dw in range(4):
            if n_weeks - dw >= 2:
                c13 = hist_c[13][dw]
                c39 = hist_c[39][dw]
                p13_dw[n_weeks * 7 : cutoff, :, :, dw] = np.clip(
                    (Xw * c13[ss]).sum(axis=1), 0.0, 16.0
                ).reshape(rem, ns, nf).astype(np.float16)
                p39_dw[n_weeks * 7 : cutoff, :, :, dw] = np.clip(
                    (Xw * c39[ss]).sum(axis=1), 0.0, 16.0
                ).reshape(rem, ns, nf).astype(np.float16)
        raw_b = cur_c[13][:, 8].reshape(ns, nf)
        fam_b = np.median(raw_b, axis=0, keepdims=True)
        beta_p[n_weeks * 7 : cutoff] = np.clip(0.65 * raw_b + 0.35 * fam_b, -1.5, 2.5).astype(np.float16)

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

    # Final pre-cutoff horizon predictions -> broadcast identically across all 4 dw slots
    t_ev = np.repeat(np.arange(cutoff, T_end, dtype=np.int64), n_series)
    s_ev = np.tile(np.arange(n_series, dtype=np.int64), HORIZON)
    Xe = _design(t_ev, s_ev)
    h13 = np.clip((Xe * cur_c[13][s_ev]).sum(axis=1), 0.0, 16.0).reshape(HORIZON, ns, nf).astype(np.float16)
    h39 = np.clip((Xe * cur_c[39][s_ev]).sum(axis=1), 0.0, 16.0).reshape(HORIZON, ns, nf).astype(np.float16)
    for dw in range(4):
        p13_dw[cutoff:T_end, :, :, dw] = h13
        p39_dw[cutoff:T_end, :, :, dw] = h39

    raw_b = cur_c[13][:, 8].reshape(ns, nf)
    fam_b = np.median(raw_b, axis=0, keepdims=True)
    beta_p[cutoff] = np.clip(0.65 * raw_b + 0.35 * fam_b, -1.5, 2.5).astype(np.float16)

    return p13_dw, p39_dw, beta_p


def compute_causal_quantiles_v13(panel: PanelV11, cutoff: int) -> dict[str, np.ndarray]:
    """Strictly causal rolling quantiles indexed by exclusive origin `o` (sees days `< o`).

    Closed store-days are masked as NaN so closures never bias medians/quantiles downward.
    """
    log_c = np.log1p(np.clip(panel.raw_sales[:cutoff], 0.0, None)).astype(np.float64)
    open_m = panel.opened[:cutoff, :, None]
    z_nan = np.where(open_m, log_c, np.nan).reshape(cutoff, N_STORES * N_FAMILIES)
    df = pd.DataFrame(z_nan)

    specs = (
        ("q50_14", 14, "q", 0.50),
        ("q50_28", 28, "q", 0.50),
        ("q20_28", 28, "q", 0.20),
        ("q80_28", 28, "q", 0.80),
        ("q50_91", 91, "q", 0.50),
        ("q80_91", 91, "q", 0.80),
        ("max_28", 28, "max", 0.0),
    )
    out: dict[str, np.ndarray] = {}
    for name, win, kind, q in specs:
        r = df.rolling(win, min_periods=1)
        vals = r.quantile(q) if kind == "q" else r.max()
        arr = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float16)
        arr[1 : cutoff + 1] = vals.fillna(0.0).to_numpy(dtype=np.float32).reshape(cutoff, N_STORES, N_FAMILIES).astype(np.float16)
        out[name] = arr
    del df, z_nan
    return out


def main() -> None:
    t0 = time.time()
    V13_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    print(f"[features_v13] cal_v12={cal_v12.shape} hol_v12={hol_v12.shape} oil_f={oil_f.shape}", flush=True)

    tx_stats: dict[str, dict] = {}
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        plife = compute_promo_lifecycle(promos_f, fs.cutoff + HORIZON)
        pred_3b, tx_r, tx_c = run_stage1_transactions_fold_v13(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f)
        eb_vel, ets_lvl = compute_eb_velocity_and_ets(panel, fs.cutoff)
        l13_dw, l39_dw, beta_p = compute_local_demand_coefs_v13(panel, fs.cutoff, promos_f, cal_v12, hol_v12)
        quants = compute_causal_quantiles_v13(panel, fs.cutoff)

        out_f = V13_DIR / f"feats_{fs.name}.npz"
        np.savez_compressed(
            out_f,
            pred_log_tx_3b=pred_3b,
            eb_vel=eb_vel,
            ets_level=ets_lvl,
            local_13w_dw=l13_dw,
            local_39w_dw=l39_dw,
            beta_promo=beta_p,
            promo_life=plife,
            **quants,
        )
        tx_stats[fs.name] = {
            "tx_rmsle": round(tx_r, 5) if np.isfinite(tx_r) else None,
            "tx_shock_corr": round(tx_c, 4) if np.isfinite(tx_c) else None,
        }
        print(
            f"  {fs.name:4s} saved ({out_f.stat().st_size/1e6:.1f} MB, {time.time()-ft0:.1f}s) | "
            f"Stage-1 tx_rmsle={tx_r:.5f} shock_corr={tx_c:+.4f}",
            flush=True,
        )
        del plife, pred_3b, eb_vel, ets_lvl, l13_dw, l39_dw, beta_p, quants
        gc.collect()

    # ------------------------------------------------------------------
    # Mandatory Test A: Cutoff Counterfactual on TEST (cutoff=1688)
    # ------------------------------------------------------------------
    print("\n[Leakage Test A] Mutating raw_sales[1688:]=1e6 and raw_tx[1688:]=1e6 ...", flush=True)
    ref = dict(np.load(V13_DIR / "feats_TEST.npz"))
    promos_t = load_promos_v12(panel, "TEST")
    b_s, b_t = panel.raw_sales.copy(), panel.raw_tx.copy()
    panel.raw_sales[1688:] = 1e6
    panel.raw_tx[1688:] = 1e6
    pred_3b_a, _, _ = run_stage1_transactions_fold_v13(panel, 1688, promos_t, cal_v12, hol_v12, oil_f)
    eb_a, ets_a = compute_eb_velocity_and_ets(panel, 1688)
    l13_a, l39_a, bp_a = compute_local_demand_coefs_v13(panel, 1688, promos_t, cal_v12, hol_v12)
    q_a = compute_causal_quantiles_v13(panel, 1688)
    panel.raw_sales[:], panel.raw_tx[:] = b_s, b_t

    diffs_a = {
        "pred_log_tx_3b": float(np.max(np.abs(pred_3b_a - ref["pred_log_tx_3b"]))),
        "eb_vel": float(np.max(np.abs(eb_a.astype(np.float32) - ref["eb_vel"].astype(np.float32)))),
        "ets_level": float(np.max(np.abs(ets_a.astype(np.float32) - ref["ets_level"].astype(np.float32)))),
        "local_13w_dw": float(np.max(np.abs(l13_a.astype(np.float32) - ref["local_13w_dw"].astype(np.float32)))),
        "local_39w_dw": float(np.max(np.abs(l39_a.astype(np.float32) - ref["local_39w_dw"].astype(np.float32)))),
        "beta_promo": float(np.max(np.abs(bp_a.astype(np.float32) - ref["beta_promo"].astype(np.float32)))),
    }
    for k, v in q_a.items():
        diffs_a[k] = float(np.max(np.abs(v.astype(np.float32) - ref[k].astype(np.float32))))
    print(f"  Test A max_diffs: {diffs_a}", flush=True)
    assert all(v == 0.0 for v in diffs_a.values()), f"Leakage Test A failed: {diffs_a}"

    # ------------------------------------------------------------------
    # Mandatory Test B: Interior Origin Causality (o_excl=1658, target=1672, h=15)
    # ------------------------------------------------------------------
    o_excl, t_int = 1658, 1672
    dw_int = (t_int // 7) - (o_excl // 7)
    print(f"\n[Leakage Test B] Interior origin o_excl={o_excl}, target={t_int} (dw={dw_int}): mutating [1658:]=1e6 ...", flush=True)
    panel.raw_sales[o_excl:] = 1e6
    panel.raw_tx[o_excl:] = 1e6
    eb_b, ets_b = compute_eb_velocity_and_ets(panel, 1688)
    l13_b, l39_b, bp_b = compute_local_demand_coefs_v13(panel, 1688, promos_t, cal_v12, hol_v12)
    q_b = compute_causal_quantiles_v13(panel, 1688)
    panel.raw_sales[:], panel.raw_tx[:] = b_s, b_t

    diffs_b = {
        "eb_vel": float(np.max(np.abs(eb_b[o_excl].astype(np.float32) - ref["eb_vel"][o_excl].astype(np.float32)))),
        "ets_level": float(np.max(np.abs(ets_b[o_excl].astype(np.float32) - ref["ets_level"][o_excl].astype(np.float32)))),
        "beta_promo": float(np.max(np.abs(bp_b[o_excl].astype(np.float32) - ref["beta_promo"][o_excl].astype(np.float32)))),
        "local_13w_dw": float(np.max(np.abs(l13_b[t_int, :, :, dw_int].astype(np.float32) - ref["local_13w_dw"][t_int, :, :, dw_int].astype(np.float32)))),
        "local_39w_dw": float(np.max(np.abs(l39_b[t_int, :, :, dw_int].astype(np.float32) - ref["local_39w_dw"][t_int, :, :, dw_int].astype(np.float32)))),
    }
    for k, v in q_b.items():
        diffs_b[k] = float(np.max(np.abs(v[o_excl].astype(np.float32) - ref[k][o_excl].astype(np.float32))))
    print(f"  Test B max_diffs: {diffs_b}", flush=True)
    assert all(v == 0.0 for v in diffs_b.values()), f"Leakage Test B failed: {diffs_b}"

    (REPORTS_DIR / "stage1_tx_v13.json").write_text(
        json.dumps({"tx_stats": tx_stats, "leakage_test_a": diffs_a, "leakage_test_b": diffs_b}, indent=2),
        encoding="utf-8",
    )
    print(f"[features_v13] ALL DONE in {time.time()-t0:.1f}s (DOUBLE zero-leakage verified).")


if __name__ == "__main__":
    main()
