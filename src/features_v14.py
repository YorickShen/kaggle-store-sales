"""Step 1a (v14): Strictly-causal feature extensions for multi-paradigm forecasting.

Produces `data/processed/v14/feats_<FOLD>.npz` for ALL 6 folds (F1..F4, S15, S16) + TEST:
  1. `payday_clock_tx_te` float32 (cutoff + HORIZON, 54):
     Empirical-Bayes (alpha=8) store x payday-clock x weekend transaction residual.
     Adapted from neibyr_tx, strictly causal via 16-day block expanding windows (< block_start)
     for t < cutoff, and fit on [cutoff-364, cutoff) for t in [cutoff, val_end].
  2. `promo_lead_v14` float16 (cutoff + HORIZON, 54, 33, 8):
     Known-future promo context truncated strictly at `val_end = cutoff + HORIZON - 1`:
       [lead1, lead2, lead3, next3_sum, next7_sum, prev3_sum, days_to_next, days_since_last]
  3. `cond_promo_v14` float16 (cutoff + 1, 54, 33, 4):
     Indexed by exclusive origin `o` (strictly observes days < o), trailing 180d open days:
       [mean_log_promo_180, mean_log_nopromo_180, promo_obs_frac_180, promo_lift_eb]
  4. `dow_ewma` float16 (cutoff, 54, 33, 2):
     Causal same-DOW EWMA (alpha=0.70 and 0.88) computed strictly from {t-7, t-14, ...} < t.
     For any future target t >= o, callers index `t_obs = t - 7 * (1 + (t - o) // 7) < o`.

Mandatory counterfactual zero-leakage test verifies `max_abs_diff == 0.0` when mutating
`raw_sales[cutoff:] = 1e6` and `raw_tx[cutoff:] = 1e6`.

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.features_v14`.
"""

from __future__ import annotations

import gc
import sys
import time
import warnings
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
    PanelV11,
    load_panel_v11,
)
from src.features_v12 import load_promos_v12

V14_DIR = DATA_PROCESSED_DIR / "v14"


def _compute_clock_bucket(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return int32 clock bucket in [0, 19]: (dist_to_15th_or_EOM.clip(-4, 5) + 4) * 2 + is_weekend."""
    day = dates.day.to_numpy(dtype=np.int32)
    dim = dates.days_in_month.to_numpy(dtype=np.int32)
    left = np.where(day >= 15, day - 15, day)
    right = np.where(day >= 15, dim - day, 15 - day)
    dist = np.where(left <= right, left, -right)
    dist = np.clip(dist, -4, 5)
    wknd = (dates.dayofweek.to_numpy(dtype=np.int32) >= 5).astype(np.int32)
    return (dist + 4) * 2 + wknd  # 0..19


def compute_payday_clock_tx_te(
    panel: PanelV11,
    cutoff: int,
    alpha: float = 8.0,
) -> np.ndarray:
    """Strictly causal store x payday-clock x weekend transaction residual TE."""
    T_end = cutoff + HORIZON
    log_tx = np.zeros((cutoff, N_STORES), dtype=np.float64)
    tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
    log_tx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])

    # Trailing 8-week same-DOW residual strictly from < t
    dev = np.zeros((cutoff, N_STORES), dtype=np.float64)
    dev_ok = np.zeros((cutoff, N_STORES), dtype=bool)
    for dow in range(7):
        idx = np.arange(dow, cutoff, 7)
        vals = log_tx[idx]
        oks = tx_ok[idx].astype(np.float64)
        # Prefix sums of previous 8 observations
        cs_v = np.zeros((len(idx) + 1, N_STORES), dtype=np.float64)
        cs_c = np.zeros((len(idx) + 1, N_STORES), dtype=np.float64)
        cs_v[1:] = np.cumsum(vals * oks, axis=0)
        cs_c[1:] = np.cumsum(oks, axis=0)
        pos = np.arange(len(idx))
        lo = np.maximum(0, pos - 8)
        cnt = cs_c[pos] - cs_c[lo]
        vsum = cs_v[pos] - cs_v[lo]
        mean8 = np.where(cnt >= 5, vsum / np.maximum(cnt, 1.0), 0.0)
        valid = tx_ok[idx] & (cnt >= 5)
        raw_d = np.clip(vals - mean8, -0.4, 0.4)
        # Cross-store daily centering across valid stores
        vc = valid.sum(axis=1, keepdims=True)
        dmean = np.where(valid, raw_d, 0.0).sum(axis=1, keepdims=True) / np.maximum(vc, 1)
        dev[idx] = np.where(valid, raw_d - dmean, 0.0)
        dev_ok[idx] = valid

    cbucket = _compute_clock_bucket(panel.dates[:T_end])  # (T_end,)
    n_keys = N_STORES * 20
    store_ids = np.arange(N_STORES, dtype=np.int32)

    out = np.zeros((T_end, N_STORES), dtype=np.float32)

    def _fit_and_apply(fit_start: int, fit_end: int, app_start: int, app_end: int) -> None:
        if fit_end - fit_start < 14:
            return
        d_sub = dev[fit_start:fit_end]
        ok_sub = dev_ok[fit_start:fit_end]
        if not ok_sub.any():
            return
        cb_sub = cbucket[fit_start:fit_end]
        key_sub = (store_ids[None, :] * 20 + cb_sub[:, None]).ravel()
        ok_flat = ok_sub.ravel()
        d_flat = d_sub.ravel()[ok_flat]
        k_flat = key_sub[ok_flat]
        gmean = float(d_flat.mean())
        sums = np.bincount(k_flat, weights=d_flat, minlength=n_keys)
        cnts = np.bincount(k_flat, minlength=n_keys)
        table = ((sums + alpha * gmean) / (cnts + alpha)).astype(np.float32)
        app_keys = store_ids[None, :] * 20 + cbucket[app_start:app_end, None]
        out[app_start:app_end] = table[app_keys]

    # Causal 16-day expanding/rolling blocks for history < cutoff
    for b_start in range(70, cutoff, HORIZON):
        b_end = min(b_start + HORIZON, cutoff)
        _fit_and_apply(max(0, b_start - 364), b_start, b_start, b_end)

    # Forecast window [cutoff, cutoff + HORIZON) uses strictly [cutoff - 364, cutoff)
    _fit_and_apply(max(0, cutoff - 364), cutoff, cutoff, T_end)
    return out


def compute_promo_lead_v14(promos_full: np.ndarray, val_end_inclusive: int) -> np.ndarray:
    """Known-future promo context truncated strictly at `val_end_inclusive`."""
    T_end = val_end_inclusive + 1
    p = np.clip(promos_full[:T_end].astype(np.float32), 0.0, None)
    lp = np.log1p(p)
    out = np.zeros((T_end, N_STORES, N_FAMILIES, 8), dtype=np.float16)

    # 0,1,2: lead 1,2,3 (log1p)
    if T_end > 1:
        out[:-1, :, :, 0] = lp[1:].astype(np.float16)
    if T_end > 2:
        out[:-2, :, :, 1] = lp[2:].astype(np.float16)
    if T_end > 3:
        out[:-3, :, :, 2] = lp[3:].astype(np.float16)

    # 3,4: next 3d / 7d sum (log1p of sum)
    cs = np.zeros((T_end + 1, N_STORES, N_FAMILIES), dtype=np.float32)
    cs[1:] = np.cumsum(p, axis=0)
    t = np.arange(T_end)
    s3 = cs[np.minimum(t + 4, T_end)] - cs[np.minimum(t + 1, T_end)]
    s7 = cs[np.minimum(t + 8, T_end)] - cs[np.minimum(t + 1, T_end)]
    p3 = cs[t] - cs[np.maximum(t - 3, 0)]
    out[:, :, :, 3] = np.log1p(np.maximum(s3, 0.0)).astype(np.float16)
    out[:, :, :, 4] = np.log1p(np.maximum(s7, 0.0)).astype(np.float16)
    out[:, :, :, 5] = np.log1p(np.maximum(p3, 0.0)).astype(np.float16)

    # 6: days_to_next_promo (1..16, 0 if >0 tomorrow; 16 if none within 16d)
    pos = p > 0.0
    d_next = np.full((N_STORES, N_FAMILIES), 16, dtype=np.int16)
    for ti in range(T_end - 1, -1, -1):
        out[ti, :, :, 6] = d_next.astype(np.float16)
        d_next = np.where(pos[ti], 1, np.minimum(d_next + 1, 16))

    # 7: days_since_last_promo (0 if promo today; capped 60)
    d_prev = np.full((N_STORES, N_FAMILIES), 60, dtype=np.int16)
    for ti in range(T_end):
        d_prev = np.where(pos[ti], 0, np.minimum(d_prev + 1, 60))
        out[ti, :, :, 7] = d_prev.astype(np.float16)

    return out


def compute_cond_promo_v14(
    panel: PanelV11,
    promos_full: np.ndarray,
    cutoff: int,
    window: int = 180,
    alpha: float = 5.0,
) -> np.ndarray:
    """Conditional trailing-180d log1p(sales) given promo>0 vs promo==0, indexed by exclusive origin `o`."""
    y = panel.log_sales[:cutoff].astype(np.float64)
    p = promos_full[:cutoff].astype(np.float64) > 0.0
    op = panel.opened[:cutoff, :, None].astype(np.float64)
    pm = p.astype(np.float64) * op
    npm = (~p).astype(np.float64) * op

    def _pref(arr: np.ndarray) -> np.ndarray:
        cs = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
        cs[1:] = np.cumsum(arr, axis=0)
        return cs

    cs_sp = _pref(y * pm)
    cs_cp = _pref(pm)
    cs_sn = _pref(y * npm)
    cs_cn = _pref(npm)
    del pm, npm

    o_idx = np.arange(cutoff + 1)
    lo = np.maximum(0, o_idx - window)
    sp = cs_sp[o_idx] - cs_sp[lo]
    cp = cs_cp[o_idx] - cs_cp[lo]
    sn = cs_sn[o_idx] - cs_sn[lo]
    cn = cs_cn[o_idx] - cs_cn[lo]

    tot_c = cp + cn
    mean_all = (sp + sn) / np.maximum(tot_c, 1.0)
    mp = np.where(cp > 0, sp / np.maximum(cp, 1.0), mean_all)
    mn = np.where(cn > 0, sn / np.maximum(cn, 1.0), mean_all)
    pfrac = cp / np.maximum(tot_c, 1.0)

    # Family-level weighted raw lift prior (strictly at each o)
    n_eff = np.minimum(cp, cn)
    raw_lift = np.where(n_eff > 0, np.clip(mp - mn, -2.5, 2.5), 0.0)
    fam_num = (raw_lift * n_eff).sum(axis=1, keepdims=True)
    fam_den = n_eff.sum(axis=1, keepdims=True)
    fam_prior = np.where(fam_den > 0, fam_num / np.maximum(fam_den, 1.0), 0.0)
    lift_eb = (raw_lift * n_eff + alpha * fam_prior) / (n_eff + alpha)

    out = np.empty((cutoff + 1, N_STORES, N_FAMILIES, 4), dtype=np.float16)
    out[..., 0] = mp.astype(np.float16)
    out[..., 1] = mn.astype(np.float16)
    out[..., 2] = pfrac.astype(np.float16)
    out[..., 3] = lift_eb.astype(np.float16)
    return out


def compute_dow_ewma_v14(
    panel: PanelV11,
    cutoff: int,
    alphas: tuple[float, float] = (0.70, 0.88),
) -> np.ndarray:
    """Strictly causal same-DOW EWMA for days [0..cutoff-1]; entry t uses only {t-7, t-14, ...} < t."""
    y = panel.log_sales[:cutoff].astype(np.float32)
    op = panel.opened[:cutoff]
    out = np.zeros((cutoff, N_STORES, N_FAMILIES, len(alphas)), dtype=np.float16)
    for dow in range(7):
        idx = np.arange(dow, cutoff, 7)
        for ai, a in enumerate(alphas):
            state = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
            seen = np.zeros((N_STORES, N_FAMILIES), dtype=bool)
            for ti in idx:
                out[ti, :, :, ai] = state.astype(np.float16)
                m = op[ti][:, None]
                if m.any():
                    yt = y[ti]
                    first = m & (~seen)
                    upd = m & seen
                    state[first] = yt[first]
                    state[upd] = (1.0 - a) * state[upd] + a * yt[upd]
                    seen |= m
    return out


def compute_fold_feats_v14(panel: PanelV11, fold_name: str, cutoff: int, promos_full: np.ndarray) -> dict[str, np.ndarray]:
    val_end = cutoff + HORIZON - 1
    return {
        "payday_clock_tx_te": compute_payday_clock_tx_te(panel, cutoff, alpha=8.0),
        "promo_lead_v14": compute_promo_lead_v14(promos_full, val_end),
        "cond_promo_v14": compute_cond_promo_v14(panel, promos_full, cutoff, window=180, alpha=5.0),
        "dow_ewma": compute_dow_ewma_v14(panel, cutoff, alphas=(0.70, 0.88)),
    }


def _zero_leakage_self_test(panel: PanelV11) -> None:
    """Mutate raw_sales[cutoff:] = 1e6 and raw_tx[cutoff:] = 1e6 on TEST and verify max_diff == 0.0."""
    import copy

    cutoff = 1688
    promos = load_promos_v12(panel, "TEST")
    clean = compute_fold_feats_v14(panel, "TEST", cutoff, promos)

    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.tx_present = panel.tx_present.copy()
    mut.opened = panel.opened.copy()
    mut.raw_sales[cutoff:] = 1e6
    mut.log_sales[cutoff:] = np.log1p(1e6)
    mut.raw_tx[cutoff:] = 1e6
    mut.tx_present[cutoff:] = True
    mut.opened[cutoff:] = True
    corrupted = compute_fold_feats_v14(mut, "TEST", cutoff, promos)

    max_diff = 0.0
    for k in clean:
        diff = float(np.max(np.abs(clean[k].astype(np.float64) - corrupted[k].astype(np.float64))))
        max_diff = max(max_diff, diff)
        assert diff == 0.0, f"LEAKAGE DETECTED in {k}: max_diff={diff}"
    print(f"[features_v14] Zero-leakage counterfactual self-test PASSED (max_diff={max_diff:.1f})")


def main() -> None:
    t0 = time.time()
    V14_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    _zero_leakage_self_test(panel)

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        promos = load_promos_v12(panel, fs.name)
        feats = compute_fold_feats_v14(panel, fs.name, fs.cutoff, promos)
        out_path = V14_DIR / f"feats_{fs.name}.npz"
        np.savez_compressed(out_path, **feats)
        sz = out_path.stat().st_size / 1e6
        print(
            f"[features_v14] Saved {fs.name:4s} cutoff={fs.cutoff} -> {out_path.name} ({sz:.2f} MB) in {time.time() - tf:.2f}s"
        )
        del feats, promos
        gc.collect()

    print(f"[features_v14] Done all folds in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
