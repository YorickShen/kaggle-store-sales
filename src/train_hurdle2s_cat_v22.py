"""Track 3 (v22): Explicit Two-Stage Calibrated Hurdle (`CatBoost-GPU` / optional `LightGBM`).

Directly targets the `60.0%` MSE on `y <= 10` and `18.8%` MSE on `y == 0` (`HARDWARE`,
`LINGERIE`, `MAGAZINES`, `PET SUPPLIES`, `SEAFOOD`, `LADIESWEAR`, `HOME APPLIANCES`)
via the exact mathematical identity (since `log1p(0) == 0`):
    E[log1p(Y) | X] = P(Y > 0 | X) * E[log1p(Y) | Y > 0, X]

Stage A (Binary Logloss classifier):
  - Predicts `p_pos = P(Y > 0 | < o_t)` using explicit intermittent zero-run features:
    `days_since_last_nonzero`, `days_since_last_zero`, `ewma_nonzero_{7,14,28,56,180}`,
    `nz_trend`, `dow_nonzero_rate_84`, `croston_interval_91`, `open_prob`,
    `promo_trans_v18` (8d), `features_basket_v20` (20d), `pos_q50_91`, `pos_skew_91`,
    `burst_ratio_91`, `in_med_zr`, `store_age_log`, `is_young_store`, calendar, horizon.
  - Inner ES on `[cutoff-16, cutoff)` (`< cutoff`) + optional 1-param Platt temperature
    scaling fitted strictly on inner holdout (kept only if inner Logloss improves).
Stage B (Positive-only regressor, `raw_sales > 0.0` ONLY):
  - Predicts `y_pos_rel = log1p(y) - base_pos_ewma_dow` over strictly `< o_t` multi-scale
    positive-day baseline (EB-shrunk to chain family positive mean) + EB-shrunk positive DOW.
  - Reconstructs `mu_pos = clip(base_pos_ewma_dow + pred_pos_rel, 0, 18)`.

Window: 540-day modern+seasonal window (`lo = max(120, cutoff - 540)`).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_hurdle2s_cat_v22 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_hurdle2s_cat_v22 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_hurdle2s_cat_v22 --backend cat
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_hurdle2s_cat_v22 --backend lgb
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    TEST_FOLD_V11,
    PanelV11,
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.features_v18 import (
    compute_causal_calendar_v18,
    compute_promo_transition_features,
)
from src.open_prob_v19 import predict_open_probability

V22_DIR = DATA_PROCESSED_DIR / "v22"
V21_OOF_PATH = DATA_PROCESSED_DIR / "v21" / "oof_ensemble_v21.npy"
WIN_DAYS = 540
V20_TEST_LOGM = 3.594854


def _encode_store_meta(panel: PanelV11) -> dict[str, np.ndarray]:
    meta = panel.store_meta
    types = meta["type"].astype(str).to_numpy()
    cities = meta["city"].astype(str).to_numpy()
    clusters = meta["cluster"].astype(np.int32).to_numpy()
    type_vocab = sorted(set(types.tolist()))
    city_vocab = sorted(set(cities.tolist()))
    cl_vocab = sorted(set(clusters.tolist()))
    return {
        "type_code": np.array([type_vocab.index(x) for x in types], dtype=np.int32),
        "city_code": np.array([city_vocab.index(x) for x in cities], dtype=np.int32),
        "cluster_code": np.array([cl_vocab.index(int(x)) for x in clusters], dtype=np.int32),
    }


def _build_fold_ctx(panel: PanelV11, fold_name: str, cutoff: int) -> dict[str, np.ndarray]:
    T_end = cutoff + HORIZON
    pr_fold = load_promos_v12(panel, fold_name)
    pr = np.clip(pr_fold[:T_end].astype(np.float32), 0.0, None)
    lp = np.log1p(pr).astype(np.float32)

    y = panel.log_sales[:cutoff].astype(np.float64)
    r = panel.raw_sales[:cutoff].astype(np.float64)
    op = panel.opened[:cutoff].astype(bool)
    op_f = op.astype(np.float64)[:, :, None]
    is_pos = (r > 0.0) & op[:, :, None]
    pos_f = is_pos.astype(np.float64)

    pr_pos = (pr[:cutoff] > 0.0) & op[:, :, None]
    pr_zero = (pr[:cutoff] == 0.0) & op[:, :, None]
    mp_f = pr_pos.astype(np.float64)
    m0_f = pr_zero.astype(np.float64)

    fo_store = np.full(N_STORES, cutoff, dtype=np.int32)
    for s in range(N_STORES):
        idxs = np.flatnonzero(op[:, s])
        if len(idxs) > 0:
            fo_store[s] = int(idxs[0])

    # Prefix sums strictly < cutoff
    cs_op = np.zeros((cutoff + 1, N_STORES, 1), dtype=np.float64)
    cs_pos = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_ypos = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_ypos2 = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_yp = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_op_p = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_y0 = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_op_0 = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_op[1:] = np.cumsum(op_f, axis=0)
    cs_pos[1:] = np.cumsum(pos_f, axis=0)
    cs_ypos[1:] = np.cumsum(y * pos_f, axis=0)
    cs_ypos2[1:] = np.cumsum((y * y) * pos_f, axis=0)
    cs_yp[1:] = np.cumsum(y * mp_f, axis=0)
    cs_op_p[1:] = np.cumsum(mp_f, axis=0)
    cs_y0[1:] = np.cumsum(y * m0_f, axis=0)
    cs_op_0[1:] = np.cumsum(m0_f, axis=0)

    # Family chain positive mean prefix sum (cutoff+1, 33) for cold-start/zero-history EB shrinkage
    cs_fpos = cs_pos.sum(axis=1)
    cs_fypos = cs_ypos.sum(axis=1)

    # DOW prefix sums for nonzero rate & positive-only log mean (7, cutoff+1, 54, 33)
    dows_h = panel.dates[:cutoff].dayofweek.to_numpy(dtype=np.int32)
    cs_dow_op = np.zeros((7, cutoff + 1, N_STORES, 1), dtype=np.float64)
    cs_dow_pos = np.zeros((7, cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_dow_ypos = np.zeros((7, cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    for d in range(7):
        md_op = (dows_h == d)[:, None, None] * op_f
        md_pos = (dows_h == d)[:, None, None] * pos_f
        cs_dow_op[d, 1:] = np.cumsum(md_op, axis=0)
        cs_dow_pos[d, 1:] = np.cumsum(md_pos, axis=0)
        cs_dow_ypos[d, 1:] = np.cumsum(y * md_pos, axis=0)

    # Exact causal days_since_last_nonzero & days_since_last_zero (strictly < o, indexed by o)
    days_since_nz = np.full((cutoff + 1, N_STORES, N_FAMILIES), 180.0, dtype=np.float32)
    days_since_z = np.full((cutoff + 1, N_STORES, N_FAMILIES), 180.0, dtype=np.float32)
    cur_nz = np.full((N_STORES, N_FAMILIES), 180.0, dtype=np.float32)
    cur_z = np.full((N_STORES, N_FAMILIES), 180.0, dtype=np.float32)
    for t in range(cutoff):
        op_t = op[t, :, None]
        nz_t = is_pos[t]
        z_t = op_t & (~nz_t)
        cur_nz = np.where(nz_t, 0.0, np.minimum(cur_nz + 1.0, 365.0))
        cur_z = np.where(z_t, 0.0, np.minimum(cur_z + 1.0, 365.0))
        days_since_nz[t + 1] = cur_nz
        days_since_z[t + 1] = cur_z

    # Shared causal v18/v19/v20 feature builders (promo transitions, basket, cal, payday, open_prob)
    pt = compute_promo_transition_features(pr_fold[:T_end])  # (T_end, 54, 33, 8)
    basket = compute_causal_basket_promos(panel, pr_fold, cutoff=cutoff)  # (T_end, 54, 20)
    cal18 = compute_causal_calendar_v18(panel, T_end)  # (T_end, 54, 3)
    pte = compute_payday_clock_tx_te(panel, cutoff=cutoff)[:T_end].astype(np.float32)
    open_ev = predict_open_probability(panel, cutoff=cutoff, run_lengths=True, horizon=HORIZON)

    dates = panel.dates[:T_end]
    doy = dates.dayofyear.to_numpy(dtype=np.float32)
    hol_sum = panel.hol_store[:T_end].sum(axis=2).astype(np.float32)
    hol_nat = panel.hol_store[:T_end, :, 0].astype(np.float32)
    hol_loc = (
        panel.hol_store[:T_end, :, 1].astype(np.float32)
        if panel.hol_store.shape[2] > 1
        else np.zeros((T_end, N_STORES), dtype=np.float32)
    )

    return {
        "cutoff": np.array(cutoff, dtype=np.int32),
        "fo_store": fo_store,
        "pr": pr,
        "lp": lp,
        "y_hist": panel.log_sales[:cutoff].astype(np.float32),
        "r_hist": panel.raw_sales[:cutoff].astype(np.float32),
        "op_hist": op,
        "cs_op": cs_op,
        "cs_pos": cs_pos,
        "cs_ypos": cs_ypos,
        "cs_ypos2": cs_ypos2,
        "cs_yp": cs_yp,
        "cs_op_p": cs_op_p,
        "cs_y0": cs_y0,
        "cs_op_0": cs_op_0,
        "cs_fpos": cs_fpos,
        "cs_fypos": cs_fypos,
        "cs_dow_op": cs_dow_op,
        "cs_dow_pos": cs_dow_pos,
        "cs_dow_ypos": cs_dow_ypos,
        "days_since_nz": days_since_nz,
        "days_since_z": days_since_z,
        "pt": pt,
        "basket": basket,
        "cal18": cal18,
        "pte": pte,
        "open_ev": open_ev,
        "dow": dates.dayofweek.to_numpy(dtype=np.int32),
        "dom": dates.day.to_numpy(dtype=np.float32),
        "sin_doy": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
        "cos_doy": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
        "hol_sum": hol_sum,
        "hol_nat": hol_nat,
        "hol_loc": hol_loc,
    }


def _compute_rows_for_days(
    ctx: dict[str, np.ndarray],
    sm: dict[str, np.ndarray],
    t_arr: np.ndarray,
    o_arr: np.ndarray,
    is_eval: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(X_num, X_cat, base_pos_ewma_dow)` strictly `< o_arr`."""
    n = len(t_arr)
    o = np.asarray(o_arr, dtype=np.int32)
    t = np.asarray(t_arr, dtype=np.int32)
    cutoff = int(ctx["cutoff"])
    assert int(o.max()) <= cutoff

    cs_op = ctx["cs_op"]
    cs_pos = ctx["cs_pos"]
    cs_ypos = ctx["cs_ypos"]
    cs_fpos = ctx["cs_fpos"]
    cs_fypos = ctx["cs_fypos"]

    def _nz_rate(w: int) -> np.ndarray:
        lo = np.maximum(0, o - w)
        den = np.maximum(cs_op[o] - cs_op[lo], 1.0)
        return np.clip((cs_pos[o] - cs_pos[lo]) / den, 0.0, 1.0).astype(np.float32)

    nz7 = _nz_rate(7)
    nz14 = _nz_rate(14)
    nz28 = _nz_rate(28)
    nz56 = _nz_rate(56)
    nz180 = _nz_rate(180)
    nz_trend = nz14 - nz56

    # Croston-style mean inter-arrival interval between positive demand days in trailing 91d (< o)
    lo91 = np.maximum(0, o - 91)
    n_op91 = np.maximum(cs_op[o] - cs_op[lo91], 1.0)
    n_pos91 = cs_pos[o] - cs_pos[lo91]
    croston_int91 = np.where(n_pos91 > 0.0, np.clip(n_op91 / np.maximum(n_pos91, 1.0), 1.0, 91.0), 91.0).astype(np.float32)

    # Multi-scale positive-day mean (< o), EB-shrunk to chain family positive mean
    def _pos_mu(w: int, eb_k: float = 5.0) -> np.ndarray:
        lo = np.maximum(0, o - w)
        c = cs_pos[o] - cs_pos[lo]
        s = cs_ypos[o] - cs_ypos[lo]
        fc = cs_fpos[o] - cs_fpos[lo]
        fs = cs_fypos[o] - cs_fypos[lo]
        f_mu = (fs / np.maximum(fc, 1.0))[:, None, :]
        r_mu = s / np.maximum(c, 1.0)
        return ((c * r_mu + eb_k * f_mu) / (c + eb_k)).astype(np.float32)

    pmu14 = _pos_mu(14, eb_k=5.0)
    pmu28 = _pos_mu(28, eb_k=5.0)
    pmu56 = _pos_mu(56, eb_k=5.0)
    pos_level = (0.60 * pmu28 + 0.40 * pmu56).astype(np.float32)

    # DOW nonzero rate (84d, EB-shrunk k=4 toward nz56) & positive DOW offset (84d, EB-shrunk k=4)
    lo84 = np.maximum(0, o - 84)
    dow_t = ctx["dow"][t]
    idx_n = np.arange(n)
    dow_nz_all = np.zeros((7, n, N_STORES, N_FAMILIES), dtype=np.float32)
    dow_poff_all = np.zeros((7, n, N_STORES, N_FAMILIES), dtype=np.float32)
    p84_base = _pos_mu(84, eb_k=5.0)
    for d in range(7):
        cd_op = cs_op[o] - cs_op[lo84]  # unused; use exact DOW open count
        c_d_op = ctx["cs_dow_op"][d, o] - ctx["cs_dow_op"][d, lo84]
        c_d_pos = ctx["cs_dow_pos"][d, o] - ctx["cs_dow_pos"][d, lo84]
        y_d_pos = ctx["cs_dow_ypos"][d, o] - ctx["cs_dow_ypos"][d, lo84]
        dow_nz_all[d] = ((c_d_pos + 4.0 * nz56) / (c_d_op + 4.0)).astype(np.float32)
        dow_poff_all[d] = ((y_d_pos - c_d_pos * p84_base) / (c_d_pos + 4.0)).astype(np.float32)
        del cd_op
    dow_poff_all -= dow_poff_all.mean(axis=0, keepdims=True)
    dow_nz_84 = dow_nz_all[dow_t, idx_n]
    dow_pos_off = dow_poff_all[dow_t, idx_n]
    base_pos_ewma_dow = np.clip(pos_level + dow_pos_off, 0.0, 18.0).astype(np.float32)

    # Zero-run lengths strictly < o
    log_ds_nz = np.log1p(ctx["days_since_nz"][o]).astype(np.float32)
    log_ds_z = np.log1p(ctx["days_since_z"][o]).astype(np.float32)

    # Promo & spillover features
    p_cur = ctx["pr"][t]
    lp_cur = ctx["lp"][t]
    is_p = (p_cur > 0.0).astype(np.float32)
    pt_t = ctx["pt"][t]
    bask = np.broadcast_to(ctx["basket"][t][:, :, None, :], (n, N_STORES, N_FAMILIES, 20))
    cal18 = np.broadcast_to(ctx["cal18"][t][:, :, None, :], (n, N_STORES, N_FAMILIES, 3))
    pte_b = np.broadcast_to(ctx["pte"][t][:, :, None], (n, N_STORES, N_FAMILIES))
    dow_b = np.broadcast_to(dow_t.astype(np.float32)[:, None, None], (n, N_STORES, N_FAMILIES))
    dom_b = np.broadcast_to(ctx["dom"][t][:, None, None], (n, N_STORES, N_FAMILIES))
    sdoy_b = np.broadcast_to(ctx["sin_doy"][t][:, None, None], (n, N_STORES, N_FAMILIES))
    cdoy_b = np.broadcast_to(ctx["cos_doy"][t][:, None, None], (n, N_STORES, N_FAMILIES))
    hsum_b = np.broadcast_to(ctx["hol_sum"][t][:, :, None], (n, N_STORES, N_FAMILIES))
    hnat_b = np.broadcast_to(ctx["hol_nat"][t][:, :, None], (n, N_STORES, N_FAMILIES))
    hloc_b = np.broadcast_to(ctx["hol_loc"][t][:, :, None], (n, N_STORES, N_FAMILIES))
    h_frac = np.broadcast_to(((t - o).astype(np.float32) / float(HORIZON))[:, None, None], (n, N_STORES, N_FAMILIES))

    # Exact < o_t static-equivalent features (zero cutoff broadcast!)
    in_med = ((nz91 := _nz_rate(91)) < 1.0) & (nz91 > 0.60)
    in_med = in_med.astype(np.float32)
    c_pos91 = ctx["cs_pos"][o] - ctx["cs_pos"][lo91]
    s_pos91 = ctx["cs_ypos"][o] - ctx["cs_ypos"][lo91]
    s2_pos91 = ctx["cs_ypos2"][o] - ctx["cs_ypos2"][lo91]
    pos_mu91 = (s_pos91 / np.maximum(c_pos91, 1.0)).astype(np.float32)
    pos_std91 = np.sqrt(np.maximum(s2_pos91 / np.maximum(c_pos91, 1.0) - pos_mu91 * pos_mu91, 0.0)).astype(np.float32)

    age_s = np.maximum(o[:, None] - ctx["fo_store"][None, :], 0).astype(np.float32)
    sage = np.broadcast_to(np.log1p(age_s)[:, :, None], (n, N_STORES, N_FAMILIES)).astype(np.float32)
    syoung = np.broadcast_to((age_s < 180.0)[:, :, None].astype(np.float32), (n, N_STORES, N_FAMILIES))

    lo365 = np.maximum(0, o - 365)
    np_ = ctx["cs_op_p"][o] - ctx["cs_op_p"][lo365]
    n0_ = ctx["cs_op_0"][o] - ctx["cs_op_0"][lo365]
    sp_ = ctx["cs_yp"][o] - ctx["cs_yp"][lo365]
    s0_ = ctx["cs_y0"][o] - ctx["cs_y0"][lo365]
    f_np = np_.sum(axis=1, keepdims=True)
    f_n0 = n0_.sum(axis=1, keepdims=True)
    f_mup = np.where(f_np > 0, sp_.sum(axis=1, keepdims=True) / np.maximum(f_np, 1.0), 0.0)
    f_mu0 = np.where(f_n0 > 0, s0_.sum(axis=1, keepdims=True) / np.maximum(f_n0, 1.0), 0.0)
    fam_lift_raw = np.where((f_np > 0) & (f_n0 > 0), np.clip(f_mup - f_mu0, -1.5, 2.5), 0.0)
    has_both = (np_ > 0) & (n0_ > 0)
    raw_lift = np.where(has_both, np.clip(sp_ / np.maximum(np_, 1.0) - s0_ / np.maximum(n0_, 1.0), -1.5, 2.5), fam_lift_raw)
    eff_n = np.where(has_both, (np_ * n0_) / np.maximum(np_ + n0_, 1.0), 0.0)
    sf_lift = ((eff_n * raw_lift + 15.0 * fam_lift_raw) / (eff_n + 15.0)).astype(np.float32)
    sf_pr91 = np.clip((ctx["cs_op_p"][o] - ctx["cs_op_p"][lo91]) / n_op91, 0.0, 1.0).astype(np.float32)

    if is_eval:
        op_b = np.broadcast_to(ctx["open_ev"][:, :, None], (n, N_STORES, N_FAMILIES))
    else:
        op_b = np.ones((n, N_STORES, N_FAMILIES), dtype=np.float32)

    base_stack = np.stack([
        base_pos_ewma_dow, pos_level, pmu14, pmu28, pmu56, pmu14 - pmu56, dow_pos_off,
        nz7, nz14, nz28, nz56, nz180, nz_trend, dow_nz_84, croston_int91,
        log_ds_nz, log_ds_z,
        in_med, pos_mu91, pos_std91, sage, syoung, op_b, pte_b,
        lp_cur, is_p, sf_lift, sf_pr91,
        dow_b, dom_b, sdoy_b, cdoy_b, hsum_b, hnat_b, hloc_b, h_frac,
    ], axis=-1).astype(np.float32)  # (n, 54, 33, 36)

    X_num = np.concatenate([base_stack, pt_t, bask, cal18], axis=-1).astype(np.float32)
    X_num = np.nan_to_num(X_num, nan=0.0, posinf=18.0, neginf=-18.0)

    s_g = np.broadcast_to(np.arange(N_STORES, dtype=np.int32)[None, :, None], (n, N_STORES, N_FAMILIES))
    f_g = np.broadcast_to(np.arange(N_FAMILIES, dtype=np.int32)[None, None, :], (n, N_STORES, N_FAMILIES))
    tc_g = np.broadcast_to(sm["type_code"][None, :, None], (n, N_STORES, N_FAMILIES))
    cl_g = np.broadcast_to(sm["cluster_code"][None, :, None], (n, N_STORES, N_FAMILIES))
    ct_g = np.broadcast_to(sm["city_code"][None, :, None], (n, N_STORES, N_FAMILIES))
    X_cat = np.stack([s_g, f_g, tc_g, cl_g, ct_g], axis=-1).astype(np.int32)

    tot = n * N_STORES * N_FAMILIES
    return X_num.reshape(tot, -1), X_cat.reshape(tot, -1), base_pos_ewma_dow.reshape(tot)


def _sample_train_hurdle(
    panel: PanelV11,
    ctx: dict[str, np.ndarray],
    sm: dict[str, np.ndarray],
    seed: int = 2204,
    max_rows: int = 900_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cutoff = int(ctx["cutoff"])
    lo = max(120, cutoff - WIN_DAYS)
    days = np.arange(lo, cutoff, dtype=np.int32)
    days = days[~panel.is_quake_acute[days]]
    rng = np.random.default_rng(seed)

    step = max(1, len(days) // 260)
    sub_days = days[::step]
    if days[-1] not in sub_days:
        sub_days = np.append(sub_days, days[-1])
    tail_days = days[days >= cutoff - HORIZON]
    all_days = np.unique(np.concatenate([sub_days, tail_days]))

    h_a = rng.integers(1, HORIZON + 1, size=len(all_days), dtype=np.int32)
    h_b = ((h_a - 1 + 8) % HORIZON) + 1
    ts_all = np.concatenate([all_days, all_days])
    os_all = np.maximum(np.concatenate([all_days - h_a, all_days - h_b]), 56)

    keep_prob = min(1.0, max_rows / float(max(len(ts_all) * N_STORES * N_FAMILIES, 1)))
    Xs, Cs, Bs, Ys, Ps, Ws, Ts = [], [], [], [], [], [], []
    for left in range(0, len(ts_all), 24):
        sl = slice(left, left + 24)
        tb, ob = ts_all[sl], os_all[sl]
        xn, xc, bp = _compute_rows_for_days(ctx, sm, tb, ob, is_eval=False)
        yb = ctx["y_hist"][tb].reshape(-1)
        rb = ctx["r_hist"][tb].reshape(-1)
        opb = np.broadcast_to(ctx["op_hist"][tb][:, :, None], (len(tb), N_STORES, N_FAMILIES)).reshape(-1)
        tb_flat = np.repeat(tb, N_STORES * N_FAMILIES)
        is_tail = tb_flat >= (cutoff - HORIZON)
        sel = opb & ((rng.random(len(opb)) < keep_prob) | is_tail)
        if not sel.any():
            continue
        age = (cutoff - 1 - tb_flat[sel]).astype(np.float32)
        w = 0.25 + 0.75 * np.exp2(-age / 240.0) + 0.50 * np.exp(-0.5 * ((age - 365.0) / 18.0) ** 2)
        Xs.append(xn[sel].astype(np.float16))
        Cs.append(xc[sel].astype(np.int16))
        Bs.append(bp[sel].astype(np.float32))
        Ys.append(yb[sel].astype(np.float32))
        Ps.append((rb[sel] > 0.0).astype(np.int8))
        Ws.append(w.astype(np.float32))
        Ts.append(tb_flat[sel].astype(np.int32))
    return (
        np.concatenate(Xs, 0),
        np.concatenate(Cs, 0),
        np.concatenate(Bs, 0),
        np.concatenate(Ys, 0),
        np.concatenate(Ps, 0),
        np.concatenate(Ws, 0),
        np.concatenate(Ts, 0),
    )


def _fit_platt_temp(probs: np.ndarray, y_bin: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-5, 1.0 - 1e-5)
    z = logit(p)
    yb = y_bin.astype(np.float64)

    def _nll(temp: float) -> float:
        q = np.clip(expit(z / temp), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(yb * np.log(q) + (1.0 - yb) * np.log(1.0 - q)))

    ll_raw = _nll(1.0)
    res = minimize_scalar(_nll, bounds=(0.75, 1.45), method="bounded")
    if res.success and res.fun < ll_raw - 1e-5:
        return float(res.x)
    return 1.0


def _fit_predict_cat(
    X_n, X_c, b_pos, y, is_pos, w, t_flat, Xe_n, Xe_c, be_pos, cutoff: int, n_seeds: int = 2
) -> tuple[np.ndarray, dict[str, float]]:
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    n_num, n_cat = X_n.shape[1], X_c.shape[1]
    cat_cols = [f"c{j}" for j in range(n_cat)]

    def _df(xn, xc):
        df = pd.DataFrame(xn.astype(np.float32), columns=[f"n{i}" for i in range(n_num)])
        for j in range(n_cat):
            df[f"c{j}"] = xc[:, j].astype(np.int32)
        return df

    es_cut = cutoff - HORIZON
    m_etr = t_flat < es_cut
    m_evl = t_flat >= es_cut

    # Stage A: Binary Logloss classifier
    p_etr_a = Pool(_df(X_n[m_etr], X_c[m_etr]), label=is_pos[m_etr], weight=w[m_etr], cat_features=cat_cols)
    p_evl_a = Pool(_df(X_n[m_evl], X_c[m_evl]), label=is_pos[m_evl], cat_features=cat_cols)
    mes_a = CatBoostClassifier(
        loss_function="Logloss", eval_metric="Logloss", task_type="GPU",
        iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=15.0,
        random_seed=42, early_stopping_rounds=60, verbose=False,
    )
    mes_a.fit(p_etr_a, eval_set=p_evl_a, use_best_model=True)
    raw_es_a = int(mes_a.get_best_iteration() or 250)
    best_it_a = int(np.clip(round(raw_es_a * 1.08), 150, 1200))
    val_probs = mes_a.predict_proba(p_evl_a)[:, 1]
    platt_t = _fit_platt_temp(val_probs, is_pos[m_evl])
    del mes_a, p_etr_a, p_evl_a

    p_tr_a = Pool(_df(X_n, X_c), label=is_pos, weight=w, cat_features=cat_cols)
    p_ev = Pool(_df(Xe_n, Xe_c), cat_features=cat_cols)
    probs_l = []
    for si in range(n_seeds):
        clf = CatBoostClassifier(
            loss_function="Logloss", task_type="GPU",
            iterations=best_it_a, learning_rate=0.04, depth=6, l2_leaf_reg=15.0,
            random_seed=2240 + si * 101 + cutoff % 97, verbose=False,
        )
        clf.fit(p_tr_a)
        pr = np.clip(clf.predict_proba(p_ev)[:, 1], 1e-5, 1.0 - 1e-5)
        if abs(platt_t - 1.0) > 1e-4:
            pr = expit(logit(pr) / platt_t)
        probs_l.append(pr)
        del clf
    del p_tr_a
    p_pos = np.mean(probs_l, axis=0).astype(np.float32)

    # Stage B: Positive-only regressor (`y > 0` rows only!)
    pos_m = is_pos == 1
    r_pos = (y[pos_m] - b_pos[pos_m]).astype(np.float32)
    m_p_etr = m_etr & pos_m
    m_p_evl = m_evl & pos_m
    p_etr_b = Pool(_df(X_n[m_p_etr], X_c[m_p_etr]), label=(y[m_p_etr] - b_pos[m_p_etr]).astype(np.float32), weight=w[m_p_etr], cat_features=cat_cols)
    p_evl_b = Pool(_df(X_n[m_p_evl], X_c[m_p_evl]), label=(y[m_p_evl] - b_pos[m_p_evl]).astype(np.float32), cat_features=cat_cols)
    mes_b = CatBoostRegressor(
        loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
        iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=25.0,
        random_seed=42, early_stopping_rounds=60, verbose=False,
    )
    mes_b.fit(p_etr_b, eval_set=p_evl_b, use_best_model=True)
    raw_es_b = int(mes_b.get_best_iteration() or 250)
    best_it_b = int(np.clip(round(raw_es_b * 1.08), 150, 1200))
    del mes_b, p_etr_b, p_evl_b

    p_tr_b = Pool(_df(X_n[pos_m], X_c[pos_m]), label=r_pos, weight=w[pos_m], cat_features=cat_cols)
    mus_l = []
    for si in range(n_seeds):
        reg = CatBoostRegressor(
            loss_function="RMSE", task_type="GPU",
            iterations=best_it_b, learning_rate=0.04, depth=6, l2_leaf_reg=25.0,
            random_seed=2245 + si * 103 + cutoff % 97, verbose=False,
        )
        reg.fit(p_tr_b)
        mus_l.append(np.clip(be_pos + reg.predict(p_ev), 0.0, 18.0))
        del reg
    del p_tr_b, p_ev
    mu_pos = np.mean(mus_l, axis=0).astype(np.float32)

    pred = np.clip(p_pos * mu_pos, 0.0, 18.0).astype(np.float32)
    info = {"it_a": best_it_a, "it_b": best_it_b, "platt_t": round(platt_t, 3), "p_mean": round(float(p_pos.mean()), 4)}
    print(f"    [h2s_cat] cut={cutoff} it_a={best_it_a}(raw={raw_es_a}) it_b={best_it_b}(raw={raw_es_b}) T={platt_t:.3f} p_mean={p_pos.mean():.4f}", flush=True)
    return pred, info


def _fit_predict_lgb(
    X_n, X_c, b_pos, y, is_pos, w, t_flat, Xe_n, Xe_c, be_pos, cutoff: int, n_seeds: int = 2
) -> tuple[np.ndarray, dict[str, float]]:
    import lightgbm as lgb

    X_tr = np.concatenate([X_n.astype(np.float32), X_c.astype(np.float32)], axis=1)
    X_ev = np.concatenate([Xe_n.astype(np.float32), Xe_c.astype(np.float32)], axis=1)
    n_num = X_n.shape[1]
    cat_idx = list(range(n_num, X_tr.shape[1]))

    es_cut = cutoff - HORIZON
    m_etr = t_flat < es_cut
    m_evl = t_flat >= es_cut

    pa = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.04,
        "num_leaves": 63, "min_child_samples": 60, "colsample_bytree": 0.7,
        "subsample": 0.8, "subsample_freq": 1, "reg_alpha": 1.0, "reg_lambda": 15.0,
        "force_col_wise": True, "n_jobs": 10, "verbose": -1,
    }
    pb = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.04,
        "num_leaves": 63, "min_child_samples": 80, "colsample_bytree": 0.7,
        "subsample": 0.8, "subsample_freq": 1, "reg_alpha": 1.0, "reg_lambda": 20.0,
        "force_col_wise": True, "n_jobs": 10, "verbose": -1,
    }

    dta = lgb.Dataset(X_tr[m_etr], label=is_pos[m_etr], weight=w[m_etr], categorical_feature=cat_idx, free_raw_data=True)
    dva = lgb.Dataset(X_tr[m_evl], label=is_pos[m_evl], reference=dta, categorical_feature=cat_idx, free_raw_data=True)
    ma = lgb.train({**pa, "seed": 42}, dta, num_boost_round=1200, valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False)])
    raw_es_a = int(ma.best_iteration or 250)
    it_a = int(np.clip(round(raw_es_a * 1.08), 150, 1200))
    platt_t = _fit_platt_temp(ma.predict(X_tr[m_evl]), is_pos[m_evl])
    del ma, dta, dva

    d_full_a = lgb.Dataset(X_tr, label=is_pos, weight=w, categorical_feature=cat_idx, free_raw_data=False)
    probs_l = []
    for si in range(n_seeds):
        clf = lgb.train({**pa, "seed": 2250 + si * 101 + cutoff % 97}, d_full_a, num_boost_round=it_a)
        pr = np.clip(clf.predict(X_ev), 1e-5, 1.0 - 1e-5)
        if abs(platt_t - 1.0) > 1e-4:
            pr = expit(logit(pr) / platt_t)
        probs_l.append(pr)
        del clf
    del d_full_a
    p_pos = np.mean(probs_l, axis=0).astype(np.float32)

    pos_m = is_pos == 1
    m_p_etr = m_etr & pos_m
    m_p_evl = m_evl & pos_m
    dtb = lgb.Dataset(X_tr[m_p_etr], label=(y[m_p_etr] - b_pos[m_p_etr]).astype(np.float32), weight=w[m_p_etr], categorical_feature=cat_idx, free_raw_data=True)
    dvb = lgb.Dataset(X_tr[m_p_evl], label=(y[m_p_evl] - b_pos[m_p_evl]).astype(np.float32), reference=dtb, categorical_feature=cat_idx, free_raw_data=True)
    mb = lgb.train({**pb, "seed": 42}, dtb, num_boost_round=1200, valid_sets=[dvb], callbacks=[lgb.early_stopping(60, verbose=False)])
    raw_es_b = int(mb.best_iteration or 250)
    it_b = int(np.clip(round(raw_es_b * 1.08), 150, 1200))
    del mb, dtb, dvb

    d_full_b = lgb.Dataset(X_tr[pos_m], label=(y[pos_m] - b_pos[pos_m]).astype(np.float32), weight=w[pos_m], categorical_feature=cat_idx, free_raw_data=False)
    mus_l = []
    for si in range(n_seeds):
        reg = lgb.train({**pb, "seed": 2255 + si * 103 + cutoff % 97}, d_full_b, num_boost_round=it_b)
        mus_l.append(np.clip(be_pos + reg.predict(X_ev), 0.0, 18.0))
        del reg
    del d_full_b
    mu_pos = np.mean(mus_l, axis=0).astype(np.float32)

    pred = np.clip(p_pos * mu_pos, 0.0, 18.0).astype(np.float32)
    info = {"it_a": it_a, "it_b": it_b, "platt_t": round(platt_t, 3), "p_mean": round(float(p_pos.mean()), 4)}
    print(f"    [h2s_lgb] cut={cutoff} it_a={it_a}(raw={raw_es_a}) it_b={it_b}(raw={raw_es_b}) T={platt_t:.3f} p_mean={p_pos.mean():.4f}", flush=True)
    return pred, info


def _self_test(panel: PanelV11) -> None:
    sm = _encode_store_meta(panel)
    rng = np.random.default_rng(2204)
    for label, fs in (("F4_eval", FOLDS_V11[3]), ("S16_eval", FOLDS_V11[5]), ("inner_1576", None)):
        o = 1576 if fs is None else fs.cutoff
        fname = "F4" if fs is None else fs.name
        pan_mut = copy.copy(panel)
        rs = panel.raw_sales.copy()
        rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy()
        tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy()
        op[o:] = ~op[o:]
        pan_mut.raw_sales = rs
        pan_mut.log_sales = np.log1p(rs).astype(np.float32)
        pan_mut.raw_tx = tx
        pan_mut.opened = op

        ctx1 = _build_fold_ctx(panel, fname, o)
        ctx2 = _build_fold_ctx(pan_mut, fname, o)
        t_ev = np.arange(o, o + HORIZON, dtype=np.int32)
        o_ev = np.full(HORIZON, o, dtype=np.int32)
        x1, c1, b1 = _compute_rows_for_days(ctx1, sm, t_ev, o_ev, is_eval=True)
        x2, c2, b2 = _compute_rows_for_days(ctx2, sm, t_ev, o_ev, is_eval=True)
        d = max(float(np.max(np.abs(x1 - x2))), float(np.max(np.abs(c1 - c2))), float(np.max(np.abs(b1 - b2))))
        assert d == 0.0, f"LEAKAGE in train_hurdle2s_cat_v22 {label}: max_abs_diff={d}"
        assert np.isfinite(x1).all() and np.isfinite(b1).all()
        print(f"[self-test] train_hurdle2s_cat_v22 {label:10s} (o={o}): max_abs_diff={d:.1f} F_num={x1.shape[1]}", flush=True)
    print("[train_hurdle2s_cat_v22] Triple counterfactual zero-leakage self-test PASSED.", flush=True)


def _run_smoke(panel: PanelV11, backend: str, n_seeds: int, max_rows: int) -> None:
    sm = _encode_store_meta(panel)
    y_log, y_raw, opened = get_fold_ground_truth(panel)
    v21 = np.load(V21_OOF_PATH).astype(np.float64)
    si = panel.school_idx
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[si] = False

    f4 = FOLDS_V11[3]
    op_f4 = opened[f4.index] & panel.opened[: f4.cutoff].any(axis=0)[None, :]
    yt_f4 = y_log[f4.index]
    r_v21_32 = (v21[f4.index][:, :, m32] - yt_f4[:, :, m32])[op_f4].ravel()

    t0 = time.time()
    fn = _fit_predict_cat if backend == "cat" else _fit_predict_lgb
    preds = {}
    for fs in (f4, TEST_FOLD_V11):
        ctx = _build_fold_ctx(panel, fs.name, fs.cutoff)
        Xn, Xc, bp, y, isp, w, tf = _sample_train_hurdle(panel, ctx, sm, seed=2204, max_rows=max_rows)
        t_ev = np.arange(fs.cutoff, fs.cutoff + HORIZON, dtype=np.int32)
        o_ev = np.full(HORIZON, fs.cutoff, dtype=np.int32)
        Xen, Xec, be = _compute_rows_for_days(ctx, sm, t_ev, o_ev, is_eval=True)
        pr, _ = fn(Xn, Xc, bp, y, isp, w, tf, Xen, Xec, be, fs.cutoff, n_seeds=n_seeds)
        preds[fs.name] = (pr.reshape(HORIZON, N_STORES, N_FAMILIES) * ctx["open_ev"][:, :, None]).astype(np.float32)

    p_f4 = preds["F4"]
    p_te = preds["TEST"]
    d32 = (p_f4[:, :, m32] - yt_f4[:, :, m32])[op_f4]
    f4_32 = float(np.sqrt(np.mean(d32 * d32)))
    f4_bias = float(d32.mean())
    corr32 = float(np.corrcoef(d32.ravel(), r_v21_32)[0, 1])
    z_m = (y_raw[f4.index] == 0.0) & op_f4[:, :, None]
    all_m = op_f4[:, :, None] & np.ones((1, 1, N_FAMILIES), dtype=bool)
    z_mse = float(((p_f4 - yt_f4) ** 2)[z_m].sum() / ((p_f4 - yt_f4) ** 2)[all_m].sum())
    t_logm = float(p_te.mean())
    t_delta = t_logm - V20_TEST_LOGM
    passed = (z_mse < 0.178) and (corr32 < 0.975) and (abs(f4_bias) <= 0.030) and (abs(t_delta) <= 0.020)
    print(
        f"[SMOKE h2s_{backend}] ({time.time()-t0:.1f}s) F4_32f={f4_32:.5f} F4_bias={f4_bias:+.4f} "
        f"corr32={corr32:.4f} z_mse={z_mse:.4f} TEST_logm={t_logm:.5f}(d={t_delta:+.5f}) | PASS={passed}",
        flush=True,
    )


def _run_full(panel: PanelV11, backend: str, n_seeds: int, max_rows: int) -> None:
    model_name = f"hurdle2s_{backend}_basket_v22"
    sm = _encode_store_meta(panel)
    fn = _fit_predict_cat if backend == "cat" else _fit_predict_lgb
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    fold_infos = {}

    t0 = time.time()
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ctx = _build_fold_ctx(panel, fs.name, fs.cutoff)
        Xn, Xc, bp, y, isp, w, t_tr = _sample_train_hurdle(panel, ctx, sm, seed=2204, max_rows=max_rows)
        t_ev = np.arange(fs.cutoff, fs.cutoff + HORIZON, dtype=np.int32)
        o_ev = np.full(HORIZON, fs.cutoff, dtype=np.int32)
        Xen, Xec, be = _compute_rows_for_days(ctx, sm, t_ev, o_ev, is_eval=True)
        pr, info = fn(Xn, Xc, bp, y, isp, w, t_tr, Xen, Xec, be, fs.cutoff, n_seeds=n_seeds)
        pr_3d = np.clip(pr.reshape(HORIZON, N_STORES, N_FAMILIES) * ctx["open_ev"][:, :, None], 0.0, 18.0).astype(np.float32)
        fold_infos[fs.name] = info
        if fs.index >= 0:
            oof[fs.index] = pr_3d
        else:
            test = pr_3d
        print(f"  [{model_name}] Fold {fs.name:4s} done in {time.time()-tf:.1f}s", flush=True)

    metrics = evaluate_oof_v11(oof, panel, label=model_name, verbose=True)
    out = save_model_preds(
        model_name, oof, test,
        meta={"backend": backend, "win_days": WIN_DAYS, "seeds": n_seeds, "max_rows": max_rows, "folds": fold_infos, "metrics_f4_all33": metrics["f4_all33"]},
        out_dir=V22_DIR,
    )
    print(f"Saved {out} ({time.time()-t0:.1f}s total)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--backend", choices=["cat", "lgb"], default="cat")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--max-rows", type=int, default=900_000)
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _self_test(panel)
        return
    if args.smoke_test:
        _run_smoke(panel, args.backend, args.seeds, args.max_rows)
        return
    _run_full(panel, args.backend, args.seeds, args.max_rows)


if __name__ == "__main__":
    main()
