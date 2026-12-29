"""Track 1 (v22): Two-Regime Decoupled `SCHOOL AND OFFICE SUPPLIES` Specialists.

Built on the exact domain physics verified via read-only forensic X-ray:
  1. `p > 0` regime (Back-to-School promo wave):
     In 2016-2017, `log1p(sales)` is nearly LINEAR in raw `onpromotion` with a fold-invariant
     slope (`2016-08: +0.385*p`, `2017-04: +0.384*p`, `2017-08: +0.406*p`, `corr=0.9614`).
     Standard `log1p(p)` saturates and trees cap `Store 47` at its 2016 ceiling (-20.3% drop!).
     Causal weighted Ridge `PromoLaw` (`[1, p, lp, p*sc, lp*sc, p*sie, lp*sie, sc, sat, sun]`
     + recent store EB residual offset, strictly `< cutoff`) beats `v13` by `-0.070` on `F4`
     and eliminates the `Store 47` cliff drop (`538.4 -> 519..538`).
  2. `p == 0` regime (off-season & pre-promo ramp):
     Clean residual GBDT/Hurdle/TabM models trained strictly on `p == 0` open days over a
     cascading EB trailing `p==0` baseline (`b0 = 0.65*b14 + 0.35*b28` with fallback
     `14->28->56->120->peer_p0`) + DOW + Sierra/Costa BTS calendar phase + `basket_v20`.
     Eliminates all `p > 0` slope-mismatch contamination (`F1=0.425`, `F2=0.420`, `S15≈0.55`).

4 orthogonal specialists (packed with `v13` `sch_lgb_dir` into `school_spec_v22.npz`):
  1. `sch_yoy_cat_v22`   : `PromoLaw(hl=45, eb=21)` on `p>0` + CatBoost-GPU residual on `p==0`
  2. `sch_yoy_lgb_v22`   : `PromoLaw(hl=75, eb=21)` on `p>0` + LightGBM-ET Hurdle residual on `p==0`
  3. `sch_yoy_tabm_v22`  : `TabM (k=32, PLE, bupt_dl)` unbounded neural residual (full-regime
                           using `anchor_promo` directly on `p>0` or `b0` on `p==0` — trained
                           separately on `p==0` with `PromoLaw(hl=60)` on `p>0` + direct `p>0` blend!)
  4. `sch_yoy_ridge_v22` : Pure Two-Regime `PromoLaw(hl=45, eb=21)` + `b0 + doff` (zero-tree baseline)

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_school_v22 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_school_v22 --models cat,lgb,ridge
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_school_v22 --models tabm
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_school_v22 --pack
"""

from __future__ import annotations

import argparse
import copy
import json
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
    FOLDS_V11,
    HORIZON,
    N_STORES,
    SIERRA_SCHOOL_START_DATES,
    PanelV11,
    get_fold_ground_truth,
    load_panel_v11,
)
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.open_prob_v19 import predict_open_probability

V13_DIR = DATA_PROCESSED_DIR / "v13"
V22_DIR = DATA_PROCESSED_DIR / "v22"

HORIZON_OFFSETS: tuple[int, ...] = (1, 4, 8, 12, 16)


def _encode_store_meta(panel: PanelV11) -> dict[str, np.ndarray]:
    meta = panel.store_meta
    types = meta["type"].astype(str).to_numpy()
    cities = meta["city"].astype(str).to_numpy()
    clusters = meta["cluster"].astype(np.int32).to_numpy()
    sierra = (panel.is_sierra > 0.5).astype(np.float32)

    type_vocab = sorted(set(types.tolist()))
    city_vocab = sorted(set(cities.tolist()))
    cl_vocab = sorted(set(clusters.tolist()))
    type_code = np.array([type_vocab.index(x) for x in types], dtype=np.int32)
    city_code = np.array([city_vocab.index(x) for x in cities], dtype=np.int32)
    cl_code = np.array([cl_vocab.index(int(x)) for x in clusters], dtype=np.int32)

    peer_keys = [(int(sierra[s]), int(type_code[s])) for s in range(N_STORES)]
    peer_vocab = sorted(set(peer_keys))
    peer_id = np.array([peer_vocab.index(k) for k in peer_keys], dtype=np.int32)
    peer_masks = np.stack([peer_id == pid for pid in range(len(peer_vocab))], axis=0)
    reg_masks = np.stack([sierra < 0.5, sierra >= 0.5], axis=0)

    return {
        "sierra": sierra,
        "type_code": type_code,
        "city_code": city_code,
        "cluster_code": cl_code,
        "n_types": np.array(len(type_vocab), dtype=np.int32),
        "n_cities": np.array(len(city_vocab), dtype=np.int32),
        "n_clusters": np.array(len(cl_vocab), dtype=np.int32),
        "peer_masks": peer_masks,
        "reg_masks": reg_masks,
    }


def _calendar_phase_arrays(panel: PanelV11, T_end: int) -> dict[str, np.ndarray]:
    dates = panel.dates[:T_end]
    years = dates.year.to_numpy()
    d_to_sierra = np.zeros(T_end, dtype=np.float32)
    d_to_costa = np.zeros(T_end, dtype=np.float32)
    for yr in sorted(set(years.tolist())):
        s_start = pd.Timestamp(SIERRA_SCHOOL_START_DATES.get(int(yr), f"{int(yr)}-09-04"))
        c_start = pd.Timestamp(f"{int(yr)}-04-20")
        mk = years == yr
        d_to_sierra[mk] = (dates[mk] - s_start).days.astype(np.float32)
        d_to_costa[mk] = (dates[mk] - c_start).days.astype(np.float32)

    doy = dates.dayofyear.to_numpy(dtype=np.float32)
    dow = dates.dayofweek.to_numpy(dtype=np.int32)
    dom = dates.day.to_numpy(dtype=np.float32)
    is_me = dates.is_month_end.astype(np.float32)
    hol_sum = panel.hol_store[:T_end].sum(axis=2).astype(np.float32)
    return {
        "d_to_sierra": d_to_sierra,
        "d_to_costa": d_to_costa,
        "sin_doy": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
        "cos_doy": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
        "dow": dow,
        "dom": dom,
        "is_payday": ((dom == 15.0) | (is_me > 0.5)).astype(np.float32),
        "is_post_payday_16": (dom == 16.0).astype(np.float32),
        "hol_sum": hol_sum,
    }


def _causal_prefix_context(panel: PanelV11, promos_fold: np.ndarray, cutoff: int) -> dict[str, np.ndarray]:
    si = panel.school_idx
    T_end = cutoff + HORIZON
    pr = np.clip(np.asarray(promos_fold[:T_end, :, si], dtype=np.float32), 0.0, None)
    lp = np.log1p(pr).astype(np.float32)

    y_hist = np.asarray(panel.log_sales[:cutoff, :, si], dtype=np.float64)
    r_hist = np.asarray(panel.raw_sales[:cutoff, :, si], dtype=np.float64)
    op_hist = np.asarray(panel.opened[:cutoff], dtype=bool)
    op_clean = op_hist & (~panel.is_quake_acute[:cutoff, None])
    op_f = op_hist.astype(np.float64)

    act_idx = np.flatnonzero(r_hist.sum(axis=1) > 5.0)
    first_active_day = int(act_idx[0]) if len(act_idx) > 0 else max(0, cutoff - 1)

    fo_store = np.full(N_STORES, cutoff, dtype=np.int32)
    for s in range(N_STORES):
        idxs = np.flatnonzero(op_hist[:, s])
        if len(idxs) > 0:
            fo_store[s] = int(idxs[0])

    cs_y = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_op = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_y[1:] = np.cumsum(y_hist * op_f, axis=0)
    cs_op[1:] = np.cumsum(op_f, axis=0)

    is_pos = (r_hist > 0.0) & op_hist
    pos_f = is_pos.astype(np.float64)
    cs_pos = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_ypos = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_pos[1:] = np.cumsum(pos_f, axis=0)
    cs_ypos[1:] = np.cumsum(y_hist * pos_f, axis=0)

    p0_m = (op_clean & (pr[:cutoff] == 0.0)).astype(np.float64)
    cs_yp0 = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_op0 = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_yp0[1:] = np.cumsum(y_hist * p0_m, axis=0)
    cs_op0[1:] = np.cumsum(p0_m, axis=0)

    st_tot_day = panel.log_sales[:cutoff].mean(axis=2).astype(np.float64)
    cs_tot = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_tot[1:] = np.cumsum(st_tot_day * op_f, axis=0)

    cs_lp = np.zeros((T_end + 1, N_STORES), dtype=np.float64)
    cs_lp[1:] = np.cumsum(lp.astype(np.float64), axis=0)

    dows_h = panel.dates[:cutoff].dayofweek.to_numpy(dtype=np.int32)
    cs_dow_yp0 = np.zeros((7, cutoff + 1, N_STORES), dtype=np.float64)
    cs_dow_op0 = np.zeros((7, cutoff + 1, N_STORES), dtype=np.float64)
    cs_dow_pos = np.zeros((7, cutoff + 1, N_STORES), dtype=np.float64)
    cs_dow_op = np.zeros((7, cutoff + 1, N_STORES), dtype=np.float64)
    for d in range(7):
        md = (dows_h == d)[:, None] * op_f
        md0 = (dows_h == d)[:, None] * p0_m
        cs_dow_op[d, 1:] = np.cumsum(md, axis=0)
        cs_dow_pos[d, 1:] = np.cumsum(pos_f * md, axis=0)
        cs_dow_op0[d, 1:] = np.cumsum(md0, axis=0)
        cs_dow_yp0[d, 1:] = np.cumsum(y_hist * md0, axis=0)

    days_since_nz = np.full((cutoff + 1, N_STORES), 180.0, dtype=np.float32)
    days_since_z = np.full((cutoff + 1, N_STORES), 180.0, dtype=np.float32)
    last_open_y = np.zeros((cutoff + 1, N_STORES), dtype=np.float32)
    cur_nz = np.full(N_STORES, 180.0, dtype=np.float32)
    cur_z = np.full(N_STORES, 180.0, dtype=np.float32)
    cur_ly = np.zeros(N_STORES, dtype=np.float32)
    for t in range(cutoff):
        op_t = op_hist[t]
        nz_t = is_pos[t]
        z_t = op_t & (~nz_t)
        cur_ly = np.where(op_t, y_hist[t].astype(np.float32), cur_ly)
        cur_nz = np.where(nz_t, 0.0, np.minimum(cur_nz + 1.0, 365.0))
        cur_z = np.where(z_t, 0.0, np.minimum(cur_z + 1.0, 365.0))
        last_open_y[t + 1] = cur_ly
        days_since_nz[t + 1] = cur_nz
        days_since_z[t + 1] = cur_z

    basket = compute_causal_basket_promos(panel, promos_fold, cutoff=cutoff)
    cal = _calendar_phase_arrays(panel, T_end)

    return {
        "cutoff": np.array(cutoff, dtype=np.int32),
        "first_active_day": np.array(first_active_day, dtype=np.int32),
        "fo_store": fo_store,
        "pr": pr,
        "lp": lp,
        "y_hist": y_hist.astype(np.float32),
        "op_hist": op_hist,
        "op_clean": op_clean,
        "cs_y": cs_y,
        "cs_op": cs_op,
        "cs_pos": cs_pos,
        "cs_ypos": cs_ypos,
        "cs_yp0": cs_yp0,
        "cs_op0": cs_op0,
        "cs_tot": cs_tot,
        "cs_lp": cs_lp,
        "cs_dow_yp0": cs_dow_yp0,
        "cs_dow_op0": cs_dow_op0,
        "cs_dow_pos": cs_dow_pos,
        "cs_dow_op": cs_dow_op,
        "last_open_y": last_open_y,
        "days_since_nz": days_since_nz,
        "days_since_z": days_since_z,
        "basket": basket,
        "cal": cal,
    }


def _peer_agg(arr: np.ndarray, valid_w: np.ndarray, sm: dict[str, np.ndarray]) -> np.ndarray:
    N = arr.shape[0]
    out = np.zeros((N, N_STORES), dtype=np.float64)
    filled = np.zeros((N, N_STORES), dtype=bool)
    for m in sm["peer_masks"]:
        num = (arr[:, m] * valid_w[:, m]).sum(axis=1, keepdims=True)
        den = valid_w[:, m].sum(axis=1, keepdims=True)
        ok = den > 1e-6
        out[:, m] = np.where(ok, num / np.maximum(den, 1e-6), 0.0)
        filled[:, m] = ok
    if not filled.all():
        for rm in sm["reg_masks"]:
            num = (arr[:, rm] * valid_w[:, rm]).sum(axis=1, keepdims=True)
            den = valid_w[:, rm].sum(axis=1, keepdims=True)
            ok = den > 1e-6
            rval = np.where(ok, num / np.maximum(den, 1e-6), 0.0)
            out[:, rm] = np.where(~filled[:, rm], rval, out[:, rm])
    return out.astype(np.float32)


def predict_promo_law_eval(
    ctx: dict[str, np.ndarray],
    sm: dict[str, np.ndarray],
    hl_fit: float = 45.0,
    hl_eb: float = 21.0,
    eb_k: float = 4.0,
    reg_l: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal `< cutoff` Two-Regime PromoLaw predictor for eval window `(16, 54)`.

    Returns `(pred_p (16, 54), pred_0 (16, 54))`.
    """
    o = int(ctx["cutoff"])
    fa = int(ctx["first_active_day"])
    pr = ctx["pr"]
    lp = ctx["lp"]
    yh = ctx["y_hist"]
    oh = ctx["op_clean"]

    # Store scale across 33 families (< o)
    lo90 = max(0, o - 90)
    st_sc = (ctx["cs_tot"][o] - ctx["cs_tot"][lo90]) / np.maximum(ctx["cs_op"][o] - ctx["cs_op"][lo90], 1.0)
    sc_sd = float(np.std(st_sc))
    st_sc_z = ((st_sc - float(np.mean(st_sc))) / (sc_sd if sc_sd > 1e-3 else 1.0)).astype(np.float32)

    # p==0 cascading EB baseline: peer <- 120 <- 56 <- 28 <- 14
    def _p0(w: int) -> tuple[np.ndarray, np.ndarray]:
        lo = min(max(fa, o - w), o)
        den = ctx["cs_op0"][o] - ctx["cs_op0"][lo]
        num = ctx["cs_yp0"][o] - ctx["cs_yp0"][lo]
        return (num / np.maximum(den, 1.0)).astype(np.float32), den.astype(np.float32)

    m14, c14 = _p0(14)
    m28, c28 = _p0(28)
    m56, c56 = _p0(56)
    m120, c120 = _p0(120)
    peer_p0 = _peer_agg(m120[None, :], (c120 >= 3.0).astype(np.float32)[None, :], sm)[0]
    b120 = (c120 * m120 + 3.0 * peer_p0) / (c120 + 3.0)
    b56 = (c56 * m56 + 4.0 * b120) / (c56 + 4.0)
    b28 = (c28 * m28 + 4.0 * b56) / (c28 + 4.0)
    b14 = (c14 * m14 + 4.0 * b28) / (c14 + 4.0)
    b0 = 0.65 * b14 + 0.35 * b28

    lo56 = min(max(fa, o - 56), o)
    doff = np.zeros((7, N_STORES), dtype=np.float32)
    for d in range(7):
        cd = (ctx["cs_dow_op0"][d, o] - ctx["cs_dow_op0"][d, lo56]).astype(np.float32)
        yd = (ctx["cs_dow_yp0"][d, o] - ctx["cs_dow_yp0"][d, lo56]).astype(np.float32)
        doff[d] = (yd - cd * b0) / (cd + 5.0)
    doff -= doff.mean(axis=0, keepdims=True)
    t_ev = np.arange(o, o + HORIZON, dtype=np.int32)
    pred_0 = np.clip(b0[None, :] + doff[ctx["cal"]["dow"][t_ev]], 0.0, 18.0).astype(np.float32)

    # p>0 PromoLaw linear-in-p + log1p(p) + scale + sierra + weekend
    t0 = max(fa, o - 400)
    if o - t0 < 14:
        t0 = max(0, o - 60)
    ts = np.arange(t0, o, dtype=np.int32)

    def _mkX(t_arr: np.ndarray) -> np.ndarray:
        p = pr[t_arr]
        lpa = lp[t_arr]
        sc = np.broadcast_to(st_sc_z[None, :], p.shape)
        sie = np.broadcast_to(sm["sierra"][None, :], p.shape)
        dw = ctx["cal"]["dow"][t_arr]
        sat = np.broadcast_to((dw == 5).astype(np.float32)[:, None], p.shape)
        sun = np.broadcast_to((dw == 6).astype(np.float32)[:, None], p.shape)
        return np.stack([np.ones_like(p), p, lpa, p * sc, lpa * sc, p * sie, lpa * sie, sc, sat, sun], axis=-1)

    mp = oh[ts] & (pr[ts] > 0.0)
    if int(mp.sum()) < 15:
        return pred_0.copy(), pred_0

    Xp = _mkX(ts)
    yp = yh[ts]
    age = (o - 1 - ts).astype(np.float64)[:, None]
    wp = np.exp(-age / hl_fit) * np.ones((1, N_STORES), dtype=np.float64)
    Xf = Xp[mp].astype(np.float64)
    yf = yp[mp].astype(np.float64)
    wf = wp[mp].astype(np.float64)
    sw = np.sqrt(wf)[:, None]
    reg = reg_l * np.eye(Xf.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve((Xf * sw).T @ (Xf * sw) + reg, (Xf * sw).T @ (yf * sw[:, 0]))

    p_hat = np.clip(Xp @ beta, 0.0, 18.0)
    w_eb = np.exp(-age / hl_eb) * mp.astype(np.float64)
    st_eb_off = (((yp - p_hat) * w_eb).sum(axis=0) / (w_eb.sum(axis=0) + eb_k)).astype(np.float32)

    pred_p = np.clip(_mkX(t_ev) @ beta + st_eb_off[None, :], 0.0, 18.0).astype(np.float32)
    return pred_p, pred_0


def build_p0_features(
    ctx: dict[str, np.ndarray],
    sm: dict[str, np.ndarray],
    t_arr: np.ndarray,
    o_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Build clean strictly `< o_arr` features for `p == 0` regime over cascading `b0` anchor."""
    n = len(t_arr)
    o = np.asarray(o_arr, dtype=np.int32)
    t = np.asarray(t_arr, dtype=np.int32)
    cutoff = int(ctx["cutoff"])
    assert int(o.max()) <= cutoff
    fa = int(ctx["first_active_day"])

    def _p0_win(w: int) -> tuple[np.ndarray, np.ndarray]:
        lo = np.minimum(np.maximum(fa, o - w), o)
        num = ctx["cs_yp0"][o] - ctx["cs_yp0"][lo]
        den = ctx["cs_op0"][o] - ctx["cs_op0"][lo]
        return (num / np.maximum(den, 1.0)).astype(np.float32), den.astype(np.float32)

    def _all_win(cs_num: np.ndarray, cs_den: np.ndarray, w: int) -> np.ndarray:
        lo = np.minimum(np.maximum(fa, o - w), o)
        return ((cs_num[o] - cs_num[lo]) / np.maximum(cs_den[o] - cs_den[lo], 1.0)).astype(np.float32)

    m14, c14 = _p0_win(14)
    m28, c28 = _p0_win(28)
    m56, c56 = _p0_win(56)
    m120, c120 = _p0_win(120)
    peer_p0 = _peer_agg(m120, (c120 >= 3.0).astype(np.float32), sm)
    b120 = (c120 * m120 + 3.0 * peer_p0) / (c120 + 3.0)
    b56 = (c56 * m56 + 4.0 * b120) / (c56 + 4.0)
    b28 = (c28 * m28 + 4.0 * b56) / (c28 + 4.0)
    b14 = (c14 * m14 + 4.0 * b28) / (c14 + 4.0)
    b0 = (0.65 * b14 + 0.35 * b28).astype(np.float32)

    cur7 = _all_win(ctx["cs_y"], ctx["cs_op"], 7)
    cur14 = _all_win(ctx["cs_y"], ctx["cs_op"], 14)
    cur28 = _all_win(ctx["cs_y"], ctx["cs_op"], 28)
    cur56 = _all_win(ctx["cs_y"], ctx["cs_op"], 56)
    ewma_pos_28 = _all_win(ctx["cs_ypos"], ctx["cs_pos"], 28)

    def _zr(w: int) -> np.ndarray:
        lo = np.minimum(np.maximum(fa, o - w), o)
        den = np.maximum(ctx["cs_op"][o] - ctx["cs_op"][lo], 1.0)
        return np.clip(1.0 - (ctx["cs_pos"][o] - ctx["cs_pos"][lo]) / den, 0.0, 1.0).astype(np.float32)

    zr7, zr14, zr28, zr91 = _zr(7), _zr(14), _zr(28), _zr(91)

    lo56 = np.minimum(np.maximum(fa, o - 56), o)
    lo84 = np.minimum(np.maximum(fa, o - 84), o)
    dow_t = ctx["cal"]["dow"][t]
    nz84 = ((ctx["cs_pos"][o] - ctx["cs_pos"][lo84]) / np.maximum(ctx["cs_op"][o] - ctx["cs_op"][lo84], 1.0)).astype(np.float32)
    doff = np.zeros((7, n, N_STORES), dtype=np.float32)
    dow_nz = np.zeros((7, n, N_STORES), dtype=np.float32)
    for d in range(7):
        cd0 = (ctx["cs_dow_op0"][d, o] - ctx["cs_dow_op0"][d, lo56]).astype(np.float32)
        yd0 = (ctx["cs_dow_yp0"][d, o] - ctx["cs_dow_yp0"][d, lo56]).astype(np.float32)
        cd = (ctx["cs_dow_op"][d, o] - ctx["cs_dow_op"][d, lo84]).astype(np.float32)
        pd_ = (ctx["cs_dow_pos"][d, o] - ctx["cs_dow_pos"][d, lo84]).astype(np.float32)
        doff[d] = (yd0 - cd0 * b0) / (cd0 + 5.0)
        dow_nz[d] = (pd_ + 4.0 * nz84) / (cd + 4.0)
    doff -= doff.mean(axis=0, keepdims=True)
    idx_n = np.arange(n)
    dow_off = doff[dow_t, idx_n]
    dow_nz_rate = dow_nz[dow_t, idx_n]
    anchor_p0 = np.clip(b0 + dow_off, 0.0, 18.0).astype(np.float32)

    lo90 = np.maximum(0, o - 90)
    st_tot90 = ((ctx["cs_tot"][o] - ctx["cs_tot"][lo90]) / np.maximum(ctx["cs_op"][o] - ctx["cs_op"][lo90], 1.0)).astype(np.float32)
    age_s = np.maximum(o[:, None] - ctx["fo_store"][None, :], 0).astype(np.float32)
    store_age_log = np.log1p(age_s).astype(np.float32)
    is_young = (age_s < 180.0).astype(np.float32)

    peer_b0 = _peer_agg(b0, np.ones_like(b0), sm)
    peer_c7_m_28 = _peer_agg(cur7 - cur28, np.ones_like(cur7), sm)

    # Masked YoY (-364d) strictly < o
    ty1 = t - 364
    y_yoy = np.zeros((n, N_STORES), dtype=np.float32)
    yoy_step = np.zeros((n, N_STORES), dtype=np.float32)
    has_yoy = np.zeros((n, N_STORES), dtype=np.float32)
    valid1 = (ty1 >= fa + 7) & (ty1 + 7 < o)
    if valid1.any():
        iv = np.flatnonzero(valid1)
        tv = ty1[iv]
        ov = o[iv]
        yc = 0.5 * ctx["y_hist"][tv] + 0.25 * ctx["y_hist"][tv - 7] + 0.25 * ctx["y_hist"][tv + 7]
        tot_y = (ctx["cs_y"][tv + 1] - ctx["cs_y"][np.maximum(0, tv - 28)]).sum(axis=1, keepdims=True)
        st_op_y = (ctx["cs_op"][tv + 1] - ctx["cs_op"][np.maximum(0, tv - 28)]) >= 5.0
        hm = (ctx["op_hist"][tv] & st_op_y & (tot_y > 10.0)).astype(np.float32)
        oy = np.maximum(0, ov - 364)
        y_pre14 = ((ctx["cs_y"][oy] - ctx["cs_y"][np.maximum(0, oy - 14)]) / np.maximum(ctx["cs_op"][oy] - ctx["cs_op"][np.maximum(0, oy - 14)], 1.0)).astype(np.float32)
        y_yoy[iv] = yc * hm
        yoy_step[iv] = (yc - y_pre14) * hm
        has_yoy[iv] = hm
    yoy_step_peer = _peer_agg(yoy_step, has_yoy, sm)

    # Region promo context (captures Sierra BTS ramp wave even when store itself has p==0!)
    lo14_o = np.maximum(0, o - 14)
    reg_frac_p = np.zeros((n, N_STORES), dtype=np.float32)
    reg_mean_lp = np.zeros((n, N_STORES), dtype=np.float32)
    reg_lp_d14 = np.zeros((n, N_STORES), dtype=np.float32)
    lp_pre14 = ((ctx["cs_lp"][o] - ctx["cs_lp"][lo14_o]) / np.maximum(o - lo14_o, 1)[:, None]).astype(np.float32)
    for rm in sm["reg_masks"]:
        reg_frac_p[:, rm] = (ctx["pr"][t][:, rm] > 0.0).mean(axis=1, keepdims=True)
        ml = ctx["lp"][t][:, rm].mean(axis=1, keepdims=True)
        reg_mean_lp[:, rm] = ml
        reg_lp_d14[:, rm] = ml - lp_pre14[:, rm].mean(axis=1, keepdims=True)

    cal = ctx["cal"]
    sie = np.broadcast_to(sm["sierra"][None, :], (n, N_STORES))
    ds_b = np.broadcast_to(cal["d_to_sierra"][t][:, None], (n, N_STORES))
    dc_b = np.broadcast_to(cal["d_to_costa"][t][:, None], (n, N_STORES))
    g_s1 = (np.exp(-0.5 * ((ds_b + 25.0) / 10.0) ** 2) * sie).astype(np.float32)
    g_s2 = (np.exp(-0.5 * ((ds_b + 10.0) / 10.0) ** 2) * sie).astype(np.float32)
    g_s3 = (np.exp(-0.5 * ((ds_b - 5.0) / 10.0) ** 2) * sie).astype(np.float32)
    g_c1 = (np.exp(-0.5 * ((dc_b + 10.0) / 15.0) ** 2) * (1.0 - sie)).astype(np.float32)
    g_c2 = (np.exp(-0.5 * ((dc_b - 10.0) / 15.0) ** 2) * (1.0 - sie)).astype(np.float32)

    X_base = np.stack([
        anchor_p0, b0, b14, b28, b56, b120, b14 - b28, b14 - b56,
        cur7, cur14, cur28, cur56, cur7 - cur28, cur14 - cur56, dow_off,
        ctx["last_open_y"][o], ewma_pos_28, st_tot90, store_age_log, is_young,
        peer_b0, peer_c7_m_28, b0 - peer_b0,
        y_yoy, has_yoy, yoy_step, yoy_step_peer,
        zr7, zr14, zr28, zr91,
        np.log1p(ctx["days_since_nz"][o]), np.log1p(ctx["days_since_z"][o]), dow_nz_rate,
        reg_frac_p, reg_mean_lp, reg_lp_d14,
        sie, ds_b, dc_b, sie * ds_b, (1.0 - sie) * dc_b,
        g_s1, g_s2, g_s3, g_c1, g_c2,
        np.broadcast_to(cal["sin_doy"][t][:, None], (n, N_STORES)),
        np.broadcast_to(cal["cos_doy"][t][:, None], (n, N_STORES)),
        np.broadcast_to(dow_t.astype(np.float32)[:, None], (n, N_STORES)),
        np.broadcast_to(cal["dom"][t][:, None], (n, N_STORES)),
        np.broadcast_to(cal["is_payday"][t][:, None], (n, N_STORES)),
        np.broadcast_to(cal["is_post_payday_16"][t][:, None], (n, N_STORES)),
        np.broadcast_to(((t - o).astype(np.float32) / float(HORIZON))[:, None], (n, N_STORES)),
        cal["hol_sum"][t],
    ], axis=-1).astype(np.float32)

    X_num = np.concatenate([X_base, ctx["basket"][t]], axis=-1).astype(np.float32)
    X_num = np.nan_to_num(X_num, nan=0.0, posinf=18.0, neginf=-18.0)

    X_cat = np.stack([
        np.broadcast_to(np.arange(N_STORES, dtype=np.int32)[None, :], (n, N_STORES)),
        np.broadcast_to(sm["type_code"][None, :], (n, N_STORES)),
        np.broadcast_to(sm["cluster_code"][None, :], (n, N_STORES)),
        np.broadcast_to(sm["city_code"][None, :], (n, N_STORES)),
        np.broadcast_to(dow_t[:, None], (n, N_STORES)),
    ], axis=-1).astype(np.int32)

    meta = {
        "n_num": X_num.shape[-1],
        "n_cat": X_cat.shape[-1],
        "cat_cards": [N_STORES, int(sm["n_types"]), int(sm["n_clusters"]), int(sm["n_cities"]), 7],
    }
    return X_num.reshape(n * N_STORES, -1), X_cat.reshape(n * N_STORES, -1), anchor_p0.reshape(n * N_STORES), meta


def _sample_fold(panel: PanelV11, fold_name: str, cutoff: int, sm: dict[str, np.ndarray]) -> dict[str, object]:
    pr_fold = load_promos_v12(panel, fold_name)
    ctx = _causal_prefix_context(panel, pr_fold, cutoff)
    fa = int(ctx["first_active_day"])

    t_start = max(fa + 16, cutoff - 800)
    if cutoff - t_start <= 30:
        t_start = max(fa + 7, cutoff - 60)
    t_base = np.arange(t_start, cutoff, dtype=np.int32)

    ts_list, os_list = [], []
    for h_off in HORIZON_OFFSETS:
        os_ = np.maximum(t_base - h_off, fa + 1)
        valid = os_ < t_base
        if valid.any():
            ts_list.append(t_base[valid])
            os_list.append(os_[valid])
    ts_tr = np.concatenate(ts_list)
    os_tr = np.concatenate(os_list)

    X_num_tr, X_cat_tr, anc_tr, meta = build_p0_features(ctx, sm, ts_tr, os_tr)
    y_mat = panel.log_sales[ts_tr, :, panel.school_idx].astype(np.float32)
    r_mat = panel.raw_sales[ts_tr, :, panel.school_idx].astype(np.float32)
    pr_mat = ctx["pr"][ts_tr]
    # STRICT p == 0 isolation for residual models!
    keep = (panel.opened[ts_tr] & (~panel.is_quake_acute[ts_tr, None]) & (pr_mat == 0.0)).ravel()
    age_mat = (cutoff - 1 - ts_tr).astype(np.float32)[:, None] * np.ones((1, N_STORES), dtype=np.float32)
    w_mat = 0.20 + 0.80 * np.exp(-age_mat / 240.0)

    t_ev = np.arange(cutoff, cutoff + HORIZON, dtype=np.int32)
    o_ev = np.full(HORIZON, cutoff, dtype=np.int32)
    X_num_ev, X_cat_ev, anc_ev, _ = build_p0_features(ctx, sm, t_ev, o_ev)
    p_ev = ctx["pr"][t_ev]
    open_ev = predict_open_probability(panel, cutoff=cutoff, run_lengths=True, horizon=HORIZON)

    pl45_p, pl_0 = predict_promo_law_eval(ctx, sm, hl_fit=45.0, hl_eb=21.0, eb_k=4.0, reg_l=10.0)
    pl75_p, _ = predict_promo_law_eval(ctx, sm, hl_fit=75.0, hl_eb=21.0, eb_k=4.0, reg_l=10.0)
    pl60_p, _ = predict_promo_law_eval(ctx, sm, hl_fit=60.0, hl_eb=21.0, eb_k=4.0, reg_l=10.0)

    return {
        "X_num_tr": X_num_tr[keep],
        "X_cat_tr": X_cat_tr[keep],
        "anc_tr": anc_tr[keep],
        "y_tr": y_mat.ravel()[keep],
        "is_pos_tr": (r_mat.ravel()[keep] > 0.0).astype(np.int32),
        "w_tr": w_mat.ravel()[keep].astype(np.float32),
        "t_flat": np.repeat(ts_tr, N_STORES)[keep],
        "X_num_ev": X_num_ev,
        "X_cat_ev": X_cat_ev,
        "anc_ev": anc_ev,
        "p_ev": p_ev,
        "open_ev": open_ev,
        "pl45_p": pl45_p,
        "pl60_p": pl60_p,
        "pl75_p": pl75_p,
        "pl_0": pl_0,
        "meta": meta,
    }


def _combine_regimes(pred_p0: np.ndarray, pred_p: np.ndarray, p_ev: np.ndarray, open_ev: np.ndarray) -> np.ndarray:
    out = np.where(p_ev > 0.0, pred_p, pred_p0)
    return np.clip(out * open_ev, 0.0, 18.0).astype(np.float32)


def _to_cat_df(X_num: np.ndarray, X_cat: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(X_num, columns=[f"n{i}" for i in range(X_num.shape[1])])
    for j in range(X_cat.shape[1]):
        df[f"c{j}"] = X_cat[:, j].astype(np.int32)
    return df


def _fit_predict_cat(d: dict[str, object], cutoff: int, n_seeds: int = 3) -> np.ndarray:
    from catboost import CatBoostRegressor, Pool

    X_num_tr, X_cat_tr, anc_tr = d["X_num_tr"], d["X_cat_tr"], d["anc_tr"]
    res_tr = d["y_tr"] - anc_tr
    w_tr, t_flat = d["w_tr"], d["t_flat"]
    cat_cols = [f"c{j}" for j in range(X_cat_tr.shape[1])]

    es_cut = cutoff - HORIZON
    m_etr = t_flat < es_cut
    m_evl = t_flat >= es_cut
    if m_etr.sum() < 500 or m_evl.sum() < 100:
        best_it = 300
    else:
        p_etr = Pool(_to_cat_df(X_num_tr[m_etr], X_cat_tr[m_etr]), label=res_tr[m_etr], weight=w_tr[m_etr], cat_features=cat_cols)
        p_evl = Pool(_to_cat_df(X_num_tr[m_evl], X_cat_tr[m_evl]), label=res_tr[m_evl], cat_features=cat_cols)
        mes = CatBoostRegressor(
            loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
            iterations=1200, learning_rate=0.03, depth=6, l2_leaf_reg=25.0,
            random_seed=42, early_stopping_rounds=70, verbose=False,
        )
        mes.fit(p_etr, eval_set=p_evl, use_best_model=True)
        best_it = int(np.clip(round((mes.get_best_iteration() or 220) * 1.08), 120, 1200))
        del mes, p_etr, p_evl

    p_tr = Pool(_to_cat_df(X_num_tr, X_cat_tr), label=res_tr, weight=w_tr, cat_features=cat_cols)
    p_ev = Pool(_to_cat_df(d["X_num_ev"], d["X_cat_ev"]), cat_features=cat_cols)
    preds = []
    for si in range(n_seeds):
        cb = CatBoostRegressor(
            loss_function="RMSE", task_type="GPU",
            iterations=best_it, learning_rate=0.03, depth=6, l2_leaf_reg=25.0,
            random_seed=2201 + si * 101 + cutoff % 97, verbose=False,
        )
        cb.fit(p_tr)
        preds.append(np.clip(d["anc_ev"] + cb.predict(p_ev), 0.0, 18.0))
        del cb
    del p_tr, p_ev
    pred_p0 = np.mean(preds, axis=0).reshape(HORIZON, N_STORES)
    return _combine_regimes(pred_p0, d["pl45_p"], d["p_ev"], d["open_ev"])


def _fit_predict_lgb(d: dict[str, object], cutoff: int, n_seeds: int = 3, hurdle_alpha: float = 0.5) -> np.ndarray:
    import lightgbm as lgb

    X_num_tr, X_cat_tr, anc_tr = d["X_num_tr"], d["X_cat_tr"], d["anc_tr"]
    res_tr = d["y_tr"] - anc_tr
    is_pos_tr, w_tr, t_flat = d["is_pos_tr"], d["w_tr"], d["t_flat"]
    X_tr = np.concatenate([X_num_tr, X_cat_tr.astype(np.float32)], axis=1)
    X_ev = np.concatenate([d["X_num_ev"], d["X_cat_ev"].astype(np.float32)], axis=1)
    cat_idx = list(range(X_num_tr.shape[1], X_tr.shape[1]))

    es_cut = cutoff - HORIZON
    m_etr = t_flat < es_cut
    m_evl = t_flat >= es_cut
    pos_m = is_pos_tr == 1

    base_reg = {
        "objective": "regression", "metric": "rmse", "extra_trees": True,
        "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 25,
        "colsample_bytree": 0.7, "subsample": 0.8, "subsample_freq": 1,
        "reg_alpha": 1.0, "reg_lambda": 20.0, "force_col_wise": True, "n_jobs": 10, "verbose": -1,
    }
    base_cls = {
        "objective": "binary", "metric": "binary_logloss", "extra_trees": True,
        "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 25,
        "colsample_bytree": 0.7, "subsample": 0.8, "subsample_freq": 1,
        "reg_alpha": 1.0, "reg_lambda": 15.0, "force_col_wise": True, "n_jobs": 10, "verbose": -1,
    }

    def _get_es(params, y_a, mask_sub=None):
        mt = m_etr if mask_sub is None else (m_etr & mask_sub)
        mv = m_evl if mask_sub is None else (m_evl & mask_sub)
        if mt.sum() < 400 or mv.sum() < 60:
            return 250
        dt = lgb.Dataset(X_tr[mt], label=y_a[mt], weight=w_tr[mt], categorical_feature=cat_idx, free_raw_data=True)
        dv = lgb.Dataset(X_tr[mv], label=y_a[mv], reference=dt, categorical_feature=cat_idx, free_raw_data=True)
        m = lgb.train(params, dt, num_boost_round=1200, valid_sets=[dv], callbacks=[lgb.early_stopping(70, verbose=False)])
        return int(np.clip(round((m.best_iteration or 180) * 1.08), 120, 1200))

    it_dir = _get_es({**base_reg, "seed": 42}, res_tr)
    it_cls = _get_es({**base_cls, "seed": 42}, is_pos_tr)
    it_pos = _get_es({**base_reg, "seed": 42}, res_tr, mask_sub=pos_m)

    d_dir_full = lgb.Dataset(X_tr, label=res_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
    d_cls_full = lgb.Dataset(X_tr, label=is_pos_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
    d_pos_full = lgb.Dataset(X_tr[pos_m], label=res_tr[pos_m], weight=w_tr[pos_m], categorical_feature=cat_idx, free_raw_data=False)

    preds = []
    for si in range(n_seeds):
        sd = 2202 + si * 103 + cutoff % 97
        m_dir = lgb.train({**base_reg, "seed": sd}, d_dir_full, num_boost_round=it_dir)
        y_dir = np.clip(d["anc_ev"] + m_dir.predict(X_ev), 0.0, 18.0)

        m_cls = lgb.train({**base_cls, "seed": sd}, d_cls_full, num_boost_round=it_cls)
        p_pos = np.clip(m_cls.predict(X_ev), 0.0, 1.0)

        m_pos = lgb.train({**base_reg, "seed": sd}, d_pos_full, num_boost_round=it_pos)
        mu_pos = np.clip(d["anc_ev"] + m_pos.predict(X_ev), 0.0, 18.0)

        preds.append(hurdle_alpha * (p_pos * mu_pos) + (1.0 - hurdle_alpha) * y_dir)
        del m_dir, m_cls, m_pos

    pred_p0 = np.mean(preds, axis=0).reshape(HORIZON, N_STORES)
    return _combine_regimes(pred_p0, d["pl75_p"], d["p_ev"], d["open_ev"])


def _fit_predict_ridge(d: dict[str, object]) -> np.ndarray:
    return _combine_regimes(d["pl_0"], d["pl45_p"], d["p_ev"], d["open_ev"])


def _fit_predict_tabm(d: dict[str, object], cutoff: int, n_seeds: int = 3, epochs: int = 20) -> np.ndarray:
    import torch
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
    from tabm import TabM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_num_tr = d["X_num_tr"].astype(np.float32)
    X_cat_tr = d["X_cat_tr"].astype(np.int64)
    anc_tr = d["anc_tr"].astype(np.float32)
    y_tr = d["y_tr"].astype(np.float32)
    w_tr = d["w_tr"].astype(np.float32)
    X_num_ev = d["X_num_ev"].astype(np.float32)
    X_cat_ev = d["X_cat_ev"].astype(np.int64)
    anc_ev = d["anc_ev"].astype(np.float32)
    cat_cards = d["meta"]["cat_cards"]

    mu_f = X_num_tr.mean(axis=0, keepdims=True)
    sd_f = np.maximum(X_num_tr.std(axis=0, keepdims=True), 1e-3)
    X_tr_s = np.clip((X_num_tr - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    X_ev_s = np.clip((X_num_ev - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    keep_cols = np.where((X_tr_s.max(axis=0) - X_tr_s.min(axis=0)) > 1e-5)[0]
    X_tr_s = X_tr_s[:, keep_cols]
    X_ev_s = X_ev_s[:, keep_cols]

    preds = []
    batch_size = 512
    for si in range(n_seeds):
        seed = 2203 + si * 137 + cutoff % 97
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        sub_idx = rng.choice(len(X_tr_s), size=min(40000, len(X_tr_s)), replace=False)
        bins = compute_bins(torch.from_numpy(X_tr_s[sub_idx]), n_bins=24)
        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")

        model = TabM.make(
            n_num_features=X_tr_s.shape[1],
            cat_cardinalities=cat_cards,
            d_out=1,
            k=32,
            n_blocks=3,
            d_block=256,
            dropout=0.20,
            num_embeddings=num_emb,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=5e-4)
        n_tr = len(X_tr_s)
        steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=8e-5)

        Xt = torch.from_numpy(X_tr_s).to(device)
        Ct = torch.from_numpy(X_cat_tr).to(device)
        At = torch.from_numpy(anc_tr).to(device)
        Yt = torch.from_numpy(y_tr).to(device)
        Wt = torch.from_numpy(w_tr).to(device)
        Xe = torch.from_numpy(X_ev_s).to(device)
        Ce = torch.from_numpy(X_cat_ev).to(device)
        Ae = torch.from_numpy(anc_ev).to(device)

        swa_state, swa_n = None, 0
        swa_ep = max(1, int(epochs * 0.75))
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_k = model(Xt[idx], Ct[idx]).squeeze(-1)
                    pred_k = At[idx].unsqueeze(1) + out_k
                    err2 = (pred_k - Yt[idx].unsqueeze(1)) ** 2
                    loss = (err2.mean(dim=1) * Wt[idx]).sum() / Wt[idx].sum().clamp_min(1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
            if ep >= swa_ep:
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    swa_n = 1
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k].add_(v.detach().float())
                    swa_n += 1

        if swa_state is not None and swa_n > 0:
            model.load_state_dict({k: (v / swa_n).to(model.state_dict()[k].dtype) for k, v in swa_state.items()})

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ok = model(Xe, Ce).squeeze(-1)
            pk = (Ae.unsqueeze(1) + ok).mean(dim=1).float().clamp(0.0, 18.0).cpu().numpy()
        preds.append(pk)
        del model, opt, sched, swa_state, Xt, Ct, At, Yt, Wt, Xe, Ce, Ae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred_p0 = np.mean(preds, axis=0).reshape(HORIZON, N_STORES)
    return _combine_regimes(pred_p0, d["pl60_p"], d["p_ev"], d["open_ev"])


def _eval_school(name: str, oof: np.ndarray, test: np.ndarray, panel: PanelV11, y_log: np.ndarray, opened: np.ndarray) -> dict[str, float]:
    si = panel.school_idx
    m4 = np.stack([opened[f.index] & panel.opened[: f.cutoff].any(axis=0)[None, :] for f in FOLDS_V11[:4]], 0)
    d4 = (oof[:4] - y_log[:4, :, :, si])[m4]
    f4_sch = float(np.sqrt(np.mean(d4 * d4)))
    row = {"f4_sch": f4_sch, "f4_sch_bias": float(d4.mean())}
    parts = []
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        m = opened[f.index] & warm[None, :]
        df = oof[f.index][m] - y_log[f.index, :, :, si][m]
        rm = float(np.sqrt(np.mean(df * df)))
        row[f.name] = rm
        row[f"{f.name}_bias"] = float(df.mean())
        parts.append(f"{f.name}={rm:.4f}({df.mean():+.3f})")
    st47 = float(np.expm1(test[:, 46]).mean())
    st52 = float(np.expm1(test[:, 51]).mean())
    top7 = np.argsort(panel.raw_sales[1672:1688, :, si].mean(axis=0))[-7:]
    sch7 = float(np.expm1(test[:, top7]).mean())
    row.update({"T_St47": st47, "T_St52": st52, "T_SCH7": sch7})
    print(f"  {name:20s}: F4_SCH={f4_sch:.5f}({d4.mean():+.3f}) | " + " ".join(parts) + f" | St47={st47:.1f} St52={st52:.2f} SCH7={sch7:.1f}", flush=True)
    return row


def _self_test(panel: PanelV11) -> None:
    sm = _encode_store_meta(panel)
    rng = np.random.default_rng(2200)
    for label, fs in (("F4_eval", FOLDS_V11[3]), ("S16_eval", FOLDS_V11[5]), ("inner_1576", None)):
        o = 1576 if fs is None else fs.cutoff
        fname = "F4" if fs is None else fs.name
        pr_orig = load_promos_v12(panel, fname)
        pr_mut = pr_orig.copy()
        pr_mut[o + HORIZON :] = rng.uniform(0.0, 60.0, size=pr_mut[o + HORIZON :].shape).astype(np.float32)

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

        ctx1 = _causal_prefix_context(panel, pr_orig, o)
        ctx2 = _causal_prefix_context(pan_mut, pr_mut, o)
        t_ev = np.arange(o, o + HORIZON, dtype=np.int32)
        o_ev = np.full(HORIZON, o, dtype=np.int32)
        xn1, xc1, a1, m1 = build_p0_features(ctx1, sm, t_ev, o_ev)
        xn2, xc2, a2, _ = build_p0_features(ctx2, sm, t_ev, o_ev)
        pp1, p01 = predict_promo_law_eval(ctx1, sm)
        pp2, p02 = predict_promo_law_eval(ctx2, sm)
        d = max(
            float(np.max(np.abs(xn1 - xn2))),
            float(np.max(np.abs(xc1 - xc2))),
            float(np.max(np.abs(a1 - a2))),
            float(np.max(np.abs(pp1 - pp2))),
            float(np.max(np.abs(p01 - p02))),
        )
        assert d == 0.0, f"LEAKAGE at {label} (o={o}): max_abs_diff={d}"
        assert np.isfinite(xn1).all() and np.isfinite(pp1).all() and np.isfinite(p01).all()
        print(f"[self-test] train_school_v22 {label:10s} (o={o}): max_abs_diff={d:.1f} n_num={m1['n_num']} n_cat={m1['n_cat']}", flush=True)
    print("[train_school_v22] Triple counterfactual zero-leakage self-test PASSED.", flush=True)


def _run_models(panel: PanelV11, models: list[str], n_seeds: int, hurdle_alpha: float) -> None:
    V22_DIR.mkdir(parents=True, exist_ok=True)
    sm = _encode_store_meta(panel)
    y_log, _, opened = get_fold_ground_truth(panel)

    oofs = {m: np.zeros((len(FOLDS_V11), HORIZON, N_STORES), dtype=np.float32) for m in models}
    tests = {m: np.zeros((HORIZON, N_STORES), dtype=np.float32) for m in models}

    t0 = time.time()
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        d = _sample_fold(panel, fs.name, fs.cutoff, sm)
        print(f"[train_school_v22] Fold {fs.name:4s} (cut={fs.cutoff}): p0_rows={len(d['y_tr'])} n_num={d['meta']['n_num']}", flush=True)
        for m in models:
            if m == "cat":
                p = _fit_predict_cat(d, fs.cutoff, n_seeds=n_seeds)
            elif m == "lgb":
                p = _fit_predict_lgb(d, fs.cutoff, n_seeds=n_seeds, hurdle_alpha=hurdle_alpha)
            elif m == "ridge":
                p = _fit_predict_ridge(d)
            elif m == "tabm":
                p = _fit_predict_tabm(d, fs.cutoff, n_seeds=n_seeds, epochs=20)
            else:
                raise ValueError(f"Unknown model key: {m}")
            if fs.index >= 0:
                oofs[m][fs.index] = p
            else:
                tests[m] = p
        print(f"  Fold {fs.name} finished in {time.time() - tf:.1f}s", flush=True)

    print(f"\n=== train_school_v22 Results ({time.time() - t0:.1f}s total) ===")
    for m in models:
        nm = f"sch_yoy_{m}_v22"
        stats = _eval_school(nm, oofs[m], tests[m], panel, y_log, opened)
        ck = V22_DIR / f"_ckpt_sch_{m}.npz"
        np.savez_compressed(
            ck,
            oof=oofs[m],
            test=tests[m],
            name=np.array(nm),
            meta_json=np.array(json.dumps({"arch": "two_regime_promo_law_decoupled", "n_seeds": n_seeds, "hurdle_alpha": hurdle_alpha, "stats": stats})),
        )
        print(f"  Saved checkpoint: {ck}", flush=True)


def _pack(panel: PanelV11) -> None:
    y_log, _, opened = get_fold_ground_truth(panel)
    z13 = np.load(V13_DIR / "school_spec_v13.npz", allow_pickle=True)
    names13 = [str(x) for x in z13["model_names"]]
    idx_dir = names13.index("sch_lgb_dir")

    oof_list = [np.asarray(z13["oof_models"][idx_dir], dtype=np.float32)]
    test_list = [np.asarray(z13["test_models"][idx_dir], dtype=np.float32)]
    name_list = ["sch_lgb_dir"]
    meta_stats = {}

    print("\n=== Packing data/processed/v22/school_spec_v22.npz ===")
    meta_stats["sch_lgb_dir"] = _eval_school("sch_lgb_dir", oof_list[0], test_list[0], panel, y_log, opened)

    for m in ("cat", "lgb", "tabm", "ridge"):
        ck = V22_DIR / f"_ckpt_sch_{m}.npz"
        if not ck.is_file():
            print(f"  [SKIP] Missing checkpoint: {ck}")
            continue
        zc = np.load(ck, allow_pickle=True)
        nm = str(zc["name"])
        om = np.asarray(zc["oof"], dtype=np.float32)
        tm = np.asarray(zc["test"], dtype=np.float32)
        assert om.shape == (len(FOLDS_V11), HORIZON, N_STORES) and tm.shape == (HORIZON, N_STORES)
        assert np.isfinite(om).all() and np.isfinite(tm).all()
        st = _eval_school(nm, om, tm, panel, y_log, opened)
        if st["f4_sch"] > 0.545 or st["T_SCH7"] > 900.0 or st["T_SCH7"] < 250.0:
            print(f"  [EXCLUDED] {nm} failed sanity check (F4_SCH={st['f4_sch']:.4f}, SCH7={st['T_SCH7']:.1f})")
            continue
        oof_list.append(om)
        test_list.append(tm)
        name_list.append(nm)
        meta_stats[nm] = st

    oof_arr = np.stack(oof_list, axis=0).astype(np.float32)
    test_arr = np.stack(test_list, axis=0).astype(np.float32)
    names_arr = np.array(name_list)
    out_path = V22_DIR / "school_spec_v22.npz"
    meta_json = json.dumps({"version": "v22", "model_names": name_list, "stats": meta_stats}, indent=2)
    np.savez_compressed(out_path, oof_models=oof_arr, test_models=test_arr, model_names=names_arr, meta_json=np.array(meta_json))
    print(f"\nSaved {out_path}: oof_models={oof_arr.shape}, test_models={test_arr.shape}, models={name_list}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--hurdle-alpha", type=float, default=0.5)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _self_test(panel)
    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        _run_models(panel, models, n_seeds=args.seeds, hurdle_alpha=args.hurdle_alpha)
    if args.pack:
        _pack(panel)


if __name__ == "__main__":
    main()
