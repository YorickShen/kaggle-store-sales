"""H2 / v19_05: Zero-gated Post-2016 Residual TabM over Google TimesFM-3.0.

100% pure NumPy/Pandas/PyTorch (NO polars/lightgbm/catboost imports) so it runs cleanly
on RTX 4060 inside `bupt_dl`!

Strict `< o` causality per origin:
  - Reads `data/processed/v18/tfm3_hist_anchor_v18.npz` + `data/processed/v16/tsfm_timesfm3_cov_v16.npz`.
  - Computes ALL rolling/quantile/DOW-EWMA/intermittency/Croston-SBA/payday-tx/v18 features
    strictly from `< o` (`promos_fold[:o+16]`, NEVER loading `feats_{par}.npz`!).
  - Strict post-2016 origins (`o >= 1243`) for S16/F1..F4/TEST; pre-S15 origins (`o < 957`) for S15.
  - Per-origin zero-mean centered residual target (`assert |mean| < 1e-5`).
  - TabM (`k=32, n_blocks=3, d_block=384, dropout=0.22`) + PLE (`n_bins=24, d_embedding=8`),
    fixed cosine schedule (`epochs=18, lr=1.5e-3, wd=1e-3`) + final-25% SWA, 3 seeds.
  - Applies proven Hurdle Law `(1 - zr91)` causal zero-gate on positive residuals.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_tfm3_v19 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_tfm3_v19 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_tfm3_v19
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

import numpy as np
import pandas as pd
import torch
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
from tabm import TabM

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
from src.features_v18 import (
    compute_causal_calendar_v18,
    compute_causal_medband_and_ramp_features,
    compute_causal_promo_elasticity,
    compute_promo_transition_features,
    stack_static_v18_at_origin,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V18_DIR = DATA_PROCESSED_DIR / "v18"
V19_DIR = DATA_PROCESSED_DIR / "v19"
TFM3_V16_PATH = V16_DIR / "tsfm_timesfm3_cov_v16.npz"
TFM3_HIST_CACHE_PATH = V18_DIR / "tfm3_hist_anchor_v18.npz"
MODEL_NAME = "res_tabm_tfm3_zgate_v19"


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_tfm3_anchor_pool() -> dict[int, np.ndarray]:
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


def _causal_zr91_at_cutoff(panel: PanelV11, cutoff: int) -> np.ndarray:
    lo = max(0, cutoff - 91)
    op = panel.opened[lo:cutoff, :, None]
    is_z = (panel.raw_sales[lo:cutoff] == 0.0) & op
    den = np.maximum(op.sum(axis=0).astype(np.float32), 1.0)
    return np.clip(is_z.sum(axis=0).astype(np.float32) / den, 0.0, 1.0)


def _apply_hurdle_zero_gate(a_ev: np.ndarray, r_hat: np.ndarray, zr91: np.ndarray) -> np.ndarray:
    p_pos = (1.0 - zr91[None, :, :]).astype(np.float32)
    r_eff = np.where(r_hat > 0.0, r_hat * p_pos, r_hat)
    return np.clip(a_ev + r_eff, 0.0, 18.0).astype(np.float32)


def _croston_sba_at_origin(raw_sales: np.ndarray, opened: np.ndarray, origin: int, alpha: float = 0.15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy causal Croston-SBA `(z_hat, p_hat, sba_rate)` strictly `< origin`."""
    lo = max(0, origin - 240)
    y = raw_sales[lo:origin].astype(np.float32)
    op = opened[lo:origin]
    T = y.shape[0]
    z_hat = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    p_hat = np.ones((N_STORES, N_FAMILIES), dtype=np.float32)
    q_cnt = np.ones((N_STORES, N_FAMILIES), dtype=np.float32)
    inited = np.zeros((N_STORES, N_FAMILIES), dtype=bool)
    for t in range(T):
        om = op[t][:, None]
        pos = (y[t] > 0.0) & om
        first = pos & (~inited)
        upd = pos & inited
        if first.any():
            z_hat[first] = y[t][first]
            p_hat[first] = q_cnt[first]
            inited[first] = True
        if upd.any():
            z_hat[upd] = alpha * y[t][upd] + (1.0 - alpha) * z_hat[upd]
            p_hat[upd] = alpha * q_cnt[upd] + (1.0 - alpha) * p_hat[upd]
        q_cnt[pos] = 1.0
        inc = om & (~pos)
        q_cnt[inc] += 1.0
    rate = (1.0 - 0.5 * alpha) * (z_hat / np.maximum(p_hat, 1.0))
    return np.log1p(np.maximum(z_hat, 0.0)), np.log1p(np.maximum(p_hat, 0.0)), np.log1p(np.maximum(rate, 0.0))


def _compute_strict_origin_stats(panel: PanelV11, origin: int) -> dict[str, np.ndarray]:
    """All per-series rolling stats strictly `< origin`, shape `(54, 33)` or `(7, 54, 33)`."""
    y_all = panel.log_sales[:origin].astype(np.float32)
    r_all = panel.raw_sales[:origin].astype(np.float32)
    op_all = panel.opened[:origin]

    def _op_mean(w: int) -> np.ndarray:
        lo = max(0, origin - w)
        opw = op_all[lo:origin][:, :, None].astype(np.float32)
        return ((y_all[lo:origin] * opw).sum(axis=0) / np.maximum(opw.sum(axis=0), 1.0)).astype(np.float32)

    def _op_std(w: int, mu: np.ndarray) -> np.ndarray:
        lo = max(0, origin - w)
        opw = op_all[lo:origin][:, :, None].astype(np.float32)
        diff2 = ((y_all[lo:origin] - mu[None]) ** 2) * opw
        return np.sqrt(diff2.sum(axis=0) / np.maximum(opw.sum(axis=0), 1.0)).astype(np.float32)

    def _op_zr(w: int) -> np.ndarray:
        lo = max(0, origin - w)
        opw = op_all[lo:origin][:, :, None]
        z = (r_all[lo:origin] == 0.0) & opw
        return (z.sum(axis=0).astype(np.float32) / np.maximum(opw.sum(axis=0).astype(np.float32), 1.0)).astype(np.float32)

    mu7 = _op_mean(7)
    mu14 = _op_mean(14)
    mu28 = _op_mean(28)
    mu63 = _op_mean(63)
    mu180 = _op_mean(180)
    sd14 = _op_std(14, mu14)
    sd28 = _op_std(28, mu28)
    zr14 = _op_zr(14)
    zr28 = _op_zr(28)
    zr91 = _op_zr(91)

    lo28 = max(0, origin - 28)
    ym = np.where(op_all[lo28:origin][:, :, None], y_all[lo28:origin], np.nan).reshape(origin - lo28, N_STORES * N_FAMILIES)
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

    # Days since last nonzero + last nonzero value strictly < origin (look back 180d)
    lo_nz = max(0, origin - 180)
    y_nz = y_all[lo_nz:origin]
    op_nz = op_all[lo_nz:origin][:, :, None]
    is_pos = (y_nz > 0.0) & op_nz
    L = y_nz.shape[0]
    t_rel = np.arange(L, dtype=np.int32)[:, None, None]
    last_pos_t = np.where(is_pos, t_rel, -1).max(axis=0)
    ds_nz = np.where(last_pos_t >= 0, (L - 1 - last_pos_t).astype(np.float32), 180.0)
    safe_t = np.clip(last_pos_t, 0, max(L - 1, 0))
    s_ar = np.arange(N_STORES)[:, None]
    f_ar = np.arange(N_FAMILIES)[None, :]
    last_nz_val = np.where(last_pos_t >= 0, y_nz[safe_t, s_ar, f_ar], 0.0).astype(np.float32)

    # Same-DOW EWMA (hl=70d) strictly < origin -> shape (7, 54, 33)
    lo_ew = max(0, origin - 280)
    y_ew = y_all[lo_ew:origin].astype(np.float64)
    op_ew = op_all[lo_ew:origin].astype(np.float64)
    t_ew = np.arange(lo_ew, origin)
    decay = np.power(0.5, (origin - t_ew) / 70.0)
    dows = panel.dates[lo_ew:origin].dayofweek.to_numpy()
    dow_ew = np.zeros((7, N_STORES, N_FAMILIES), dtype=np.float32)
    for d in range(7):
        md = dows == d
        if md.any():
            wd = (decay[md, None] * op_ew[md])[:, :, None]
            den = wd.sum(axis=0)
            num = (y_ew[md] * wd).sum(axis=0)
            dow_ew[d] = np.where(den > 1e-6, num / np.maximum(den, 1e-6), mu28).astype(np.float32)
        else:
            dow_ew[d] = mu28

    cr_z, cr_p, cr_sba = _croston_sba_at_origin(panel.raw_sales, panel.opened, origin)

    return {
        "mu7": mu7, "mu14": mu14, "mu28": mu28, "mu63": mu63, "mu180": mu180,
        "sd14": sd14, "sd28": sd28, "zr14": zr14, "zr28": zr28, "zr91": zr91,
        "q20": q20, "q50": q50, "q80": q80, "mx28": mx28,
        "log_ds_nz": np.log1p(ds_nz).astype(np.float32), "last_nz_val": last_nz_val,
        "dow_ew": dow_ew,
        "store_mu7": np.broadcast_to(mu7.mean(axis=1, keepdims=True), mu7.shape).copy(),
        "store_mu28": np.broadcast_to(mu28.mean(axis=1, keepdims=True), mu28.shape).copy(),
        "fam_mu7": np.broadcast_to(mu7.mean(axis=0, keepdims=True), mu7.shape).copy(),
        "fam_mu28": np.broadcast_to(mu28.mean(axis=0, keepdims=True), mu28.shape).copy(),
        "cr_z": cr_z, "cr_p": cr_p, "cr_sba": cr_sba,
    }


def _build_origin_tensors(
    panel: PanelV11,
    promos_fold: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    store_cats: np.ndarray,  # (54, 4) [type, cluster, city, state]
    origin: int,
    tfm3_hat: np.ndarray,
    center_resid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(X_num, X_cat, a_flat, r_target, open_mask)` for all 28,512 cells at `origin`."""
    T_end = origin + HORIZON
    st = _compute_strict_origin_stats(panel, origin)
    pte = compute_payday_clock_tx_te(panel, cutoff=origin)[:T_end].astype(np.float32)
    pt = compute_promo_transition_features(promos_fold[:T_end])[origin:T_end]  # (16, 54, 33, 8)
    cal18 = compute_causal_calendar_v18(panel, T_end)[origin:T_end]  # (16, 54, 3)
    elast = compute_causal_promo_elasticity(panel.log_sales, panel.opened, promos_fold, origin)
    mr = compute_causal_medband_and_ramp_features(
        panel.raw_sales, panel.log_sales, panel.opened, panel.first_open_idx, origin
    )

    # Grids (16, 54, 33)
    hh = np.arange(HORIZON, dtype=np.int32)
    ss = np.arange(N_STORES, dtype=np.int32)
    ff = np.arange(N_FAMILIES, dtype=np.int32)
    h_g, s_g, f_g = np.meshgrid(hh, ss, ff, indexing="ij")
    t_g = origin + h_g
    hf, sf, ff_ = h_g.ravel(), s_g.ravel(), f_g.ravel()
    tf = t_g.ravel()

    dows_h = panel.dates[origin:T_end].dayofweek.to_numpy()
    months_h = panel.dates[origin:T_end].month.to_numpy() - 1
    dow_v = st["dow_ew"][dows_h[hf], sf, ff_]
    stat_v18 = stack_static_v18_at_origin(elast, mr, sf, ff_)  # (N, 15)

    a_hat = np.clip(tfm3_hat.astype(np.float32), 0.0, 18.0)
    a_val = a_hat[hf, sf, ff_]
    a_store_m = a_hat.mean(axis=2)
    a_fam_m = a_hat.mean(axis=1)
    a_h_diff = a_hat - a_hat[0:1]
    a_m16 = a_hat.mean(axis=0)
    a_s16 = a_hat.std(axis=0)

    lp_ev = np.log1p(np.clip(promos_fold[origin:T_end], 0.0, None)).astype(np.float32)
    oil_c = float(oil_f[origin - 1, 0])

    # Numeric block
    X_num = np.column_stack(
        [
            st["mu7"][sf, ff_],
            st["mu14"][sf, ff_],
            st["mu28"][sf, ff_],
            st["mu63"][sf, ff_],
            st["mu180"][sf, ff_],
            st["sd14"][sf, ff_],
            st["sd28"][sf, ff_],
            st["q20"][sf, ff_],
            st["q50"][sf, ff_],
            st["q80"][sf, ff_],
            st["mx28"][sf, ff_],
            dow_v,
            st["zr14"][sf, ff_],
            st["zr28"][sf, ff_],
            st["zr91"][sf, ff_],
            st["log_ds_nz"][sf, ff_],
            st["last_nz_val"][sf, ff_],
            (st["mu7"] - st["mu28"])[sf, ff_],
            st["store_mu7"][sf, ff_],
            st["store_mu28"][sf, ff_],
            st["fam_mu7"][sf, ff_],
            st["fam_mu28"][sf, ff_],
            st["cr_z"][sf, ff_],
            st["cr_p"][sf, ff_],
            st["cr_sba"][sf, ff_],
            lp_ev[hf, sf, ff_],
            pte[tf, sf],
            cal_v12[tf].astype(np.float32),  # 22
            hol_v12[tf, sf].astype(np.float32),  # 13
            np.full(len(tf), oil_c, dtype=np.float32),
            pt[hf, sf, ff_],  # 8
            cal18[hf, sf],  # 3
            stat_v18,  # 15
            # 12 anchor interactions over TimesFM-3.0
            a_val,
            a_val - st["mu28"][sf, ff_],
            a_val - st["q50"][sf, ff_],
            a_val - dow_v,
            a_val - st["cr_sba"][sf, ff_],
            a_store_m[hf, sf],
            a_fam_m[hf, ff_],
            a_h_diff[hf, sf, ff_],
            a_m16[sf, ff_],
            a_s16[sf, ff_],
            (a_val < 0.35).astype(np.float32),
            ((hf + 1.0) / float(HORIZON)).astype(np.float32),
        ]
    ).astype(np.float32)
    X_num = np.nan_to_num(X_num, nan=0.0, posinf=10.0, neginf=-10.0)

    X_cat = np.column_stack(
        [
            sf,
            ff_,
            dows_h[hf],
            months_h[hf],
            store_cats[sf, 0],
            store_cats[sf, 1],
            store_cats[sf, 2],
            store_cats[sf, 3],
        ]
    ).astype(np.int16)

    warm = panel.opened[:origin].any(axis=0)
    m_open = (panel.opened[origin:T_end] & warm[None, :])[:, :, None]
    m_flat = np.broadcast_to(m_open, (HORIZON, N_STORES, N_FAMILIES)).reshape(-1)
    if origin + HORIZON <= panel.log_sales.shape[0]:
        y_flat = panel.log_sales[origin:T_end].reshape(-1).astype(np.float32)
        r_raw = y_flat - a_val
        if center_resid and m_flat.any():
            rm = float(r_raw[m_flat].mean())
            r_tgt = (r_raw - rm).astype(np.float32)
            assert abs(float(r_tgt[m_flat].mean())) < 1e-5, f"Centering failed o={origin}"
        else:
            r_tgt = r_raw.astype(np.float32)
    else:
        r_tgt = np.zeros_like(a_val)
    return X_num, X_cat, a_val.astype(np.float32), r_tgt, m_flat


def _make_store_cats(panel: PanelV11) -> np.ndarray:
    sm = panel.store_meta
    return np.column_stack(
        [
            pd.Categorical(sm["type"]).codes,
            pd.Categorical(sm["cluster"]).codes,
            pd.Categorical(sm["city"]).codes,
            pd.Categorical(sm["state"]).codes,
        ]
    ).astype(np.int16)


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray, store_cats: np.ndarray) -> None:
    rng = np.random.default_rng(1905)
    dummy_a = np.full((HORIZON, N_STORES, N_FAMILIES), 2.5, dtype=np.float32)
    for label, o in (("F4_eval", FOLDS_V11[3].cutoff), ("inner_1576", 1576)):
        pr_orig = load_promos_v12(panel, "F4") if label == "F4_eval" else panel.promos.copy()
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

        X1, C1, _, _, _ = _build_origin_tensors(panel, pr_orig, cal_v12, hol_v12, oil_f, store_cats, o, dummy_a, center_resid=False)
        X2, C2, _, _, _ = _build_origin_tensors(pan_p, pr_pert, cal_v12, hol_v12, oil_f, store_cats, o, dummy_a, center_resid=False)
        dx = float(np.max(np.abs(X1 - X2)))
        dc = float(np.max(np.abs(C1 - C2)))
        zr1 = _causal_zr91_at_cutoff(panel, o)
        zr2 = _causal_zr91_at_cutoff(pan_p, o)
        dzr = float(np.max(np.abs(zr1 - zr2)))
        assert dx == 0.0 and dc == 0.0 and dzr == 0.0, f"{label} leaked: dx={dx} dc={dc} dzr={dzr}"
        assert np.isfinite(X1).all()
        print(f"[self-test] {MODEL_NAME} {label} (o={o}): dx={dx:.1f} dc={dc:.1f} dzr={dzr:.1f} (n_num={X1.shape[1]}, n_cat={C1.shape[1]})", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual self-test PASSED.", flush=True)


def _train_fold(
    panel: PanelV11,
    fs,
    anchor_pool: dict[int, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    store_cats: np.ndarray,
    args,
    device: torch.device,
) -> np.ndarray:
    if fs.cutoff >= 1323:
        allowed = sorted(o for o in anchor_pool if o >= 1243 and o + HORIZON <= fs.cutoff)
    else:
        allowed = sorted(o for o in anchor_pool if o < 957 and o + HORIZON <= fs.cutoff)
    if len(allowed) < 3:
        raise RuntimeError(f"Fold {fs.name} only has {len(allowed)} allowed origins: {allowed}")

    pr_ev = load_promos_v12(panel, fs.name)
    a_ev = _get_eval_tfm3_anchor(fs.name)
    X_ev_raw, C_ev, _, _, _ = _build_origin_tensors(
        panel, pr_ev, cal_v12, hol_v12, oil_f, store_cats, fs.cutoff, a_ev, center_resid=False
    )
    cat_cards = [N_STORES, N_FAMILIES, 7, 12, int(store_cats[:, 0].max()) + 1, int(store_cats[:, 1].max()) + 1, int(store_cats[:, 2].max()) + 1, int(store_cats[:, 3].max()) + 1]

    tb = time.time()
    X_l, C_l, r_l, w_l = [], [], [], []
    for o in allowed:
        Xo, Co, _, ro, mo = _build_origin_tensors(
            panel, panel.promos, cal_v12, hol_v12, oil_f, store_cats, o, anchor_pool[o], center_resid=True
        )
        age = max(0.0, float(fs.cutoff - o))
        wv = float(0.35 + 0.65 * np.exp2(-age / 240.0) + 0.45 * np.exp(-0.5 * ((age - 365.0) / 25.0) ** 2))
        X_l.append(Xo[mo].astype(np.float16))
        C_l.append(Co[mo])
        r_l.append(ro[mo])
        w_l.append(np.full(int(mo.sum()), wv, dtype=np.float32))
    print(f"    [{fs.name}] built {len(allowed)} origins in {time.time() - tb:.1f}s", flush=True)

    X_tr_f = np.concatenate(X_l, axis=0).astype(np.float32)
    C_tr = np.concatenate(C_l, axis=0)
    r_tr = np.concatenate(r_l, axis=0)
    w_tr = np.concatenate(w_l, axis=0)
    w_tr = w_tr / max(float(w_tr.mean()), 1e-6)
    del X_l, C_l, r_l, w_l
    gc.collect()

    mu_f = X_tr_f.mean(axis=0, keepdims=True)
    sd_f = np.maximum(X_tr_f.std(axis=0, keepdims=True), 1e-3)
    X_tr_s = np.clip((X_tr_f - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    X_ev_s = np.clip((X_ev_raw - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    del X_tr_f, X_ev_raw

    r_preds = []
    for si in range(args.seeds):
        ts = time.time()
        seed = 503 + si * 197 + fs.cutoff % 97
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(len(X_tr_s), size=min(40_000, len(X_tr_s)), replace=False)
        X_sub = X_tr_s[sub_idx]
        keep_cols = np.where((X_sub.max(axis=0) - X_sub.min(axis=0)) > 1e-5)[0]
        X_tr_u = X_tr_s[:, keep_cols]
        X_ev_u = X_ev_s[:, keep_cols]
        bins = compute_bins(torch.from_numpy(X_sub[:, keep_cols]), n_bins=24)
        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")

        model = TabM.make(
            n_num_features=X_tr_u.shape[1],
            cat_cardinalities=cat_cards,
            d_out=1,
            k=32,
            n_blocks=3,
            d_block=384,
            dropout=0.22,
            num_embeddings=num_emb,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        n_tr = len(X_tr_u)
        steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.04)

        Xt = torch.from_numpy(X_tr_u).to(device)
        Ct = torch.from_numpy(C_tr.astype(np.int64)).to(device)
        Rt = torch.from_numpy(r_tr).to(device)
        Wt = torch.from_numpy(w_tr).to(device)
        Xe = torch.from_numpy(X_ev_u).to(device)
        Ce = torch.from_numpy(C_ev.astype(np.int64)).to(device)

        swa_state, swa_n = None, 0
        swa_ep = max(1, int(args.epochs * 0.75))
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, args.batch_size):
                idx = perm[i : i + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    r_k = model(Xt[idx], Ct[idx]).squeeze(-1)  # (B, k)
                    loss = (((r_k - Rt[idx].unsqueeze(1)) ** 2) * Wt[idx].unsqueeze(1) + args.resid_reg * (r_k ** 2)).mean()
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
        p_out = np.zeros(len(Xe), dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for i in range(0, len(Xe), 1024):
                rk = model(Xe[i : i + 1024], Ce[i : i + 1024]).squeeze(-1).mean(dim=1)
                p_out[i : i + 1024] = rk.float().cpu().numpy()
        r_preds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        print(f"    [{fs.name}] seed {si + 1}/{args.seeds} done in {time.time() - ts:.1f}s", flush=True)
        del model, opt, sched, swa_state, Xt, Ct, Rt, Wt, Xe, Ce
        torch.cuda.empty_cache()

    r_mean = np.mean(r_preds, axis=0).astype(np.float32)
    zr91 = _causal_zr91_at_cutoff(panel, fs.cutoff)
    pred = _apply_hurdle_zero_gate(a_ev, r_mean, zr91)
    del X_tr_s, X_ev_s, C_tr, r_tr, w_tr, C_ev
    gc.collect()
    return pred


def _print_f4_diag(pred: np.ndarray, panel: PanelV11, elapsed: float) -> None:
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
    w3 = ["LINGERIE", "GROCERY II", "CELEBRATION"]
    w3_str = " ".join(f"{k[:4]}={np.sqrt(np.mean(sq[:, :, panel.family_to_idx[k]])):.4f}" for k in w3)
    print(
        f"[smoke-test] {MODEL_NAME} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} | F4_32f={r_32:.5f} | corr32={corr32:.4f} | z_mse={z_mse:.4f} | "
        f"bias={err.mean():+.4f} | 32f_bias={err[:, :, m32].mean():+.4f}\n"
        f"  Worst3: {w3_str}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--resid-reg", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    store_cats = _make_store_cats(panel)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f, store_cats)
        return

    t0 = time.time()
    V19_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anchor_pool = _load_tfm3_anchor_pool()
    print(f"[{MODEL_NAME}] device={device} origins={len(anchor_pool)} seeds={args.seeds} epochs={args.epochs}", flush=True)

    if args.smoke_test:
        tf = time.time()
        p4 = _train_fold(panel, FOLDS_V11[3], anchor_pool, cal_v12, hol_v12, oil_f, store_cats, args, device)
        _print_f4_diag(p4, panel, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V19_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            tf = time.time()
            pred = _train_fold(panel, fs, anchor_pool, cal_v12, hol_v12, oil_f, store_cats, args, device)
            np.save(ckpt, pred)
            print(f"  [{MODEL_NAME}] {fs.name:4s} done ({time.time() - tf:.1f}s)", flush=True)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME, verbose=True)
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
    print(f"  corr32({MODEL_NAME}, v16) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME,
        oof,
        test,
        {
            "family": MODEL_NAME,
            "centered": True,
            "post2016_only": True,
            "hurdle_zero_gate": "1-zr91",
            "seeds": args.seeds,
            "epochs": args.epochs,
            "corr32_vs_v16": c32,
            "metrics": m,
        },
        out_dir=V19_DIR,
    )
    for p in V19_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
