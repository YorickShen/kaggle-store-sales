"""Track C (v20_06): Rescued Regularized 33-Family Recursive XGBoost-GPU + Basket Promos.

Rescues `pf_xgb_ar_v19` (`z_mse=0.1728`, `corr32=0.9649`, blocked only by `S16_32f=0.41251`):
  - Tightens XGBoost capacity/regularization to crush post-quake S16 recursive variance:
    `max_depth=5`, `reg_lambda=20.0`, `reg_alpha=3.0`, `colsample_bytree=0.6`,
    `min_child_weight=35.0`, `subsample=0.8`, `learning_rate=0.03`, `max_bin=128`.
  - Adds the 20 strictly causal cross-family basket promo spillover features
    (`src/features_basket_v20.py`) into the day-store exogenous tensor (21 -> 41 cols).
  - Applies causal recursive rollout stability cap based on trailing 180d 99.5th percentile + 1.0
    (falling back to `hist_cap` when `recent_cap < 0.5`).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_xgb_ar_v20 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_xgb_ar_v20 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_xgb_ar_v20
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
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.train_gbdt_v12 import anniversary_weights
from src.train_pf_gbdt_ar_v19 import (
    LAGS_7,
    LAGS_63_EXTRA,
    LAGS_365_EXTRA,
    SUBMODELS,
    _build_promo_family,
    _build_static_day_store,
    _build_store_meta_codes,
    _detect_xgb_device,
    _n_feats as _base_n_feats,
    _window_start,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"
MODEL_NAME = "pf_xgb_ar_v20"
BASKET_DIM = 20
EXOG_DIM = 21 + BASKET_DIM  # 41


def _n_feats_v20(scale: str) -> int:
    return _base_n_feats(scale) + BASKET_DIM


def _build_train_matrix_v20(
    scale: str,
    y_buf: np.ndarray,
    op_mask: np.ndarray,
    promo_f: np.ndarray,
    exog41: np.ndarray,
    store_meta: np.ndarray,
    t_start: int,
    t_end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    D = t_end - t_start
    F = _n_feats_v20(scale)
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
        X[:, :, col] = ((cs[ts - 361] - cs[ts - 368]) / 7.0).astype(np.float32); col += 1

    X[:, :, col : col + 10] = promo_f[t_start:t_end]; col += 10
    X[:, :, col : col + EXOG_DIM] = exog41[t_start:t_end]; col += EXOG_DIM
    X[:, :, col : col + 5] = store_meta[None, :, :]; col += 5
    assert col == F

    valid = op_mask[t_start:t_end]
    t_grid = np.broadcast_to(ts[:, None], (D, N_STORES))
    return X[valid], y_buf[t_start:t_end][valid].astype(np.float32), t_grid[valid].astype(np.int32)


def _build_day_row_v20(
    scale: str,
    y_buf: np.ndarray,
    op_mask: np.ndarray,
    promo_f: np.ndarray,
    exog41: np.ndarray,
    store_meta: np.ndarray,
    t: int,
) -> np.ndarray:
    F = _n_feats_v20(scale)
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
    X[:, col : col + EXOG_DIM] = exog41[t]; col += EXOG_DIM
    X[:, col : col + 5] = store_meta; col += 5
    assert col == F
    return X


def _fit_and_rollout_xgb(
    scale: str,
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, t_tr: np.ndarray,
    y_init: np.ndarray, op_eval: np.ndarray, promo_f: np.ndarray, exog41: np.ndarray,
    store_meta: np.ndarray, cutoff: int, cap_val: float, seed: int, xgb_device: str,
) -> np.ndarray:
    es_cut = cutoff - HORIZON
    m_etr = t_tr < es_cut
    m_evl = t_tr >= es_cut
    p = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": xgb_device,
        "learning_rate": 0.03,
        "max_depth": 5,
        "min_child_weight": 35.0,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "reg_alpha": 3.0,
        "reg_lambda": 20.0,
        "max_bin": 128,
        "seed": seed,
    }
    d_etr = xgb.DMatrix(X_tr[m_etr], label=y_tr[m_etr], weight=w_tr[m_etr])
    d_evl = xgb.DMatrix(X_tr[m_evl], label=y_tr[m_evl])
    mes = xgb.train(p, d_etr, num_boost_round=550, evals=[(d_evl, "v")], early_stopping_rounds=35, verbose_eval=False)
    bi = getattr(mes, "best_iteration", None)
    best_it = int(np.clip(round(((bi + 1) if bi is not None else 120) * 1.05), 40, 500))
    del mes, d_etr, d_evl

    d_full = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr)
    mdl = xgb.train(p, d_full, num_boost_round=best_it)
    del d_full

    y_buf = y_init.copy()
    preds = np.zeros((HORIZON, N_STORES), dtype=np.float32)
    for h in range(HORIZON):
        t = cutoff + h
        row = _build_day_row_v20(scale, y_buf, op_eval, promo_f, exog41, store_meta, t)
        pr = np.clip(np.asarray(mdl.predict(xgb.DMatrix(row)), dtype=np.float32), 0.0, cap_val)
        y_buf[t] = pr
        preds[h] = pr
    del mdl
    return preds


def _predict_fold(
    panel: PanelV11,
    cutoff: int,
    promos_fold: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    store_meta: np.ndarray,
    xgb_device: str,
) -> np.ndarray:
    T_end = cutoff + HORIZON
    pte = compute_payday_clock_tx_te(panel, cutoff=cutoff)[:T_end]
    exog21 = _build_static_day_store(panel, cal_v12, hol_v12, pte, cutoff, T_end)
    basket = compute_causal_basket_promos(panel, promos_fold, cutoff=cutoff)
    exog41 = np.concatenate([exog21, basket], axis=-1).astype(np.float32)
    lpromos = np.log1p(np.clip(promos_fold[:T_end], 0.0, None)).astype(np.float32)

    op_train = panel.opened[:cutoff] & (~panel.is_quake_acute[:cutoff, None])
    op_eval = np.ones((T_end, N_STORES), dtype=bool)
    op_eval[:cutoff] = panel.opened[:cutoff]

    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fi in range(N_FAMILIES):
        pf = _build_promo_family(lpromos[:, :, fi], T_end)
        y_init = np.zeros((T_end, N_STORES), dtype=np.float32)
        y_init[:cutoff] = panel.log_sales[:cutoff, :, fi]
        hist_cap = float(min(18.0, float(np.max(y_init[:cutoff])) + 1.5))
        recent_cap = float(min(18.0, float(np.percentile(y_init[max(0, cutoff - 180) : cutoff], 99.5)) + 1.0))
        cap_val = recent_cap if recent_cap >= 0.5 else hist_cap

        sub_preds = []
        for si, (scale, win) in enumerate(SUBMODELS):
            wstart = _window_start(scale, win, cutoff)
            if cutoff - wstart < 60:
                continue
            X_tr, y_tr, t_tr = _build_train_matrix_v20(
                scale, y_init[:cutoff], op_train, pf[:cutoff], exog41[:cutoff], store_meta, wstart, cutoff
            )
            w_tr = anniversary_weights(cutoff - 1, t_tr).astype(np.float32)
            pr = _fit_and_rollout_xgb(
                scale, X_tr, y_tr, w_tr, t_tr, y_init, op_eval, pf, exog41, store_meta,
                cutoff=cutoff, cap_val=cap_val, seed=2006 + fi * 13 + si * 101, xgb_device=xgb_device,
            )
            sub_preds.append(pr)
        pred_f = np.mean(sub_preds, axis=0).astype(np.float32)

        z21 = panel.raw_sales[max(0, cutoff - 21) : cutoff, :, fi].sum(axis=0) == 0.0
        no_p = pf[cutoff:T_end, :, 0] <= 0.0
        pred_f[no_p & z21[None, :]] = 0.0
        out[:, :, fi] = np.clip(np.nan_to_num(pred_f, nan=0.0, posinf=18.0, neginf=0.0), 0.0, 18.0)
        if (fi + 1) % 11 == 0 or (fi + 1) == N_FAMILIES:
            print(f"    [xgb_v20] family {fi + 1:2d}/{N_FAMILIES} done", flush=True)
    return out


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, store_meta: np.ndarray) -> None:
    rng = np.random.default_rng(2006)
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
            exog21 = _build_static_day_store(pan, cal_v12, hol_v12, pte, o, T_end)
            basket = compute_causal_basket_promos(pan, pr, cutoff=o)
            exog41 = np.concatenate([exog21, basket], axis=-1).astype(np.float32)
            lp = np.log1p(np.clip(pr[:T_end], 0.0, None)).astype(np.float32)
            op_tr = pan.opened[:o] & (~pan.is_quake_acute[:o, None])
            res = []
            for fi in fams:
                pf = _build_promo_family(lp[:, :, fi], T_end)
                yi = np.zeros((T_end, N_STORES), dtype=np.float32)
                yi[:o] = pan.log_sales[:o, :, fi]
                for scale, win in SUBMODELS:
                    ws = _window_start(scale, win, o)
                    X, y, _ = _build_train_matrix_v20(scale, yi[:o], op_tr, pf[:o], exog41[:o], store_meta, ws, o)
                    res.extend([X, y, _build_day_row_v20(scale, yi, op_tr, pf, exog41, store_meta, o)])
            return res

        m1 = _mats(panel, pr_orig)
        m2 = _mats(pan_p, pr_pert)
        d = max(float(np.max(np.abs(a - b))) for a, b in zip(m1, m2))
        assert d == 0.0, f"LEAKAGE in {MODEL_NAME} {label}: max_abs_diff={d}"
        assert all(np.isfinite(a).all() for a in m1)
        print(f"[self-test] {MODEL_NAME} {label:10s} (o={o}): max_abs_diff={d:.1f} (exog=41)", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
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
    xgb_device = _detect_xgb_device()
    print(f"[{MODEL_NAME}] Starting (xgb_device={xgb_device}, max_depth=5, reg_lambda=20, basket=20)", flush=True)

    if args.smoke_test:
        fs4 = FOLDS_V11[3]
        pr4 = load_promos_v12(panel, "F4")
        p4 = _predict_fold(panel, fs4.cutoff, pr4, cal_v12, hol_v12, store_meta, xgb_device)
        yt = panel.log_sales[fs4.val_start : fs4.val_end + 1]
        yraw = panel.raw_sales[fs4.val_start : fs4.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        v19_f4 = np.load(V19_DIR / "oof_ensemble_v19.npy")[3]
        err = p4 - yt
        sq = err ** 2
        z_mse = float(sq[yraw == 0.0].sum() / (sq.sum() + 1e-12))
        c32 = float(np.corrcoef(err[:, :, m32].ravel(), (v19_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        print(
            f"[smoke-test] {MODEL_NAME} ({time.time()-t0:.1f}s)\n"
            f"  F4_all33={np.sqrt(np.mean(sq)):.5f} | F4_32f={np.sqrt(np.mean(sq[:,:,m32])):.5f} | "
            f"corr32_vs_v19={c32:.4f} | z_mse={z_mse:.4f} | bias={err.mean():+.4f}",
            flush=True,
        )
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V20_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            tf = time.time()
            pr = load_promos_v12(panel, fs.name)
            pred = _predict_fold(panel, fs.cutoff, pr, cal_v12, hol_v12, store_meta, xgb_device)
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
        gc.collect()

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v19 = np.load(V19_DIR / "oof_ensemble_v19.npy")
    c32 = float(
        np.corrcoef(
            (oof[:4][..., m32] - y_log[:4][..., m32]).ravel(),
            (v19[:4][..., m32] - y_log[:4][..., m32]).ravel(),
        )[0, 1]
    )
    print(f"  corr32({MODEL_NAME}, v19) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME, oof, test,
        {
            "family": MODEL_NAME,
            "max_depth": 5,
            "reg_lambda": 20.0,
            "colsample_bytree": 0.6,
            "min_child_weight": 35.0,
            "basket_features_dim": 20,
            "recent_cap_pct": 99.5,
            "corr32_vs_v19": c32,
            "metrics": m,
        },
        out_dir=V20_DIR,
    )
    for p in V20_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
