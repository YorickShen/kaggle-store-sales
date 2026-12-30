"""Track 1B (v21_03): Recursive 1-step XGBoost-GPU + Basket Promos + Promo Transitions.

Upgrades `gbdt_xgb_recursive_v14` (`6.51%` legacy weight in `v20_champ`) by injecting:
  - 20 strictly causal cross-family basket promo spillover features (`features_basket_v20`)
  - 8 strictly causal promo-transition features (`features_v18`)
inserted BEFORE the 7 static categorical columns.

3-seed XGBoost-GPU (`seeds=(42, 2024, 777)`, fixed `num_boost_round=520`, zero val-fold ES leakage).
Writes strictly to `data/processed/v21/gbdt_xgb_recursive_basket_v21.npz`.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_gbdt_xgb_rec_v21 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_gbdt_xgb_rec_v21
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
from src.features_v18 import compute_promo_transition_features
from src.train_gbdt_v12 import anniversary_weights
from src.train_gbdt_v14 import _rec_day_matrix

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V20_DIR = DATA_PROCESSED_DIR / "v20"
V21_DIR = DATA_PROCESSED_DIR / "v21"
MODEL_NAME = "gbdt_xgb_recursive_basket_v21"


def _make_grids(panel: PanelV11):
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
    return s_grid, f_grid, ser_grid, meta_static


def _rec_day_matrix_v21(
    ti: int,
    y_buf: np.ndarray,
    op_buf: np.ndarray,
    lpromos: np.ndarray,
    promo_life: np.ndarray,
    promo_lead: np.ndarray,
    cp_t: np.ndarray,
    de_t: np.ndarray,
    pte_t: np.ndarray,
    tx_t: np.ndarray,
    cal_t: np.ndarray,
    hol_t: np.ndarray,
    oil_t: np.ndarray,
    basket_t: np.ndarray,
    pt_t: np.ndarray,
    s_grid: np.ndarray,
    f_grid: np.ndarray,
    meta_static: np.ndarray,
    ser_grid: np.ndarray,
) -> np.ndarray:
    base = _rec_day_matrix(
        ti, y_buf, op_buf, lpromos, promo_life, promo_lead,
        cp_t, de_t, pte_t, tx_t, cal_t, hol_t, oil_t,
        s_grid, f_grid, meta_static, ser_grid,
    )
    b_mat = basket_t[s_grid]  # (1782, 20)
    pt_mat = pt_t.reshape(N_STORES * N_FAMILIES, 8)
    return np.concatenate([base[:, :-7], b_mat, pt_mat, base[:, -7:]], axis=1).astype(np.float32)


def _dual_self_test(
    panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray
) -> None:
    s_grid, f_grid, ser_grid, meta_static = _make_grids(panel)
    rng = np.random.default_rng(2103)
    for label, o, fname in (("F4_eval", FOLDS_V11[3].cutoff, "F4"), ("inner_1576", 1576, "F4")):
        T_end = o + HORIZON
        pr_orig = load_promos_v12(panel, fname) if label == "F4_eval" else panel.promos.copy()
        pr_mut = pr_orig.copy()
        pr_mut[T_end:] = rng.uniform(0.0, 60.0, size=pr_mut[T_end:].shape).astype(np.float32)

        z13 = np.load(V13_DIR / f"feats_{fname}.npz")
        z14 = np.load(V14_DIR / f"feats_{fname}.npz")

        def _build_eval_row(pan: PanelV11, pr: np.ndarray) -> np.ndarray:
            lp = np.log1p(np.clip(pr[:T_end], 0.0, None)).astype(np.float32)
            basket = compute_causal_basket_promos(pan, pr, cutoff=o)
            pt = compute_promo_transition_features(pr[:T_end])
            y_buf = np.zeros((T_end, N_STORES, N_FAMILIES), dtype=np.float32)
            y_buf[:o] = pan.log_sales[:o]
            op_buf = np.ones((T_end, N_STORES), dtype=bool)
            op_buf[:o] = pan.opened[:o]
            return _rec_day_matrix_v21(
                o, y_buf, op_buf, lp,
                z13["promo_life"][:T_end], z14["promo_lead_v14"][:T_end],
                z14["cond_promo_v14"][o], z14["dow_ewma"][o - 7],
                z14["payday_clock_tx_te"][o], z13["pred_log_tx_3b"][o, :, 0],
                cal_v12[o], hol_v12[o], oil_f[o],
                basket[o], pt[o], s_grid, f_grid, meta_static, ser_grid,
            )

        pan_mut = copy.copy(panel)
        rs = panel.raw_sales.copy(); rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy(); tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy(); op[o:] = ~op[o:]
        pan_mut.raw_sales = rs
        pan_mut.log_sales = np.log1p(rs).astype(np.float32)
        pan_mut.raw_tx = tx
        pan_mut.opened = op

        X1 = _build_eval_row(panel, pr_orig)
        X2 = _build_eval_row(pan_mut, pr_mut)
        d = float(np.max(np.abs(np.nan_to_num(X1, nan=-999.0) - np.nan_to_num(X2, nan=-999.0))))
        assert d == 0.0, f"LEAKAGE in {MODEL_NAME} at {label} (o={o}): max_abs_diff={d}"
        print(f"[self-test] {MODEL_NAME} {label:10s} (o={o}): shape={X1.shape} max_abs_diff={d:.1f}", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,2024,777")
    parser.add_argument("--rounds", type=int, default=520)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f)
        return

    t0 = time.time()
    V21_DIR.mkdir(parents=True, exist_ok=True)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    s_grid, f_grid, ser_grid, meta_static = _make_grids(panel)

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V21_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            preds = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            cutoff = fs.cutoff
            T_end = cutoff + HORIZON
            promos = load_promos_v12(panel, fs.name)[:T_end].astype(np.float32)
            lpromos = np.log1p(np.clip(promos, 0.0, None))
            basket = compute_causal_basket_promos(panel, promos, cutoff=cutoff)
            pt = compute_promo_transition_features(promos[:T_end])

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

            parts = [np.arange(max(90, cutoff - 320), cutoff, 1, dtype=np.int32)]
            r_a, m_a = max(90, cutoff - 320), max(90, cutoff - 740)
            if r_a > m_a:
                parts.append(np.arange(m_a, r_a, 4, dtype=np.int32))
            for lag in (365, 730):
                ya, yb_i = max(90, cutoff - lag - 28), min(cutoff, cutoff - lag + 24)
                if yb_i > ya:
                    parts.append(np.arange(ya, yb_i, 1, dtype=np.int32))
            t_days = np.unique(np.concatenate(parts))
            t_days = t_days[t_days < cutoff]

            Xs, ys, ws = [], [], []
            for ti in t_days:
                om = op_buf[ti]
                if not om.any():
                    continue
                Xd = _rec_day_matrix_v21(
                    int(ti), y_buf, op_buf, lpromos, promo_life, promo_lead,
                    cond_p[ti], dow_ew[ti], pte[ti], pred_tx_3b[ti, :, 0],
                    cal_v12[ti], hol_v12[ti], oil_f[ti], basket[ti], pt[ti],
                    s_grid, f_grid, meta_static, ser_grid,
                )
                m_flat = np.repeat(om, N_FAMILIES)
                Xs.append(Xd[m_flat])
                ys.append(y_buf[ti].ravel()[m_flat])
                ws.append(np.full(int(m_flat.sum()), float(anniversary_weights(cutoff, np.array([ti]))[0]), dtype=np.float32))
            X_tr = np.concatenate(Xs, axis=0)
            y_tr = np.concatenate(ys, axis=0)
            w_tr = np.concatenate(ws, axis=0)
            del Xs, ys, ws
            gc.collect()

            n_feat = X_tr.shape[1]
            ft = ["q"] * (n_feat - 7) + ["c"] * 7
            xgb_p = {
                "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror",
                "learning_rate": 0.032, "max_depth": 8, "min_child_weight": 30,
                "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0,
            }
            dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
            m_xgbs = [xgb.train(dict(xgb_p, seed=sd), dtr, num_boost_round=args.rounds, verbose_eval=False) for sd in seeds]
            del dtr, X_tr, y_tr, w_tr
            gc.collect()

            yb = y_buf.copy()
            preds = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
            for h in range(HORIZON):
                ti = cutoff + h
                t_obs = max(0, min(cutoff - 1, ti - 7 * (1 + (ti - cutoff) // 7)))
                tx_ch = 0 if h < 4 else (1 if h < 10 else 2)
                Xd = _rec_day_matrix_v21(
                    ti, yb, op_buf, lpromos, promo_life, promo_lead,
                    cond_p[cutoff], dow_ew[t_obs], pte[ti], pred_tx_3b[ti, :, tx_ch],
                    cal_v12[ti], hol_v12[ti], oil_f[ti], basket[ti], pt[ti],
                    s_grid, f_grid, meta_static, ser_grid,
                )
                dm = xgb.DMatrix(Xd, enable_categorical=True, feature_types=ft)
                pd_h = np.clip(np.mean([m.predict(dm) for m in m_xgbs], axis=0), 0.0, 18.0).reshape(N_STORES, N_FAMILIES).astype(np.float32)
                yb[ti] = pd_h
                preds[h] = pd_h
            np.save(ckpt, preds)
            del m_xgbs
            gc.collect()

        if fs.index >= 0:
            oof[fs.index] = preds
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{MODEL_NAME}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean((preds[op] - yt[op]) ** 2))):.5f} bias={float((preds - yt)[op].mean()):+.4f} ({time.time() - tf:.1f}s)", flush=True)
        else:
            test = preds
            print(f"  [{MODEL_NAME}] TEST mean={test.mean():.4f} ({time.time() - tf:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({MODEL_NAME}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME, oof, test,
        {"family": "gbdt_xgb_recursive_v21", "seeds": list(seeds), "rounds": args.rounds, "corr32_vs_v20": c32, "metrics": m},
        out_dir=V21_DIR,
    )
    for p in V21_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
