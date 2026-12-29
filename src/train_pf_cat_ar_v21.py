"""Track 3B (v21_06): 33-Family Independent Recursive CatBoost + Basket Promos.

Symmetric oblivious trees (`depth=6, l2_leaf_reg=25.0, border_count=128`) resist small-sample
overfitting on `LINGERIE`/`HARDWARE`/`GROCERY II` far better than `pf_xgb`.
Reuses `_build_train_matrix_v20` and `_build_day_row_v20` (41 exog cols incl. 20 causal
basket promo spillover features from `features_basket_v20`).

Writes strictly to `data/processed/v21/pf_cat_ar_basket_v21.npz` with per-fold checkpoints.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_cat_ar_v21 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_cat_ar_v21 --device cpu --n-jobs 6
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
    SUBMODELS,
    _build_promo_family,
    _build_static_day_store,
    _build_store_meta_codes,
    _window_start,
)
from src.train_pf_xgb_ar_v20 import _build_day_row_v20, _build_train_matrix_v20

V12_DIR = DATA_PROCESSED_DIR / "v12"
V20_DIR = DATA_PROCESSED_DIR / "v20"
V21_DIR = DATA_PROCESSED_DIR / "v21"
MODEL_NAME = "pf_cat_ar_basket_v21"


def _to_cat_df(X: np.ndarray) -> tuple[pd.DataFrame, list[str]]:
    n_f = X.shape[1]
    n_num = n_f - 5
    df = pd.DataFrame(X[:, :n_num], columns=[f"n{i}" for i in range(n_num)])
    cat_cols = [f"c{j}" for j in range(5)]
    for j in range(5):
        df[cat_cols[j]] = np.nan_to_num(X[:, n_num + j], nan=-1.0).astype(np.int32)
    return df, cat_cols


def _fit_and_rollout_cat(
    scale: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    t_tr: np.ndarray,
    y_init: np.ndarray,
    op_eval: np.ndarray,
    promo_f: np.ndarray,
    exog41: np.ndarray,
    store_meta: np.ndarray,
    cutoff: int,
    hist_cap: float,
    seed: int,
    task_type: str,
    n_jobs: int,
) -> np.ndarray:
    es_cut = cutoff - HORIZON
    m_etr = t_tr < es_cut
    m_evl = t_tr >= es_cut
    if float(np.ptp(y_tr[m_etr])) == 0.0 or float(np.ptp(y_tr)) == 0.0:
        return np.full((HORIZON, N_STORES), float(y_tr[0]), dtype=np.float32)
    df_etr, cc = _to_cat_df(X_tr[m_etr])
    df_evl, _ = _to_cat_df(X_tr[m_evl])

    kw: dict = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "iterations": 600,
        "learning_rate": 0.04,
        "depth": 6,
        "l2_leaf_reg": 25.0,
        "border_count": 128,
        "one_hot_max_size": 60,
        "max_ctr_complexity": 1,
        "random_seed": seed,
        "early_stopping_rounds": 45,
        "verbose": False,
        "task_type": task_type,
    }
    if task_type == "CPU":
        kw["thread_count"] = n_jobs

    p_etr = Pool(df_etr, label=y_tr[m_etr], weight=w_tr[m_etr], cat_features=cc)
    p_evl = Pool(df_evl, label=y_tr[m_evl], cat_features=cc)
    mes = CatBoostRegressor(**kw)
    mes.fit(p_etr, eval_set=p_evl, use_best_model=True)
    best_it = int(np.clip(round((mes.get_best_iteration() or 120) * 1.06), 60, 600))
    del mes, p_etr, p_evl, df_etr, df_evl

    kw_f = {k: v for k, v in kw.items() if k not in ("early_stopping_rounds", "eval_metric")}
    kw_f["iterations"] = best_it
    df_all, _ = _to_cat_df(X_tr)
    p_all = Pool(df_all, label=y_tr, weight=w_tr, cat_features=cc)
    cb = CatBoostRegressor(**kw_f)
    cb.fit(p_all)
    del p_all, df_all

    y_buf = y_init.copy()
    preds = np.zeros((HORIZON, N_STORES), dtype=np.float32)
    for h in range(HORIZON):
        t = cutoff + h
        row = _build_day_row_v20(scale, y_buf, op_eval, promo_f, exog41, store_meta, t)
        df_r, _ = _to_cat_df(row)
        pr = np.clip(np.asarray(cb.predict(df_r), dtype=np.float32), 0.0, hist_cap)
        y_buf[t] = pr
        preds[h] = pr
    del cb
    return preds


def _predict_fold(
    panel: PanelV11,
    cutoff: int,
    promos_fold: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    store_meta: np.ndarray,
    task_type: str,
    n_jobs: int,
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

        sub_preds = []
        for si, (scale, win) in enumerate(SUBMODELS):
            ws = _window_start(scale, win, cutoff)
            if cutoff - ws < 60:
                continue
            X_tr, y_tr, t_tr = _build_train_matrix_v20(
                scale, y_init[:cutoff], op_train, pf[:cutoff], exog41[:cutoff], store_meta, ws, cutoff
            )
            w_tr = anniversary_weights(cutoff - 1, t_tr).astype(np.float32)
            pr = _fit_and_rollout_cat(
                scale, X_tr, y_tr, w_tr, t_tr, y_init, op_eval, pf, exog41, store_meta,
                cutoff=cutoff, hist_cap=hist_cap, seed=2106 + fi * 13 + si * 101,
                task_type=task_type, n_jobs=n_jobs,
            )
            sub_preds.append(pr)
        pred_f = np.mean(sub_preds, axis=0).astype(np.float32)

        z21 = panel.raw_sales[max(0, cutoff - 21) : cutoff, :, fi].sum(axis=0) == 0.0
        no_p = pf[cutoff:T_end, :, 0] <= 0.0
        pred_f[no_p & z21[None, :]] = 0.0
        out[:, :, fi] = np.clip(np.nan_to_num(pred_f, nan=0.0, posinf=18.0, neginf=0.0), 0.0, 18.0)
        if (fi + 1) % 11 == 0 or (fi + 1) == N_FAMILIES:
            print(f"    [cat_ar_v21] family {fi + 1:2d}/{N_FAMILIES} done", flush=True)
    return out


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, store_meta: np.ndarray) -> None:
    rng = np.random.default_rng(2106)
    fams = [0, 12, 20]
    for label, o, fname in (("F4_eval", FOLDS_V11[3].cutoff, "F4"), ("inner_1576", 1576, "F4")):
        pr_orig = load_promos_v12(panel, fname) if label == "F4_eval" else panel.promos.copy()
        pr_pert = pr_orig.copy()
        pr_pert[o + HORIZON :] = rng.uniform(0.0, 50.0, size=pr_pert[o + HORIZON :].shape).astype(np.float32)

        pan_p = copy.copy(panel)
        rs = panel.raw_sales.copy(); rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy(); tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy(); op[o:] = ~op[o:]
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
                for scale, win in SUBMODELS[:1]:
                    ws = _window_start(scale, win, o)
                    X, _, _ = _build_train_matrix_v20(scale, pan.log_sales[:o, :, fi], op_tr, pf[:o], exog41[:o], store_meta, ws, o)
                    res.append(X)
            return res

        m1 = _mats(panel, pr_orig)
        m2 = _mats(pan_p, pr_pert)
        max_d = max(float(np.max(np.abs(np.nan_to_num(a, nan=-999.0) - np.nan_to_num(b, nan=-999.0)))) for a, b in zip(m1, m2))
        assert max_d == 0.0, f"LEAKAGE in {MODEL_NAME} at {label} (o={o}): max_abs_diff={max_d}"
        print(f"[self-test] {MODEL_NAME} {label:10s} (o={o}): max_abs_diff={max_d:.1f}", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = cz["cal_v12"].astype(np.float32)
    hol_v12 = cz["hol_v12"].astype(np.float32)
    store_meta = _build_store_meta_codes(panel)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, store_meta)
        return

    t0 = time.time()
    V21_DIR.mkdir(parents=True, exist_ok=True)
    task_type = args.device.upper()

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V21_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            promos_f = load_promos_v12(panel, fs.name)
            pred = _predict_fold(panel, fs.cutoff, promos_f, cal_v12, hol_v12, store_meta, task_type=task_type, n_jobs=args.n_jobs)
            np.save(ckpt, pred)
            gc.collect()
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{MODEL_NAME}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f} ({time.time() - tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{MODEL_NAME}] TEST mean={test.mean():.4f} ({time.time() - tf:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({MODEL_NAME}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME, oof, test,
        {"family": "pf_cat_ar_v21", "task_type": task_type, "corr32_vs_v20": c32, "metrics": m},
        out_dir=V21_DIR,
    )
    for p in V21_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
