"""Step 1B (v20_09): 33-Family Independent Recursive LightGBM + Basket Promos (pure CPU).

Upgrades `pf_lgb_ar_v19` (`5.21%` weight in `v19_champ`, `corr32=0.9698, z_mse=0.1830,
S16o=0.39320`) by reusing `_build_train_matrix_v20` and `_build_day_row_v20` from
`src.train_pf_xgb_ar_v20` (expanding `exog` from 21 -> 41 cols with 20 strictly causal
cross-family basket promotion spillover features from `src.features_basket_v20`).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_lgb_ar_v20 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_lgb_ar_v20 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_pf_lgb_ar_v20 --n-jobs 10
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
from src.train_pf_xgb_ar_v20 import (
    _build_day_row_v20,
    _build_train_matrix_v20,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"
MODEL_NAME = "pf_lgb_ar_basket_v20"


def _fit_and_rollout_lgb(
    scale: str,
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, t_tr: np.ndarray,
    y_init: np.ndarray, op_eval: np.ndarray, promo_f: np.ndarray, exog41: np.ndarray,
    store_meta: np.ndarray, cutoff: int, hist_cap: float, seed: int, n_jobs: int,
) -> np.ndarray:
    es_cut = cutoff - HORIZON
    m_etr = t_tr < es_cut
    m_evl = t_tr >= es_cut
    n_f = X_tr.shape[1]
    cat_idx = list(range(n_f - 5, n_f))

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
    d_etr = lgb.Dataset(X_tr[m_etr], label=y_tr[m_etr], weight=w_tr[m_etr], categorical_feature=cat_idx, free_raw_data=True)
    d_evl = lgb.Dataset(X_tr[m_evl], label=y_tr[m_evl], reference=d_etr, categorical_feature=cat_idx, free_raw_data=True)
    mes = lgb.train(
        p, d_etr, num_boost_round=600, valid_sets=[d_evl],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    best_it = int(np.clip(round((mes.best_iteration or 120) * 1.06), 40, 600))
    del mes, d_etr, d_evl

    d_full = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
    mdl = lgb.train(p, d_full, num_boost_round=best_it)
    del d_full

    y_buf = y_init.copy()
    preds = np.zeros((HORIZON, N_STORES), dtype=np.float32)
    for h in range(HORIZON):
        t = cutoff + h
        row = _build_day_row_v20(scale, y_buf, op_eval, promo_f, exog41, store_meta, t)
        pr = np.clip(np.asarray(mdl.predict(row), dtype=np.float32), 0.0, hist_cap)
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
            wstart = _window_start(scale, win, cutoff)
            if cutoff - wstart < 60:
                continue
            X_tr, y_tr, t_tr = _build_train_matrix_v20(
                scale, y_init[:cutoff], op_train, pf[:cutoff], exog41[:cutoff], store_meta, wstart, cutoff
            )
            w_tr = anniversary_weights(cutoff - 1, t_tr).astype(np.float32)
            pr = _fit_and_rollout_lgb(
                scale, X_tr, y_tr, w_tr, t_tr, y_init, op_eval, pf, exog41, store_meta,
                cutoff=cutoff, hist_cap=hist_cap, seed=2009 + fi * 13 + si * 101, n_jobs=n_jobs,
            )
            sub_preds.append(pr)
        pred_f = np.mean(sub_preds, axis=0).astype(np.float32)

        z21 = panel.raw_sales[max(0, cutoff - 21) : cutoff, :, fi].sum(axis=0) == 0.0
        no_p = pf[cutoff:T_end, :, 0] <= 0.0
        pred_f[no_p & z21[None, :]] = 0.0
        out[:, :, fi] = np.clip(np.nan_to_num(pred_f, nan=0.0, posinf=18.0, neginf=0.0), 0.0, 18.0)
        if (fi + 1) % 11 == 0 or (fi + 1) == N_FAMILIES:
            print(f"    [lgb_ar_v20] family {fi + 1:2d}/{N_FAMILIES} done", flush=True)
    return out


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, store_meta: np.ndarray) -> None:
    rng = np.random.default_rng(2009)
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
    parser.add_argument("--n-jobs", type=int, default=10)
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
    print(f"[{MODEL_NAME}] Starting (n_jobs={args.n_jobs}, basket=20, 4 submodels x 33 families)", flush=True)

    if args.smoke_test:
        fs4 = FOLDS_V11[3]
        pr4 = load_promos_v12(panel, "F4")
        p4 = _predict_fold(panel, fs4.cutoff, pr4, cal_v12, hol_v12, store_meta, n_jobs=args.n_jobs)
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
            pred = _predict_fold(panel, fs.cutoff, pr, cal_v12, hol_v12, store_meta, n_jobs=args.n_jobs)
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
            "submodels": [list(s) for s in SUBMODELS],
            "basket_features_dim": 20,
            "zero_fc_window": 21,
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
