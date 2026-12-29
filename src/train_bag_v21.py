"""Track 4A (v21_09, v21_10): Pure Variance-Reduction Multi-Seed Bagging for Top Basket Models.

Modes:
  - `--mode res_cat` (`v21_09`, GPU): Trains 3 fresh seeds `(1042, 2042, 3042)` of
    `res_cat_tfm3_basket` (exact same architecture/ES as `v20_08`) and averages 50/50
    with read-only `data/processed/v20/res_cat_tfm3_basket_v20.npz` -> 6-seed bag!
    Saves `data/processed/v21/res_cat_tfm3_basket_bag_v21.npz`.
  - `--mode pf_lgb` (`v21_10`, CPU): Trains 2 fresh seeds (`seed_offset` 10000 & 20000)
    of `pf_lgb_ar_basket` (exact same architecture/ES as `v20_09`) and averages
    `(v20_1seed + fresh_1 + fresh_2) / 3.0` -> 3-seed bag!
    Saves `data/processed/v21/pf_lgb_ar_basket_3seed_v21.npz`.

Writes strictly to `data/processed/v21/` with per-fold checkpoints.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_bag_v21 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_bag_v21 --mode res_cat
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_bag_v21 --mode pf_lgb --n-jobs 6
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
from src.data_utils import load_raw_tables
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import patch_exact_sierra_dates
from src.train_gbdt_v12 import anniversary_weights
from src.train_pf_gbdt_ar_v19 import (
    SUBMODELS,
    _build_promo_family,
    _build_static_day_store,
    _build_store_meta_codes,
    _window_start,
)
from src.train_pf_lgb_ar_v20 import _fit_and_rollout_lgb
from src.train_pf_xgb_ar_v20 import _build_train_matrix_v20
from src.train_residual_cat_tfm3_v20 import _to_cat_df
from src.train_residual_tfm3_v18 import (
    _apply_hurdle_zero_gate,
    _causal_zr91_at_cutoff,
    _get_eval_tfm3_anchor,
    _load_tfm3_anchor_pool,
)
from src.train_residual_tfm3_v20 import _build_origin_with_basket

V12_DIR = DATA_PROCESSED_DIR / "v12"
V20_DIR = DATA_PROCESSED_DIR / "v20"
V21_DIR = DATA_PROCESSED_DIR / "v21"


def _fit_cat_gpu_seeds(
    X_tr: np.ndarray, r_tr: np.ndarray, w_tr: np.ndarray,
    X_es_tr: np.ndarray, r_es_tr: np.ndarray, w_es_tr: np.ndarray,
    X_es_val: np.ndarray, r_es_val: np.ndarray,
    X_ev: np.ndarray,
    n_num: int, n_cat: int, seeds: tuple[int, ...],
) -> tuple[np.ndarray, int, int]:
    cat_cols = [f"c{j}" for j in range(n_cat)]
    p_etr = Pool(_to_cat_df(X_es_tr, n_num, n_cat), label=r_es_tr, weight=w_es_tr, cat_features=cat_cols)
    p_evl = Pool(_to_cat_df(X_es_val, n_num, n_cat), label=r_es_val, cat_features=cat_cols)
    mes = CatBoostRegressor(
        loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
        iterations=1200, learning_rate=0.03, depth=6, l2_leaf_reg=35.0,
        random_seed=seeds[0], early_stopping_rounds=70, verbose=False,
    )
    mes.fit(p_etr, eval_set=p_evl, use_best_model=True)
    raw_es = int(mes.get_best_iteration() or 200)
    best_it = int(np.clip(round(raw_es * 1.08), 100, 1200))
    del mes, p_etr, p_evl

    p_tr = Pool(_to_cat_df(X_tr, n_num, n_cat), label=r_tr, weight=w_tr, cat_features=cat_cols)
    p_ev = Pool(_to_cat_df(X_ev, n_num, n_cat), cat_features=cat_cols)
    preds = []
    for sd in seeds:
        cb = CatBoostRegressor(
            loss_function="RMSE", task_type="GPU",
            iterations=best_it, learning_rate=0.03, depth=6, l2_leaf_reg=35.0,
            random_seed=sd, verbose=False,
        )
        cb.fit(p_tr)
        preds.append(cb.predict(p_ev))
        del cb
    del p_tr, p_ev
    return np.mean(preds, axis=0).astype(np.float32), best_it, raw_es


def _run_res_cat_bag(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray) -> None:
    model_name = "res_cat_tfm3_basket_bag_v21"
    fresh_seeds = (1042, 2042, 3042)
    t0 = time.time()

    anchor_pool = _load_tfm3_anchor_pool()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, _ = eng.get_feature_names()
    tip = orig_num.index("time_idx")

    oof_new = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test_new = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V21_DIR / f"_ckpt_{model_name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{model_name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            if fs.cutoff >= 1323:
                allowed = sorted(o for o in anchor_pool if o >= 1243 and o + HORIZON <= fs.cutoff)
            else:
                allowed = sorted(o for o in anchor_pool if o < 957 and o + HORIZON <= fs.cutoff)
            promos_fs = load_promos_v12(panel, fs.name)
            a_ev = _get_eval_tfm3_anchor(fs.name)
            X_ev, _, _, meta_ev = _build_origin_with_basket(
                panel, eng, promos_fs, fs.cutoff, a_ev, cal_v12, hol_v12, tip, ref_idx=fs.train_end, is_eval=True,
            )
            n_num, n_cat = int(meta_ev["n_num"]), int(meta_ev["n_cat"])
            Xs, rs, ws = [], [], []
            for o in allowed:
                Xo, ro, wo, _ = _build_origin_with_basket(
                    panel, eng, panel.promos, o, anchor_pool[o], cal_v12, hol_v12, tip,
                    ref_idx=fs.train_end, is_eval=False, center_resid=True,
                )
                Xs.append(Xo); rs.append(ro); ws.append(wo)
            X_es_tr = np.concatenate(Xs[:-1], axis=0)
            r_es_tr = np.concatenate(rs[:-1], axis=0)
            w_es_tr = np.concatenate(ws[:-1], axis=0)
            X_es_val, r_es_val = Xs[-1], rs[-1]
            X_tr = np.concatenate(Xs, axis=0)
            r_tr = np.concatenate(rs, axis=0)
            w_tr = np.concatenate(ws, axis=0)
            del Xs, rs, ws
            gc.collect()

            r_hat, best_it, raw_es = _fit_cat_gpu_seeds(
                X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev,
                n_num=n_num, n_cat=n_cat, seeds=fresh_seeds,
            )
            r_grid = np.zeros_like(a_ev)
            r_grid[meta_ev["horizon"] - 1, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
            zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
            pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev).astype(np.float32)
            np.save(ckpt, pred)
            print(f"  [{model_name}] {fs.name:4s} raw_es={raw_es:3d} refit_it={best_it:3d} ({time.time() - tf:.1f}s)", flush=True)
            del X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev
            gc.collect()

        if fs.index >= 0:
            oof_new[fs.index] = pred
        else:
            test_new = pred

    # Exact 6-seed bag: 50/50 average with read-only v20 (seeds 42, 142, 242)
    z20 = np.load(V20_DIR / "res_cat_tfm3_basket_v20.npz", allow_pickle=True)
    oof_bag = (0.5 * np.asarray(z20["oof"], dtype=np.float32) + 0.5 * oof_new).astype(np.float32)
    test_bag = (0.5 * np.asarray(z20["test"], dtype=np.float32) + 0.5 * test_new).astype(np.float32)

    m = evaluate_oof_v11(oof_bag, panel, label=model_name)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof_bag[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({model_name}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        model_name, oof_bag, test_bag,
        {"family": "res_cat_tfm3_basket_bag_v21", "seeds": [42, 142, 242, 1042, 2042, 3042], "corr32_vs_v20": c32, "metrics": m},
        out_dir=V21_DIR,
    )
    for p in V21_DIR.glob(f"_ckpt_{model_name}_*.npy"):
        p.unlink()
    print(f"[{model_name}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


def _run_pf_lgb_bag(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, n_jobs: int) -> None:
    model_name = "pf_lgb_ar_basket_3seed_v21"
    seed_offsets = (10000, 20000)
    t0 = time.time()
    store_meta = _build_store_meta_codes(panel)

    oof_fresh = np.zeros((2, len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test_fresh = np.zeros((2, HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for oi, soff in enumerate(seed_offsets):
        for fs in ALL_FOLDS_AND_TEST:
            tf = time.time()
            ckpt = V21_DIR / f"_ckpt_{model_name}_s{soff}_{fs.name}.npy"
            if ckpt.is_file():
                out = np.load(ckpt)
                print(f"  [{model_name}] s={soff} {fs.name:4s} loaded ckpt", flush=True)
            else:
                cutoff = fs.cutoff
                T_end = cutoff + HORIZON
                promos_fold = load_promos_v12(panel, fs.name)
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
                            cutoff=cutoff, hist_cap=hist_cap, seed=soff + fi * 13 + si * 101, n_jobs=n_jobs,
                        )
                        sub_preds.append(pr)
                    pred_f = np.mean(sub_preds, axis=0).astype(np.float32)
                    z21 = panel.raw_sales[max(0, cutoff - 21) : cutoff, :, fi].sum(axis=0) == 0.0
                    pred_f[(pf[cutoff:T_end, :, 0] <= 0.0) & z21[None, :]] = 0.0
                    out[:, :, fi] = np.clip(np.nan_to_num(pred_f, nan=0.0, posinf=18.0, neginf=0.0), 0.0, 18.0)
                np.save(ckpt, out)
                print(f"  [{model_name}] s={soff} {fs.name:4s} done ({time.time() - tf:.1f}s)", flush=True)
                gc.collect()

            if fs.index >= 0:
                oof_fresh[oi, fs.index] = out
            else:
                test_fresh[oi] = out

    # Exact 3-seed bag with read-only v20_09 (seed base 2009)
    z20 = np.load(V20_DIR / "pf_lgb_ar_basket_v20.npz", allow_pickle=True)
    oof_bag = ((np.asarray(z20["oof"], dtype=np.float32) + oof_fresh[0] + oof_fresh[1]) / 3.0).astype(np.float32)
    test_bag = ((np.asarray(z20["test"], dtype=np.float32) + test_fresh[0] + test_fresh[1]) / 3.0).astype(np.float32)

    m = evaluate_oof_v11(oof_bag, panel, label=model_name)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof_bag[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({model_name}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        model_name, oof_bag, test_bag,
        {"family": "pf_lgb_ar_basket_3seed_v21", "seed_offsets": [2009, 10000, 20000], "corr32_vs_v20": c32, "metrics": m},
        out_dir=V21_DIR,
    )
    for p in V21_DIR.glob(f"_ckpt_{model_name}_*.npy"):
        p.unlink()
    print(f"[{model_name}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray) -> None:
    rng = np.random.default_rng(2109)
    anchor_pool = _load_tfm3_anchor_pool()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, _ = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    store_meta = _build_store_meta_codes(panel)

    for label, o, fname in (("F4_eval", FOLDS_V11[3].cutoff, "F4"), ("inner_1576", 1576, "F4")):
        pr_orig = load_promos_v12(panel, fname) if label == "F4_eval" else panel.promos.copy()
        pr_mut = pr_orig.copy()
        pr_mut[o + HORIZON :] = rng.uniform(0.0, 60.0, size=pr_mut[o + HORIZON :].shape).astype(np.float32)
        pan_mut = copy.copy(panel)
        rs = panel.raw_sales.copy(); rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy(); tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy(); op[o:] = ~op[o:]
        pan_mut.raw_sales = rs; pan_mut.log_sales = np.log1p(rs).astype(np.float32)
        pan_mut.raw_tx = tx; pan_mut.opened = op

        anchor = _get_eval_tfm3_anchor("F4") if label == "F4_eval" else anchor_pool.get(o, np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32))
        X1, _, _, _ = _build_origin_with_basket(panel, eng, pr_orig, o, anchor, cal_v12, hol_v12, tip, ref_idx=o - 1, is_eval=True)
        X2, _, _, _ = _build_origin_with_basket(pan_mut, eng, pr_mut, o, anchor, cal_v12, hol_v12, tip, ref_idx=o - 1, is_eval=True)
        d1 = float(np.max(np.abs(np.nan_to_num(X1, nan=-999.0) - np.nan_to_num(X2, nan=-999.0))))
        assert d1 == 0.0, f"LEAKAGE in res_cat bag at {label}: {d1}"

        b1 = compute_causal_basket_promos(panel, pr_orig, cutoff=o)
        b2 = compute_causal_basket_promos(pan_mut, pr_mut, cutoff=o)
        d2 = float(np.max(np.abs(b1 - b2)))
        assert d2 == 0.0, f"LEAKAGE in pf_lgb bag basket at {label}: {d2}"
        print(f"[self-test] train_bag_v21 {label:10s} (o={o}): d_res={d1:.1f} d_basket={d2:.1f}", flush=True)
    print("[train_bag_v21] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["res_cat", "pf_lgb"], default="res_cat")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = cz["cal_v12"].astype(np.float32)
    hol_v12 = cz["hol_v12"].astype(np.float32)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12)
        return

    V21_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "res_cat":
        _run_res_cat_bag(panel, cal_v12, hol_v12)
    else:
        _run_pf_lgb_bag(panel, cal_v12, hol_v12, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
