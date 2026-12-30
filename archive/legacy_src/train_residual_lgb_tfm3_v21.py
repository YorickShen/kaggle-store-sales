"""Track 3A (v21_07): Rescued Zero-Gated Post-2016 Extra-Trees LightGBM Residual over TimesFM-3.0.

Fixes `res_lgb_tfm3_zgate_v20`'s S16 early-stopping collapse (`raw_es=1` on 5 origins) via:
  1. Multi-origin leave-one-origin-out (LOO) inner CV over the last `K = min(3, len(allowed) - 2)`
     origins, averaging element-wise validation RMSE curves to pick `raw_es = argmin(mean_curve) + 1`.
  2. Smooth regularized Extra-Trees (`extra_trees=True`, `lr=0.02`, `max_depth=5`, `num_leaves=23`,
     `min_child_samples=350`, `reg_alpha=15`, `reg_lambda=35`, `colsample_bytree=0.50`).
  3. Reuses `_build_origin_with_basket` (20 causal basket promo cols) and read-only
     `data/processed/v18/tfm3_hist_anchor_v18.npz`. Writes strictly to `data/processed/v21/`.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_lgb_tfm3_v21 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_lgb_tfm3_v21 --n-jobs 6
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
from src.data_utils import load_raw_tables
from src.features_v12 import load_promos_v12
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import patch_exact_sierra_dates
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
MODEL_NAME = "res_lgb_tfm3_basket_v21"


def _fit_lgb_loo_et(
    Xs: list[np.ndarray],
    rs: list[np.ndarray],
    ws: list[np.ndarray],
    X_ev: np.ndarray,
    n_num: int,
    n_cat: int,
    seeds: tuple[int, ...],
    n_jobs: int,
    max_rounds: int = 700,
    min_it: int = 150,
) -> tuple[np.ndarray, int, int]:
    cat_idx = list(range(n_num, n_num + n_cat))
    p = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.02,
        "max_depth": 5,
        "num_leaves": 23,
        "min_child_samples": 350,
        "max_bin": 127,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.50,
        "reg_alpha": 15.0,
        "reg_lambda": 35.0,
        "extra_trees": True,
        "force_col_wise": True,
        "n_jobs": n_jobs,
        "verbose": -1,
    }
    K = min(3, max(1, len(Xs) - 2))
    loo_idxs = list(range(len(Xs) - K, len(Xs)))
    curves = []
    for j in loo_idxs:
        X_k = np.concatenate([Xs[i] for i in range(len(Xs)) if i != j], axis=0)
        r_k = np.concatenate([rs[i] for i in range(len(Xs)) if i != j], axis=0)
        w_k = np.concatenate([ws[i] for i in range(len(Xs)) if i != j], axis=0)
        dtr = lgb.Dataset(X_k, label=r_k, weight=w_k, categorical_feature=cat_idx, free_raw_data=True)
        dvl = lgb.Dataset(Xs[j], label=rs[j], reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
        ev_res: dict = {}
        lgb.train(
            dict(p, seed=42), dtr, num_boost_round=max_rounds, valid_sets=[dvl], valid_names=["val"],
            callbacks=[lgb.record_evaluation(ev_res)],
        )
        curves.append(np.asarray(ev_res["val"]["rmse"], dtype=np.float64))
        del dtr, dvl, X_k, r_k, w_k
    mean_curve = np.mean(curves, axis=0)
    raw_es = int(np.argmin(mean_curve) + 1)
    best_it = int(np.clip(round(raw_es * 1.08), min_it, max_rounds))

    X_tr = np.concatenate(Xs, axis=0)
    r_tr = np.concatenate(rs, axis=0)
    w_tr = np.concatenate(ws, axis=0)
    df = lgb.Dataset(X_tr, label=r_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
    preds = [lgb.train(dict(p, seed=sd), df, num_boost_round=best_it).predict(X_ev) for sd in seeds]
    del df, X_tr, r_tr, w_tr
    return np.mean(preds, axis=0).astype(np.float32), best_it, raw_es


def _dual_self_test(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    anchor_pool: dict[int, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    tip: int,
) -> None:
    rng = np.random.default_rng(2107)
    for label, o, fname in (("F4_eval", FOLDS_V11[3].cutoff, "F4"), ("inner_1576", 1576, "F4")):
        pr_orig = load_promos_v12(panel, fname) if label == "F4_eval" else panel.promos.copy()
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

        anchor = _get_eval_tfm3_anchor("F4") if label == "F4_eval" else anchor_pool.get(o, np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32))
        X1, _, _, m1 = _build_origin_with_basket(panel, eng, pr_orig, o, anchor, cal_v12, hol_v12, tip, ref_idx=o - 1, is_eval=True)
        X2, _, _, _ = _build_origin_with_basket(pan_mut, eng, pr_mut, o, anchor, cal_v12, hol_v12, tip, ref_idx=o - 1, is_eval=True)
        d = float(np.max(np.abs(np.nan_to_num(X1, nan=-999.0) - np.nan_to_num(X2, nan=-999.0))))
        assert d == 0.0, f"LEAKAGE in {MODEL_NAME} at {label} (o={o}): max_abs_diff={d}"
        print(f"[self-test] {MODEL_NAME} {label:10s} (o={o}): max_abs_diff={d:.1f} n_num={m1['n_num']} n_cat={m1['n_cat']}", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--max-rounds", type=int, default=700)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    anchor_pool = _load_tfm3_anchor_pool()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, _ = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    if args.self_test:
        _dual_self_test(panel, eng, anchor_pool, cal_v12, hol_v12, tip)
        return

    t0 = time.time()
    V21_DIR.mkdir(parents=True, exist_ok=True)
    seeds = tuple(42 + 100 * i for i in range(args.seeds))

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    fold_stats = {}

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V21_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            if fs.cutoff >= 1323:
                allowed = sorted(o for o in anchor_pool if o >= 1243 and o + HORIZON <= fs.cutoff)
            else:
                allowed = sorted(o for o in anchor_pool if o < 957 and o + HORIZON <= fs.cutoff)
            if len(allowed) < 3:
                raise RuntimeError(f"Fold {fs.name} has only {len(allowed)} allowed origins: {allowed}")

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

            r_hat, best_it, raw_es = _fit_lgb_loo_et(
                Xs, rs, ws, X_ev, n_num=n_num, n_cat=n_cat, seeds=seeds,
                n_jobs=args.n_jobs, max_rounds=args.max_rounds,
            )
            r_grid = np.zeros_like(a_ev)
            r_grid[meta_ev["horizon"] - 1, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
            zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
            pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev).astype(np.float32)
            np.save(ckpt, pred)
            fold_stats[fs.name] = {"n_origins": len(allowed), "raw_es": raw_es, "best_it": best_it}
            print(
                f"  [{MODEL_NAME}] {fs.name:4s} origins={len(allowed):2d} raw_es={raw_es:3d} refit_it={best_it:3d} "
                f"r_mean={r_hat.mean():+.4f} ({time.time() - tf:.1f}s)",
                flush=True,
            )
            del Xs, rs, ws, X_ev
            gc.collect()

        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    TEST mean={test.mean():.4f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({MODEL_NAME}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME, oof, test,
        {"family": "residual_lgb_tfm3_v21", "seeds": list(seeds), "extra_trees": True, "loo_es": True, "fold_stats": fold_stats, "corr32_vs_v20": c32, "metrics": m},
        out_dir=V21_DIR,
    )
    for p in V21_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
