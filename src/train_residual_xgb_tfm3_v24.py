"""v24_01: Zero-Gated Post-2016 XGBoost-GPU Residual over TimesFM-3.0 + Basket Promos.

Orthogonal asymmetric-tree complement to `res_cat_tfm3_basket_bag_v21` (14.36% weight in
LB champion `v23_32f` `0.36675`) with ZERO Amazon Chronos-3 weight:
  - Reuses `_build_origin_with_basket` (`features_basket_v20`, 20 causal cross-family promo
    spillover features) + read-only `data/processed/v18/tfm3_hist_anchor_v18.npz`.
  - Uses multi-origin LOO early stopping (last 3 origins average best_it) to prevent
    single-origin S16 ES collapse while strictly staying `< cutoff`.
  - Depth-wise XGBoost-GPU (`hist`, `max_depth=6`, `reg_lambda=45`, `reg_alpha=3`,
    `colsample_bytree=0.65`, `subsample=0.80`, native categorical support, 6 seeds).
  - Strict post-2016 isolation (`o >= 1243` for `cutoff >= 1323`), `center_resid=True`,
    Hurdle Law `(1 - zr91)` zero-gate.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_xgb_tfm3_v24 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_xgb_tfm3_v24 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_xgb_tfm3_v24 --seeds 6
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
V24_DIR = DATA_PROCESSED_DIR / "v24"
MODEL_NAME = "res_xgb_tfm3_basket_v24"


def _to_xgb_df(X: np.ndarray, n_num: int, n_cat: int) -> pd.DataFrame:
    df = pd.DataFrame(X[:, :n_num].astype(np.float32), columns=[f"n{i}" for i in range(n_num)])
    for j in range(n_cat):
        c = np.nan_to_num(X[:, n_num + j], nan=-1.0).astype(np.int32)
        df[f"c{j}"] = pd.Categorical(c)
    return df


def _fit_xgb_gpu_loo(
    Xs: list[np.ndarray],
    rs: list[np.ndarray],
    ws: list[np.ndarray],
    X_ev: np.ndarray,
    n_num: int,
    n_cat: int,
    n_seeds: int,
    max_depth: int = 6,
    reg_lambda: float = 45.0,
    min_child_weight: float = 80.0,
) -> tuple[np.ndarray, int, list[int]]:
    base_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "max_depth": max_depth,
        "min_child_weight": min_child_weight,
        "learning_rate": 0.025,
        "subsample": 0.80,
        "colsample_bytree": 0.65,
        "reg_alpha": 3.0,
        "reg_lambda": reg_lambda,
        "max_bin": 256,
        "max_cat_to_onehot": 12,
        "max_cat_threshold": 64,
        "verbosity": 0,
    }

    # Multi-origin LOO ES over last min(3, n-2) origins for stable iteration budget (especially on S16!)
    n_o = len(Xs)
    val_idxs = list(range(max(1, n_o - 3), n_o)) if n_o >= 4 else [n_o - 1]
    raw_its: list[int] = []
    for vi in val_idxs:
        X_et = np.concatenate([Xs[k] for k in range(n_o) if k != vi], axis=0)
        r_et = np.concatenate([rs[k] for k in range(n_o) if k != vi], axis=0)
        w_et = np.concatenate([ws[k] for k in range(n_o) if k != vi], axis=0)
        dm_tr = xgb.DMatrix(_to_xgb_df(X_et, n_num, n_cat), label=r_et, weight=w_et, enable_categorical=True)
        dm_vl = xgb.DMatrix(_to_xgb_df(Xs[vi], n_num, n_cat), label=rs[vi], enable_categorical=True)
        bst = xgb.train(
            {**base_params, "seed": 2401 + vi},
            dm_tr,
            num_boost_round=1400,
            evals=[(dm_vl, "val")],
            early_stopping_rounds=70,
            verbose_eval=False,
        )
        raw_its.append(int(bst.best_iteration + 1))
        del bst, dm_tr, dm_vl, X_et, r_et, w_et
        gc.collect()

    med_es = float(np.median(raw_its))
    best_it = int(np.clip(round(med_es * 1.08), 160, 1400))

    X_tr = np.concatenate(Xs, axis=0)
    r_tr = np.concatenate(rs, axis=0)
    w_tr = np.concatenate(ws, axis=0)
    dm_full = xgb.DMatrix(_to_xgb_df(X_tr, n_num, n_cat), label=r_tr, weight=w_tr, enable_categorical=True)
    dm_ev = xgb.DMatrix(_to_xgb_df(X_ev, n_num, n_cat), enable_categorical=True)

    preds = []
    for i in range(n_seeds):
        sd = 2400 + 137 * i
        bst = xgb.train({**base_params, "seed": sd}, dm_full, num_boost_round=best_it, verbose_eval=False)
        preds.append(bst.predict(dm_ev))
        del bst
    del dm_full, dm_ev, X_tr, r_tr, w_tr
    gc.collect()
    return np.mean(preds, axis=0).astype(np.float32), best_it, raw_its


def _dual_self_test(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    anchor_pool: dict[int, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    tip: int,
) -> None:
    rng = np.random.default_rng(2401)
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
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--reg-lambda", type=float, default=45.0)
    parser.add_argument("--min-child-weight", type=float, default=80.0)
    parser.add_argument("--name", type=str, default=MODEL_NAME)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    model_name = args.name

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
    V24_DIR.mkdir(parents=True, exist_ok=True)

    def _run_fold(fs) -> np.ndarray:
        tf = time.time()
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

        r_hat, best_it, raw_its = _fit_xgb_gpu_loo(
            Xs, rs, ws, X_ev, n_num=n_num, n_cat=n_cat, n_seeds=args.seeds,
            max_depth=args.max_depth, reg_lambda=args.reg_lambda, min_child_weight=args.min_child_weight,
        )
        r_grid = np.zeros_like(a_ev)
        hh = meta_ev["horizon"] - 1
        r_grid[hh, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
        zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
        pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev)
        print(
            f"  [{model_name}] {fs.name:4s} origins={len(allowed):2d} ({allowed[0]}..{allowed[-1]}) "
            f"raw_es={raw_its} refit_it={best_it:4d} r_hat_mean={r_hat.mean():+.4f} ({time.time() - tf:.1f}s)",
            flush=True,
        )
        del Xs, rs, ws, X_ev
        gc.collect()
        return pred.astype(np.float32)

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        fs = FOLDS_V11[3]
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool)
        m32[panel.school_idx] = False
        v20_f4 = np.load(V20_DIR / "oof_ensemble_v20.npy")[3]
        cat_f4 = np.load(V20_DIR / "res_cat_tfm3_basket_v20.npz", allow_pickle=True)["oof"][3]
        err = pred_f4 - yt
        sq = err ** 2
        r_all = float(np.sqrt(np.mean(sq)))
        r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
        r_cat = float(np.sqrt(np.mean((cat_f4[:, :, m32] - yt[:, :, m32]) ** 2)))
        z_mse = float(sq[yraw == 0.0].sum() / (sq.sum() + 1e-12))
        c_v20 = float(np.corrcoef(err[:, :, m32].ravel(), (v20_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        c_cat = float(np.corrcoef(err[:, :, m32].ravel(), (cat_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        print(
            f"[smoke-test] {MODEL_NAME} ({time.time() - tf:.1f}s)\n"
            f"  F4_all33={r_all:.5f} | F4_32f={r_32:.5f} (res_cat={r_cat:.5f}, d={r_32-r_cat:+.5f})\n"
            f"  corr32_vs_v20={c_v20:.4f} | corr32_vs_cat={c_cat:.4f} | z_mse={z_mse:.4f} | bias={err.mean():+.4f} | 32f_bias={err[:,:,m32].mean():+.4f}",
            flush=True,
        )
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V24_DIR / f"_ckpt_{model_name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{model_name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
        else:
            test = pred

    m = evaluate_oof_v11(oof, panel, label=model_name)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({model_name}, v20) = {c32:.4f} | TEST_logm={test.mean():.5f} (32f={test[..., m32].mean():.5f})", flush=True)
    save_model_preds(
        model_name, oof, test,
        {"family": "residual_xgb_tfm3_v24", "seeds": args.seeds, "max_depth": args.max_depth, "reg_lambda": args.reg_lambda, "corr32_vs_v20": c32, "metrics": m},
        out_dir=V24_DIR,
    )
    for p in V24_DIR.glob(f"_ckpt_{model_name}_*.npy"):
        p.unlink()
    print(f"[{model_name}] Done in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
