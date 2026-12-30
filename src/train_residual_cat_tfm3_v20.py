"""Step 1A (v20_08): Zero-Gated Post-2016 CatBoost-GPU Residual over TimesFM-3.0 + Basket Promos.

Upgrades the #1 non-Chronos-3 model in `v19_champ` (`res_cat_tfm3_zgate_v18`, `14.84%` weight,
`S16o=0.38659`, `GROCERY II=0.5654`) by injecting the 20 strictly causal cross-family basket
promotion spillover features (`src/features_basket_v20.py`):
  - Reuses `_build_origin_with_basket` from `src.train_residual_tfm3_v20` and read-only
    `data/processed/v18/tfm3_hist_anchor_v18.npz`.
  - CatBoost-GPU oblivious trees: `depth=6, lr=0.03, l2_leaf_reg=35.0, iterations=1200,
    early_stopping_rounds=70, seeds=3`, `best_it = clip(round(es*1.08), 100, 1200)`.
  - Strict post-2016 isolation (`o >= 1243` for `cutoff >= 1323`), `center_resid=True`,
    Hurdle Law `(1 - zr91)` zero-gate.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_cat_tfm3_v20 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_cat_tfm3_v20 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_cat_tfm3_v20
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
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"
MODEL_NAME = "res_cat_tfm3_basket_v20"


def _to_cat_df(X: np.ndarray, n_num: int, n_cat: int) -> pd.DataFrame:
    df = pd.DataFrame(X[:, :n_num], columns=[f"n{i}" for i in range(n_num)])
    for j in range(n_cat):
        df[f"c{j}"] = np.nan_to_num(X[:, n_num + j], nan=-1.0).astype(np.int32)
    return df


def _fit_cat_gpu(
    X_tr: np.ndarray, r_tr: np.ndarray, w_tr: np.ndarray,
    X_es_tr: np.ndarray, r_es_tr: np.ndarray, w_es_tr: np.ndarray,
    X_es_val: np.ndarray, r_es_val: np.ndarray,
    X_ev: np.ndarray,
    n_num: int, n_cat: int, n_seeds: int,
    depth: int = 6, l2_leaf_reg: float = 35.0,
) -> tuple[np.ndarray, int, int]:
    cat_cols = [f"c{j}" for j in range(n_cat)]
    seed_list = [42 + 100 * i for i in range(n_seeds)]

    p_etr = Pool(_to_cat_df(X_es_tr, n_num, n_cat), label=r_es_tr, weight=w_es_tr, cat_features=cat_cols)
    p_evl = Pool(_to_cat_df(X_es_val, n_num, n_cat), label=r_es_val, cat_features=cat_cols)
    mes = CatBoostRegressor(
        loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
        iterations=1200, learning_rate=0.03, depth=depth, l2_leaf_reg=l2_leaf_reg,
        random_seed=42, early_stopping_rounds=70, verbose=False,
    )
    mes.fit(p_etr, eval_set=p_evl, use_best_model=True)
    raw_es = int(mes.get_best_iteration() or 200)
    best_it = int(np.clip(round(raw_es * 1.08), 100, 1200))
    del mes, p_etr, p_evl

    p_tr = Pool(_to_cat_df(X_tr, n_num, n_cat), label=r_tr, weight=w_tr, cat_features=cat_cols)
    p_ev = Pool(_to_cat_df(X_ev, n_num, n_cat), cat_features=cat_cols)
    preds = []
    for sd in seed_list:
        cb = CatBoostRegressor(
            loss_function="RMSE", task_type="GPU",
            iterations=best_it, learning_rate=0.03, depth=depth, l2_leaf_reg=l2_leaf_reg,
            random_seed=sd, verbose=False,
        )
        cb.fit(p_tr)
        preds.append(cb.predict(p_ev))
        del cb
    del p_tr, p_ev
    return np.mean(preds, axis=0).astype(np.float32), best_it, raw_es


def _dual_self_test(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    anchor_pool: dict[int, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    tip: int,
) -> None:
    rng = np.random.default_rng(2008)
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
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--l2", type=float, default=35.0)
    parser.add_argument("--name", type=str, default=MODEL_NAME)
    parser.add_argument("--out-dir", type=str, default="v20")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    model_name = args.name
    out_dir = DATA_PROCESSED_DIR / args.out_dir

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
    out_dir.mkdir(parents=True, exist_ok=True)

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

        X_es_tr = np.concatenate(Xs[:-1], axis=0)
        r_es_tr = np.concatenate(rs[:-1], axis=0)
        w_es_tr = np.concatenate(ws[:-1], axis=0)
        X_es_val, r_es_val = Xs[-1], rs[-1]
        X_tr = np.concatenate(Xs, axis=0)
        r_tr = np.concatenate(rs, axis=0)
        w_tr = np.concatenate(ws, axis=0)
        del Xs, rs, ws
        gc.collect()

        r_hat, best_it, raw_es = _fit_cat_gpu(
            X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev,
            n_num=n_num, n_cat=n_cat, n_seeds=args.seeds, depth=args.depth, l2_leaf_reg=args.l2,
        )
        r_grid = np.zeros_like(a_ev)
        hh = meta_ev["horizon"] - 1
        r_grid[hh, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
        zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
        pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev)
        print(
            f"  [{model_name}] {fs.name:4s} origins={len(allowed):2d} ({allowed[0]}..{allowed[-1]}) "
            f"raw_es={raw_es:4d} refit_it={best_it:4d} r_hat_mean={r_hat.mean():+.4f} ({time.time() - tf:.1f}s)",
            flush=True,
        )
        del X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev
        gc.collect()
        return pred.astype(np.float32)

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        fs = FOLDS_V11[3]
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        v19_f4 = np.load(V19_DIR / "oof_ensemble_v19.npy")[3]
        err = pred_f4 - yt
        sq = err ** 2
        z_mse = float(sq[yraw == 0.0].sum() / (sq.sum() + 1e-12))
        c32 = float(np.corrcoef(err[:, :, m32].ravel(), (v19_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        print(
            f"[smoke-test] {MODEL_NAME} ({time.time()-tf:.1f}s)\n"
            f"  F4_all33={np.sqrt(np.mean(sq)):.5f} | F4_32f={np.sqrt(np.mean(sq[:,:,m32])):.5f} | "
            f"corr32_vs_v19={c32:.4f} | z_mse={z_mse:.4f} | bias={err.mean():+.4f}",
            flush=True,
        )
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = out_dir / f"_ckpt_{model_name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{model_name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=model_name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v19 = np.load(V19_DIR / "oof_ensemble_v19.npy")
    c32 = float(
        np.corrcoef(
            (oof[:4][..., m32] - y_log[:4][..., m32]).ravel(),
            (v19[:4][..., m32] - y_log[:4][..., m32]).ravel(),
        )[0, 1]
    )
    print(f"  corr32({model_name}, v19) = {c32:.4f}", flush=True)
    save_model_preds(
        model_name, oof, test,
        {
            "family": model_name,
            "centered": True,
            "post2016_only": True,
            "hurdle_zero_gate": "1-zr91",
            "depth": args.depth,
            "l2_leaf_reg": args.l2,
            "seeds": args.seeds,
            "basket_features_dim": 20,
            "corr32_vs_v19": c32,
            "metrics": m,
        },
        out_dir=out_dir,
    )
    for p in out_dir.glob(f"_ckpt_{model_name}_*.npy"):
        p.unlink()
    print(f"[{model_name}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
