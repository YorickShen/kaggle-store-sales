"""Track C (v20_05): Rescued Zero-Gated Post-2016 LightGBM Residual over TimesFM-3.0.

Fixes `res_lgb_tfm3_zgate_v19`'s ONLY blocker (S16 early-stopping collapse at `best_it=60`
on 5 origins) and adds the 20 strictly causal cross-family basket promo spillover features
(`src/features_basket_v20.py`):
  - Floors refit iterations at `>= 200` (`clip(round(es*1.08), 200, 700)`, default fallback 240).
  - Stronger regularization: `reg_lambda=25.0`, `min_child_samples=300`, `reg_alpha=10.0`.
  - Reuses read-only `data/processed/v18/tfm3_hist_anchor_v18.npz` (never modifies v18/v19!).
  - Strict post-2016 isolation (`o >= 1243` for `cutoff >= 1323`), zero-centered residuals,
    Hurdle Law `(1 - zr91)` zero-gate.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v20 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v20 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v20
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
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import patch_exact_sierra_dates
from src.train_residual_tfm3_v18 import (
    _apply_hurdle_zero_gate,
    _build_strict_origin_residual_matrix,
    _causal_zr91_at_cutoff,
    _get_eval_tfm3_anchor,
    _load_tfm3_anchor_pool,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"
MODEL_NAME = "res_lgb_tfm3_zgate_v20"


def _build_origin_with_basket(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    promos_use: np.ndarray,
    origin: int,
    anchor_hat: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    tip: int,
    ref_idx: int,
    is_eval: bool,
    center_resid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    X, r, w, meta = _build_strict_origin_residual_matrix(
        panel, eng, promos_use, origin, anchor_hat, cal_v12, hol_v12, tip,
        ref_idx=ref_idx, is_eval=is_eval, center_resid=center_resid,
    )
    basket = compute_causal_basket_promos(panel, promos_use, cutoff=origin)
    b_feat = basket[meta["t_idx"], meta["store_idx"]].astype(np.float32)  # (N, 20)
    n_cat = int(meta["n_cat"])
    X_out = np.concatenate([X[:, :-n_cat], b_feat, X[:, -n_cat:]], axis=1).astype(np.float32)
    meta_out = dict(meta)
    meta_out["n_num"] = int(meta["n_num"]) + b_feat.shape[1]
    del X, b_feat, basket
    return X_out, r, w, meta_out


def _fit_lgb_floored(
    X_tr: np.ndarray, r_tr: np.ndarray, w_tr: np.ndarray,
    X_es_tr: np.ndarray, r_es_tr: np.ndarray, w_es_tr: np.ndarray,
    X_es_val: np.ndarray, r_es_val: np.ndarray,
    X_ev: np.ndarray,
    n_num: int, n_cat: int, n_seeds: int,
    min_it: int = 200,
) -> tuple[np.ndarray, int, int]:
    cat_idx = list(range(n_num, n_num + n_cat))
    seed_list = [42 + 100 * i for i in range(n_seeds)]
    p = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.025,
        "num_leaves": 31,
        "min_child_samples": 300,
        "max_bin": 127,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.55,
        "reg_alpha": 10.0,
        "reg_lambda": 25.0,
        "force_col_wise": True,
        "n_jobs": -1,
        "verbose": -1,
    }
    dtr = lgb.Dataset(X_es_tr, label=r_es_tr, weight=w_es_tr, categorical_feature=cat_idx, free_raw_data=True)
    des = lgb.Dataset(X_es_val, label=r_es_val, reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
    mes = lgb.train(
        dict(p, seed=42), dtr, num_boost_round=700, valid_sets=[des],
        callbacks=[lgb.early_stopping(45, verbose=False)],
    )
    raw_es = int(mes.best_iteration or 240)
    best_it = int(np.clip(round(raw_es * 1.08), min_it, 700))
    del mes, dtr, des

    df = lgb.Dataset(X_tr, label=r_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
    preds = [lgb.train(dict(p, seed=sd), df, num_boost_round=best_it).predict(X_ev) for sd in seed_list]
    del df
    return np.mean(preds, axis=0).astype(np.float32), best_it, raw_es


def _dual_self_test(
    panel: PanelV11,
    eng: CausalPanelEngineV3,
    anchor_pool: dict[int, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    tip: int,
) -> None:
    rng = np.random.default_rng(2005)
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
    parser.add_argument("--min-it", type=int, default=200)
    parser.add_argument("--smoke-test", action="store_true")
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
    V20_DIR.mkdir(parents=True, exist_ok=True)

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

        r_hat, best_it, raw_es = _fit_lgb_floored(
            X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev,
            n_num=n_num, n_cat=n_cat, n_seeds=args.seeds, min_it=args.min_it,
        )
        r_grid = np.zeros_like(a_ev)
        hh = meta_ev["horizon"] - 1
        r_grid[hh, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
        zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
        pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev)
        print(
            f"  [{MODEL_NAME}] {fs.name:4s} origins={len(allowed):2d} ({allowed[0]}..{allowed[-1]}) "
            f"raw_es={raw_es:3d} refit_it={best_it:3d} r_hat_mean={r_hat.mean():+.4f} ({time.time() - tf:.1f}s)",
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
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        v19_f4 = np.load(V19_DIR / "oof_ensemble_v19.npy")[3]
        err = pred_f4 - yt
        c32 = float(np.corrcoef(err[:, :, m32].ravel(), (v19_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        print(
            f"[smoke-test] {MODEL_NAME} ({time.time()-tf:.1f}s)\n"
            f"  F4_all33={np.sqrt(np.mean(err**2)):.5f} | F4_32f={np.sqrt(np.mean(err[:,:,m32]**2)):.5f} | "
            f"corr32_vs_v19={c32:.4f} | bias={err.mean():+.4f}",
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
            "centered": True,
            "post2016_only": True,
            "hurdle_zero_gate": "1-zr91",
            "min_it": args.min_it,
            "reg_lambda": 25.0,
            "min_child_samples": 300,
            "basket_features_dim": 20,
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
