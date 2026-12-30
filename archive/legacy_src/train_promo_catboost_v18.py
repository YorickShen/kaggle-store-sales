"""H3 / v18_05: Promo-Transition & Medium-Count Specialist (CatBoost GPU).

Pure CatBoost inductive bias (oblivious trees + ordered target statistics; 0% CatBoost weight
existed in v16!) over the strictly `< o` causal v18 feature set targeting:
  - `promo_started` (0 -> >0) bias = -0.0179 & `promo_ended` (>0 -> 0) bias = +0.0076
  - Medium-count occasional-zero band (`0 < zr91 < 0.40`, 51.4% of ALL MSE)
  - Bursty right-skewed families (`GROCERY II` pos_bias=-0.124, `LINGERIE`, `HARDWARE`)
  - Store 52 cold-start ramp (`bias = -0.0325`) & post-payday Aug 16 surge (`bias = -0.0641`)

Zero Chronos-3 weight! Uses 4 horizon buckets for fast GPU turnaround (~1-2 min/fold) and
strictly leak-free inner 16-day holdout early stopping (never touches outer val folds).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_promo_catboost_v18 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_promo_catboost_v18
"""

from __future__ import annotations

import argparse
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
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.data_utils import load_raw_tables
from src.features_v12 import load_promos_v12
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import (
    apply_promos_to_engine,
    compute_causal_series_te,
    compute_v11_intermittent_arrays,
    patch_exact_sierra_dates,
)
from src.train_gbdt_v12 import HORIZON_BUCKETS_V12
from src.train_gbdt_v13 import build_bucket_origins_v13
from src.train_intermittent_gbdt_v17 import compute_croston_interm_arrays
from src.train_promo_lgb_v18 import (
    build_causal_v18_feature_bundle,
    extract_v18_matrix,
    print_v18_f4_diag,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V18_DIR = DATA_PROCESSED_DIR / "v18"

CAT_BUCKETS_4 = HORIZON_BUCKETS_V12


def _to_cat_df(X: np.ndarray, n_num: int, n_cat: int) -> pd.DataFrame:
    num_cols = [f"n{i}" for i in range(n_num)]
    cat_cols = [f"c{i}" for i in range(n_cat)]
    df = pd.DataFrame(X[:, :n_num], columns=num_cols)
    for j, col in enumerate(cat_cols):
        df[col] = np.nan_to_num(X[:, n_num + j], nan=-1.0).astype(np.int32)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--lr", type=float, default=0.045)
    parser.add_argument("--l2", type=float, default=10.0)
    parser.add_argument("--name", type=str, default="gbdt_cat_promo_v18")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    V18_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    orig_num, orig_cat = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    td4 = orig_num.index("tx_dow4") - (1 if tip < orig_num.index("tx_dow4") else 0)
    n_cat = len(orig_cat) + 1
    cat_cols = [f"c{i}" for i in range(n_cat)]
    seed_list = [42 + 100 * i for i in range(args.seeds)]

    def _run_fold(fs) -> np.ndarray:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)
        pref = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref["valid_store"], fs.cutoff)
        cr = compute_croston_interm_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        v18_b = build_causal_v18_feature_bundle(panel, eng.raw_sales, panel.log_sales, pref["valid_store"], promos_f, fs.cutoff)
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        grid = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

        for bname, h_lo, h_hi, rec_d, mid_s, yoy_s in CAT_BUCKETS_4:
            # Leak-free inner 16d ES
            o_in = build_bucket_origins_v13(inner_origin, h_lo, max(45, rec_d // 2), mid_s * 2, yoy_s * 2, inner_origin)
            X_itr, y_itr, w_itr, _ = extract_v18_matrix(
                eng, pref, o_in, h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, inner_origin, inner_origin, n_cat, True,
            )
            X_ies, y_ies, _, _ = extract_v18_matrix(
                eng, pref, np.array([inner_origin], dtype=np.int32), h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, tr_end, tr_end, n_cat, True,
            )
            z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
            z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)
            n_num = X_itr.shape[1] - n_cat

            p_itr = Pool(_to_cat_df(X_itr, n_num, n_cat), label=z_itr, weight=w_itr, cat_features=cat_cols)
            p_ies = Pool(_to_cat_df(X_ies, n_num, n_cat), label=z_ies, cat_features=cat_cols)
            m_es = CatBoostRegressor(
                loss_function="RMSE", eval_metric="RMSE", task_type="GPU",
                iterations=2400, learning_rate=args.lr, depth=args.depth,
                l2_leaf_reg=args.l2, random_seed=42, early_stopping_rounds=100, verbose=False,
            )
            m_es.fit(p_itr, eval_set=p_ies, use_best_model=True)
            best_it = int(np.clip(round((m_es.get_best_iteration() or 800) * 1.05), 300, 2400))
            del m_es, p_itr, p_ies, X_itr, X_ies, y_itr, y_ies, w_itr
            gc.collect()

            # Full refit <= tr_end
            o_full = build_bucket_origins_v13(tr_end, h_lo, rec_d, mid_s, yoy_s, tr_end)
            X_tr, y_tr, w_tr, _ = extract_v18_matrix(
                eng, pref, o_full, h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, tr_end, tr_end, n_cat, True,
            )
            X_ev, _, _, meta_ev = extract_v18_matrix(
                eng, pref, np.array([tr_end], dtype=np.int32), h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, tr_end, tr_end, n_cat, False,
            )
            z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
            p_tr = Pool(_to_cat_df(X_tr, n_num, n_cat), label=z_tr, weight=w_tr, cat_features=cat_cols)
            p_ev = Pool(_to_cat_df(X_ev, n_num, n_cat), cat_features=cat_cols)
            preds_s = []
            for sd in seed_list:
                cb = CatBoostRegressor(
                    loss_function="RMSE", task_type="GPU",
                    iterations=best_it, learning_rate=args.lr, depth=args.depth,
                    l2_leaf_reg=args.l2, random_seed=sd, verbose=False,
                )
                cb.fit(p_tr)
                preds_s.append(np.clip(cb.predict(p_ev), 0.0, 18.0))
                del cb
            del p_tr, p_ev, X_tr, X_ev, y_tr, w_tr
            gc.collect()

            grid[meta_ev["horizon"] - 1, meta_ev["store_idx"], meta_ev["family_idx"]] = np.mean(preds_s, axis=0).astype(np.float32)
            print(f"    [{bname} h={h_lo}..{h_hi}] it={best_it}", flush=True)

        del f13, f14, cr, v18_b
        gc.collect()
        print(f"  [{args.name}] {fs.name:4s} done in {time.time()-ft0:.1f}s", flush=True)
        return grid

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        print_v18_f4_diag(pred_f4, panel, args.name, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V18_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[op]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=args.name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v16[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({args.name}, v16) = {c32:.4f}", flush=True)
    save_model_preds(args.name, oof, test, {"family": "cat_promo_v18", "depth": args.depth, "lr": args.lr, "metrics": m}, out_dir=V18_DIR)
    for p in V18_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[{args.name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
