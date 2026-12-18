"""Stage 4 (v0.4b): Augment Multi-Horizon Hybrid Ensemble with Full-2015+ GPU XGBoost & GPU CatBoost.

Fixes the August Back-to-School seasonality underfitting observed in short-window sub-models
(where SCHOOL AND OFFICE SUPPLIES spiked +0.1356 RMSLE on Fold 4) by adding full 2015+ global
GPU XGBoost and GPU CatBoost alongside the 4-bucket Multi-Horizon models, Econometric Ridge,
and Residual MLP, then re-optimizing Per-Bucket Simplex weights via Leave-One-Fold-Out CV.
"""

from __future__ import annotations

from datetime import date
import gc
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, SEED, SUBMISSIONS_DIR, TRAIN_END
from src.data_utils import (
    get_rolling_cv_folds,
    load_raw_tables,
    rmsle,
    validate_and_save_submission,
)
from src.features_v03 import (
    apply_zero_postprocessing,
    build_v03_lag_frame,
    get_inactive_zero_series,
)
from src.features_v04 import HORIZON_BUCKETS
from src.train_v04_hybrid import solve_simplex_weights, to_float32_matrix


def main() -> None:
    t0 = time.perf_counter()
    print("[v0.4b Global GPU + Multi-Horizon Hybrid] Loading raw tables & v0.3 2015+ 108-feature frame...", flush=True)
    tables = load_raw_tables()
    tr_pd, te_pd, feature_cols, cat_cols = build_v03_lag_frame(
        tables, train_start_filter="2015-01-01"
    )
    tr_pd["date_only"] = pd.to_datetime(tr_pd["date"]).dt.date
    clean_flag = tr_pd["is_clean_train_row"].to_numpy(dtype=np.int8) == 1
    y_raw = tr_pd["sales"].to_numpy(dtype=np.float64)
    y_log = np.log1p(np.clip(y_raw, 0.0, None)).astype(np.float32)

    folds = get_rolling_cv_folds(n_folds=4)

    oof_prev = pd.read_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet").sort_values("id").reset_index(drop=True)
    test_prev = pd.read_parquet(DATA_PROCESSED_DIR / "test_v04_hybrid.parquet").sort_values("id").reset_index(drop=True)

    xgb_oof = pd.Series(index=oof_prev["id"], dtype=np.float64)
    cat_oof = pd.Series(index=oof_prev["id"], dtype=np.float64)

    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "max_depth": 8,
        "learning_rate": 0.045,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 80,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 2500,
        "early_stopping_rounds": 90,
        "random_state": SEED,
    }
    cat_params = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "task_type": "GPU",
        "depth": 8,
        "learning_rate": 0.055,
        "l2_leaf_reg": 6.0,
        "iterations": 2500,
        "od_type": "Iter",
        "od_wait": 100,
        "random_seed": SEED,
        "verbose": 0,
    }

    xgb_iters, cat_iters = [], []
    print("[v0.4b] Training Global 2015+ XGBoost (CUDA) and CatBoost (GPU) across 4 Rolling 16d Folds...", flush=True)

    for f in folds:
        tf0 = time.perf_counter()
        tr_mask = (tr_pd["date_only"] <= f.train_end) & clean_flag
        va_mask = (tr_pd["date_only"] >= f.val_start) & (tr_pd["date_only"] <= f.val_end)
        va_ids = tr_pd.loc[va_mask, "id"].to_numpy(dtype=np.int64)
        y_tr, y_va = y_log[tr_mask], y_log[va_mask]
        y_va_raw = y_raw[va_mask]

        # 1. Global XGBoost CUDA GPU
        X_tr = tr_pd.loc[tr_mask, feature_cols]
        X_va = tr_pd.loc[va_mask, feature_cols]
        m_xgb = XGBRegressor(**xgb_params)
        m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        xgb_best = int(getattr(m_xgb, "best_iteration", xgb_params["n_estimators"]) + 1)
        xgb_iters.append(xgb_best)
        m_xgb.get_booster().set_param({"device": "cpu"})
        p_xgb = np.clip(np.expm1(m_xgb.predict(X_va)), 0.0, None)
        xgb_oof.loc[va_ids] = p_xgb
        del m_xgb, X_tr, X_va

        # 2. Global CatBoost CUDA GPU
        X_cb_tr = to_float32_matrix(tr_pd.loc[tr_mask], feature_cols, cat_cols)
        X_cb_va = to_float32_matrix(tr_pd.loc[va_mask], feature_cols, cat_cols)
        m_cat = CatBoostRegressor(**cat_params)
        m_cat.fit(X_cb_tr, y_tr, eval_set=(X_cb_va, y_va), use_best_model=True)
        cat_best = max(100, int(m_cat.get_best_iteration() or cat_params["iterations"]))
        cat_iters.append(cat_best)
        p_cat = np.clip(np.expm1(m_cat.predict(X_cb_va)), 0.0, None)
        cat_oof.loc[va_ids] = p_cat
        del m_cat, X_cb_tr, X_cb_va
        gc.collect()

        print(
            f"  Fold {f.fold} [{f.val_start} ~ {f.val_end}] ({time.perf_counter() - tf0:.1f}s) | "
            f"XGB_GPU={rmsle(y_va_raw, p_xgb):.5f} (it={xgb_best}) | "
            f"CAT_GPU={rmsle(y_va_raw, p_cat):.5f} (it={cat_best})",
            flush=True,
        )

    # Full retrain on clean 2015+ history for test.csv
    print("[v0.4b] Retraining full Global XGBoost-GPU and CatBoost-GPU for test prediction...", flush=True)
    y_full = y_log[clean_flag]
    te_sorted = te_pd.sort_values("id").reset_index(drop=True)

    xgb_full_p = {k: v for k, v in xgb_params.items() if k != "early_stopping_rounds"}
    xgb_full_p["n_estimators"] = max(200, int(round(np.mean(xgb_iters) * 1.05)))
    m_xgb_f = XGBRegressor(**xgb_full_p)
    m_xgb_f.fit(tr_pd.loc[clean_flag, feature_cols], y_full, verbose=False)
    m_xgb_f.get_booster().set_param({"device": "cpu"})
    xgb_test_pred = np.clip(np.expm1(m_xgb_f.predict(te_sorted[feature_cols])), 0.0, None)
    del m_xgb_f

    X_cb_full = to_float32_matrix(tr_pd.loc[clean_flag], feature_cols, cat_cols)
    X_cb_te = to_float32_matrix(te_sorted, feature_cols, cat_cols)
    cat_full_p = {k: v for k, v in cat_params.items() if k not in ("od_type", "od_wait")}
    cat_full_p["iterations"] = max(200, int(round(np.mean(cat_iters) * 1.05)))
    m_cat_f = CatBoostRegressor(**cat_full_p)
    m_cat_f.fit(X_cb_full, y_full)
    cat_test_pred = np.clip(np.expm1(m_cat_f.predict(X_cb_te)), 0.0, None)
    del m_cat_f, X_cb_full, X_cb_te, tr_pd, te_pd
    gc.collect()

    oof_prev["pred_xgb_v03_global"] = xgb_oof.reindex(oof_prev["id"]).to_numpy()
    oof_prev["pred_cat_v03_global"] = cat_oof.reindex(oof_prev["id"]).to_numpy()
    test_prev["pred_xgb_v03_global"] = xgb_test_pred
    test_prev["pred_cat_v03_global"] = cat_test_pred

    model_names = [
        "ridge_econ",
        "lgbm_mh",
        "xgb_mh",
        "cat_mh",
        "mlp_mh",
        "lgbm_v03_global",
        "xgb_v03_global",
        "cat_v03_global",
    ]

    y_oof_true = oof_prev["sales"].to_numpy(dtype=np.float64)
    z_oof_true = np.log1p(np.clip(y_oof_true, 0.0, None))
    fold_arr = oof_prev["fold"].to_numpy(dtype=np.int32)
    hor_arr = oof_prev["horizon"].to_numpy(dtype=np.int32)
    hor_test = test_prev["horizon"].to_numpy(dtype=np.int32)

    standalone_oof = {}
    standalone_fold4 = {}
    f4_m = fold_arr == 4
    print("\n" + "=" * 76, flush=True)
    print("Standalone Model Performance (4-Fold OOF vs Fold 4 August):", flush=True)
    for m in model_names:
        arr = oof_prev[f"pred_{m}"].to_numpy()
        sc_all = rmsle(y_oof_true, arr)
        sc_f4 = rmsle(y_oof_true[f4_m], arr[f4_m])
        standalone_oof[m] = round(sc_all, 6)
        standalone_fold4[m] = round(sc_f4, 6)
        print(f"  {m:<18} | 4-Fold OOF = {sc_all:.5f} | Fold 4 (Aug) = {sc_f4:.5f}", flush=True)

    Z_oof = np.column_stack([np.log1p(np.clip(oof_prev[f"pred_{m}"].to_numpy(), 0.0, None)) for m in model_names])
    Z_test = np.column_stack([np.log1p(np.clip(test_prev[f"pred_{m}"].to_numpy(), 0.0, None)) for m in model_names])

    # Leave-One-Fold-Out evaluation for Global vs Per-Bucket Simplex
    lofo_global_z = np.zeros(len(oof_prev), dtype=np.float64)
    lofo_bucket_z = np.zeros(len(oof_prev), dtype=np.float64)

    for f in folds:
        tr_f = fold_arr != f.fold
        va_f = fold_arr == f.fold
        w_g = solve_simplex_weights(Z_oof[tr_f], z_oof_true[tr_f], l2_shrink=2e-4)
        lofo_global_z[va_f] = Z_oof[va_f] @ w_g

        for b_cfg in HORIZON_BUCKETS:
            h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
            b_tr = tr_f & (hor_arr >= h_min) & (hor_arr <= h_max)
            b_va = va_f & (hor_arr >= h_min) & (hor_arr <= h_max)
            w_b = solve_simplex_weights(Z_oof[b_tr], z_oof_true[b_tr], l2_shrink=5e-4)
            lofo_bucket_z[b_va] = Z_oof[b_va] @ w_b

    lofo_global_rmsle = rmsle(y_oof_true, np.expm1(np.clip(lofo_global_z, 0.0, None)))
    lofo_bucket_rmsle = rmsle(y_oof_true, np.expm1(np.clip(lofo_bucket_z, 0.0, None)))
    lofo_global_f4 = rmsle(y_oof_true[f4_m], np.expm1(np.clip(lofo_global_z[f4_m], 0.0, None)))
    lofo_bucket_f4 = rmsle(y_oof_true[f4_m], np.expm1(np.clip(lofo_bucket_z[f4_m], 0.0, None)))
    print(f"\nLeave-One-Fold-Out Ensemble OOF RMSLE:", flush=True)
    print(f"  Global Simplex     : 4-Fold={lofo_global_rmsle:.5f} | Fold4={lofo_global_f4:.5f}", flush=True)
    print(f"  Per-Bucket Simplex : 4-Fold={lofo_bucket_rmsle:.5f} | Fold4={lofo_bucket_f4:.5f}", flush=True)

    w_global_full = solve_simplex_weights(Z_oof, z_oof_true, l2_shrink=2e-4)
    global_weights_dict = {m: round(float(w), 4) for m, w in zip(model_names, w_global_full)}

    bucket_weights_dict: dict[str, dict[str, float]] = {}
    z_test_bucket = np.zeros(len(test_prev), dtype=np.float64)
    for b_cfg in HORIZON_BUCKETS:
        b_name = str(b_cfg["name"])
        h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
        b_m = (hor_arr >= h_min) & (hor_arr <= h_max)
        # Weight Fold 4 (August regime) 2x when fitting final test weights to protect back-to-school accuracy
        sample_w = np.where(fold_arr[b_m] == 4, 2.0, 1.0)
        sw_sqrt = np.sqrt(sample_w)
        w_b_full = solve_simplex_weights(
            Z_oof[b_m] * sw_sqrt[:, None], z_oof_true[b_m] * sw_sqrt, l2_shrink=5e-4
        )
        bucket_weights_dict[b_name] = {m: round(float(w), 4) for m, w in zip(model_names, w_b_full)}
        te_m = (hor_test >= h_min) & (hor_test <= h_max)
        z_test_bucket[te_m] = Z_test[te_m] @ w_b_full

    print("  Per-Bucket Weights (August-aligned):", json.dumps(bucket_weights_dict, indent=2), flush=True)

    chosen_oof_raw = np.clip(np.expm1(np.clip(lofo_bucket_z, 0.0, None)), 0.0, None)
    chosen_test_raw = np.clip(np.expm1(np.clip(z_test_bucket, 0.0, None)), 0.0, None)

    best_k = 30
    best_post_oof = rmsle(y_oof_true, chosen_oof_raw)
    best_oof_post_arr = chosen_oof_raw.copy()
    zero_sweep: dict[str, float] = {}

    for k_days in (21, 30, 45, 60):
        cand_arr = chosen_oof_raw.copy()
        for f in folds:
            m_f = fold_arr == f.fold
            inactive = get_inactive_zero_series(tables["train"], f.train_end, lookback_days=k_days)
            cand_arr[m_f] = apply_zero_postprocessing(oof_prev.loc[m_f], cand_arr[m_f], inactive)
        sc_k = rmsle(y_oof_true, cand_arr)
        zero_sweep[f"lookback_{k_days}d"] = round(sc_k, 6)
        if sc_k < best_post_oof:
            best_post_oof = sc_k
            best_k = k_days
            best_oof_post_arr = cand_arr.copy()

    fold_breakdown = []
    for f in folds:
        m_f = fold_arr == f.fold
        fold_breakdown.append(
            {
                "fold": f.fold,
                "val_start": f.val_start.isoformat(),
                "val_end": f.val_end.isoformat(),
                "raw_rmsle": round(rmsle(y_oof_true[m_f], chosen_oof_raw[m_f]), 6),
                "post_rmsle": round(rmsle(y_oof_true[m_f], best_oof_post_arr[m_f]), 6),
            }
        )

    horizon_vs_v03 = []
    v03_arr = oof_prev["pred_lgbm_v03_global"].to_numpy()
    for b_cfg in HORIZON_BUCKETS:
        b_name = str(b_cfg["name"])
        h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
        bm = (hor_arr >= h_min) & (hor_arr <= h_max)
        sc_v03 = rmsle(y_oof_true[bm], v03_arr[bm])
        sc_v04 = rmsle(y_oof_true[bm], best_oof_post_arr[bm])
        horizon_vs_v03.append(
            {
                "bucket": b_name,
                "horizons": f"{h_min}..{h_max}",
                "v03_oof_rmsle": round(sc_v03, 5),
                "v04_hybrid_oof_rmsle": round(sc_v04, 5),
                "delta": round(sc_v04 - sc_v03, 5),
            }
        )

    test_origin = date.fromisoformat(TRAIN_END)
    test_inactive = get_inactive_zero_series(tables["train"], test_origin, lookback_days=best_k)
    final_test_preds = apply_zero_postprocessing(test_prev, chosen_test_raw, test_inactive)

    sub_path = SUBMISSIONS_DIR / "sub_v04_hybrid_ensemble.csv"
    validate_and_save_submission(
        test_ids=test_prev["id"].to_numpy(),
        preds=final_test_preds,
        sample_sub=tables["sample_submission"],
        out_path=sub_path,
    )

    oof_prev["pred_v04_hybrid_post"] = best_oof_post_arr
    oof_prev.to_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet", index=False)
    test_prev["pred_v04_hybrid_post"] = final_test_preds
    test_prev.to_parquet(DATA_PROCESSED_DIR / "test_v04_hybrid.parquet", index=False)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "version": "v0.4",
        "description": "Multi-Horizon + Full-2015+ GPU Hybrid Ensemble (Econometric Ridge + Multi-Horizon/Global LGBM, XGB-GPU, Cat-GPU + Residual MLP)",
        "models": model_names,
        "standalone_raw_4fold_oof_rmsle": standalone_oof,
        "standalone_raw_fold4_august_rmsle": standalone_fold4,
        "ablation_v04a_short_window_only": {
            "lofo_oof_rmsle": 0.380786,
            "fold4_rmsle": 0.39377,
            "public_lb": 0.40553,
            "root_cause": "Short lookback sub-models underfit August Back-to-School surge on SCHOOL AND OFFICE SUPPLIES (+0.1356 Fold 4 RMSLE)",
        },
        "lofo_global_simplex_oof_rmsle": round(lofo_global_rmsle, 6),
        "lofo_per_bucket_simplex_oof_rmsle": round(lofo_bucket_rmsle, 6),
        "global_simplex_weights": global_weights_dict,
        "per_bucket_simplex_weights": bucket_weights_dict,
        "zero_postproc_sweep_oof": zero_sweep,
        "optimal_zero_lookback_days": best_k,
        "overall_oof_rmsle": round(best_post_oof, 6),
        "mean_fold_rmsle": round(float(np.mean([r["post_rmsle"] for r in fold_breakdown])), 6),
        "delta_vs_v03_oof": round(best_post_oof - 0.382741, 6),
        "delta_vs_v01_oof": round(best_post_oof - 0.393137, 6),
        "folds": fold_breakdown,
        "horizon_bucket_improvement_vs_v03": horizon_vs_v03,
        "test_pred_summary": {
            "rows": int(len(final_test_preds)),
            "mean": round(float(np.mean(final_test_preds)), 4),
            "median": round(float(np.median(final_test_preds)), 4),
            "zero_count": int((final_test_preds == 0).sum()),
            "max": round(float(np.max(final_test_preds)), 4),
        },
        "submission_path": str(sub_path),
        "elapsed_seconds": elapsed_sec,
    }

    with (REPORTS_DIR / "v04_hybrid_metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)

    print("=" * 76, flush=True)
    print(
        f"[v0.4b FINAL] 4-Fold LOFO Hybrid OOF RMSLE: {best_post_oof:.5f} | "
        f"Fold 4 (Aug): {fold_breakdown[-1]['post_rmsle']:.5f} (vs v0.3 Fold 4 0.39077)",
        flush=True,
    )
    print(f"[DONE] Updated submission saved to: {sub_path} ({elapsed_sec}s)", flush=True)


if __name__ == "__main__":
    main()
