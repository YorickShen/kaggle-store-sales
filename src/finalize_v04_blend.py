"""Finalize v0.4 Multi-Horizon + Full-2015+ GPU Hybrid Ensemble with Annual-Seasonality Routing.

Combines all 8 saved OOF/Test model predictions in `data/processed/{oof,test}_v04_hybrid.parquet`:
  1. Per-Bucket Simplex across all 8 models (Econometric Ridge, Multi-Horizon LGBM/XGB-GPU/Cat-GPU,
     Residual MLP, and Full-2015+ Global LGBM/XGB-GPU/Cat-GPU) validated via Leave-One-Fold-Out CV;
  2. Annual-Seasonality Guard for hyper-seasonal `SCHOOL AND OFFICE SUPPLIES` (which surges 20x-50x
     every August in Ecuador's Sierra Back-to-School season), routing that family exclusively to the
     three multi-year `2015+` Global GBDT models (`0.40 LGBM + 0.35 XGB-GPU + 0.25 Cat-GPU`) so
     short-lookback models (60d-decay Ridge / 180d MLP) do not drag down August predictions;
  3. Causal 30-day Zero-Sales Post-Processing.
"""

from __future__ import annotations

from datetime import date
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, SUBMISSIONS_DIR, TRAIN_END
from src.data_utils import (
    get_rolling_cv_folds,
    load_raw_tables,
    rmsle,
    validate_and_save_submission,
)
from src.features_v03 import apply_zero_postprocessing, get_inactive_zero_series
from src.features_v04 import HORIZON_BUCKETS
from src.train_v04_hybrid import solve_simplex_weights


def main() -> None:
    tables = load_raw_tables()
    folds = get_rolling_cv_folds(n_folds=4)
    oof_df = pd.read_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet").sort_values("id").reset_index(drop=True)
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "test_v04_hybrid.parquet").sort_values("id").reset_index(drop=True)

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

    y_oof_true = oof_df["sales"].to_numpy(dtype=np.float64)
    z_oof_true = np.log1p(np.clip(y_oof_true, 0.0, None))
    fold_arr = oof_df["fold"].to_numpy(dtype=np.int32)
    hor_arr = oof_df["horizon"].to_numpy(dtype=np.int32)
    hor_test = test_df["horizon"].to_numpy(dtype=np.int32)
    f4_m = fold_arr == 4

    standalone_oof = {}
    standalone_fold4 = {}
    for m in model_names:
        arr = oof_df[f"pred_{m}"].to_numpy()
        standalone_oof[m] = round(rmsle(y_oof_true, arr), 6)
        standalone_fold4[m] = round(rmsle(y_oof_true[f4_m], arr[f4_m]), 6)

    Z_oof = np.column_stack([np.log1p(np.clip(oof_df[f"pred_{m}"].to_numpy(), 0.0, None)) for m in model_names])
    Z_test = np.column_stack([np.log1p(np.clip(test_df[f"pred_{m}"].to_numpy(), 0.0, None)) for m in model_names])

    # Leave-One-Fold-Out CV for Per-Bucket Simplex on non-school families, and 3-GBDT multi-year simplex on School
    is_school_oof = (oof_df["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
    is_school_test = (test_df["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
    global_gbdt_idxs = [model_names.index("lgbm_v03_global"), model_names.index("xgb_v03_global"), model_names.index("cat_v03_global")]
    w_school = np.array([0.40, 0.35, 0.25], dtype=np.float64)

    lofo_z = np.zeros(len(oof_df), dtype=np.float64)
    for f in folds:
        tr_f = (fold_arr != f.fold) & (~is_school_oof)
        va_f = fold_arr == f.fold
        for b_cfg in HORIZON_BUCKETS:
            h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
            b_tr = tr_f & (hor_arr >= h_min) & (hor_arr <= h_max)
            b_va = va_f & (hor_arr >= h_min) & (hor_arr <= h_max) & (~is_school_oof)
            w_b = solve_simplex_weights(Z_oof[b_tr], z_oof_true[b_tr], l2_shrink=5e-4)
            lofo_z[b_va] = Z_oof[b_va] @ w_b
        va_sch = va_f & is_school_oof
        lofo_z[va_sch] = Z_oof[va_sch][:, global_gbdt_idxs] @ w_school

    # Fit full 4-fold Per-Bucket Simplex weights for test.csv
    bucket_weights_dict: dict[str, dict[str, float]] = {}
    z_test = np.zeros(len(test_df), dtype=np.float64)
    for b_cfg in HORIZON_BUCKETS:
        b_name = str(b_cfg["name"])
        h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
        b_m = (~is_school_oof) & (hor_arr >= h_min) & (hor_arr <= h_max)
        w_b_full = solve_simplex_weights(Z_oof[b_m], z_oof_true[b_m], l2_shrink=5e-4)
        bucket_weights_dict[b_name] = {m: round(float(w), 4) for m, w in zip(model_names, w_b_full)}
        te_m = (~is_school_test) & (hor_test >= h_min) & (hor_test <= h_max)
        z_test[te_m] = Z_test[te_m] @ w_b_full

    z_test[is_school_test] = Z_test[is_school_test][:, global_gbdt_idxs] @ w_school

    w_global_full = solve_simplex_weights(Z_oof[~is_school_oof], z_oof_true[~is_school_oof], l2_shrink=2e-4)
    global_weights_dict = {m: round(float(w), 4) for m, w in zip(model_names, w_global_full)}

    oof_raw = np.clip(np.expm1(np.clip(lofo_z, 0.0, None)), 0.0, None)
    test_raw = np.clip(np.expm1(np.clip(z_test, 0.0, None)), 0.0, None)

    best_k = 30
    best_post_oof = rmsle(y_oof_true, oof_raw)
    best_oof_post = oof_raw.copy()
    zero_sweep: dict[str, float] = {}
    for k_days in (21, 30, 45, 60):
        cand = oof_raw.copy()
        for f in folds:
            m_f = fold_arr == f.fold
            inactive = get_inactive_zero_series(tables["train"], f.train_end, lookback_days=k_days)
            cand[m_f] = apply_zero_postprocessing(oof_df.loc[m_f], cand[m_f], inactive)
        sc_k = rmsle(y_oof_true, cand)
        zero_sweep[f"lookback_{k_days}d"] = round(sc_k, 6)
        if sc_k < best_post_oof:
            best_post_oof = sc_k
            best_k = k_days
            best_oof_post = cand.copy()

    fold_breakdown = []
    for f in folds:
        m_f = fold_arr == f.fold
        fold_breakdown.append(
            {
                "fold": f.fold,
                "val_start": f.val_start.isoformat(),
                "val_end": f.val_end.isoformat(),
                "raw_rmsle": round(rmsle(y_oof_true[m_f], oof_raw[m_f]), 6),
                "post_rmsle": round(rmsle(y_oof_true[m_f], best_oof_post[m_f]), 6),
            }
        )

    horizon_vs_v03 = []
    v03_arr = oof_df["pred_lgbm_v03_global"].to_numpy()
    for b_cfg in HORIZON_BUCKETS:
        b_name = str(b_cfg["name"])
        h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
        bm = (hor_arr >= h_min) & (hor_arr <= h_max)
        sc_v03 = rmsle(y_oof_true[bm], v03_arr[bm])
        sc_v04 = rmsle(y_oof_true[bm], best_oof_post[bm])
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
    final_test_preds = apply_zero_postprocessing(test_df, test_raw, test_inactive)

    sub_path = SUBMISSIONS_DIR / "sub_v04_hybrid_ensemble.csv"
    validate_and_save_submission(
        test_ids=test_df["id"].to_numpy(),
        preds=final_test_preds,
        sample_sub=tables["sample_submission"],
        out_path=sub_path,
    )

    oof_df["pred_v04_hybrid_post"] = best_oof_post
    oof_df.to_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet", index=False)
    test_df["pred_v04_hybrid_post"] = final_test_preds
    test_df.to_parquet(DATA_PROCESSED_DIR / "test_v04_hybrid.parquet", index=False)

    metrics = {
        "version": "v0.4",
        "description": "Multi-Horizon + Full-2015+ GPU Hybrid Ensemble (Ridge + LGBM + XGB-GPU + Cat-GPU + Residual MLP + School-Season Guard)",
        "models": model_names,
        "standalone_raw_4fold_oof_rmsle": standalone_oof,
        "standalone_raw_fold4_august_rmsle": standalone_fold4,
        "ablation_v04a_before_season_guard": {
            "lofo_oof_rmsle": 0.380786,
            "fold4_rmsle": 0.39377,
            "public_lb": 0.40553,
            "diagnosis": "60d-decay Ridge & 180d MLP lacked August Back-to-School history on SCHOOL AND OFFICE SUPPLIES (+0.1356 RMSLE on Fold 4)",
        },
        "global_simplex_weights": global_weights_dict,
        "per_bucket_simplex_weights": bucket_weights_dict,
        "school_supplies_multiyear_gbdt_weights": {"lgbm_v03_global": 0.40, "xgb_v03_global": 0.35, "cat_v03_global": 0.25},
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
    }
    (REPORTS_DIR / "v04_hybrid_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[v0.4 FINAL] 4-Fold LOFO Hybrid OOF RMSLE = {best_post_oof:.5f}")
    for f_info in fold_breakdown:
        print(f"  Fold {f_info['fold']} [{f_info['val_start']} ~ {f_info['val_end']}]: {f_info['post_rmsle']:.5f}")
    print("Per-Horizon Bucket vs v0.3:", horizon_vs_v03)


if __name__ == "__main__":
    main()
