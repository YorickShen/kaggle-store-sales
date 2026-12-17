"""Stage 4 (v0.3): LightGBM + 108 Autoregressive/Domain Features + Pre-Opening/Quake Cleaning + Zero Post-Processing."""

from __future__ import annotations

from datetime import date
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REPORTS_DIR, SEED, SUBMISSIONS_DIR, TRAIN_END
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


def main() -> None:
    t0 = time.perf_counter()
    print("[v0.3 Lags & Cleaning] Loading raw tables and engineering 108 features on unbroken daily grid...")
    tables = load_raw_tables()
    tr_pd, te_pd, feature_cols, cat_cols = build_v03_lag_frame(
        tables, train_start_filter="2015-01-01"
    )

    null_train = int(tr_pd[feature_cols].isna().sum().sum())
    null_test = int(te_pd[feature_cols].isna().sum().sum())
    print(
        f"[v0.3 Lags & Cleaning] Feature matrix ready: {len(feature_cols)} features | "
        f"nulls(train={null_train}, test={null_test})"
    )

    tr_pd["date_only"] = pd.to_datetime(tr_pd["date"]).dt.date
    clean_flag = tr_pd["is_clean_train_row"].to_numpy(dtype=np.int8) == 1
    y_raw = tr_pd["sales"].to_numpy(dtype=np.float64)
    y_log = np.log1p(np.clip(y_raw, 0.0, None))

    folds = get_rolling_cv_folds(n_folds=4)
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 3000,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    fold_results: list[dict] = []
    oof_true_list: list[np.ndarray] = []
    oof_raw_pred_list: list[np.ndarray] = []
    oof_va_frames: list[pd.DataFrame] = []
    best_iters: list[int] = []
    gain_importances = np.zeros(len(feature_cols), dtype=np.float64)

    # Save OOF predictions to disk for Stage 4 v0.4 Hybrid Ensembling!
    print("[v0.3 Lags & Cleaning] Running 4-fold Rolling 16-Day CV (with pre-opening & quake filtering)...")
    for f in folds:
        tr_mask = (tr_pd["date_only"] <= f.train_end) & clean_flag
        va_mask = (tr_pd["date_only"] >= f.val_start) & (tr_pd["date_only"] <= f.val_end)

        X_tr, y_tr = tr_pd.loc[tr_mask, feature_cols], y_log[tr_mask]
        X_va, y_va = tr_pd.loc[va_mask, feature_cols], y_log[va_mask]
        y_va_raw = y_raw[va_mask]

        model = lgb.LGBMRegressor(**lgb_params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
        )

        pred_log = model.predict(X_va)
        pred_sales_raw = np.clip(np.expm1(pred_log), 0.0, None)
        raw_score = rmsle(y_va_raw, pred_sales_raw)

        best_iter = int(model.best_iteration_ or lgb_params["n_estimators"])
        best_iters.append(best_iter)
        oof_true_list.append(y_va_raw)
        oof_raw_pred_list.append(pred_sales_raw)
        oof_va_frames.append(
            tr_pd.loc[va_mask, ["id", "date", "store_nbr", "family", "onpromotion", "sales"]].copy()
        )
        gain_importances += model.booster_.feature_importance(importance_type="gain") / len(folds)

        fold_results.append(
            {
                "fold": f.fold,
                "train_end": f.train_end.isoformat(),
                "val_start": f.val_start.isoformat(),
                "val_end": f.val_end.isoformat(),
                "train_rows_clean": int(tr_mask.sum()),
                "val_rows": int(va_mask.sum()),
                "best_iteration": best_iter,
                "raw_rmsle": round(raw_score, 6),
            }
        )
        print(
            f"  Fold {f.fold} [{f.val_start} ~ {f.val_end}] | "
            f"clean_train={int(tr_mask.sum()):,} | best_iter={best_iter:4d} | Raw RMSLE={raw_score:.5f}"
        )

    raw_oof_rmsle = rmsle(np.concatenate(oof_true_list), np.concatenate(oof_raw_pred_list))

    # Calibrate optimal zero-sales lookback window K on CV causally per fold
    zero_sweep: dict[str, float] = {}
    best_k = 60
    best_post_oof = raw_oof_rmsle
    best_fold_post_preds: list[np.ndarray] = oof_raw_pred_list

    for k_days in (30, 45, 60, 90):
        cand_preds: list[np.ndarray] = []
        for f, va_df, raw_p in zip(folds, oof_va_frames, oof_raw_pred_list):
            inactive = get_inactive_zero_series(tables["train"], f.train_end, lookback_days=k_days)
            cand_preds.append(apply_zero_postprocessing(va_df, raw_p, inactive))
        score_k = rmsle(np.concatenate(oof_true_list), np.concatenate(cand_preds))
        zero_sweep[f"lookback_{k_days}d"] = round(score_k, 6)
        if score_k < best_post_oof:
            best_post_oof = score_k
            best_k = k_days
            best_fold_post_preds = cand_preds

    for res, y_va_raw, post_p in zip(fold_results, oof_true_list, best_fold_post_preds):
        res["post_rmsle"] = round(rmsle(y_va_raw, post_p), 6)

    mean_fold_post_rmsle = float(np.mean([r["post_rmsle"] for r in fold_results]))
    full_iters = max(200, int(round(np.mean(best_iters) * 1.05)))

    print("-" * 72)
    print(f"  Raw  4-Fold Rolling OOF RMSLE: {raw_oof_rmsle:.5f}")
    print(
        f"  Post 4-Fold Rolling OOF RMSLE: {best_post_oof:.5f} "
        f"(Optimal zero-lookback={best_k}d | vs v0.2 0.39261: {best_post_oof - 0.392608:+.5f})"
    )

    top_features = sorted(
        [
            {"feature": col, "mean_gain": round(float(g), 2)}
            for col, g in zip(feature_cols, gain_importances)
        ],
        key=lambda x: x["mean_gain"],
        reverse=True,
    )
    print("  Top 12 Features by Gain:", [x["feature"] for x in top_features[:12]])
    print(f"[v0.3 Lags & Cleaning] Retraining full model on clean 2015+ rows for {full_iters} iterations...")

    full_params = dict(lgb_params)
    full_params["n_estimators"] = full_iters
    full_model = lgb.LGBMRegressor(**full_params)
    full_model.fit(
        tr_pd.loc[clean_flag, feature_cols],
        y_log[clean_flag],
        categorical_feature=cat_cols,
    )

    test_pred_log = full_model.predict(te_pd[feature_cols])
    test_pred_raw = np.clip(np.expm1(test_pred_log), 0.0, None)

    test_inactive = get_inactive_zero_series(
        tables["train"], date.fromisoformat(TRAIN_END), lookback_days=best_k
    )
    test_pred_post = apply_zero_postprocessing(te_pd, test_pred_raw, test_inactive)

    sub_path = SUBMISSIONS_DIR / "sub_v03_lgbm_lags.csv"
    validate_and_save_submission(
        test_ids=te_pd["id"].to_numpy(),
        preds=test_pred_post,
        sample_sub=tables["sample_submission"],
        out_path=sub_path,
    )

    # Persist OOF & Test predictions in data/processed for Stage 4 v0.4 Hybrid Ensemble
    proc_dir = SUBMISSIONS_DIR.parent / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    oof_df = pd.concat(oof_va_frames, ignore_index=True)
    oof_df["pred_lgbm_v03_raw"] = np.concatenate(oof_raw_pred_list)
    oof_df["pred_lgbm_v03_post"] = np.concatenate(best_fold_post_preds)
    oof_df.to_parquet(proc_dir / "oof_v03_lgbm.parquet", index=False)

    pd.DataFrame(
        {
            "id": te_pd["id"].to_numpy(dtype=np.int64),
            "pred_lgbm_v03_raw": test_pred_raw,
            "pred_lgbm_v03_post": test_pred_post,
        }
    ).to_parquet(proc_dir / "test_v03_lgbm.parquet", index=False)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "version": "v0.3",
        "description": "LightGBM + 108 Features (Calendar-Exact Lags>=16 + Transactions Lags + Pre-Opening/Quake Filter + Zero Post-Proc)",
        "n_features": len(feature_cols),
        "features": feature_cols,
        "folds": fold_results,
        "raw_oof_rmsle": round(raw_oof_rmsle, 6),
        "zero_postproc_sweep_oof": zero_sweep,
        "optimal_zero_lookback_days": best_k,
        "inactive_test_series_count": len(test_inactive),
        "overall_oof_rmsle": round(best_post_oof, 6),
        "mean_fold_rmsle": round(mean_fold_post_rmsle, 6),
        "delta_vs_v02_oof": round(best_post_oof - 0.392608, 6),
        "delta_vs_v01_oof": round(best_post_oof - 0.393137, 6),
        "full_retrain_iterations": full_iters,
        "top_25_features_by_gain": top_features[:25],
        "test_pred_summary": {
            "rows": int(len(test_pred_post)),
            "mean": round(float(np.mean(test_pred_post)), 4),
            "median": round(float(np.median(test_pred_post)), 4),
            "zero_count_before_postproc": int((test_pred_raw == 0).sum()),
            "zero_count_after_postproc": int((test_pred_post == 0).sum()),
            "max": round(float(np.max(test_pred_post)), 4),
        },
        "submission_path": str(sub_path),
        "elapsed_seconds": elapsed_sec,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "v03_lags_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)

    print(f"[DONE] Submission saved to: {sub_path}")
    print(f"[DONE] Metrics saved to   : {metrics_path}")
    print(f"[DONE] Total elapsed time : {elapsed_sec}s")


if __name__ == "__main__":
    main()
