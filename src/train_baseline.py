"""Stage 3: v0.1 LightGBM Baseline with 4-fold Rolling 16-Day Time-Series CV."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import REPORTS_DIR, SEED, SUBMISSIONS_DIR
from src.data_utils import (
    build_baseline_frame,
    get_rolling_cv_folds,
    load_raw_tables,
    rmsle,
    validate_and_save_submission,
)


def main() -> None:
    t0 = time.perf_counter()
    print("[v0.1 Baseline] Loading raw tables...")
    tables = load_raw_tables()
    tr_pd, te_pd, feature_cols, cat_cols = build_baseline_frame(
        tables["train"], tables["test"], tables["stores"]
    )
    tr_pd["date_only"] = pd.to_datetime(tr_pd["date"]).dt.date
    y_raw = tr_pd["sales"].to_numpy(dtype=np.float64)
    y_log = np.log1p(np.clip(y_raw, 0.0, None))

    folds = get_rolling_cv_folds(n_folds=4)
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.08,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_estimators": 2000,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    fold_results: list[dict] = []
    oof_true: list[np.ndarray] = []
    oof_pred: list[np.ndarray] = []
    best_iters: list[int] = []

    print(f"[v0.1 Baseline] Features ({len(feature_cols)}): {feature_cols}")
    print("[v0.1 Baseline] Running 4-fold Rolling 16-Day Time-Series CV...")

    for f in folds:
        tr_mask = tr_pd["date_only"] <= f.train_end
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
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )

        pred_log = model.predict(X_va)
        pred_sales = np.clip(np.expm1(pred_log), 0.0, None)
        fold_score = rmsle(y_va_raw, pred_sales)

        best_iter = int(model.best_iteration_ or lgb_params["n_estimators"])
        best_iters.append(best_iter)
        oof_true.append(y_va_raw)
        oof_pred.append(pred_sales)

        fold_info = {
            "fold": f.fold,
            "train_end": f.train_end.isoformat(),
            "val_start": f.val_start.isoformat(),
            "val_end": f.val_end.isoformat(),
            "train_rows": int(tr_mask.sum()),
            "val_rows": int(va_mask.sum()),
            "best_iteration": best_iter,
            "rmsle": round(fold_score, 6),
        }
        fold_results.append(fold_info)
        print(
            f"  Fold {f.fold} [{f.val_start} ~ {f.val_end}] | "
            f"train={fold_info['train_rows']:,} | best_iter={best_iter:4d} | RMSLE={fold_score:.5f}"
        )

    overall_oof_rmsle = rmsle(np.concatenate(oof_true), np.concatenate(oof_pred))
    mean_fold_rmsle = float(np.mean([r["rmsle"] for r in fold_results]))
    full_iters = max(100, int(round(np.mean(best_iters) * 1.05)))

    print("-" * 68)
    print(
        f"  Overall 4-Fold Rolling OOF RMSLE: {overall_oof_rmsle:.5f} "
        f"(Fold Mean: {mean_fold_rmsle:.5f})"
    )
    print(f"[v0.1 Baseline] Retraining full model for {full_iters} iterations...")

    full_params = dict(lgb_params)
    full_params["n_estimators"] = full_iters
    full_model = lgb.LGBMRegressor(**full_params)
    full_model.fit(
        tr_pd[feature_cols],
        y_log,
        categorical_feature=cat_cols,
    )

    test_pred_log = full_model.predict(te_pd[feature_cols])
    test_pred_sales = np.clip(np.expm1(test_pred_log), 0.0, None)

    sub_path = SUBMISSIONS_DIR / "sub_v01_lgbm_baseline.csv"
    validate_and_save_submission(
        test_ids=te_pd["id"].to_numpy(),
        preds=test_pred_sales,
        sample_sub=tables["sample_submission"],
        out_path=sub_path,
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "version": "v0.1",
        "description": "LightGBM Baseline (full history + basic calendar + store metadata)",
        "features": feature_cols,
        "folds": fold_results,
        "mean_fold_rmsle": round(mean_fold_rmsle, 6),
        "overall_oof_rmsle": round(overall_oof_rmsle, 6),
        "full_retrain_iterations": full_iters,
        "test_pred_summary": {
            "rows": int(len(test_pred_sales)),
            "mean": round(float(np.mean(test_pred_sales)), 4),
            "median": round(float(np.median(test_pred_sales)), 4),
            "zero_count": int((test_pred_sales == 0).sum()),
            "max": round(float(np.max(test_pred_sales)), 4),
        },
        "submission_path": str(sub_path),
        "elapsed_seconds": elapsed_sec,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "v01_baseline_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)

    print(f"[DONE] Submission saved to: {sub_path}")
    print(f"[DONE] Metrics saved to   : {metrics_path}")
    print(f"[DONE] Total elapsed time : {elapsed_sec}s")


if __name__ == "__main__":
    main()
