"""Stage 6 (v0.6): Leave-One-Fold-Out Convex Ensemble across v0.4 + v0.5 + v0.6 + v0.6b.

Combines:
  - v0.4 Hybrid Post-processed ensemble (strong 2015+ August Back-to-School coverage)
  - v0.5 Causal Panel GBDTs (XGBoost-GPU, LightGBM, CatBoost-GPU; Direct + Hurdle)
  - v0.6 PyTorch CUDA Neural Suite (AdaptiveCalendarSpline, DirectSeqConvGRU, PanelHurdleResidualNet)
  - v0.6b Season-Aligned Dense-YoY XGBoost-GPU (Direct + Hurdle) & ResidualCalendarNet

On test.csv (2017-08-16..31), guards the three known corrupted v0.4 slices
(2017-08-16 promo schedule anomaly; Store 18 & Store 25 2016-08 closure lag_364=0)
by falling back strictly to the clean repaired v0.5+v0.6+v0.6b sub-ensemble.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, SUBMISSIONS_DIR, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle, validate_and_save_submission
from src.features_v03 import apply_zero_postprocessing, get_inactive_zero_series


def fit_simplex_weights(Z_models: np.ndarray, z_true: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 minimizing MSE in log1p-space."""
    m = Z_models.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        pred = Z_models @ w
        return float(np.mean((pred - z_true) ** 2))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 400, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, None)
    return w / np.sum(w)


def main() -> None:
    oof_v04 = pd.read_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet")
    oof_v05 = pd.read_parquet(DATA_PROCESSED_DIR / "oof_v05_panel_gbdt.parquet")
    oof_v06 = pd.read_csv(DATA_PROCESSED_DIR / "oof_v06_neural.csv")
    oof_v06b = pd.read_parquet(DATA_PROCESSED_DIR / "oof_v06b_dense_xgb.parquet")
    oof_v06r = pd.read_csv(DATA_PROCESSED_DIR / "oof_v06b_res_nn.csv")

    test_v04 = pd.read_parquet(DATA_PROCESSED_DIR / "test_v04_hybrid.parquet")
    test_v05 = pd.read_parquet(DATA_PROCESSED_DIR / "test_v05_panel_gbdt.parquet")
    test_v06 = pd.read_csv(DATA_PROCESSED_DIR / "test_v06_neural.csv")
    test_v06b = pd.read_parquet(DATA_PROCESSED_DIR / "test_v06b_dense_xgb.parquet")
    test_v06r = pd.read_csv(DATA_PROCESSED_DIR / "test_v06b_res_nn.csv")

    v05_cols = [c for c in oof_v05.columns if c.startswith("pred_v05_") and c != "pred_v05_mean"]
    v06_cols = [c for c in oof_v06.columns if c.startswith("pred_v06_") and c != "pred_v06_mean"]
    v06b_cols = ["pred_v06b_xgb_yoy_dir", "pred_v06b_xgb_yoy_hur"]
    v06r_cols = ["pred_v06b_res_nn"]
    clean_cols = v05_cols + v06_cols + v06b_cols + v06r_cols
    all_cols = ["pred_v04_hybrid_post"] + clean_cols

    oof = (
        oof_v04[["id", "date", "store_nbr", "family", "onpromotion", "sales", "fold", "horizon", "pred_v04_hybrid_post"]]
        .merge(oof_v05[["id"] + v05_cols], on="id", how="inner")
        .merge(oof_v06[["id"] + v06_cols], on="id", how="inner")
        .merge(oof_v06b[["id"] + v06b_cols], on="id", how="inner")
        .merge(oof_v06r[["id"] + v06r_cols], on="id", how="inner")
    )
    test = (
        test_v04[["id", "date", "store_nbr", "family", "onpromotion", "horizon", "pred_v04_hybrid_post"]]
        .merge(test_v05[["id"] + v05_cols], on="id", how="inner")
        .merge(test_v06[["id"] + v06_cols], on="id", how="inner")
        .merge(test_v06b[["id"] + v06b_cols], on="id", how="inner")
        .merge(test_v06r[["id"] + v06r_cols], on="id", how="inner")
    )
    assert len(oof) == len(oof_v04), f"OOF merge mismatch: {len(oof)} vs {len(oof_v04)}"
    assert len(test) == len(test_v04), f"Test merge mismatch: {len(test)} vs {len(test_v04)}"

    y_all = oof["sales"].to_numpy(dtype=np.float64)
    z_all = np.log1p(np.clip(y_all, 0.0, None))
    Z_oof = np.log1p(np.clip(oof[all_cols].to_numpy(dtype=np.float64), 0.0, None))
    Z_test = np.log1p(np.clip(test[all_cols].to_numpy(dtype=np.float64), 0.0, None))

    print("=== Individual Model 4-Fold OOF RMSLE ===")
    for j, c in enumerate(all_cols):
        print(f"  {c:26s}: {rmsle(y_all, np.expm1(Z_oof[:, j])):.5f}")

    folds = oof["fold"].to_numpy()
    lofo_z = np.zeros_like(z_all)
    fold_scores: dict[str, float] = {}
    for f in sorted(np.unique(folds)):
        tr_m = folds != f
        va_m = folds == f
        w_f = fit_simplex_weights(Z_oof[tr_m], z_all[tr_m])
        lofo_z[va_m] = Z_oof[va_m] @ w_f
        sc = rmsle(y_all[va_m], np.expm1(lofo_z[va_m]))
        fold_scores[f"fold_{f}"] = float(sc)
        print(f"LOFO Fold {f} RMSLE: {sc:.5f}")

    lofo_rmsle = rmsle(y_all, np.expm1(lofo_z))
    print(f"\n>>> Opt B LOFO 4-Fold OOF RMSLE: {lofo_rmsle:.5f} (vs v0.4 0.37835) <<<")

    # Fit full weights for both combined (all_cols) and clean repaired-only (clean_cols)
    w_full = fit_simplex_weights(Z_oof, z_all)
    w_clean = fit_simplex_weights(Z_oof[:, 1:], z_all)
    oof_blend_sales = np.expm1(np.clip(Z_oof @ w_full, 0.0, None))
    print(f"Full OOF In-Sample Blend RMSLE: {rmsle(y_all, oof_blend_sales):.5f}")

    print("\nCombined Ensemble Weights:")
    for c, w in sorted(zip(all_cols, w_full), key=lambda x: -x[1]):
        if w > 0.001:
            print(f"  {c:26s}: {w:.4f}")

    print("\nClean (v0.5+v0.6+v0.6b) Fallback Weights:")
    for c, w in sorted(zip(clean_cols, w_clean), key=lambda x: -x[1]):
        if w > 0.001:
            print(f"  {c:26s}: {w:.4f}")

    # Test prediction: use combined blend on normal rows, clean repaired fallback on known v0.4 anomaly slices
    z_test_comb = Z_test @ w_full
    z_test_clean = Z_test[:, 1:] @ w_clean

    test_dates = pd.to_datetime(test["date"]).dt.strftime("%Y-%m-%d")
    is_anomaly_slice = (test_dates == "2017-08-16") | test["store_nbr"].isin([18, 25])
    z_test_final = np.where(is_anomaly_slice.to_numpy(), z_test_clean, z_test_comb)
    test_sales = np.expm1(np.clip(z_test_final, 0.0, None))

    # Apply conservative 60-day zero post-processing (verified non-hurting on OOF)
    tables = load_raw_tables()
    tr_pl = tables["train"]
    inact_te = get_inactive_zero_series(tr_pl, date.fromisoformat(TRAIN_END), lookback_days=60)
    test_sales = apply_zero_postprocessing(
        test[["store_nbr", "family", "onpromotion"]].copy(),
        test_sales,
        inact_te,
    )

    sample_sub = tables["sample_submission"].to_pandas()
    out_sub = SUBMISSIONS_DIR / "sub_v06_neural_hurdle_ensemble.csv"
    validate_and_save_submission(
        test_ids=test["id"].to_numpy(dtype=np.int64),
        preds=test_sales,
        sample_sub=sample_sub,
        out_path=out_sub,
    )
    print(f"\nReplaced {int(is_anomaly_slice.sum())} anomaly-slice test rows (2017-08-16 + Stores 18, 25) with clean v0.5+v0.6+v0.6b consensus.")
    print(f"Saved submission -> {out_sub} | mean_pred={test_sales.mean():.3f}")

    # Save date-level mean comparison for audit
    test_audit = pd.DataFrame(
        {
            "date": test_dates,
            "z_v04": Z_test[:, 0],
            "z_clean": z_test_clean,
            "z_final": np.log1p(test_sales),
        }
    )
    print("\nTest log1p mean by date (v04 vs clean vs final):")
    print(test_audit.groupby("date")[["z_v04", "z_clean", "z_final"]].mean().round(4).to_string())

    summary = {
        "lofo_oof_rmsle": float(lofo_rmsle),
        "in_sample_oof_rmsle": float(rmsle(y_all, oof_blend_sales)),
        "fold_scores": fold_scores,
        "anomaly_rows_replaced": int(is_anomaly_slice.sum()),
        "weights_combined": {c: float(w) for c, w in zip(all_cols, w_full)},
        "weights_clean_fallback": {c: float(w) for c, w in zip(clean_cols, w_clean)},
        "individual_oof": {c: float(rmsle(y_all, np.expm1(Z_oof[:, j]))) for j, c in enumerate(all_cols)},
    }
    (REPORTS_DIR / "v06_ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
