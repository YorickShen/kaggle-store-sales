"""Leave-One-Fold-Out Convex Ensemble over clean repaired GBDT + PyTorch CUDA Neural models.

Reads:
  - data/processed/oof_gbdt.parquet, test_gbdt.parquet
  - data/processed/oof_gbdt_yoy.parquet, test_gbdt_yoy.parquet
  - data/processed/oof_neural.csv, test_neural.csv
  - data/processed/oof_neural_residual.csv, test_neural_residual.csv

Outputs:
  - submissions/submission_best.csv
  - reports/ensemble_summary.json
"""

from __future__ import annotations

import argparse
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
from src.data_utils import load_raw_tables, rmsle, validate_and_save_submission
from src.features_lags import apply_zero_postprocessing, get_inactive_zero_series


def fit_simplex_weights(Z_models: np.ndarray, z_true: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 minimizing MSE in log1p-space."""
    m = Z_models.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def obj(w: np.ndarray) -> float:
        return float(np.mean((Z_models @ w - z_true) ** 2))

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
    parser = argparse.ArgumentParser(description="LOFO Convex Ensemble over GBDT + PyTorch Neural models.")
    parser.add_argument(
        "--nn-suffix",
        type=str,
        default="",
        help="Optional suffix for neural OOF/Test CSVs (e.g. '_v07'). When set, writes _v07 outputs without overwriting baseline.",
    )
    parser.add_argument(
        "--include-both",
        action="store_true",
        help="When --nn-suffix is set, include both baseline oof_neural.csv and oof_neural<suffix>.csv.",
    )
    parser.add_argument(
        "--v08",
        action="store_true",
        help="Include v0.8 Dense-YoY GBDT (XGB3s/LGB/Tweedie/Cat) and v0.8 5-seed SWA Neural models.",
    )
    args = parser.parse_args()
    nn_suf = args.nn_suffix

    tables = load_raw_tables()
    tr_pl = tables["train"]
    te_pd = tables["test"].to_pandas()[["id", "store_nbr", "family", "onpromotion"]]

    oof_gbdt = pd.read_parquet(DATA_PROCESSED_DIR / "oof_gbdt.parquet")
    oof_yoy = pd.read_parquet(DATA_PROCESSED_DIR / "oof_gbdt_yoy.parquet")
    oof_res = pd.read_csv(DATA_PROCESSED_DIR / "oof_neural_residual.csv")

    te_gbdt = pd.read_parquet(DATA_PROCESSED_DIR / "test_gbdt.parquet")
    te_yoy = pd.read_parquet(DATA_PROCESSED_DIR / "test_gbdt_yoy.parquet")
    te_res = pd.read_csv(DATA_PROCESSED_DIR / "test_neural_residual.csv")

    extra_sources: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    if args.v08:
        oof_yoy8 = DATA_PROCESSED_DIR / "oof_gbdt_yoy_v08.parquet"
        te_yoy8 = DATA_PROCESSED_DIR / "test_gbdt_yoy_v08.parquet"
        if oof_yoy8.exists() and te_yoy8.exists():
            extra_sources.append((pd.read_parquet(oof_yoy8), pd.read_parquet(te_yoy8)))
        oof_nn8 = DATA_PROCESSED_DIR / "oof_neural_v08.csv"
        te_nn8 = DATA_PROCESSED_DIR / "test_neural_v08.csv"
        if oof_nn8.exists() and te_nn8.exists():
            extra_sources.append((pd.read_csv(oof_nn8), pd.read_csv(te_nn8)))

    nn_sources: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    if args.include_both and nn_suf:
        nn_sources.append((
            pd.read_csv(DATA_PROCESSED_DIR / "oof_neural.csv"),
            pd.read_csv(DATA_PROCESSED_DIR / "test_neural.csv"),
        ))
    nn_oof_name = f"oof_neural{nn_suf}.csv"
    nn_te_name = f"test_neural{nn_suf}.csv"
    nn_sources.append((
        pd.read_csv(DATA_PROCESSED_DIR / nn_oof_name),
        pd.read_csv(DATA_PROCESSED_DIR / nn_te_name),
    ))

    gbdt_cols = [c for c in oof_gbdt.columns if c.startswith("pred_") and not c.endswith("_mean")]
    yoy_cols = [c for c in oof_yoy.columns if c.startswith("pred_") and not c.endswith("_mean")]
    res_cols = [c for c in oof_res.columns if c.startswith("pred_")]

    oof = (
        oof_gbdt[["id", "fold", "sales"] + gbdt_cols]
        .merge(oof_yoy[["id"] + yoy_cols], on="id", how="inner")
        .merge(oof_res[["id"] + res_cols], on="id", how="inner")
    )
    test = (
        te_pd
        .merge(te_gbdt[["id"] + gbdt_cols], on="id", how="inner")
        .merge(te_yoy[["id"] + yoy_cols], on="id", how="inner")
        .merge(te_res[["id"] + res_cols], on="id", how="inner")
    )

    nn_cols: list[str] = []
    for oof_nn_df, te_nn_df in nn_sources:
        cols = [c for c in oof_nn_df.columns if c.startswith("pred_") and not c.endswith("_mean")]
        nn_cols.extend(cols)
        oof = oof.merge(oof_nn_df[["id"] + cols], on="id", how="inner")
        test = test.merge(te_nn_df[["id"] + cols], on="id", how="inner")

    extra_cols: list[str] = []
    for oof_ex_df, te_ex_df in extra_sources:
        cols = [c for c in oof_ex_df.columns if c.startswith("pred_") and not c.endswith("_mean")]
        extra_cols.extend(cols)
        oof = oof.merge(oof_ex_df[["id"] + cols], on="id", how="inner")
        test = test.merge(te_ex_df[["id"] + cols], on="id", how="inner")

    model_cols = gbdt_cols + yoy_cols + nn_cols + res_cols + extra_cols
    assert len(oof) == len(oof_gbdt), f"OOF merge mismatch: {len(oof)} vs {len(oof_gbdt)}"
    assert len(test) == len(te_pd), f"Test merge mismatch: {len(test)} vs {len(te_pd)}"

    y_all = oof["sales"].to_numpy(dtype=np.float64)
    z_all = np.log1p(np.clip(y_all, 0.0, None))
    Z_oof = np.log1p(np.clip(oof[model_cols].to_numpy(dtype=np.float64), 0.0, None))
    Z_test = np.log1p(np.clip(test[model_cols].to_numpy(dtype=np.float64), 0.0, None))

    tag = "v08" if args.v08 else (f"both{nn_suf}" if (args.include_both and nn_suf) else (nn_suf.lstrip("_") if nn_suf else "baseline"))
    print(f"=== Individual Model 4-Fold OOF RMSLE [{tag}] ===")
    for j, c in enumerate(model_cols):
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
    print(f"\n>>> [{tag}] LOFO 4-Fold OOF RMSLE: {lofo_rmsle:.5f} <<<")

    w_full = fit_simplex_weights(Z_oof, z_all)
    oof_blend_sales = np.expm1(np.clip(Z_oof @ w_full, 0.0, None))
    in_sample_rmsle = rmsle(y_all, oof_blend_sales)
    print(f"Full OOF In-Sample Blend RMSLE: {in_sample_rmsle:.5f}")

    base_summary_path = REPORTS_DIR / "ensemble_summary.json"
    if nn_suf and base_summary_path.exists():
        base_sum = json.loads(base_summary_path.read_text(encoding="utf-8"))
        d_lofo = lofo_rmsle - base_sum["lofo_oof_rmsle"]
        d_ins = in_sample_rmsle - base_sum["in_sample_oof_rmsle"]
        print(
            f"Delta vs Baseline: LOFO {d_lofo:+.5f} ({base_sum['lofo_oof_rmsle']:.5f} -> {lofo_rmsle:.5f}) | "
            f"In-Sample {d_ins:+.5f} ({base_sum['in_sample_oof_rmsle']:.5f} -> {in_sample_rmsle:.5f})"
        )

    print("\nEnsemble Weights:")
    for c, w in sorted(zip(model_cols, w_full), key=lambda x: -x[1]):
        if w > 0.001:
            print(f"  {c:26s}: {w:.4f}")

    test_sales = np.expm1(np.clip(Z_test @ w_full, 0.0, None))
    inact_te = get_inactive_zero_series(tr_pl, date.fromisoformat(TRAIN_END), lookback_days=60)
    test_sales = apply_zero_postprocessing(
        test[["store_nbr", "family", "onpromotion"]].copy(),
        test_sales,
        inact_te,
    )

    write_new = bool(nn_suf or args.v08)
    out_sub = SUBMISSIONS_DIR / (f"submission_{tag}.csv" if write_new else "submission_best.csv")
    validate_and_save_submission(
        test_ids=test["id"].to_numpy(dtype=np.int64),
        preds=test_sales,
        sample_sub=tables["sample_submission"].to_pandas(),
        out_path=out_sub,
    )
    print(f"\nSaved submission -> {out_sub} | mean_pred={test_sales.mean():.3f}")

    summary = {
        "tag": tag,
        "lofo_oof_rmsle": float(lofo_rmsle),
        "in_sample_oof_rmsle": float(in_sample_rmsle),
        "fold_scores": fold_scores,
        "weights": {c: float(w) for c, w in zip(model_cols, w_full)},
        "individual_oof": {c: float(rmsle(y_all, np.expm1(Z_oof[:, j]))) for j, c in enumerate(model_cols)},
    }
    out_sum = REPORTS_DIR / (f"ensemble_summary_{tag}.json" if write_new else "ensemble_summary.json")
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_sum}")


if __name__ == "__main__":
    main()
