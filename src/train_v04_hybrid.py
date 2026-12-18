"""Stage 4 (v0.4): Multi-Horizon Hybrid Ensemble (Econometric Ridge + LightGBM + XGBoost-GPU + CatBoost-GPU + Residual MLP).

Trains 5 distinct model paradigms across 4 causal horizon buckets (L in {2, 7, 14, 16}),
blends with v0.3 Global LightGBM in log1p-space via Leave-One-Fold-Out validated convex
optimization, and applies CV-calibrated zero-sales post-processing.
"""

from __future__ import annotations

from datetime import date, timedelta
import gc
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from catboost import CatBoostRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
from src.features_v03 import apply_zero_postprocessing, get_inactive_zero_series
from src.features_v04 import (
    HORIZON_BUCKETS,
    build_base_exogenous_grid,
    build_bucket_features_from_grid,
)


def fit_predict_per_series_ridge(
    df_hist: pd.DataFrame,
    df_eval: pd.DataFrame,
    origin_date: date,
    lookback_days: int = 365,
    half_life_days: float = 60.0,
) -> pd.Series:
    """Fit 1,782 independent exponentially-weighted Ridge regressions per (store_nbr, family)."""
    start_dt = origin_date - timedelta(days=lookback_days)
    sub = df_hist[
        (df_hist["date_only"] >= start_dt)
        & (df_hist["date_only"] <= origin_date)
        & (df_hist["is_clean_train_row"] == 1)
    ].copy()

    def _design_matrix(df: pd.DataFrame) -> np.ndarray:
        days_rel = np.array([(d - origin_date).days for d in df["date_only"]], dtype=np.float64) / 365.0
        dow = df["dow"].to_numpy(dtype=np.int32)
        dow_oh = np.column_stack([(dow == k).astype(np.float64) for k in range(2, 8)])  # 6 cols (Mon ref)
        cols = [
            np.ones(len(df), dtype=np.float64),  # 0: intercept (unpenalized)
            days_rel,                             # 1: damped linear trend
            dow_oh,                               # 2..7: weekday effects
            df["sin_doy"].to_numpy(dtype=np.float64),
            df["cos_doy"].to_numpy(dtype=np.float64),
            df["log_onpromotion"].to_numpy(dtype=np.float64),
            df["has_promo"].to_numpy(dtype=np.float64),
            df["is_payday"].to_numpy(dtype=np.float64),
            df["is_post_payday"].to_numpy(dtype=np.float64),
            df["is_active_holiday"].to_numpy(dtype=np.float64),
        ]
        return np.column_stack(cols)

    penalties = np.array([0.0, 30.0] + [3.0] * 6 + [12.0, 12.0, 3.0, 3.0, 5.0, 5.0, 5.0], dtype=np.float64)
    reg_mat = np.diag(penalties)

    sub["sf_key"] = list(zip(sub["store_nbr"].astype(int), sub["family"].astype(str)))
    eval_copy = df_eval.copy()
    eval_copy["sf_key"] = list(zip(eval_copy["store_nbr"].astype(int), eval_copy["family"].astype(str)))

    hist_groups = {k: g for k, g in sub.groupby("sf_key", sort=False)}
    preds_by_id: dict[int, float] = {}

    for key, ev_grp in eval_copy.groupby("sf_key", sort=False):
        ev_ids = ev_grp["id"].to_numpy(dtype=np.int64)
        h_grp = hist_groups.get(key)
        if h_grp is None or len(h_grp) < 14:
            for eid in ev_ids:
                preds_by_id[int(eid)] = 0.0
            continue

        y_h = np.log1p(np.clip(h_grp["sales"].to_numpy(dtype=np.float64), 0.0, None))
        if float(np.sum(y_h)) <= 1e-9:
            for eid in ev_ids:
                preds_by_id[int(eid)] = 0.0
            continue

        age_days = np.array([(origin_date - d).days for d in h_grp["date_only"]], dtype=np.float64)
        w = np.power(0.5, age_days / half_life_days)

        X_h = _design_matrix(h_grp)
        Xw = X_h * w[:, None]
        lhs = Xw.T @ X_h + reg_mat
        rhs = Xw.T @ y_h
        beta = np.linalg.solve(lhs, rhs)

        X_e = _design_matrix(ev_grp)
        y_hat_log = np.clip(X_e @ beta, 0.0, float(np.max(y_h)) + 0.35)
        y_hat_sales = np.clip(np.expm1(y_hat_log), 0.0, None)
        for eid, val in zip(ev_ids, y_hat_sales):
            preds_by_id[int(eid)] = float(val)

    return pd.Series(preds_by_id, name="pred_ridge")


def to_float32_matrix(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> np.ndarray:
    """Pack DataFrame into a single contiguous float32 matrix without duplicating DataFrames."""
    cat_set = set(cat_cols)
    arr = np.empty((len(df), len(feature_cols)), dtype=np.float32)
    for idx, col in enumerate(feature_cols):
        if col in cat_set:
            arr[:, idx] = df[col].cat.codes.to_numpy(dtype=np.float32)
        else:
            arr[:, idx] = df[col].to_numpy(dtype=np.float32)
    return arr


def fit_predict_residual_mlp(
    df_tr: pd.DataFrame,
    y_tr_log: np.ndarray,
    df_ev: pd.DataFrame,
    origin_date: date,
    num_cols: list[str],
) -> np.ndarray:
    """Train a compact 2-layer Residual MLP predicting (y_log - sales_dow_wmean_4w) on recent 180 clean days."""
    recent_cutoff = origin_date - timedelta(days=180)
    recent_mask = df_tr["date_only"].to_numpy() >= recent_cutoff
    if int(recent_mask.sum()) < 50000:
        recent_mask = np.ones(len(df_tr), dtype=bool)

    sub_tr = df_tr.loc[recent_mask]
    anchor_tr = sub_tr["sales_dow_wmean_4w"].to_numpy(dtype=np.float32)
    resid_tr = y_tr_log[recent_mask].astype(np.float32) - anchor_tr

    scaler = StandardScaler()
    X_num_tr = scaler.fit_transform(sub_tr[num_cols].to_numpy(dtype=np.float32))
    X_num_ev = scaler.transform(df_ev[num_cols].to_numpy(dtype=np.float32))

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    cat_sub = ["family", "type", "dow"]
    X_cat_tr = ohe.fit_transform(sub_tr[cat_sub].astype(str))
    X_cat_ev = ohe.transform(df_ev[cat_sub].astype(str))

    X_mlp_tr = np.hstack([X_num_tr, X_cat_tr]).astype(np.float32)
    X_mlp_ev = np.hstack([X_num_ev, X_cat_ev]).astype(np.float32)
    del X_num_tr, X_num_ev, X_cat_tr, X_cat_ev

    mlp = MLPRegressor(
        hidden_layer_sizes=(96, 48),
        activation="relu",
        alpha=0.02,
        batch_size=2048,
        learning_rate_init=1e-3,
        max_iter=14,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=3,
        random_state=SEED,
    )
    mlp.fit(X_mlp_tr, resid_tr)
    pred_resid = mlp.predict(X_mlp_ev)
    del X_mlp_tr, X_mlp_ev, mlp
    anchor_ev = df_ev["sales_dow_wmean_4w"].to_numpy(dtype=np.float64)
    pred_log = np.clip(anchor_ev + pred_resid, 0.0, None)
    return np.clip(np.expm1(pred_log), 0.0, None)


def solve_simplex_weights(Z_models: np.ndarray, z_true: np.ndarray, l2_shrink: float = 1e-4) -> np.ndarray:
    """Solve convex simplex weights w >= 0, sum(w) = 1 minimizing log-space MSE (exact RMSLE^2)."""
    n_models = Z_models.shape[1]
    w_unif = np.ones(n_models, dtype=np.float64) / n_models

    def _loss(w: np.ndarray) -> float:
        diff = Z_models @ w - z_true
        return float(np.mean(diff * diff) + l2_shrink * np.sum((w - w_unif) ** 2))

    def _grad(w: np.ndarray) -> np.ndarray:
        diff = Z_models @ w - z_true
        return (2.0 / len(z_true)) * (Z_models.T @ diff) + 2.0 * l2_shrink * (w - w_unif)

    res = minimize(
        _loss,
        w_unif,
        jac=_grad,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-10, "maxiter": 300},
    )
    w_opt = np.clip(res.x, 0.0, None)
    return w_opt / np.sum(w_opt)


def main() -> None:
    t0 = time.perf_counter()
    print("[v0.4 Hybrid] Building shared 1,704-day x 1,782-series base exogenous grid...", flush=True)
    tables = load_raw_tables()
    base_grid, transactions = build_base_exogenous_grid(tables)
    folds = get_rolling_cv_folds(n_folds=4)
    test_origin = date.fromisoformat(TRAIN_END)

    oof_meta_pl = (
        tables["train"]
        .filter((pl.col("date") >= folds[0].val_start) & (pl.col("date") <= folds[-1].val_end))
        .sort("id")
    )
    oof_df = oof_meta_pl.to_pandas()
    oof_df["date_only"] = pd.to_datetime(oof_df["date"]).dt.date
    oof_df["fold"] = 0
    oof_df["horizon"] = 0
    for f in folds:
        m = (oof_df["date_only"] >= f.val_start) & (oof_df["date_only"] <= f.val_end)
        oof_df.loc[m, "fold"] = f.fold
        oof_df.loc[m, "horizon"] = [(d - f.train_end).days for d in oof_df.loc[m, "date_only"]]

    test_df = tables["test"].sort("id").to_pandas()
    test_df["date_only"] = pd.to_datetime(test_df["date"]).dt.date
    test_df["horizon"] = [(d - test_origin).days for d in test_df["date_only"]]

    model_names = ["ridge_econ", "lgbm_mh", "xgb_mh", "cat_mh", "mlp_mh"]
    oof_preds = {m: pd.Series(index=oof_df["id"], dtype=np.float64) for m in model_names}
    test_preds = {m: pd.Series(index=test_df["id"], dtype=np.float64) for m in model_names}

    # Check cached v0.3 Global LightGBM (L=16)
    oof_v03_path = DATA_PROCESSED_DIR / "oof_v03_lgbm.parquet"
    test_v03_path = DATA_PROCESSED_DIR / "test_v03_lgbm.parquet"
    v03_oof_s = pd.read_parquet(oof_v03_path).set_index("id")["pred_lgbm_v03_raw"] if oof_v03_path.is_file() else None
    v03_te_s = pd.read_parquet(test_v03_path).set_index("id")["pred_lgbm_v03_raw"] if test_v03_path.is_file() else None

    # 1. Per-Series Exponentially-Weighted Econometric Ridge
    print("[1/2] Fitting Per-Series Exponentially-Weighted Econometric Ridge (1,782 local models)...", flush=True)
    tr_base_2016, te_base_2016, _, _ = build_bucket_features_from_grid(
        base_grid, transactions, min_lag=16, train_start_filter="2016-05-01"
    )
    tr_base_2016["date_only"] = pd.to_datetime(tr_base_2016["date"]).dt.date
    te_base_2016["date_only"] = pd.to_datetime(te_base_2016["date"]).dt.date

    for f in folds:
        va_slice = tr_base_2016[
            (tr_base_2016["date_only"] >= f.val_start) & (tr_base_2016["date_only"] <= f.val_end)
        ]
        s_ridge = fit_predict_per_series_ridge(tr_base_2016, va_slice, origin_date=f.train_end)
        oof_preds["ridge_econ"].loc[s_ridge.index] = s_ridge.values

    s_ridge_test = fit_predict_per_series_ridge(tr_base_2016, te_base_2016, origin_date=test_origin)
    test_preds["ridge_econ"].loc[s_ridge_test.index] = s_ridge_test.values
    ridge_oof_score = rmsle(oof_df["sales"].to_numpy(), oof_preds["ridge_econ"].to_numpy())
    print(f"  -> Econometric Per-Series Ridge 4-Fold OOF RMSLE: {ridge_oof_score:.5f}", flush=True)
    del tr_base_2016, te_base_2016
    gc.collect()

    # 2. Multi-Horizon Specialist Models across L in {2, 7, 14, 16}
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.06,
        "num_leaves": 127,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 1600,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }
    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cuda",
        "enable_categorical": True,
        "max_depth": 8,
        "learning_rate": 0.055,
        "subsample": 0.8,
        "colsample_bytree": 0.65,
        "min_child_weight": 60,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_estimators": 1500,
        "early_stopping_rounds": 60,
        "random_state": SEED,
    }
    # Numeric float32 GPU CatBoost (<800MB VRAM, zero CTR memory thrashing, fast oblivious trees!)
    cat_params = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "task_type": "GPU",
        "depth": 7,
        "learning_rate": 0.065,
        "l2_leaf_reg": 5.0,
        "iterations": 1600,
        "od_type": "Iter",
        "od_wait": 70,
        "random_seed": SEED,
        "verbose": 0,
    }

    bucket_diagnostics: list[dict] = []

    for b_cfg in HORIZON_BUCKETS:
        b_name = str(b_cfg["name"])
        h_min, h_max, min_lag = int(b_cfg["h_min"]), int(b_cfg["h_max"]), int(b_cfg["min_lag"])
        tb = time.perf_counter()
        print(f"\n[Bucket {b_name}] Horizons h={h_min}..{h_max} (causal min_lag={min_lag}d)...", flush=True)

        tr_pd, te_pd, feature_cols, cat_cols = build_bucket_features_from_grid(
            base_grid, transactions, min_lag=min_lag, train_start_filter="2015-08-01"
        )
        tr_pd["date_only"] = pd.to_datetime(tr_pd["date"]).dt.date
        te_pd["date_only"] = pd.to_datetime(te_pd["date"]).dt.date
        clean_flag = tr_pd["is_clean_train_row"].to_numpy(dtype=np.int8) == 1
        y_raw = tr_pd["sales"].to_numpy(dtype=np.float64)
        y_log = np.log1p(np.clip(y_raw, 0.0, None)).astype(np.float32)

        num_cols_mlp = [c for c in feature_cols if c not in cat_cols]
        reuse_v03_for_lgbm = (min_lag == 16) and (v03_oof_s is not None) and (v03_te_s is not None)

        lgb_iters, xgb_iters, cat_iters = [], [], []

        for f in folds:
            tf0 = time.perf_counter()
            tr_mask = (tr_pd["date_only"] <= f.train_end) & clean_flag
            va_start_b = f.train_end + timedelta(days=h_min)
            va_end_b = f.train_end + timedelta(days=h_max)
            va_mask_b = (tr_pd["date_only"] >= va_start_b) & (tr_pd["date_only"] <= va_end_b)
            va_ids = tr_pd.loc[va_mask_b, "id"].to_numpy(dtype=np.int64)

            X_tr = tr_pd.loc[tr_mask, feature_cols]
            y_tr = y_log[tr_mask]
            X_va_b = tr_pd.loc[va_mask_b, feature_cols]
            y_va_b = y_log[va_mask_b]

            # (a) LightGBM
            if reuse_v03_for_lgbm:
                oof_preds["lgbm_mh"].loc[va_ids] = v03_oof_s.loc[va_ids].values
                lgb_iters.append(1078)
            else:
                m_lgb = lgb.LGBMRegressor(**lgb_params)
                m_lgb.fit(
                    X_tr,
                    y_tr,
                    eval_set=[(X_va_b, y_va_b)],
                    categorical_feature=cat_cols,
                    callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
                )
                oof_preds["lgbm_mh"].loc[va_ids] = np.clip(np.expm1(m_lgb.predict(X_va_b)), 0.0, None)
                lgb_iters.append(int(m_lgb.best_iteration_ or lgb_params["n_estimators"]))
                del m_lgb

            # (b) XGBoost CUDA GPU
            m_xgb = XGBRegressor(**xgb_params)
            m_xgb.fit(X_tr, y_tr, eval_set=[(X_va_b, y_va_b)], verbose=False)
            xgb_iters.append(int(getattr(m_xgb, "best_iteration", xgb_params["n_estimators"]) + 1))
            m_xgb.get_booster().set_param({"device": "cpu"})
            oof_preds["xgb_mh"].loc[va_ids] = np.clip(np.expm1(m_xgb.predict(X_va_b)), 0.0, None)
            del m_xgb, X_tr, X_va_b

            # (c) CatBoost CUDA GPU (compact float32 matrix -> <800MB VRAM, ~4s!)
            X_cb_tr = to_float32_matrix(tr_pd.loc[tr_mask], feature_cols, cat_cols)
            X_cb_va = to_float32_matrix(tr_pd.loc[va_mask_b], feature_cols, cat_cols)
            m_cat = CatBoostRegressor(**cat_params)
            m_cat.fit(X_cb_tr, y_tr, eval_set=(X_cb_va, y_va_b), use_best_model=True)
            cat_iters.append(max(80, int(m_cat.get_best_iteration() or cat_params["iterations"])))
            oof_preds["cat_mh"].loc[va_ids] = np.clip(np.expm1(m_cat.predict(X_cb_va)), 0.0, None)
            del m_cat, X_cb_tr, X_cb_va

            # (d) Residual Neural Network (MLP)
            oof_preds["mlp_mh"].loc[va_ids] = fit_predict_residual_mlp(
                tr_pd.loc[tr_mask],
                y_tr,
                tr_pd.loc[va_mask_b],
                origin_date=f.train_end,
                num_cols=num_cols_mlp,
            )
            gc.collect()
            print(
                f"  Fold {f.fold} done ({time.perf_counter() - tf0:.1f}s) | "
                f"iters(lgb={lgb_iters[-1]}, xgb={xgb_iters[-1]}, cat={cat_iters[-1]})",
                flush=True,
            )

        # Full retrain for test slice of this horizon bucket
        tf_full = time.perf_counter()
        te_start_b = test_origin + timedelta(days=h_min)
        te_end_b = test_origin + timedelta(days=h_max)
        te_mask_b = (te_pd["date_only"] >= te_start_b) & (te_pd["date_only"] <= te_end_b)
        te_ids = te_pd.loc[te_mask_b, "id"].to_numpy(dtype=np.int64)
        y_full = y_log[clean_flag]

        # Full LightGBM
        if reuse_v03_for_lgbm:
            test_preds["lgbm_mh"].loc[te_ids] = v03_te_s.loc[te_ids].values
        else:
            lgb_full_p = dict(lgb_params, n_estimators=max(150, int(round(np.mean(lgb_iters) * 1.05))))
            m_lgb_f = lgb.LGBMRegressor(**lgb_full_p)
            m_lgb_f.fit(tr_pd.loc[clean_flag, feature_cols], y_full, categorical_feature=cat_cols)
            test_preds["lgbm_mh"].loc[te_ids] = np.clip(
                np.expm1(m_lgb_f.predict(te_pd.loc[te_mask_b, feature_cols])), 0.0, None
            )
            del m_lgb_f

        # Full XGBoost GPU
        xgb_full_p = {k: v for k, v in xgb_params.items() if k != "early_stopping_rounds"}
        xgb_full_p["n_estimators"] = max(150, int(round(np.mean(xgb_iters) * 1.05)))
        m_xgb_f = XGBRegressor(**xgb_full_p)
        m_xgb_f.fit(tr_pd.loc[clean_flag, feature_cols], y_full, verbose=False)
        m_xgb_f.get_booster().set_param({"device": "cpu"})
        test_preds["xgb_mh"].loc[te_ids] = np.clip(
            np.expm1(m_xgb_f.predict(te_pd.loc[te_mask_b, feature_cols])), 0.0, None
        )
        del m_xgb_f

        # Full CatBoost GPU
        X_cb_full = to_float32_matrix(tr_pd.loc[clean_flag], feature_cols, cat_cols)
        X_cb_te = to_float32_matrix(te_pd.loc[te_mask_b], feature_cols, cat_cols)
        cat_full_p = {k: v for k, v in cat_params.items() if k not in ("od_type", "od_wait")}
        cat_full_p["iterations"] = max(150, int(round(np.mean(cat_iters) * 1.05)))
        m_cat_f = CatBoostRegressor(**cat_full_p)
        m_cat_f.fit(X_cb_full, y_full)
        test_preds["cat_mh"].loc[te_ids] = np.clip(np.expm1(m_cat_f.predict(X_cb_te)), 0.0, None)
        del m_cat_f, X_cb_full, X_cb_te

        # Full Residual MLP
        test_preds["mlp_mh"].loc[te_ids] = fit_predict_residual_mlp(
            tr_pd.loc[clean_flag],
            y_full,
            te_pd.loc[te_mask_b],
            origin_date=test_origin,
            num_cols=num_cols_mlp,
        )
        print(f"  Full retrain done ({time.perf_counter() - tf_full:.1f}s)", flush=True)

        b_oof_mask = (oof_df["horizon"] >= h_min) & (oof_df["horizon"] <= h_max)
        b_ids = oof_df.loc[b_oof_mask, "id"].to_numpy(dtype=np.int64)
        b_y = oof_df.loc[b_oof_mask, "sales"].to_numpy(dtype=np.float64)
        b_scores = {
            m: round(rmsle(b_y, oof_preds[m].loc[b_ids].to_numpy()), 5) for m in model_names
        }
        elapsed_b = round(time.perf_counter() - tb, 1)
        print(f"  -> Bucket {b_name} OOF RMSLEs ({elapsed_b}s): {b_scores}", flush=True)
        bucket_diagnostics.append(
            {
                "bucket": b_name,
                "h_min": h_min,
                "h_max": h_max,
                "min_lag": min_lag,
                "mean_iters": {
                    "lgbm": int(round(np.mean(lgb_iters))),
                    "xgb": int(round(np.mean(xgb_iters))),
                    "cat": int(round(np.mean(cat_iters))),
                },
                "oof_rmsle_by_model": b_scores,
                "elapsed_sec": elapsed_b,
            }
        )

        del tr_pd, te_pd
        gc.collect()

    del base_grid, transactions
    gc.collect()

    if v03_oof_s is not None and v03_te_s is not None:
        oof_preds["lgbm_v03_global"] = v03_oof_s.reindex(oof_df["id"])
        test_preds["lgbm_v03_global"] = v03_te_s.reindex(test_df["id"])
        model_names.append("lgbm_v03_global")

    for m in model_names:
        if oof_preds[m].isna().any() or test_preds[m].isna().any():
            raise RuntimeError(f"Missing predictions found in model {m}!")

    y_oof_true = oof_df["sales"].to_numpy(dtype=np.float64)
    z_oof_true = np.log1p(np.clip(y_oof_true, 0.0, None))

    standalone_raw_oof = {
        m: round(rmsle(y_oof_true, oof_preds[m].to_numpy()), 6) for m in model_names
    }
    print("\n" + "=" * 72, flush=True)
    print("Standalone 4-Fold Rolling OOF RMSLE (before zero post-processing):", flush=True)
    for m, sc in standalone_raw_oof.items():
        print(f"  {m:<18}: {sc:.5f}", flush=True)

    Z_oof = np.column_stack([np.log1p(np.clip(oof_preds[m].to_numpy(), 0.0, None)) for m in model_names])
    Z_test = np.column_stack([np.log1p(np.clip(test_preds[m].to_numpy(), 0.0, None)) for m in model_names])

    fold_arr = oof_df["fold"].to_numpy(dtype=np.int32)
    hor_arr = oof_df["horizon"].to_numpy(dtype=np.int32)

    lofo_global_z = np.zeros(len(oof_df), dtype=np.float64)
    lofo_bucket_z = np.zeros(len(oof_df), dtype=np.float64)

    for f in folds:
        tr_f = fold_arr != f.fold
        va_f = fold_arr == f.fold
        w_g = solve_simplex_weights(Z_oof[tr_f], z_oof_true[tr_f])
        lofo_global_z[va_f] = Z_oof[va_f] @ w_g

        for b_cfg in HORIZON_BUCKETS:
            h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
            b_tr = tr_f & (hor_arr >= h_min) & (hor_arr <= h_max)
            b_va = va_f & (hor_arr >= h_min) & (hor_arr <= h_max)
            w_b = solve_simplex_weights(Z_oof[b_tr], z_oof_true[b_tr], l2_shrink=5e-4)
            lofo_bucket_z[b_va] = Z_oof[b_va] @ w_b

    lofo_global_rmsle = rmsle(y_oof_true, np.expm1(np.clip(lofo_global_z, 0.0, None)))
    lofo_bucket_rmsle = rmsle(y_oof_true, np.expm1(np.clip(lofo_bucket_z, 0.0, None)))
    print(f"\nLeave-One-Fold-Out Ensemble OOF RMSLE:", flush=True)
    print(f"  Global Simplex Blend     : {lofo_global_rmsle:.5f}", flush=True)
    print(f"  Per-Bucket Simplex Blend : {lofo_bucket_rmsle:.5f}", flush=True)

    w_global_full = solve_simplex_weights(Z_oof, z_oof_true)
    global_weights_dict = {m: round(float(w), 4) for m, w in zip(model_names, w_global_full)}
    print("  Global Ensemble Weights  :", global_weights_dict, flush=True)

    bucket_weights_dict: dict[str, dict[str, float]] = {}
    z_test_bucket = np.zeros(len(test_df), dtype=np.float64)
    hor_test = test_df["horizon"].to_numpy(dtype=np.int32)
    for b_cfg in HORIZON_BUCKETS:
        b_name = str(b_cfg["name"])
        h_min, h_max = int(b_cfg["h_min"]), int(b_cfg["h_max"])
        b_m = (hor_arr >= h_min) & (hor_arr <= h_max)
        w_b_full = solve_simplex_weights(Z_oof[b_m], z_oof_true[b_m], l2_shrink=5e-4)
        bucket_weights_dict[b_name] = {m: round(float(w), 4) for m, w in zip(model_names, w_b_full)}
        te_m = (hor_test >= h_min) & (hor_test <= h_max)
        z_test_bucket[te_m] = Z_test[te_m] @ w_b_full

    if lofo_bucket_rmsle <= lofo_global_rmsle:
        chosen_scheme = "per_bucket_simplex"
        chosen_oof_raw = np.clip(np.expm1(np.clip(lofo_bucket_z, 0.0, None)), 0.0, None)
        chosen_test_raw = np.clip(np.expm1(np.clip(z_test_bucket, 0.0, None)), 0.0, None)
        chosen_raw_rmsle = lofo_bucket_rmsle
    else:
        chosen_scheme = "global_simplex"
        chosen_oof_raw = np.clip(np.expm1(np.clip(lofo_global_z, 0.0, None)), 0.0, None)
        chosen_test_raw = np.clip(np.expm1(np.clip(Z_test @ w_global_full, 0.0, None)), 0.0, None)
        chosen_raw_rmsle = lofo_global_rmsle

    best_k = 30
    best_post_oof = chosen_raw_rmsle
    best_oof_post_arr = chosen_oof_raw.copy()
    zero_sweep: dict[str, float] = {}

    for k_days in (21, 30, 45, 60):
        cand_arr = chosen_oof_raw.copy()
        for f in folds:
            m_f = fold_arr == f.fold
            inactive = get_inactive_zero_series(tables["train"], f.train_end, lookback_days=k_days)
            cand_arr[m_f] = apply_zero_postprocessing(oof_df.loc[m_f], cand_arr[m_f], inactive)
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
    if "lgbm_v03_global" in oof_preds:
        v03_arr = oof_preds["lgbm_v03_global"].to_numpy()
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

    test_inactive = get_inactive_zero_series(tables["train"], test_origin, lookback_days=best_k)
    final_test_preds = apply_zero_postprocessing(test_df, chosen_test_raw, test_inactive)

    sub_path = SUBMISSIONS_DIR / "sub_v04_hybrid_ensemble.csv"
    validate_and_save_submission(
        test_ids=test_df["id"].to_numpy(),
        preds=final_test_preds,
        sample_sub=tables["sample_submission"],
        out_path=sub_path,
    )

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    oof_out = oof_df[["id", "date", "store_nbr", "family", "onpromotion", "sales", "fold", "horizon"]].copy()
    for m in model_names:
        oof_out[f"pred_{m}"] = oof_preds[m].to_numpy()
    oof_out["pred_v04_hybrid_post"] = best_oof_post_arr
    oof_out.to_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet", index=False)

    test_out = test_df[["id", "date", "store_nbr", "family", "onpromotion", "horizon"]].copy()
    for m in model_names:
        test_out[f"pred_{m}"] = test_preds[m].to_numpy()
    test_out["pred_v04_hybrid_post"] = final_test_preds
    test_out.to_parquet(DATA_PROCESSED_DIR / "test_v04_hybrid.parquet", index=False)

    elapsed_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "version": "v0.4",
        "description": "Multi-Horizon Hybrid Ensemble (Econometric Ridge + LightGBM + XGBoost-GPU + CatBoost-GPU + Residual MLP)",
        "models": model_names,
        "standalone_raw_4fold_oof_rmsle": standalone_raw_oof,
        "bucket_diagnostics": bucket_diagnostics,
        "lofo_global_simplex_oof_rmsle": round(lofo_global_rmsle, 6),
        "lofo_per_bucket_simplex_oof_rmsle": round(lofo_bucket_rmsle, 6),
        "chosen_ensemble_scheme": chosen_scheme,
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

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "v04_hybrid_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)

    print("=" * 72, flush=True)
    print(
        f"[v0.4 FINAL] Leave-One-Fold-Out Hybrid OOF RMSLE: {best_post_oof:.5f} "
        f"(vs v0.3 0.38274: {best_post_oof - 0.382741:+.5f} | vs v0.1 0.39314: {best_post_oof - 0.393137:+.5f})",
        flush=True,
    )
    print("Per-Horizon Bucket Gain vs v0.3:", horizon_vs_v03, flush=True)
    print("Per-Fold Breakdown:", fold_breakdown, flush=True)
    print(f"[DONE] Submission saved to: {sub_path} ({elapsed_sec}s)", flush=True)


if __name__ == "__main__":
    main()
