"""Stage 6b (v0.6b): Season-Aligned Dense-YoY XGBoost-GPU (Direct + Hurdle).

Fixes the August Back-to-School under-sampling in v0.5 by sampling stride=1 origins
from the exact same calendar window 1 year ago ([cutoff-385 .. cutoff-345]) and stride=2
from 2 years ago ([cutoff-750 .. cutoff-710]), alongside dense recent origins.
Outputs:
  - data/processed/oof_v06b_dense_xgb.parquet
  - data/processed/test_v06b_dense_xgb.parquet
"""

from __future__ import annotations

import gc
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, SEED, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.panel_features import CausalPanelEngine


def build_yoy_origin_schedule(cutoff_idx: int) -> np.ndarray:
    """Dense same-season YoY origins + sparse background + dense recent 100d."""
    last_origin = cutoff_idx - 16
    yoy2 = np.arange(max(365, cutoff_idx - 755), max(365, cutoff_idx - 705), 2, dtype=np.int32)
    yoy1 = np.arange(max(365, cutoff_idx - 390), max(365, cutoff_idx - 340), 1, dtype=np.int32)
    bg = np.arange(max(365, cutoff_idx - 700), max(365, cutoff_idx - 105), 14, dtype=np.int32)
    rec = np.arange(max(365, cutoff_idx - 105), last_origin + 1, 2, dtype=np.int32)
    origins = np.unique(np.concatenate([yoy2, yoy1, bg, rec]))
    return origins[origins <= last_origin]


def build_feature_df(X_num: np.ndarray, cats: np.ndarray, num_names: list[str], cat_names: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(X_num, columns=num_names)
    for j, cname in enumerate(cat_names):
        df[cname] = pd.Categorical(cats[:, j])
    return df


def extract_dataset(
    eng: CausalPanelEngine,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    ref_idx: int,
    half_life_days: float = 365.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xp, cp, yp, tp = [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(pref, origins[i : i + 8], is_training=True)
        Xp.append(Xb)
        cp.append(cb)
        yp.append(yb)
        tp.append(mb["t_idx"])
    X_num = np.concatenate(Xp, axis=0)
    cats = np.concatenate(cp, axis=0)
    y = np.concatenate(yp, axis=0)
    t_idx = np.concatenate(tp, axis=0)
    del Xp, cp, yp, tp
    gc.collect()
    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / half_life_days).astype(np.float32)
    return X_num, cats, y, w


def fit_predict_xgb_pair(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev_df: pd.DataFrame,
    y_ev: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    z_tr = np.log1p(y_tr)
    pos_tr = (y_tr > 0).astype(np.float32)
    mask_pos_tr = y_tr > 0
    has_ev = y_ev is not None
    z_ev = np.log1p(y_ev) if has_ev else None
    pos_ev = (y_ev > 0).astype(np.float32) if has_ev else None
    mask_pos_ev = (y_ev > 0) if has_ev else None

    preds: dict[str, np.ndarray] = {}

    m_dir = xgb.XGBRegressor(
        n_estimators=1000 if not has_ev else 1200,
        learning_rate=0.035,
        max_depth=9,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=6.0,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED + 10,
        early_stopping_rounds=55 if has_ev else None,
        eval_metric="rmse",
    )
    if has_ev:
        m_dir.fit(X_tr_df, z_tr, sample_weight=w_tr, eval_set=[(X_ev_df, z_ev)], verbose=False)
    else:
        m_dir.fit(X_tr_df, z_tr, sample_weight=w_tr, verbose=False)
    preds["pred_v06b_xgb_yoy_dir"] = np.expm1(np.clip(m_dir.predict(X_ev_df), 0.0, None))
    del m_dir
    gc.collect()

    m_clf = xgb.XGBClassifier(
        n_estimators=650 if not has_ev else 750,
        learning_rate=0.04,
        max_depth=7,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.75,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED + 11,
        early_stopping_rounds=50 if has_ev else None,
        eval_metric="logloss",
    )
    if has_ev:
        m_clf.fit(X_tr_df, pos_tr, sample_weight=w_tr, eval_set=[(X_ev_df, pos_ev)], verbose=False)
    else:
        m_clf.fit(X_tr_df, pos_tr, sample_weight=w_tr, verbose=False)
    p_pos = m_clf.predict_proba(X_ev_df)[:, 1]
    del m_clf
    gc.collect()

    m_pos = xgb.XGBRegressor(
        n_estimators=1000 if not has_ev else 1200,
        learning_rate=0.035,
        max_depth=9,
        min_child_weight=25,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=6.0,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED + 12,
        early_stopping_rounds=55 if has_ev else None,
        eval_metric="rmse",
    )
    if has_ev:
        m_pos.fit(
            X_tr_df.iloc[mask_pos_tr],
            z_tr[mask_pos_tr],
            sample_weight=w_tr[mask_pos_tr],
            eval_set=[(X_ev_df.iloc[mask_pos_ev], z_ev[mask_pos_ev])],
            verbose=False,
        )
    else:
        m_pos.fit(
            X_tr_df.iloc[mask_pos_tr],
            z_tr[mask_pos_tr],
            sample_weight=w_tr[mask_pos_tr],
            verbose=False,
        )
    p_pos_z = np.clip(m_pos.predict(X_ev_df), 0.0, None)
    preds["pred_v06b_xgb_yoy_hur"] = np.expm1(p_pos * p_pos_z)
    del m_pos
    gc.collect()
    return preds


def main() -> None:
    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngine(tables, repair_promo_anomaly=True)
    num_names, cat_names = eng.get_feature_names()
    folds = get_rolling_cv_folds(n_folds=4)

    oof_rows = []
    for fold in folds:
        ft0 = time.time()
        pref = eng.build_causal_prefix_tables(mask_after_date=fold.train_end)
        val_start_idx = eng.date_to_idx[fold.val_start]
        train_end_idx = eng.date_to_idx[fold.train_end]
        val_origin_t0 = np.array([val_start_idx - 1], dtype=np.int32)

        origins = build_yoy_origin_schedule(train_end_idx)
        X_num_tr, c_tr, y_tr, w_tr = extract_dataset(eng, pref, origins, train_end_idx)
        X_tr_df = build_feature_df(X_num_tr, c_tr, num_names, cat_names)
        del X_num_tr, c_tr
        gc.collect()

        X_va_num, c_va, _, meta_va = eng.extract_origin_horizon_batch(pref, val_origin_t0, is_training=False)
        X_ev_df = build_feature_df(X_va_num, c_va, num_names, cat_names)
        y_va = eng.raw_sales[meta_va["t_idx"], meta_va["store_idx"], meta_va["family_idx"]]
        del X_va_num, c_va, pref
        gc.collect()

        preds = fit_predict_xgb_pair(X_tr_df, y_tr, w_tr, X_ev_df, y_ev=y_va)
        del X_tr_df, X_ev_df, y_tr, w_tr
        gc.collect()

        fold_df = pd.DataFrame({"id": meta_va["id"], "fold": fold.fold, "sales": y_va, **preds})
        oof_rows.append(fold_df)
        p50 = np.expm1(0.5 * np.log1p(preds["pred_v06b_xgb_yoy_dir"]) + 0.5 * np.log1p(preds["pred_v06b_xgb_yoy_hur"]))
        print(
            f"Fold {fold.fold} | origins={len(origins)} | "
            f"dir={rmsle(y_va, preds['pred_v06b_xgb_yoy_dir']):.5f} | "
            f"hur={rmsle(y_va, preds['pred_v06b_xgb_yoy_hur']):.5f} | "
            f"50/50={rmsle(y_va, p50):.5f} | {time.time()-ft0:.1f}s",
            flush=True,
        )

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print(
        f"4-Fold OOF | dir={rmsle(y_all, oof_df['pred_v06b_xgb_yoy_dir']):.5f} | "
        f"hur={rmsle(y_all, oof_df['pred_v06b_xgb_yoy_hur']):.5f}",
        flush=True,
    )
    oof_df.to_parquet(DATA_PROCESSED_DIR / "oof_v06b_dense_xgb.parquet", index=False)

    # Full test
    tt0 = time.time()
    last_train_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)
    origins_te = build_yoy_origin_schedule(last_train_idx)
    X_num_tr, c_tr, y_tr, w_tr = extract_dataset(eng, pref_full, origins_te, last_train_idx)
    X_tr_df = build_feature_df(X_num_tr, c_tr, num_names, cat_names)
    del X_num_tr, c_tr
    gc.collect()

    X_te_num, c_te, _, meta_te = eng.extract_origin_horizon_batch(
        pref_full, np.array([last_train_idx], dtype=np.int32), is_training=False
    )
    X_te_df = build_feature_df(X_te_num, c_te, num_names, cat_names)
    del X_te_num, c_te, pref_full
    gc.collect()

    te_preds = fit_predict_xgb_pair(X_tr_df, y_tr, w_tr, X_te_df, y_ev=None)
    test_df = pd.DataFrame({"id": meta_te["id"], **te_preds})
    test_df.to_parquet(DATA_PROCESSED_DIR / "test_v06b_dense_xgb.parquet", index=False)
    print(f"Saved v06b test ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
