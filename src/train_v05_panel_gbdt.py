"""Stage 5 (v0.5): Causal Panel Hurdle + Direct GBDT Suite (XGBoost-GPU, LightGBM, CatBoost-GPU).

Trains Direct + Hurdle (P(y>0) * E[log1p(y)|y>0]) models on CausalPanelEngine
with closed-store masking, promo-bin conditional expectations, and 2017-08-16
promotion anomaly repair. Outputs:
  - data/processed/oof_v05_panel_gbdt.parquet
  - data/processed/test_v05_panel_gbdt.parquet
"""

from __future__ import annotations

from datetime import date
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, SEED, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.panel_features import CausalPanelEngine


def build_feature_df(
    X_num: np.ndarray,
    cats: np.ndarray,
    num_names: list[str],
    cat_names: list[str],
) -> pd.DataFrame:
    """Create a memory-compact DataFrame with float32 numerics and int32 categoricals."""
    df = pd.DataFrame(X_num, columns=num_names)
    for j, cname in enumerate(cat_names):
        df[cname] = pd.Categorical(cats[:, j])
    return df


def build_origin_schedule(eng: CausalPanelEngine, cutoff_idx: int) -> np.ndarray:
    """Build multi-year origin schedule: sparse 2015-2016/early-2017 + dense recent 120d."""
    last_origin = cutoff_idx - 16
    old_start = max(365, cutoff_idx - 760)
    mid_start = max(old_start, cutoff_idx - 120)
    o_old = np.arange(old_start, mid_start, 10, dtype=np.int32)
    o_rec = np.arange(mid_start, last_origin + 1, 2, dtype=np.int32)
    return np.concatenate([o_old, o_rec])


def extract_dataset(
    eng: CausalPanelEngine,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    ref_idx: int,
    half_life_days: float = 270.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract training origins in chunks to keep peak RAM low."""
    X_parts, c_parts, y_parts, t_parts = [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(
            pref, origins[i : i + 8], is_training=True
        )
        X_parts.append(Xb)
        c_parts.append(cb)
        y_parts.append(yb)
        t_parts.append(mb["t_idx"])

    X_num = np.concatenate(X_parts, axis=0)
    cats = np.concatenate(c_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    t_idx = np.concatenate(t_parts, axis=0)
    del X_parts, c_parts, y_parts, t_parts
    gc.collect()

    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / half_life_days).astype(np.float32)
    return X_num, cats, y, w


def fit_predict_suite(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev_df: pd.DataFrame,
    cat_names: list[str],
    y_ev: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Fit XGBoost-GPU (Direct+Hurdle), LightGBM (Direct+Hurdle), CatBoost-GPU (Direct)."""
    z_tr = np.log1p(y_tr)
    pos_tr = (y_tr > 0).astype(np.float32)
    mask_pos_tr = y_tr > 0

    has_ev = y_ev is not None
    z_ev = np.log1p(y_ev) if has_ev else None
    pos_ev = (y_ev > 0).astype(np.float32) if has_ev else None
    mask_pos_ev = (y_ev > 0) if has_ev else None

    preds: dict[str, np.ndarray] = {}

    # 1. XGBoost-GPU Direct
    m_xgb_dir = xgb.XGBRegressor(
        n_estimators=850 if not has_ev else 1000,
        learning_rate=0.04,
        max_depth=8,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED,
        early_stopping_rounds=50 if has_ev else None,
        eval_metric="rmse",
    )
    if has_ev:
        m_xgb_dir.fit(X_tr_df, z_tr, sample_weight=w_tr, eval_set=[(X_ev_df, z_ev)], verbose=False)
    else:
        m_xgb_dir.fit(X_tr_df, z_tr, sample_weight=w_tr, verbose=False)
    p_xgb_dir_z = np.clip(m_xgb_dir.predict(X_ev_df), 0.0, None)
    preds["pred_v05_xgb_dir"] = np.expm1(p_xgb_dir_z)
    del m_xgb_dir
    gc.collect()

    # 2. XGBoost-GPU Hurdle (P(y>0) * E[z|y>0])
    m_xgb_clf = xgb.XGBClassifier(
        n_estimators=550 if not has_ev else 650,
        learning_rate=0.04,
        max_depth=7,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.75,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED,
        early_stopping_rounds=50 if has_ev else None,
        eval_metric="logloss",
    )
    if has_ev:
        m_xgb_clf.fit(X_tr_df, pos_tr, sample_weight=w_tr, eval_set=[(X_ev_df, pos_ev)], verbose=False)
    else:
        m_xgb_clf.fit(X_tr_df, pos_tr, sample_weight=w_tr, verbose=False)
    p_xgb_pos = m_xgb_clf.predict_proba(X_ev_df)[:, 1]
    del m_xgb_clf
    gc.collect()

    m_xgb_pos = xgb.XGBRegressor(
        n_estimators=850 if not has_ev else 1000,
        learning_rate=0.04,
        max_depth=8,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=SEED + 1,
        early_stopping_rounds=50 if has_ev else None,
        eval_metric="rmse",
    )
    if has_ev:
        m_xgb_pos.fit(
            X_tr_df.iloc[mask_pos_tr],
            z_tr[mask_pos_tr],
            sample_weight=w_tr[mask_pos_tr],
            eval_set=[(X_ev_df.iloc[mask_pos_ev], z_ev[mask_pos_ev])],
            verbose=False,
        )
    else:
        m_xgb_pos.fit(
            X_tr_df.iloc[mask_pos_tr],
            z_tr[mask_pos_tr],
            sample_weight=w_tr[mask_pos_tr],
            verbose=False,
        )
    p_xgb_pos_z = np.clip(m_xgb_pos.predict(X_ev_df), 0.0, None)
    preds["pred_v05_xgb_hur"] = np.expm1(p_xgb_pos * p_xgb_pos_z)
    del m_xgb_pos
    gc.collect()

    # 3. LightGBM Direct
    m_lgb_dir = lgb.LGBMRegressor(
        n_estimators=1000 if not has_ev else 1200,
        learning_rate=0.04,
        num_leaves=95,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    if has_ev:
        m_lgb_dir.fit(
            X_tr_df,
            z_tr,
            sample_weight=w_tr,
            eval_set=[(X_ev_df, z_ev)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        m_lgb_dir.fit(X_tr_df, z_tr, sample_weight=w_tr)
    p_lgb_dir_z = np.clip(m_lgb_dir.predict(X_ev_df), 0.0, None)
    preds["pred_v05_lgb_dir"] = np.expm1(p_lgb_dir_z)
    del m_lgb_dir
    gc.collect()

    # 4. LightGBM Hurdle
    m_lgb_clf = lgb.LGBMClassifier(
        n_estimators=650 if not has_ev else 800,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    if has_ev:
        m_lgb_clf.fit(
            X_tr_df,
            pos_tr,
            sample_weight=w_tr,
            eval_set=[(X_ev_df, pos_ev)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        m_lgb_clf.fit(X_tr_df, pos_tr, sample_weight=w_tr)
    p_lgb_pos = m_lgb_clf.predict_proba(X_ev_df)[:, 1]
    del m_lgb_clf
    gc.collect()

    m_lgb_pos = lgb.LGBMRegressor(
        n_estimators=1000 if not has_ev else 1200,
        learning_rate=0.04,
        num_leaves=95,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED + 1,
        n_jobs=-1,
        verbose=-1,
    )
    if has_ev:
        m_lgb_pos.fit(
            X_tr_df.iloc[mask_pos_tr],
            z_tr[mask_pos_tr],
            sample_weight=w_tr[mask_pos_tr],
            eval_set=[(X_ev_df.iloc[mask_pos_ev], z_ev[mask_pos_ev])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        m_lgb_pos.fit(
            X_tr_df.iloc[mask_pos_tr],
            z_tr[mask_pos_tr],
            sample_weight=w_tr[mask_pos_tr],
        )
    p_lgb_pos_z = np.clip(m_lgb_pos.predict(X_ev_df), 0.0, None)
    preds["pred_v05_lgb_hur"] = np.expm1(p_lgb_pos * p_lgb_pos_z)
    del m_lgb_pos
    gc.collect()

    # 5. CatBoost-GPU Direct
    tr_pool = Pool(X_tr_df, label=z_tr, weight=w_tr, cat_features=cat_names)
    ev_pool = Pool(X_ev_df, label=z_ev, cat_features=cat_names) if has_ev else Pool(X_ev_df, cat_features=cat_names)
    m_cat = CatBoostRegressor(
        iterations=1000 if not has_ev else 1200,
        learning_rate=0.05,
        depth=7,
        l2_leaf_reg=5.0,
        max_ctr_complexity=1,
        random_seed=SEED,
        task_type="GPU",
        verbose=False,
    )
    if has_ev:
        m_cat.fit(tr_pool, eval_set=ev_pool, early_stopping_rounds=60, verbose=False)
    else:
        m_cat.fit(tr_pool, verbose=False)
    p_cat_z = np.clip(m_cat.predict(ev_pool), 0.0, None)
    preds["pred_v05_cat_dir"] = np.expm1(p_cat_z)
    del m_cat, tr_pool, ev_pool
    gc.collect()

    return preds


def main() -> None:
    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngine(tables, repair_promo_anomaly=True)
    num_names, cat_names = eng.get_feature_names()
    print(f"CausalPanelEngine ready | repaired={eng.repaired_dates} | n_num={len(num_names)}, n_cat={len(cat_names)}", flush=True)

    folds = get_rolling_cv_folds(n_folds=4)
    oof_rows = []

    for fold in folds:
        ft0 = time.time()
        pref = eng.build_causal_prefix_tables(mask_after_date=fold.train_end)
        val_start_idx = eng.date_to_idx[fold.val_start]
        train_end_idx = eng.date_to_idx[fold.train_end]
        val_origin_t0 = np.array([val_start_idx - 1], dtype=np.int32)

        origins = build_origin_schedule(eng, train_end_idx)
        X_num_tr, c_tr, y_tr, w_tr = extract_dataset(eng, pref, origins, train_end_idx)
        X_tr_df = build_feature_df(X_num_tr, c_tr, num_names, cat_names)
        del X_num_tr, c_tr
        gc.collect()

        X_va_num, c_va, _, meta_va = eng.extract_origin_horizon_batch(pref, val_origin_t0, is_training=False)
        X_ev_df = build_feature_df(X_va_num, c_va, num_names, cat_names)
        y_va = eng.raw_sales[meta_va["t_idx"], meta_va["store_idx"], meta_va["family_idx"]]
        del X_va_num, c_va, pref
        gc.collect()

        preds = fit_predict_suite(X_tr_df, y_tr, w_tr, X_ev_df, cat_names, y_ev=y_va)
        del X_tr_df, X_ev_df, y_tr, w_tr
        gc.collect()

        fold_df = pd.DataFrame(
            {
                "id": meta_va["id"],
                "fold": fold.fold,
                "horizon": meta_va["horizon"],
                "store_idx": meta_va["store_idx"],
                "family_idx": meta_va["family_idx"],
                "sales": y_va,
                **preds,
            }
        )
        mean_log = np.mean([np.log1p(preds[k]) for k in preds], axis=0)
        fold_df["pred_v05_mean"] = np.expm1(mean_log)
        oof_rows.append(fold_df)

        scores_str = " | ".join(f"{k.replace('pred_v05_', '')}={rmsle(y_va, v):.5f}" for k, v in preds.items())
        print(
            f"Fold {fold.fold} ({fold.val_start}..{fold.val_end}) | {scores_str} | "
            f"mean={rmsle(y_va, fold_df['pred_v05_mean'].to_numpy()):.5f} | {time.time()-ft0:.1f}s",
            flush=True,
        )

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v0.5 4-Fold OOF Summary ===", flush=True)
    for col in [c for c in oof_df.columns if c.startswith("pred_v05_")]:
        print(f"  {col}: {rmsle(y_all, oof_df[col].to_numpy()):.5f}", flush=True)

    oof_path = DATA_PROCESSED_DIR / "oof_v05_panel_gbdt.parquet"
    oof_df.to_parquet(oof_path, index=False)
    print(f"Saved OOF -> {oof_path}", flush=True)

    # Full test training (train_end = 2017-08-15, test_origin = 2017-08-15)
    tt0 = time.time()
    last_train_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)
    test_origins = build_origin_schedule(eng, last_train_idx)
    X_num_tr, c_tr, y_tr, w_tr = extract_dataset(eng, pref_full, test_origins, last_train_idx)
    X_tr_df = build_feature_df(X_num_tr, c_tr, num_names, cat_names)
    del X_num_tr, c_tr
    gc.collect()

    test_origin_t0 = np.array([last_train_idx], dtype=np.int32)
    X_te_num, c_te, _, meta_te = eng.extract_origin_horizon_batch(pref_full, test_origin_t0, is_training=False)
    X_te_df = build_feature_df(X_te_num, c_te, num_names, cat_names)
    del X_te_num, c_te, pref_full
    gc.collect()

    test_preds = fit_predict_suite(X_tr_df, y_tr, w_tr, X_te_df, cat_names, y_ev=None)
    test_df = pd.DataFrame(
        {
            "id": meta_te["id"],
            "horizon": meta_te["horizon"],
            "store_idx": meta_te["store_idx"],
            "family_idx": meta_te["family_idx"],
            **test_preds,
        }
    )
    test_df["pred_v05_mean"] = np.expm1(np.mean([np.log1p(test_preds[k]) for k in test_preds], axis=0))
    test_path = DATA_PROCESSED_DIR / "test_v05_panel_gbdt.parquet"
    test_df.to_parquet(test_path, index=False)
    print(f"Saved Test -> {test_path} ({time.time()-tt0:.1f}s) | Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
