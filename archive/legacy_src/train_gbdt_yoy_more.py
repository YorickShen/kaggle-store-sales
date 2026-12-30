"""Stage 8 (v0.8): Dense-YoY Multi-Family GBDT Suite (3-seed XGB, 2-seed LGB Direct/Hurdle/Tweedie, 2-seed Cat Direct/Hurdle).

Expands the high-impact Dense-YoY origin schedule (previously XGBoost-only, contributing 34.3%
of the v0.7 ensemble) to LightGBM (including a raw-space Tweedie objective for zero-inflated
retail sales) and CatBoost-GPU, adds multi-seed bagging, and aligns full-test iteration counts
to 1.10x the mean CV early-stopped best_iteration.

Outputs (non-destructive, preserves baseline oof_gbdt*.parquet):
  - data/processed/oof_gbdt_yoy_v08.parquet
  - data/processed/test_gbdt_yoy_v08.parquet
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.panel_features import CausalPanelEngine
from src.train_gbdt_yoy import build_feature_df, build_yoy_origin_schedule, extract_dataset


def _log_mean_expm1(preds: list[np.ndarray]) -> np.ndarray:
    stack = np.stack([np.log1p(np.clip(p, 0.0, None)) for p in preds], axis=0)
    return np.expm1(stack.mean(axis=0)).astype(np.float32)


def _mean_raw(preds: list[np.ndarray]) -> np.ndarray:
    return np.mean([np.clip(p, 0.0, None) for p in preds], axis=0).astype(np.float32)


def _lgb_rmsle_metric(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
    yt = np.clip(y_true, 0.0, None)
    yp = np.clip(y_pred, 0.0, None)
    val = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))
    return "rmsle", val, False


def _aligned_iters(iters_list: list[int], fallback: int, lo: int = 200, hi: int = 1600, scale: float = 1.10) -> int:
    if not iters_list:
        return fallback
    return int(np.clip(round(float(np.mean(iters_list)) * scale), lo, hi))


def fit_predict_v08_suite(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev_df: pd.DataFrame,
    cat_names: list[str],
    y_ev: np.ndarray | None = None,
    xgb_seeds: tuple[int, ...] = (42, 2024, 2026),
    lgb_seeds: tuple[int, ...] = (42, 2024),
    cat_seeds: tuple[int, ...] = (42, 2024),
    fixed_iters: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Train Dense-YoY XGB (3s), LGB Direct/Hurdle/Tweedie (2s), and CatBoost-GPU Direct/Hurdle (2s)."""
    z_tr = np.log1p(np.clip(y_tr, 0.0, None))
    pos_tr = (y_tr > 0).astype(np.float32)
    mask_pos_tr = y_tr > 0

    has_ev = y_ev is not None
    z_ev = np.log1p(np.clip(y_ev, 0.0, None)) if has_ev else None
    pos_ev = (y_ev > 0).astype(np.float32) if has_ev else None
    mask_pos_ev = (y_ev > 0) if has_ev else None

    fi = fixed_iters or {}
    preds: dict[str, np.ndarray] = {}
    best_iters: dict[str, int] = {}

    # --- 1. XGBoost-GPU Dense-YoY Direct (3 seeds) ---
    n_xgb_dir = 1400 if has_ev else fi.get("xgb_dir", 1000)
    seed_p, iters = [], []
    for s in xgb_seeds:
        m = xgb.XGBRegressor(
            n_estimators=n_xgb_dir,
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
            random_state=s + 10,
            early_stopping_rounds=55 if has_ev else None,
            eval_metric="rmse",
        )
        if has_ev:
            m.fit(X_tr_df, z_tr, sample_weight=w_tr, eval_set=[(X_ev_df, z_ev)], verbose=False)
            iters.append(int(m.best_iteration) + 1)
        else:
            m.fit(X_tr_df, z_tr, sample_weight=w_tr, verbose=False)
        seed_p.append(np.expm1(np.clip(m.predict(X_ev_df), 0.0, None)))
        del m
        gc.collect()
    preds["pred_v08_xgb_yoy_dir"] = _log_mean_expm1(seed_p)
    if has_ev:
        best_iters["xgb_dir"] = int(round(np.mean(iters)))
    print(f"    xgb_yoy_dir ({len(xgb_seeds)}s) done | best_it={best_iters.get('xgb_dir', n_xgb_dir)}", flush=True)

    # --- 2. XGBoost-GPU Dense-YoY Hurdle (3 seeds) ---
    n_xgb_clf = 800 if has_ev else fi.get("xgb_clf", 650)
    n_xgb_pos = 1400 if has_ev else fi.get("xgb_pos", 1000)
    p_clf_list, it_clf = [], []
    for s in xgb_seeds:
        m = xgb.XGBClassifier(
            n_estimators=n_xgb_clf,
            learning_rate=0.04,
            max_depth=7,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.75,
            tree_method="hist",
            device="cuda",
            enable_categorical=True,
            random_state=s + 11,
            early_stopping_rounds=50 if has_ev else None,
            eval_metric="logloss",
        )
        if has_ev:
            m.fit(X_tr_df, pos_tr, sample_weight=w_tr, eval_set=[(X_ev_df, pos_ev)], verbose=False)
            it_clf.append(int(m.best_iteration) + 1)
        else:
            m.fit(X_tr_df, pos_tr, sample_weight=w_tr, verbose=False)
        p_clf_list.append(m.predict_proba(X_ev_df)[:, 1])
        del m
        gc.collect()
    p_xgb_pos = _mean_raw(p_clf_list)

    p_mag_list, it_pos = [], []
    X_tr_pos = X_tr_df.iloc[mask_pos_tr]
    z_tr_pos = z_tr[mask_pos_tr]
    w_tr_pos = w_tr[mask_pos_tr]
    X_ev_pos = X_ev_df.iloc[mask_pos_ev] if has_ev else None
    z_ev_pos = z_ev[mask_pos_ev] if has_ev else None
    for s in xgb_seeds:
        m = xgb.XGBRegressor(
            n_estimators=n_xgb_pos,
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
            random_state=s + 12,
            early_stopping_rounds=55 if has_ev else None,
            eval_metric="rmse",
        )
        if has_ev:
            m.fit(X_tr_pos, z_tr_pos, sample_weight=w_tr_pos, eval_set=[(X_ev_pos, z_ev_pos)], verbose=False)
            it_pos.append(int(m.best_iteration) + 1)
        else:
            m.fit(X_tr_pos, z_tr_pos, sample_weight=w_tr_pos, verbose=False)
        p_mag_list.append(np.clip(m.predict(X_ev_df), 0.0, None))
        del m
        gc.collect()
    preds["pred_v08_xgb_yoy_hur"] = np.expm1(p_xgb_pos * _mean_raw(p_mag_list)).astype(np.float32)
    if has_ev:
        best_iters["xgb_clf"] = int(round(np.mean(it_clf)))
        best_iters["xgb_pos"] = int(round(np.mean(it_pos)))
    print(
        f"    xgb_yoy_hur ({len(xgb_seeds)}s) done | best_it=({best_iters.get('xgb_clf', n_xgb_clf)}, {best_iters.get('xgb_pos', n_xgb_pos)})",
        flush=True,
    )

    # --- 3. LightGBM Dense-YoY Direct (2 seeds) ---
    n_lgb_dir = 1400 if has_ev else fi.get("lgb_dir", 1000)
    seed_p, iters = [], []
    for s in lgb_seeds:
        m = lgb.LGBMRegressor(
            n_estimators=n_lgb_dir,
            learning_rate=0.04,
            num_leaves=95,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=s + 20,
            n_jobs=-1,
            verbose=-1,
        )
        if has_ev:
            m.fit(
                X_tr_df,
                z_tr,
                sample_weight=w_tr,
                eval_set=[(X_ev_df, z_ev)],
                callbacks=[lgb.early_stopping(55, verbose=False)],
            )
            iters.append(int(m.best_iteration_))
        else:
            m.fit(X_tr_df, z_tr, sample_weight=w_tr)
        seed_p.append(np.expm1(np.clip(m.predict(X_ev_df), 0.0, None)))
        del m
        gc.collect()
    preds["pred_v08_lgb_yoy_dir"] = _log_mean_expm1(seed_p)
    if has_ev:
        best_iters["lgb_dir"] = int(round(np.mean(iters)))
    print(f"    lgb_yoy_dir ({len(lgb_seeds)}s) done | best_it={best_iters.get('lgb_dir', n_lgb_dir)}", flush=True)

    # --- 4. LightGBM Dense-YoY Hurdle (2 seeds) ---
    n_lgb_clf = 900 if has_ev else fi.get("lgb_clf", 650)
    n_lgb_pos = 1400 if has_ev else fi.get("lgb_pos", 1000)
    p_clf_list, it_clf = [], []
    for s in lgb_seeds:
        m = lgb.LGBMClassifier(
            n_estimators=n_lgb_clf,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            random_state=s + 21,
            n_jobs=-1,
            verbose=-1,
        )
        if has_ev:
            m.fit(
                X_tr_df,
                pos_tr,
                sample_weight=w_tr,
                eval_set=[(X_ev_df, pos_ev)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            it_clf.append(int(m.best_iteration_))
        else:
            m.fit(X_tr_df, pos_tr, sample_weight=w_tr)
        p_clf_list.append(m.predict_proba(X_ev_df)[:, 1])
        del m
        gc.collect()
    p_lgb_pos = _mean_raw(p_clf_list)

    p_mag_list, it_pos = [], []
    for s in lgb_seeds:
        m = lgb.LGBMRegressor(
            n_estimators=n_lgb_pos,
            learning_rate=0.04,
            num_leaves=95,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=s + 22,
            n_jobs=-1,
            verbose=-1,
        )
        if has_ev:
            m.fit(
                X_tr_pos,
                z_tr_pos,
                sample_weight=w_tr_pos,
                eval_set=[(X_ev_pos, z_ev_pos)],
                callbacks=[lgb.early_stopping(55, verbose=False)],
            )
            it_pos.append(int(m.best_iteration_))
        else:
            m.fit(X_tr_pos, z_tr_pos, sample_weight=w_tr_pos)
        p_mag_list.append(np.clip(m.predict(X_ev_df), 0.0, None))
        del m
        gc.collect()
    preds["pred_v08_lgb_yoy_hur"] = np.expm1(p_lgb_pos * _mean_raw(p_mag_list)).astype(np.float32)
    if has_ev:
        best_iters["lgb_clf"] = int(round(np.mean(it_clf)))
        best_iters["lgb_pos"] = int(round(np.mean(it_pos)))
    print(
        f"    lgb_yoy_hur ({len(lgb_seeds)}s) done | best_it=({best_iters.get('lgb_clf', n_lgb_clf)}, {best_iters.get('lgb_pos', n_lgb_pos)})",
        flush=True,
    )

    # --- 5. LightGBM Dense-YoY Tweedie (raw sales, p=1.5, 2 seeds) ---
    n_lgb_tw = 1400 if has_ev else fi.get("lgb_tw", 900)
    seed_p, iters = [], []
    for s in lgb_seeds:
        m = lgb.LGBMRegressor(
            objective="tweedie",
            metric="None",
            tweedie_variance_power=1.5,
            n_estimators=n_lgb_tw,
            learning_rate=0.035,
            num_leaves=95,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=10.0,
            random_state=s + 23,
            n_jobs=-1,
            verbose=-1,
        )
        if has_ev:
            m.fit(
                X_tr_df,
                np.clip(y_tr, 0.0, None),
                sample_weight=w_tr,
                eval_set=[(X_ev_df, np.clip(y_ev, 0.0, None))],
                eval_metric=_lgb_rmsle_metric,
                callbacks=[lgb.early_stopping(55, verbose=False)],
            )
            iters.append(int(m.best_iteration_))
        else:
            m.fit(X_tr_df, np.clip(y_tr, 0.0, None), sample_weight=w_tr)
        seed_p.append(np.clip(m.predict(X_ev_df), 0.0, None))
        del m
        gc.collect()
    preds["pred_v08_lgb_yoy_tweedie"] = _log_mean_expm1(seed_p)
    if has_ev:
        best_iters["lgb_tw"] = int(round(np.mean(iters)))
    print(f"    lgb_yoy_tweedie ({len(lgb_seeds)}s) done | best_it={best_iters.get('lgb_tw', n_lgb_tw)}", flush=True)

    del X_tr_pos, z_tr_pos, w_tr_pos, X_ev_pos, z_ev_pos
    gc.collect()

    # --- 6. CatBoost-GPU Dense-YoY Direct (2 seeds) ---
    n_cat_dir = 1600 if has_ev else fi.get("cat_dir", 1200)
    tr_pool = Pool(X_tr_df, label=z_tr, weight=w_tr, cat_features=cat_names)
    ev_pool = Pool(X_ev_df, label=z_ev, cat_features=cat_names) if has_ev else Pool(X_ev_df, cat_features=cat_names)
    seed_p, iters = [], []
    for s in cat_seeds:
        m = CatBoostRegressor(
            iterations=n_cat_dir,
            learning_rate=0.045,
            depth=8,
            l2_leaf_reg=6.0,
            max_ctr_complexity=1,
            random_seed=s + 30,
            task_type="GPU",
            verbose=False,
        )
        if has_ev:
            m.fit(tr_pool, eval_set=ev_pool, early_stopping_rounds=70, verbose=False)
            iters.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_pool, verbose=False)
        seed_p.append(np.expm1(np.clip(m.predict(ev_pool), 0.0, None)))
        del m
        gc.collect()
    preds["pred_v08_cat_yoy_dir"] = _log_mean_expm1(seed_p)
    if has_ev:
        best_iters["cat_dir"] = int(round(np.mean(iters)))
    del tr_pool, ev_pool
    gc.collect()
    print(f"    cat_yoy_dir ({len(cat_seeds)}s) done | best_it={best_iters.get('cat_dir', n_cat_dir)}", flush=True)

    # --- 7. CatBoost-GPU Dense-YoY Hurdle (2 seeds) ---
    n_cat_clf = 1000 if has_ev else fi.get("cat_clf", 800)
    n_cat_pos = 1600 if has_ev else fi.get("cat_pos", 1200)
    tr_clf_pool = Pool(X_tr_df, label=pos_tr, weight=w_tr, cat_features=cat_names)
    ev_clf_pool = Pool(X_ev_df, label=pos_ev, cat_features=cat_names) if has_ev else Pool(X_ev_df, cat_features=cat_names)
    p_clf_list, it_clf = [], []
    for s in cat_seeds:
        m = CatBoostClassifier(
            iterations=n_cat_clf,
            learning_rate=0.05,
            depth=7,
            l2_leaf_reg=5.0,
            max_ctr_complexity=1,
            random_seed=s + 31,
            task_type="GPU",
            eval_metric="Logloss",
            verbose=False,
        )
        if has_ev:
            m.fit(tr_clf_pool, eval_set=ev_clf_pool, early_stopping_rounds=60, verbose=False)
            it_clf.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_clf_pool, verbose=False)
        p_clf_list.append(m.predict_proba(ev_clf_pool)[:, 1])
        del m
        gc.collect()
    p_cat_pos = _mean_raw(p_clf_list)
    del tr_clf_pool, ev_clf_pool
    gc.collect()

    tr_pos_pool = Pool(X_tr_df.iloc[mask_pos_tr], label=z_tr[mask_pos_tr], weight=w_tr[mask_pos_tr], cat_features=cat_names)
    ev_pos_pool = (
        Pool(X_ev_df.iloc[mask_pos_ev], label=z_ev[mask_pos_ev], cat_features=cat_names) if has_ev else None
    )
    ev_all_pool = Pool(X_ev_df, cat_features=cat_names)
    p_mag_list, it_pos = [], []
    for s in cat_seeds:
        m = CatBoostRegressor(
            iterations=n_cat_pos,
            learning_rate=0.045,
            depth=8,
            l2_leaf_reg=6.0,
            max_ctr_complexity=1,
            random_seed=s + 32,
            task_type="GPU",
            verbose=False,
        )
        if has_ev:
            m.fit(tr_pos_pool, eval_set=ev_pos_pool, early_stopping_rounds=70, verbose=False)
            it_pos.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_pos_pool, verbose=False)
        p_mag_list.append(np.clip(m.predict(ev_all_pool), 0.0, None))
        del m
        gc.collect()
    preds["pred_v08_cat_yoy_hur"] = np.expm1(p_cat_pos * _mean_raw(p_mag_list)).astype(np.float32)
    if has_ev:
        best_iters["cat_clf"] = int(round(np.mean(it_clf)))
        best_iters["cat_pos"] = int(round(np.mean(it_pos)))
    del tr_pos_pool, ev_pos_pool, ev_all_pool
    gc.collect()
    print(
        f"    cat_yoy_hur ({len(cat_seeds)}s) done | best_it=({best_iters.get('cat_clf', n_cat_clf)}, {best_iters.get('cat_pos', n_cat_pos)})",
        flush=True,
    )

    return preds, best_iters


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v0.8 Dense-YoY XGB/LGB(+Tweedie)/Cat suite.")
    parser.add_argument("--suffix", type=str, default="_v08")
    args = parser.parse_args()
    suf = args.suffix

    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngine(tables, repair_promo_anomaly=True)
    num_names, cat_names = eng.get_feature_names()
    print(
        f"CausalPanelEngine ready | repaired={eng.repaired_dates} | n_num={len(num_names)}, n_cat={len(cat_names)}",
        flush=True,
    )

    folds = get_rolling_cv_folds(n_folds=4)
    oof_rows = []
    fold_iters: dict[str, list[int]] = {}

    for fold in folds:
        ft0 = time.time()
        print(f"\n--- Fold {fold.fold} ({fold.val_start}..{fold.val_end}) ---", flush=True)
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

        print(f"  Dataset ready | origins={len(origins)} | rows={len(X_tr_df):,} | feats={X_tr_df.shape[1]}", flush=True)
        preds, bi = fit_predict_v08_suite(X_tr_df, y_tr, w_tr, X_ev_df, cat_names, y_ev=y_va)
        for k, v in bi.items():
            fold_iters.setdefault(k, []).append(v)

        del X_tr_df, X_ev_df, y_tr, w_tr
        gc.collect()

        fold_df = pd.DataFrame({"id": meta_va["id"], "fold": fold.fold, "sales": y_va, **preds})
        oof_rows.append(fold_df)

        scores_str = " | ".join(f"{k.replace('pred_v08_', '')}={rmsle(y_va, v):.5f}" for k, v in preds.items())
        print(f"Fold {fold.fold} DONE ({time.time()-ft0:.1f}s) | {scores_str}", flush=True)

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v0.8 Dense-YoY GBDT 4-Fold OOF Summary ===", flush=True)
    pred_cols = [c for c in oof_df.columns if c.startswith("pred_v08_")]
    for c in pred_cols:
        print(f"  {c:26s}: {rmsle(y_all, oof_df[c].to_numpy()):.5f}", flush=True)

    oof_out = DATA_PROCESSED_DIR / f"oof_gbdt_yoy{suf}.parquet"
    oof_df.to_parquet(oof_out, index=False)
    print(f"Saved OOF -> {oof_out}", flush=True)

    # Align full-test iterations to 1.10x mean CV best_iteration
    aligned_iters = {k: _aligned_iters(v, fallback=1000) for k, v in fold_iters.items()}
    print(f"\nAligned full-test iterations (1.10x CV mean): {aligned_iters}", flush=True)
    print(f"Raw CV fold best iterations: {fold_iters}", flush=True)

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

    print(f"  Full-test dataset ready | origins={len(origins_te)} | rows={len(X_tr_df):,}", flush=True)
    te_preds, _ = fit_predict_v08_suite(X_tr_df, y_tr, w_tr, X_te_df, cat_names, y_ev=None, fixed_iters=aligned_iters)
    test_df = pd.DataFrame({"id": meta_te["id"], **te_preds})
    te_out = DATA_PROCESSED_DIR / f"test_gbdt_yoy{suf}.parquet"
    test_df.to_parquet(te_out, index=False)

    meta_out = REPORTS_DIR / f"gbdt_yoy{suf}_meta.json"
    meta_out.write_text(
        json.dumps({"fold_iters": fold_iters, "aligned_iters": aligned_iters}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved Test -> {te_out} ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
