"""Stage 9 (v0.9): CausalPanelEngineV2 Residual + Hurdle + Direct GBDT Suite (GPU-first, low-RAM).

Key breakthroughs over v0.8:
  1. Uses CausalPanelEngineV2 (163 numeric + 6 cat = 169 strictly leak-free features):
     adds rolling std, weekday std, EWMs (3/7/14/28/60d), Croston intermittent features,
     exact short lags (0..6, 13), LOO peer hierarchy (cluster/type/city x family),
     90d promo-bin conditional lift, promo_share_store / promo_rel_family / promo_vs_fut,
     is_last_wed clearance indicator, holiday_lead2, hol distances, and days_to_sept1.
  2. Residual learning (`target = log1p(y) - base_z`) anchored at current-level `base_z`
     (0.50*dow_m4 + 0.30*ewm7 + 0.20*ewm28) so trees extrapolate cleanly on 2017 regime
     shifts (e.g. SCHOOL AND OFFICE SUPPLIES Stores 45/47) instead of collapsing to 2016 caps.
  3. Trains BOTH Dense-YoY (half_life=365d) and Recent-Dense (last 75d stride=1, half_life=180d)
     XGBoost-GPU + CatBoost-GPU models via low-RAM QuantileDMatrix with CV-aligned test iters.
  4. Also exports compact `data/processed/panel_tensors_v09.npz` for `train_neural_v09.py`.

Outputs:
  - data/processed/panel_tensors_v09.npz
  - data/processed/oof_gbdt_v09.parquet
  - data/processed/test_gbdt_v09.parquet
  - reports/gbdt_v09_meta.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.panel_features import N_PROMO_BINS
from src.panel_features_v2 import CausalPanelEngineV2


def _log_mean_expm1(preds: list[np.ndarray]) -> np.ndarray:
    stack = np.stack([np.log1p(np.clip(p, 0.0, None)) for p in preds], axis=0)
    return np.expm1(stack.mean(axis=0)).astype(np.float32)


def _mean_arr(preds: list[np.ndarray]) -> np.ndarray:
    return np.mean(preds, axis=0).astype(np.float32)


def _aligned_iters(iters_list: list[int], fallback: int, lo: int = 180, hi: int = 1600, scale: float = 1.10) -> int:
    if not iters_list:
        return fallback
    return int(np.clip(round(float(np.mean(iters_list)) * scale), lo, hi))


def build_yoy_origins_compact(cutoff_idx: int) -> np.ndarray:
    """~86 origins (~2.35M rows) covering YoY2, YoY1, background, and dense recent 105d."""
    last_origin = cutoff_idx - 16
    yoy2 = np.arange(max(365, cutoff_idx - 755), max(365, cutoff_idx - 705), 4, dtype=np.int32)
    yoy1 = np.arange(max(365, cutoff_idx - 390), max(365, cutoff_idx - 340), 2, dtype=np.int32)
    bg = np.arange(max(365, cutoff_idx - 700), max(365, cutoff_idx - 105), 28, dtype=np.int32)
    rec = np.arange(max(365, cutoff_idx - 105), last_origin + 1, 3, dtype=np.int32)
    origins = np.unique(np.concatenate([yoy2, yoy1, bg, rec]))
    return origins[origins <= last_origin]


def build_recent_origins_compact(cutoff_idx: int) -> np.ndarray:
    """~86 origins heavily focused on recent 80d (stride=1) to adapt to 2017 regime shifts."""
    last_origin = cutoff_idx - 16
    bg = np.arange(max(365, cutoff_idx - 730), max(365, cutoff_idx - 90), 30, dtype=np.int32)
    rec = np.arange(max(365, cutoff_idx - 90), last_origin + 1, 1, dtype=np.int32)
    origins = np.unique(np.concatenate([bg, rec]))
    return origins[origins <= last_origin]


def extract_matrix(
    eng: CausalPanelEngineV2,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    ref_idx: int,
    half_life_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(X_mat float32 [N, n_num+n_cat], y, w, base_z, n_num)` in compact RAM."""
    Xp, cp, yp, tp, bp = [], [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(pref, origins[i : i + 8], is_training=True)
        Xp.append(Xb)
        cp.append(cb.astype(np.float32))
        yp.append(yb)
        tp.append(mb["t_idx"])
        bp.append(mb["base_z"])

    X_num = np.concatenate(Xp, axis=0)
    cats_f = np.concatenate(cp, axis=0)
    del Xp, cp
    X_mat = np.concatenate([X_num, cats_f], axis=1)
    del X_num, cats_f
    y = np.concatenate(yp, axis=0)
    t_idx = np.concatenate(tp, axis=0)
    base_z = np.concatenate(bp, axis=0)
    del yp, tp, bp
    gc.collect()

    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / half_life_days).astype(np.float32)
    return X_mat, y, w, base_z


def export_v09_npz(eng: CausalPanelEngineV2, folds: list) -> None:
    train_end_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)
    store_meta = np.stack(
        [eng.store_type_codes, eng.store_state_codes, eng.store_city_codes, eng.store_cluster_codes],
        axis=1,
    ).astype(np.int32)
    out_path = DATA_PROCESSED_DIR / "panel_tensors_v09.npz"
    np.savez_compressed(
        out_path,
        raw_sales=eng.raw_sales.astype(np.float32),
        valid_store=pref_full["valid_store"].astype(np.bool_),
        first_open_idx=pref_full["first_open_idx"].astype(np.int32),
        is_quake_acute=eng.is_quake_acute.astype(np.bool_),
        promos=eng.promos.astype(np.float32),
        promo_log=eng.promo_log.astype(np.float32),
        promo_ma7=eng.promo_ma7.astype(np.float32),
        promo_ma28=eng.promo_ma28.astype(np.float32),
        promo_rmean90=eng.promo_rmean90.astype(np.float32),
        promo_rstd90=eng.promo_rstd90.astype(np.float32),
        promo_diff1=eng.promo_diff1.astype(np.float32),
        promo_store_sum=eng.promo_store_sum.astype(np.float32),
        promo_fam_mean=eng.promo_fam_mean.astype(np.float32),
        promo_bins=eng.promo_bins.astype(np.int8),
        n_promo_bins=np.int32(N_PROMO_BINS),
        raw_tx=eng.raw_tx.astype(np.float32),
        tx_present=eng.tx_present.astype(np.bool_),
        exog_day=eng.exog_day.astype(np.float32),
        exog_day_names=np.array(eng.exog_day_names),
        hol_store=eng.hol_store.astype(np.float32),
        hol_names=np.array(eng.hol_names),
        store_meta=store_meta,
        train_id_grid=eng.train_id_grid.astype(np.int64),
        test_id_grid=eng.test_id_grid.astype(np.int64),
        train_end_idx=np.int32(train_end_idx),
        fold_ids=np.array([f.fold for f in folds], dtype=np.int32),
        fold_train_ends=np.array([eng.date_to_idx[f.train_end] for f in folds], dtype=np.int32),
        fold_val_starts=np.array([eng.date_to_idx[f.val_start] for f in folds], dtype=np.int32),
        fold_val_ends=np.array([eng.date_to_idx[f.val_end] for f in folds], dtype=np.int32),
    )
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | exog={eng.exog_day.shape[1]}, hol={eng.hol_store.shape[2]}", flush=True)


def fit_xgb_native(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray | None,
    ft: list[str],
    params: dict,
    seeds: tuple[int, ...],
    max_rounds: int,
    early_stop: int,
    is_clf: bool = False,
    X_es: np.ndarray | None = None,
    y_es: np.ndarray | None = None,
) -> tuple[list[np.ndarray], int]:
    """Low-RAM GPU XGBoost native training via QuantileDMatrix."""
    has_ev = y_ev is not None
    dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
    dpred = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
    if has_ev:
        if X_es is not None and y_es is not None:
            des = xgb.QuantileDMatrix(X_es, label=y_es, ref=dtr, enable_categorical=True, feature_types=ft)
        else:
            des = xgb.QuantileDMatrix(X_ev, label=y_ev, ref=dtr, enable_categorical=True, feature_types=ft)
    else:
        des = None
    preds, iters = [], []
    for s in seeds:
        p = dict(params)
        p["seed"] = s
        if has_ev:
            bst = xgb.train(
                p, dtr, num_boost_round=max_rounds,
                evals=[(des, "val")], early_stopping_rounds=early_stop, verbose_eval=False,
            )
            best_it = int(bst.best_iteration) + 1
            iters.append(best_it)
            preds.append(bst.predict(dpred, iteration_range=(0, best_it)))
        else:
            bst = xgb.train(p, dtr, num_boost_round=max_rounds, verbose_eval=False)
            preds.append(bst.predict(dpred))
        del bst
    del dtr, dpred, des
    gc.collect()
    return preds, (int(round(np.mean(iters))) if iters else max_rounds)


def build_cat_df(X_mat: np.ndarray, num_names: list[str], cat_names: list[str]) -> pd.DataFrame:
    n_num = len(num_names)
    df = pd.DataFrame(X_mat[:, :n_num], columns=num_names)
    for j, cname in enumerate(cat_names):
        df[cname] = X_mat[:, n_num + j].astype(np.int32)
    return df


def fit_yoy_block(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, base_tr: np.ndarray,
    X_ev: np.ndarray, y_ev: np.ndarray | None, base_ev: np.ndarray,
    num_names: list[str], cat_names: list[str],
    fixed_iters: dict[str, int] | None = None,
    xgb_seeds: tuple[int, ...] = (42, 2024, 2026),
    cat_seeds: tuple[int, ...] = (42, 2024),
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    has_ev = y_ev is not None
    z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
    r_tr = (z_tr - base_tr).astype(np.float32)
    pos_tr = (y_tr > 0).astype(np.float32)
    mp_tr = y_tr > 0

    z_ev = np.log1p(np.clip(y_ev, 0.0, None)).astype(np.float32) if has_ev else None
    r_ev = (z_ev - base_ev).astype(np.float32) if has_ev else None
    pos_ev = (y_ev > 0).astype(np.float32) if has_ev else None
    mp_ev = (y_ev > 0) if has_ev else None

    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)
    fi = fixed_iters or {}
    preds: dict[str, np.ndarray] = {}
    bi: dict[str, int] = {}

    xgb_reg_base = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.03, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    xgb_clf_base = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0,
    }

    # 1. XGB-GPU Residual (z - base_z)
    p_r, it = fit_xgb_native(
        X_tr, r_tr, w_tr, X_ev, r_ev, ft, xgb_reg_base, xgb_seeds,
        max_rounds=1400 if has_ev else fi.get("xgb_res", 400), early_stop=60,
    )
    preds["pred_v09_xgb_res"] = np.expm1(np.clip(base_ev + _mean_arr(p_r), 0.0, None)).astype(np.float32)
    bi["xgb_res"] = it
    print(f"    xgb_res (3s) | it={it}", flush=True)

    # 2. XGB-GPU Direct (v2 features)
    p_d, it = fit_xgb_native(
        X_tr, z_tr, w_tr, X_ev, z_ev, ft, xgb_reg_base, xgb_seeds,
        max_rounds=1400 if has_ev else fi.get("xgb_dir", 400), early_stop=60,
    )
    preds["pred_v09_xgb_dir_v2"] = np.expm1(np.clip(_mean_arr(p_d), 0.0, None)).astype(np.float32)
    bi["xgb_dir"] = it
    print(f"    xgb_dir_v2 (3s) | it={it}", flush=True)

    # 3. XGB-GPU Hurdle (v2 features)
    p_c, it_c = fit_xgb_native(
        X_tr, pos_tr, w_tr, X_ev, pos_ev, ft, xgb_clf_base, xgb_seeds,
        max_rounds=900 if has_ev else fi.get("xgb_clf", 300), early_stop=55, is_clf=True,
    )
    p_m, it_m = fit_xgb_native(
        X_tr[mp_tr], z_tr[mp_tr], w_tr[mp_tr], X_ev, (z_ev if has_ev else None), ft, xgb_reg_base,
        tuple(s + 100 for s in xgb_seeds),
        max_rounds=1400 if has_ev else fi.get("xgb_pos", 400), early_stop=60,
        X_es=(X_ev[mp_ev] if has_ev else None),
        y_es=(z_ev[mp_ev] if has_ev else None),
    )
    preds["pred_v09_xgb_hur_v2"] = np.expm1(np.clip(_mean_arr(p_c) * np.clip(_mean_arr(p_m), 0.0, None), 0.0, None)).astype(np.float32)
    bi["xgb_clf"] = it_c
    bi["xgb_pos"] = it_m
    print(f"    xgb_hur_v2 (3s) | it=({it_c}, {it_m})", flush=True)

    # 4. CatBoost-GPU Residual (z - base_z)
    X_tr_df = build_cat_df(X_tr, num_names, cat_names)
    X_ev_df = build_cat_df(X_ev, num_names, cat_names)
    ev_r_pool = Pool(X_ev_df, label=r_ev, cat_features=cat_names) if has_ev else Pool(X_ev_df, cat_features=cat_names)
    tr_r_pool = Pool(X_tr_df, label=r_tr, weight=w_tr, cat_features=cat_names)
    c_preds, c_its = [], []
    n_cr = 1500 if has_ev else fi.get("cat_res", 900)
    for s in cat_seeds:
        m = CatBoostRegressor(
            iterations=n_cr, learning_rate=0.045, depth=8, l2_leaf_reg=7.0,
            max_ctr_complexity=1, random_seed=s + 50, task_type="GPU", verbose=False,
        )
        if has_ev:
            m.fit(tr_r_pool, eval_set=ev_r_pool, early_stopping_rounds=70, verbose=False)
            c_its.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_r_pool, verbose=False)
        c_preds.append(m.predict(ev_r_pool))
        del m
    preds["pred_v09_cat_res"] = np.expm1(np.clip(base_ev + _mean_arr(c_preds), 0.0, None)).astype(np.float32)
    bi["cat_res"] = int(round(np.mean(c_its))) if c_its else n_cr
    del tr_r_pool, ev_r_pool
    gc.collect()
    print(f"    cat_res (2s) | it={bi['cat_res']}", flush=True)

    # 5. CatBoost-GPU Residual-Hurdle (P(y>0) * (base_z + delta_pos))
    tr_c_pool = Pool(X_tr_df, label=pos_tr, weight=w_tr, cat_features=cat_names)
    ev_c_pool = Pool(X_ev_df, label=pos_ev, cat_features=cat_names) if has_ev else Pool(X_ev_df, cat_features=cat_names)
    n_cc = 1000 if has_ev else fi.get("cat_clf", 500)
    cp_list, cc_its = [], []
    for s in cat_seeds:
        m = CatBoostClassifier(
            iterations=n_cc, learning_rate=0.05, depth=7, l2_leaf_reg=6.0,
            max_ctr_complexity=1, random_seed=s + 51, task_type="GPU", eval_metric="Logloss", verbose=False,
        )
        if has_ev:
            m.fit(tr_c_pool, eval_set=ev_c_pool, early_stopping_rounds=60, verbose=False)
            cc_its.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_c_pool, verbose=False)
        cp_list.append(m.predict_proba(ev_c_pool)[:, 1])
        del m
    p_cat_pos = _mean_arr(cp_list)
    bi["cat_clf"] = int(round(np.mean(cc_its))) if cc_its else n_cc
    del tr_c_pool, ev_c_pool
    gc.collect()

    tr_p_pool = Pool(X_tr_df.iloc[mp_tr], label=z_tr[mp_tr], weight=w_tr[mp_tr], cat_features=cat_names)
    ev_p_pool = Pool(X_ev_df.iloc[mp_ev], label=z_ev[mp_ev], cat_features=cat_names) if has_ev else None
    ev_all_pool = Pool(X_ev_df, cat_features=cat_names)
    n_cp = 1500 if has_ev else fi.get("cat_pos", 1000)
    pm_list, cp_its = [], []
    for s in cat_seeds:
        m = CatBoostRegressor(
            iterations=n_cp, learning_rate=0.045, depth=8, l2_leaf_reg=7.0,
            max_ctr_complexity=1, random_seed=s + 52, task_type="GPU", verbose=False,
        )
        if has_ev:
            m.fit(tr_p_pool, eval_set=ev_p_pool, early_stopping_rounds=70, verbose=False)
            cp_its.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_p_pool, verbose=False)
        pm_list.append(np.clip(m.predict(ev_all_pool), 0.0, None))
        del m
    preds["pred_v09_cat_hur_v2"] = np.expm1(np.clip(p_cat_pos * _mean_arr(pm_list), 0.0, None)).astype(np.float32)
    bi["cat_pos"] = int(round(np.mean(cp_its))) if cp_its else n_cp
    del tr_p_pool, ev_p_pool, ev_all_pool, X_tr_df, X_ev_df
    gc.collect()
    print(f"    cat_hur_v2 (2s) | it=({bi['cat_clf']}, {bi['cat_pos']})", flush=True)

    return preds, bi


def fit_recent_block(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, base_tr: np.ndarray,
    X_ev: np.ndarray, y_ev: np.ndarray | None, base_ev: np.ndarray,
    num_names: list[str], cat_names: list[str],
    fixed_iters: dict[str, int] | None = None,
    xgb_seeds: tuple[int, ...] = (42, 2024, 2026),
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    has_ev = y_ev is not None
    z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
    r_tr = (z_tr - base_tr).astype(np.float32)
    z_ev = np.log1p(np.clip(y_ev, 0.0, None)).astype(np.float32) if has_ev else None
    r_ev = (z_ev - base_ev).astype(np.float32) if has_ev else None
    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)
    fi = fixed_iters or {}

    params = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.03, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    p_r, it = fit_xgb_native(
        X_tr, r_tr, w_tr, X_ev, r_ev, ft, params, xgb_seeds,
        max_rounds=1400 if has_ev else fi.get("xgb_res_rec", 400), early_stop=60,
    )
    print(f"    xgb_res_rec (3s, stride=1 recent 90d) | it={it}", flush=True)
    return {"pred_v09_xgb_res_rec": np.expm1(np.clip(base_ev + _mean_arr(p_r), 0.0, None)).astype(np.float32)}, {"xgb_res_rec": it}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v0.9 CausalPanelEngineV2 Residual+Hurdle GBDT Suite.")
    parser.add_argument("--skip-npz", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngineV2(tables, repair_promo_anomaly=True)
    num_names, cat_names = eng.get_feature_names()
    folds = get_rolling_cv_folds(n_folds=4)
    print(f"CausalPanelEngineV2 ready | repaired={eng.repaired_dates} | n_num={len(num_names)}, n_cat={len(cat_names)}", flush=True)

    if not args.skip_npz:
        export_v09_npz(eng, folds)

    oof_rows = []
    fold_iters: dict[str, list[int]] = {}

    for fold in folds:
        ft0 = time.time()
        print(f"\n--- Fold {fold.fold} ({fold.val_start}..{fold.val_end}) ---", flush=True)
        pref = eng.build_causal_prefix_tables(mask_after_date=fold.train_end)
        val_start_idx = eng.date_to_idx[fold.val_start]
        train_end_idx = eng.date_to_idx[fold.train_end]
        val_origin_t0 = np.array([val_start_idx - 1], dtype=np.int32)

        X_va_num, c_va, _, meta_va = eng.extract_origin_horizon_batch(pref, val_origin_t0, is_training=False)
        X_ev = np.concatenate([X_va_num, c_va.astype(np.float32)], axis=1)
        y_va = eng.raw_sales[meta_va["t_idx"], meta_va["store_idx"], meta_va["family_idx"]]
        base_ev = meta_va["base_z"]
        del X_va_num, c_va

        # Block A: Compact Dense-YoY (half_life=365d)
        o_yoy = build_yoy_origins_compact(train_end_idx)
        X_tr, y_tr, w_tr, base_tr = extract_matrix(eng, pref, o_yoy, train_end_idx, 365.0)
        print(f"  [YoY] origins={len(o_yoy)} | rows={len(X_tr):,} | feats={X_tr.shape[1]}", flush=True)
        preds_a, bi_a = fit_yoy_block(X_tr, y_tr, w_tr, base_tr, X_ev, y_va, base_ev, num_names, cat_names)
        del X_tr, y_tr, w_tr, base_tr
        gc.collect()

        # Block B: Recent-Dense stride=1 (half_life=180d) — regime-shift specialist!
        o_rec = build_recent_origins_compact(train_end_idx)
        X_tr_r, y_tr_r, w_tr_r, base_tr_r = extract_matrix(eng, pref, o_rec, train_end_idx, 180.0)
        print(f"  [Rec] origins={len(o_rec)} | rows={len(X_tr_r):,}", flush=True)
        preds_b, bi_b = fit_recent_block(X_tr_r, y_tr_r, w_tr_r, base_tr_r, X_ev, y_va, base_ev, num_names, cat_names)
        del X_tr_r, y_tr_r, w_tr_r, base_tr_r, X_ev, pref
        gc.collect()

        preds = {**preds_a, **preds_b}
        for k, v in {**bi_a, **bi_b}.items():
            fold_iters.setdefault(k, []).append(v)

        fold_df = pd.DataFrame({
            "id": meta_va["id"], "fold": fold.fold, "sales": y_va, "base_z": base_ev, **preds,
        })
        oof_rows.append(fold_df)
        s_str = " | ".join(f"{k.replace('pred_v09_','')}={rmsle(y_va, v):.5f}" for k, v in preds.items())
        print(f"Fold {fold.fold} DONE ({time.time()-ft0:.1f}s) | {s_str}", flush=True)

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v0.9 CausalPanelEngineV2 GBDT 4-Fold OOF Summary ===", flush=True)
    for c in [c for c in oof_df.columns if c.startswith("pred_v09_")]:
        z_b = float((np.log1p(np.clip(oof_df[c], 0, None)) - np.log1p(np.clip(y_all, 0, None))).mean())
        print(f"  {c:24s}: {rmsle(y_all, oof_df[c].to_numpy()):.5f} | bias={z_b:+.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / "oof_gbdt_v09.parquet"
    oof_df.to_parquet(oof_out, index=False)
    print(f"Saved OOF -> {oof_out}", flush=True)

    # Full test with CV-aligned iterations
    aligned_iters = {k: _aligned_iters(v, fallback=400) for k, v in fold_iters.items()}
    print(f"\nAligned full-test iters (1.10x CV mean): {aligned_iters}", flush=True)
    tt0 = time.time()
    last_train_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)

    X_te_num, c_te, _, meta_te = eng.extract_origin_horizon_batch(
        pref_full, np.array([last_train_idx], dtype=np.int32), is_training=False
    )
    X_te = np.concatenate([X_te_num, c_te.astype(np.float32)], axis=1)
    base_te = meta_te["base_z"]
    del X_te_num, c_te

    o_yoy_te = build_yoy_origins_compact(last_train_idx)
    X_tr, y_tr, w_tr, base_tr = extract_matrix(eng, pref_full, o_yoy_te, last_train_idx, 365.0)
    te_a, _ = fit_yoy_block(X_tr, y_tr, w_tr, base_tr, X_te, None, base_te, num_names, cat_names, fixed_iters=aligned_iters)
    del X_tr, y_tr, w_tr, base_tr
    gc.collect()

    o_rec_te = build_recent_origins_compact(last_train_idx)
    X_tr_r, y_tr_r, w_tr_r, base_tr_r = extract_matrix(eng, pref_full, o_rec_te, last_train_idx, 180.0)
    te_b, _ = fit_recent_block(X_tr_r, y_tr_r, w_tr_r, base_tr_r, X_te, None, base_te, num_names, cat_names, fixed_iters=aligned_iters)
    del X_tr_r, y_tr_r, w_tr_r, base_tr_r, X_te, pref_full
    gc.collect()

    test_df = pd.DataFrame({"id": meta_te["id"], "base_z": base_te, **te_a, **te_b})
    te_out = DATA_PROCESSED_DIR / "test_gbdt_v09.parquet"
    test_df.to_parquet(te_out, index=False)
    (REPORTS_DIR / "gbdt_v09_meta.json").write_text(
        json.dumps({"fold_iters": fold_iters, "aligned_iters": aligned_iters}, indent=2), encoding="utf-8"
    )
    print(f"Saved Test -> {te_out} ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
