"""Stage 10c (v10): Multi-Horizon + Partial-Horizon + True Residual-Hurdle GBDT Suite (GPU-first, low-RAM).

Key breakthroughs over v0.8 & v0.9:
  1. Uses `CausalPanelEngineV3` (clean 2017-08-16 repair excluding 2017-08-30 clearance spike,
     long-weekend flags, empirical Sierra vs Costa dual school calendar, EWM acceleration,
     LOO cross-store same-family promo-bin lifts, and positive-only `base_pos_z` anchor).
  2. Partial-Horizon Origins (`o in [cutoff-15 .. cutoff-1]` strictly masked to `t_idx <= cutoff`):
     ALL models now learn from the freshest 15 days right up to `train_end` (zero leakage!).
  3. True Residual-Hurdle (`P(y>0) * clip(base_pos_z + delta_pos, 0)`): fixes the v0.9 comment bug
     and keeps low-volume zero calibration sharp while letting high-volume series extrapolate cleanly!
  4. Restores Multi-Horizon Buckets (`h=1..3`, `h=4..8`, `h=9..16`) across XGB-GPU, LightGBM, and
     CatBoost-GPU so short horizons split aggressively on fresh lags (`lag 1..7`) without competing
     with long horizons (`h=9..16`).
  5. CV-aligned full-test iterations (`1.10x` mean CV best_iteration).

Outputs (non-destructive):
  - data/processed/oof_gbdt_v10.parquet
  - data/processed/test_gbdt_v10.parquet
  - reports/gbdt_v10_meta.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.panel_features_v3 import CausalPanelEngineV3

HORIZON_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("h1_3", 1, 3),
    ("h4_8", 4, 8),
    ("h9_16", 9, 16),
)


def _aligned(vals: list[int], fallback: int = 350, lo: int = 150, hi: int = 1400, scale: float = 1.10) -> int:
    if not vals:
        return fallback
    return int(np.clip(round(float(np.mean(vals)) * scale), lo, hi))


def build_bucket_origins(cutoff_idx: int, h_min: int, h_max: int) -> np.ndarray:
    """Dense-YoY + recent origins + ALL valid partial-horizon origins up to `cutoff_idx - h_min`."""
    if h_max <= 3:
        yoy2 = np.arange(max(365, cutoff_idx - 755), max(365, cutoff_idx - 705), 3, dtype=np.int32)
        yoy1 = np.arange(max(365, cutoff_idx - 390), max(365, cutoff_idx - 340), 1, dtype=np.int32)
        bg = np.arange(max(365, cutoff_idx - 700), max(365, cutoff_idx - 105), 14, dtype=np.int32)
        rec = np.arange(max(365, cutoff_idx - 105), cutoff_idx - h_min + 1, 1, dtype=np.int32)
    elif h_max <= 8:
        yoy2 = np.arange(max(365, cutoff_idx - 755), max(365, cutoff_idx - 705), 3, dtype=np.int32)
        yoy1 = np.arange(max(365, cutoff_idx - 390), max(365, cutoff_idx - 340), 2, dtype=np.int32)
        bg = np.arange(max(365, cutoff_idx - 700), max(365, cutoff_idx - 105), 18, dtype=np.int32)
        rec = np.arange(max(365, cutoff_idx - 105), cutoff_idx - h_min + 1, 2, dtype=np.int32)
    else:
        yoy2 = np.arange(max(365, cutoff_idx - 755), max(365, cutoff_idx - 705), 4, dtype=np.int32)
        yoy1 = np.arange(max(365, cutoff_idx - 390), max(365, cutoff_idx - 340), 2, dtype=np.int32)
        bg = np.arange(max(365, cutoff_idx - 700), max(365, cutoff_idx - 105), 21, dtype=np.int32)
        rec = np.arange(max(365, cutoff_idx - 105), cutoff_idx - h_min + 1, 2, dtype=np.int32)
    part = np.arange(max(365, cutoff_idx - 15), cutoff_idx - h_min + 1, 1, dtype=np.int32)
    origins = np.unique(np.concatenate([yoy2, yoy1, bg, rec, part]))
    return origins[origins + h_min <= cutoff_idx]


def build_global_origins(cutoff_idx: int) -> np.ndarray:
    """Compact Dense-YoY + ALL 15 partial-horizon origins (RAM-safe for 4.6 GB free RAM)."""
    yoy2 = np.arange(max(365, cutoff_idx - 755), max(365, cutoff_idx - 705), 5, dtype=np.int32)
    yoy1 = np.arange(max(365, cutoff_idx - 390), max(365, cutoff_idx - 340), 3, dtype=np.int32)
    bg = np.arange(max(365, cutoff_idx - 700), max(365, cutoff_idx - 105), 30, dtype=np.int32)
    rec = np.arange(max(365, cutoff_idx - 105), cutoff_idx - 15, 3, dtype=np.int32)
    part = np.arange(cutoff_idx - 15, cutoff_idx, 1, dtype=np.int32)
    origins = np.unique(np.concatenate([yoy2, yoy1, bg, rec, part]))
    return origins[origins <= cutoff_idx - 1]


def extract_matrix_v3(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    ref_idx: int,
    half_life_days: float,
    h_min: int = 1,
    h_max: int = 16,
    cutoff_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xp, cp, yp, tp, bp, bpp = [], [], [], [], [], []
    chunk = 8 if (h_max - h_min + 1) >= 8 else 16
    for i in range(0, len(origins), chunk):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(
            pref, origins[i : i + chunk], is_training=True,
            h_min=h_min, h_max=h_max, cutoff_idx=cutoff_idx,
        )
        if len(yb) == 0:
            continue
        Xp.append(Xb)
        cp.append(cb.astype(np.float32))
        yp.append(yb)
        tp.append(mb["t_idx"])
        bp.append(mb["base_z"])
        bpp.append(mb["base_pos_z"])

    X_num = np.concatenate(Xp, axis=0)
    cats_f = np.concatenate(cp, axis=0)
    del Xp, cp
    X_mat = np.concatenate([X_num, cats_f], axis=1)
    del X_num, cats_f
    y = np.concatenate(yp, axis=0)
    t_idx = np.concatenate(tp, axis=0)
    base_z = np.concatenate(bp, axis=0)
    base_pos_z = np.concatenate(bpp, axis=0)
    del yp, tp, bp, bpp
    gc.collect()

    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / half_life_days).astype(np.float32)
    return X_mat, y, w, base_z, base_pos_z


def build_cat_df(X_mat: np.ndarray, num_names: list[str], cat_names: list[str]) -> pd.DataFrame:
    n_num = len(num_names)
    df = pd.DataFrame(X_mat[:, :n_num], columns=num_names)
    for j, cn in enumerate(cat_names):
        df[cn] = X_mat[:, n_num + j].astype(np.int32)
    return df


def fit_xgb_native(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    X_ev: np.ndarray, y_ev: np.ndarray | None,
    ft: list[str], params: dict, seeds: tuple[int, ...],
    max_rounds: int, early_stop: int,
    X_es: np.ndarray | None = None, y_es: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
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
        p = dict(params, seed=s)
        if has_ev:
            bst = xgb.train(p, dtr, num_boost_round=max_rounds, evals=[(des, "v")], early_stopping_rounds=early_stop, verbose_eval=False)
            bi = int(bst.best_iteration) + 1
            iters.append(bi)
            preds.append(bst.predict(dpred, iteration_range=(0, bi)))
        else:
            bst = xgb.train(p, dtr, num_boost_round=max_rounds, verbose_eval=False)
            preds.append(bst.predict(dpred))
        del bst
    del dtr, dpred, des
    gc.collect()
    return np.mean(preds, axis=0).astype(np.float32), (int(round(np.mean(iters))) if iters else max_rounds)


def run_global_block(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, bpos_tr: np.ndarray,
    X_ev: np.ndarray, y_ev: np.ndarray | None, bpos_ev: np.ndarray,
    ft: list[str], num_names: list[str], cat_names: list[str],
    fixed_iters: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    has_ev = y_ev is not None
    z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
    pos_tr = (y_tr > 0.0).astype(np.float32)
    mp_tr = y_tr > 0.0
    rpos_tr = (z_tr[mp_tr] - bpos_tr[mp_tr]).astype(np.float32)

    z_ev = np.log1p(np.clip(y_ev, 0.0, None)).astype(np.float32) if has_ev else None
    pos_ev = (y_ev > 0.0).astype(np.float32) if has_ev else None
    mp_ev = (y_ev > 0.0) if has_ev else None
    rpos_ev = (z_ev[mp_ev] - bpos_ev[mp_ev]).astype(np.float32) if has_ev else None

    fi = fixed_iters or {}
    preds: dict[str, np.ndarray] = {}
    bi: dict[str, int] = {}
    seeds = (42, 2024, 2026)

    xgb_reg = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.03, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    xgb_clf = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0,
    }

    # 1. XGB-GPU Direct-Hurdle (v3 + partial origins)
    p_c, ic = fit_xgb_native(
        X_tr, pos_tr, w_tr, X_ev, pos_ev, ft, xgb_clf, seeds,
        max_rounds=900 if has_ev else fi.get("gl_xgb_clf", 280), early_stop=55,
    )
    p_m, im = fit_xgb_native(
        X_tr[mp_tr], z_tr[mp_tr], w_tr[mp_tr], X_ev, (z_ev if has_ev else None), ft, xgb_reg,
        tuple(s + 100 for s in seeds),
        max_rounds=1400 if has_ev else fi.get("gl_xgb_pos", 400), early_stop=60,
        X_es=(X_ev[mp_ev] if has_ev else None), y_es=(z_ev[mp_ev] if has_ev else None),
    )
    preds["pred_v10_xgb_hur_all"] = np.expm1(np.clip(p_c * np.clip(p_m, 0.0, None), 0.0, None)).astype(np.float32)
    bi["gl_xgb_clf"], bi["gl_xgb_pos"] = ic, im
    print(f"    [Global] xgb_hur_all (3s) | it=({ic}, {im})", flush=True)

    # 2. XGB-GPU TRUE Residual-Hurdle (P(y>0) * clip(base_pos_z + delta_pos, 0))
    p_rp, irp = fit_xgb_native(
        X_tr[mp_tr], rpos_tr, w_tr[mp_tr], X_ev, (rpos_ev if has_ev else None), ft, xgb_reg,
        tuple(s + 200 for s in seeds),
        max_rounds=1400 if has_ev else fi.get("gl_xgb_rpos", 380), early_stop=60,
        X_es=(X_ev[mp_ev] if has_ev else None), y_es=(rpos_ev if has_ev else None),
    )
    preds["pred_v10_xgb_res_hur"] = np.expm1(np.clip(p_c * np.clip(bpos_ev + p_rp, 0.0, None), 0.0, None)).astype(np.float32)
    bi["gl_xgb_rpos"] = irp
    print(f"    [Global] xgb_res_hur (3s) | it=({ic}, {irp})", flush=True)

    # 3. CatBoost-GPU TRUE Residual-Hurdle (2s — fixes v0.9 comment bug!)
    X_tr_df = build_cat_df(X_tr, num_names, cat_names)
    X_ev_df = build_cat_df(X_ev, num_names, cat_names)
    ev_all_p = Pool(X_ev_df, cat_features=cat_names)

    tr_cc = Pool(X_tr_df, label=pos_tr, weight=w_tr, cat_features=cat_names)
    ev_cc = Pool(X_ev_df, label=pos_ev, cat_features=cat_names) if has_ev else None
    n_cc = 1000 if has_ev else fi.get("gl_cat_clf", 420)
    cp_l, cc_i = [], []
    for s in (42, 2024):
        m = CatBoostClassifier(
            iterations=n_cc, learning_rate=0.05, depth=7, l2_leaf_reg=6.0,
            max_ctr_complexity=1, random_seed=s + 60, task_type="GPU", eval_metric="Logloss", verbose=False,
        )
        if has_ev:
            m.fit(tr_cc, eval_set=ev_cc, early_stopping_rounds=60, verbose=False)
            cc_i.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_cc, verbose=False)
        cp_l.append(m.predict_proba(ev_all_p)[:, 1])
        del m
    p_cc = np.mean(cp_l, axis=0).astype(np.float32)
    bi["gl_cat_clf"] = int(round(np.mean(cc_i))) if cc_i else n_cc
    del tr_cc, ev_cc
    gc.collect()

    tr_cr = Pool(X_tr_df.iloc[mp_tr], label=rpos_tr, weight=w_tr[mp_tr], cat_features=cat_names)
    ev_cr = Pool(X_ev_df.iloc[mp_ev], label=rpos_ev, cat_features=cat_names) if has_ev else None
    n_cr = 1500 if has_ev else fi.get("gl_cat_rpos", 900)
    cr_l, cr_i = [], []
    for s in (42, 2024):
        m = CatBoostRegressor(
            iterations=n_cr, learning_rate=0.045, depth=8, l2_leaf_reg=7.0,
            max_ctr_complexity=1, random_seed=s + 70, task_type="GPU", verbose=False,
        )
        if has_ev:
            m.fit(tr_cr, eval_set=ev_cr, early_stopping_rounds=70, verbose=False)
            cr_i.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_cr, verbose=False)
        cr_l.append(np.clip(bpos_ev + m.predict(ev_all_p), 0.0, None))
        del m
    preds["pred_v10_cat_res_hur"] = np.expm1(np.clip(p_cc * np.mean(cr_l, axis=0), 0.0, None)).astype(np.float32)
    bi["gl_cat_rpos"] = int(round(np.mean(cr_i))) if cr_i else n_cr
    del tr_cr, ev_cr, ev_all_p, X_tr_df, X_ev_df
    gc.collect()
    print(f"    [Global] cat_res_hur (2s) | it=({bi['gl_cat_clf']}, {bi['gl_cat_rpos']})", flush=True)

    return preds, bi


def run_bucket_block(
    bname: str,
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    X_ev: np.ndarray, y_ev: np.ndarray | None,
    ft: list[str], num_names: list[str], cat_names: list[str],
    fixed_iters: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    has_ev = y_ev is not None
    z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
    pos_tr = (y_tr > 0.0).astype(np.float32)
    mp_tr = y_tr > 0.0

    z_ev = np.log1p(np.clip(y_ev, 0.0, None)).astype(np.float32) if has_ev else None
    pos_ev = (y_ev > 0.0).astype(np.float32) if has_ev else None
    mp_ev = (y_ev > 0.0) if has_ev else None

    fi = fixed_iters or {}
    preds: dict[str, np.ndarray] = {}
    bi: dict[str, int] = {}

    xgb_reg = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.035, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    xgb_clf = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 20,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0,
    }

    # 1. XGB-GPU Direct (3s)
    p_d, id_ = fit_xgb_native(
        X_tr, z_tr, w_tr, X_ev, z_ev, ft, xgb_reg, (42, 2024, 2026),
        max_rounds=1200 if has_ev else fi.get(f"{bname}_xgb_dir", 350), early_stop=55,
    )
    preds["xgb_mh_dir"] = np.expm1(np.clip(p_d, 0.0, None)).astype(np.float32)
    bi[f"{bname}_xgb_dir"] = id_

    # 2. XGB-GPU Hurdle (3s)
    p_c, ic = fit_xgb_native(
        X_tr, pos_tr, w_tr, X_ev, pos_ev, ft, xgb_clf, (42, 2024, 2026),
        max_rounds=900 if has_ev else fi.get(f"{bname}_xgb_clf", 260), early_stop=50,
    )
    p_m, im = fit_xgb_native(
        X_tr[mp_tr], z_tr[mp_tr], w_tr[mp_tr], X_ev, (z_ev if has_ev else None), ft, xgb_reg, (142, 2124, 2126),
        max_rounds=1200 if has_ev else fi.get(f"{bname}_xgb_pos", 350), early_stop=55,
        X_es=(X_ev[mp_ev] if has_ev else None), y_es=(z_ev[mp_ev] if has_ev else None),
    )
    preds["xgb_mh_hur"] = np.expm1(np.clip(p_c * np.clip(p_m, 0.0, None), 0.0, None)).astype(np.float32)
    bi[f"{bname}_xgb_clf"], bi[f"{bname}_xgb_pos"] = ic, im

    # 3. LightGBM Direct (2s — brings LightGBM to CausalPanelEngineV3 + multi-horizon!)
    n_ld = 1200 if has_ev else fi.get(f"{bname}_lgb_dir", 380)
    lp, li = [], []
    for s in (42, 2024):
        m = lgb.LGBMRegressor(
            n_estimators=n_ld, learning_rate=0.04, num_leaves=95, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=6.0, random_state=s + 50, n_jobs=-1, verbose=-1,
        )
        if has_ev:
            m.fit(X_tr, z_tr, sample_weight=w_tr, eval_set=[(X_ev, z_ev)], callbacks=[lgb.early_stopping(50, verbose=False)])
            li.append(int(m.best_iteration_))
        else:
            m.fit(X_tr, z_tr, sample_weight=w_tr)
        lp.append(np.clip(m.predict(X_ev), 0.0, None))
        del m
    preds["lgb_mh_dir"] = np.expm1(np.mean(lp, axis=0)).astype(np.float32)
    bi[f"{bname}_lgb_dir"] = int(round(np.mean(li))) if li else n_ld
    gc.collect()

    # 4. CatBoost-GPU Direct (2s — fast on 1/3 rows!)
    X_tr_df = build_cat_df(X_tr, num_names, cat_names)
    X_ev_df = build_cat_df(X_ev, num_names, cat_names)
    tr_p = Pool(X_tr_df, label=z_tr, weight=w_tr, cat_features=cat_names)
    ev_p = Pool(X_ev_df, label=z_ev, cat_features=cat_names) if has_ev else Pool(X_ev_df, cat_features=cat_names)
    n_cd = 1300 if has_ev else fi.get(f"{bname}_cat_dir", 800)
    cp, ci = [], []
    for s in (42, 2024):
        m = CatBoostRegressor(
            iterations=n_cd, learning_rate=0.05, depth=8, l2_leaf_reg=6.0,
            max_ctr_complexity=1, random_seed=s + 80, task_type="GPU", verbose=False,
        )
        if has_ev:
            m.fit(tr_p, eval_set=ev_p, early_stopping_rounds=65, verbose=False)
            ci.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_p, verbose=False)
        cp.append(np.clip(m.predict(ev_p), 0.0, None))
        del m
    preds["cat_mh_dir"] = np.expm1(np.mean(cp, axis=0)).astype(np.float32)
    bi[f"{bname}_cat_dir"] = int(round(np.mean(ci))) if ci else n_cd
    del tr_p, ev_p, X_tr_df, X_ev_df
    gc.collect()

    print(
        f"    [{bname}] xgb_dir={id_} | xgb_hur=({ic},{im}) | lgb_dir={bi[f'{bname}_lgb_dir']} | cat_dir={bi[f'{bname}_cat_dir']}",
        flush=True,
    )
    return preds, bi


def run_split(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    cutoff_idx: int,
    eval_origin_t0: int,
    num_names: list[str],
    cat_names: list[str],
    y_eval_true: np.ndarray | None,
    fixed_iters: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)
    bi_all: dict[str, int] = {}

    # Full eval batch (16 horizons)
    X_ev_num, c_ev, _, meta_ev = eng.extract_origin_horizon_batch(
        pref, np.array([eval_origin_t0], dtype=np.int32), is_training=False
    )
    X_ev_all = np.concatenate([X_ev_num, c_ev.astype(np.float32)], axis=1)
    h_ev = meta_ev["horizon"]
    bpos_ev_all = meta_ev["base_pos_z"]
    del X_ev_num, c_ev

    # Block A: Global V3 + Partial-Horizon + True Residual-Hurdle
    o_gl = build_global_origins(cutoff_idx)
    X_tr, y_tr, w_tr, _, bpos_tr = extract_matrix_v3(
        eng, pref, o_gl, cutoff_idx, 365.0, h_min=1, h_max=16, cutoff_idx=cutoff_idx
    )
    print(f"  [Global] origins={len(o_gl)} | rows={len(X_tr):,} | feats={X_tr.shape[1]}", flush=True)
    p_gl, bi_gl = run_global_block(
        X_tr, y_tr, w_tr, bpos_tr, X_ev_all, y_eval_true, bpos_ev_all,
        ft, num_names, cat_names, fixed_iters=fixed_iters,
    )
    bi_all.update(bi_gl)
    del X_tr, y_tr, w_tr, bpos_tr
    gc.collect()

    # Block B: Multi-Horizon Buckets (h=1..3, 4..8, 9..16)
    mh_cols = ("xgb_mh_dir", "xgb_mh_hur", "lgb_mh_dir", "cat_mh_dir")
    mh_out = {f"pred_v10_{c}": np.zeros(len(X_ev_all), dtype=np.float32) for c in mh_cols}
    for bname, h_lo, h_hi in HORIZON_BUCKETS:
        o_b = build_bucket_origins(cutoff_idx, h_lo, h_hi)
        X_tr, y_tr, w_tr, _, _ = extract_matrix_v3(
            eng, pref, o_b, cutoff_idx, 300.0, h_min=h_lo, h_max=h_hi, cutoff_idx=cutoff_idx
        )
        m_ev = (h_ev >= h_lo) & (h_ev <= h_hi)
        y_b_ev = y_eval_true[m_ev] if y_eval_true is not None else None
        print(f"  [{bname}] origins={len(o_b)} | rows={len(X_tr):,}", flush=True)
        p_b, bi_b = run_bucket_block(
            bname, X_tr, y_tr, w_tr, X_ev_all[m_ev], y_b_ev,
            ft, num_names, cat_names, fixed_iters=fixed_iters,
        )
        for c in mh_cols:
            mh_out[f"pred_v10_{c}"][m_ev] = p_b[c]
        bi_all.update(bi_b)
        del X_tr, y_tr, w_tr
        gc.collect()

    df_out = pd.DataFrame({
        "id": meta_ev["id"],
        "horizon": h_ev,
        "base_z": meta_ev["base_z"],
        **p_gl,
        **mh_out,
    })
    return df_out, bi_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v10 Multi-Horizon + Partial-Horizon GBDT Suite.")
    parser.add_argument("--folds", type=str, default="1,2,3,4")
    args = parser.parse_args()
    sel_folds = {int(x) for x in args.folds.split(",")}

    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=True)
    num_names, cat_names = eng.get_feature_names()
    folds = get_rolling_cv_folds(n_folds=4)
    print(f"CausalPanelEngineV3 ready | repaired={eng.repaired_dates} | n_num={len(num_names)}, n_cat={len(cat_names)}", flush=True)

    oof_rows = []
    fold_iters: dict[str, list[int]] = {}
    for fold in folds:
        if fold.fold not in sel_folds:
            continue
        ft0 = time.time()
        print(f"\n--- Fold {fold.fold} ({fold.val_start}..{fold.val_end}) ---", flush=True)
        pref = eng.build_causal_prefix_tables(mask_after_date=fold.train_end)
        tr_end_idx = eng.date_to_idx[fold.train_end]
        val_start_idx = eng.date_to_idx[fold.val_start]
        _, _, _, meta_va = eng.extract_origin_horizon_batch(
            pref, np.array([val_start_idx - 1], dtype=np.int32), is_training=False
        )
        y_va = eng.raw_sales[meta_va["t_idx"], meta_va["store_idx"], meta_va["family_idx"]]
        df_f, bi_f = run_split(eng, pref, tr_end_idx, val_start_idx - 1, num_names, cat_names, y_va)
        df_f.insert(1, "fold", fold.fold)
        df_f.insert(2, "sales", y_va)
        oof_rows.append(df_f)
        for k, v in bi_f.items():
            fold_iters.setdefault(k, []).append(v)

        pcols = [c for c in df_f.columns if c.startswith("pred_v10_")]
        s_str = " | ".join(f"{c.replace('pred_v10_','')}={rmsle(y_va, df_f[c]):.5f}" for c in pcols)
        print(f"Fold {fold.fold} DONE ({time.time()-ft0:.1f}s) | {s_str}", flush=True)
        del pref
        gc.collect()

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    pcols = [c for c in oof_df.columns if c.startswith("pred_v10_")]
    print("\n=== v10 Multi-Horizon GBDT 4-Fold OOF Summary ===", flush=True)
    for c in pcols:
        b = float((np.log1p(np.clip(oof_df[c], 0, None)) - np.log1p(y_all)).mean())
        print(f"  {c:26s}: {rmsle(y_all, oof_df[c]):.5f} | bias={b:+.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / "oof_gbdt_v10.parquet"
    oof_df.to_parquet(oof_out, index=False)
    print(f"Saved OOF -> {oof_out}", flush=True)

    # Full-test with CV-aligned iterations
    aligned = {k: _aligned(v) for k, v in fold_iters.items()}
    print(f"\nAligned full-test iters (1.10x CV mean): {aligned}", flush=True)
    tt0 = time.time()
    last_train_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)
    te_df, _ = run_split(eng, pref_full, last_train_idx, last_train_idx, num_names, cat_names, None, fixed_iters=aligned)
    te_out = DATA_PROCESSED_DIR / "test_gbdt_v10.parquet"
    te_df.to_parquet(te_out, index=False)
    (REPORTS_DIR / "gbdt_v10_meta.json").write_text(
        json.dumps({"fold_iters": fold_iters, "aligned_iters": aligned, "total_sec": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved Test -> {te_out} ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
