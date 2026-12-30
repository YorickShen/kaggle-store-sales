"""Stage 10a (v10): Dedicated SCHOOL AND OFFICE SUPPLIES Specialist Suite with Partial-Horizon Origins.

Addresses the #1 single-family bottleneck (+0.0185 RMSLE drag on Fold 4 and ~48% test-set under-prediction
on Sierra Stores 44..50 caused by `last_origin = cutoff - 16` hiding all of August 1..15!).

Trains 6 multi-seed models (LGB/XGB-GPU/CatBoost-GPU x Direct & True Residual-Hurdle) strictly
inside each fold using Dense-YoY + ALL 15 Partial-Horizon origins `[cutoff-15 .. cutoff-1]`
(masked strictly to `t_idx <= cutoff` for zero leakage!).

Outputs:
  - data/processed/oof_school_v10.parquet
  - data/processed/test_school_v10.parquet
  - reports/school_v10_meta.json
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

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


def _aligned(vals: list[int], fallback: int = 350, lo: int = 120, hi: int = 1400, scale: float = 1.10) -> int:
    if not vals:
        return fallback
    return int(np.clip(round(float(np.mean(vals)) * scale), lo, hi))


def build_school_origins(cutoff_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense multi-year YoY origins + ALL 15 partial-horizon origins `[cutoff-15 .. cutoff-1]`."""
    last_full = cutoff_idx - 16
    yoy2 = np.arange(max(365, cutoff_idx - 760), max(365, cutoff_idx - 700), 2, dtype=np.int32)
    yoy1 = np.arange(max(365, cutoff_idx - 395), max(365, cutoff_idx - 335), 1, dtype=np.int32)
    bg = np.arange(max(365, cutoff_idx - 730), max(365, cutoff_idx - 120), 10, dtype=np.int32)
    rec = np.arange(max(365, cutoff_idx - 120), last_full + 1, 1, dtype=np.int32)
    full_o = np.unique(np.concatenate([yoy2, yoy1, bg, rec]))
    full_o = full_o[full_o <= last_full]
    part_o = np.arange(cutoff_idx - 15, cutoff_idx, dtype=np.int32)
    return full_o, part_o


def extract_school_rows(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    fam_idx: int,
    ref_idx: int,
    half_life: float = 240.0,
    cutoff_idx: int | None = None,
    is_training: bool = True,
):
    Xp, cp, yp, tp, bp, bpp, idp = [], [], [], [], [], [], []
    for i in range(0, len(origins), 16):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(
            pref, origins[i : i + 16], is_training=is_training, cutoff_idx=cutoff_idx
        )
        if len(yb) == 0:
            continue
        mf = mb["family_idx"] == fam_idx
        if not np.any(mf):
            continue
        Xp.append(Xb[mf])
        cp.append(cb[mf].astype(np.float32))
        yp.append(yb[mf])
        tp.append(mb["t_idx"][mf])
        bp.append(mb["base_z"][mf])
        bpp.append(mb["base_pos_z"][mf])
        idp.append(mb["id"][mf])

    X_num = np.concatenate(Xp, axis=0)
    cats = np.concatenate(cp, axis=0)
    X_mat = np.concatenate([X_num, cats], axis=1)
    y = np.concatenate(yp, axis=0)
    t_idx = np.concatenate(tp, axis=0)
    base_z = np.concatenate(bp, axis=0)
    base_pos_z = np.concatenate(bpp, axis=0)
    ids = np.concatenate(idp, axis=0)
    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / half_life).astype(np.float32)
    return X_mat, y, w, base_z, base_pos_z, ids, t_idx


def _make_df(X_mat: np.ndarray, num_names: list[str], cat_names: list[str]) -> pd.DataFrame:
    n_num = len(num_names)
    df = pd.DataFrame(X_mat[:, :n_num], columns=num_names)
    for j, cn in enumerate(cat_names):
        df[cn] = X_mat[:, n_num + j].astype(np.int32)
    return df


def fit_predict_school(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, bpos_tr: np.ndarray,
    X_ev: np.ndarray, y_ev: np.ndarray | None, bpos_ev: np.ndarray,
    num_names: list[str], cat_names: list[str],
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
    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)

    # --- 1. LightGBM Direct (3s) ---
    n_ld = 1200 if has_ev else fi.get("lgb_dir", 350)
    ps, its = [], []
    for s in seeds:
        m = lgb.LGBMRegressor(
            n_estimators=n_ld, learning_rate=0.03, num_leaves=31, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=10.0, random_state=s, n_jobs=-1, verbose=-1,
        )
        if has_ev:
            m.fit(X_tr, z_tr, sample_weight=w_tr, eval_set=[(X_ev, z_ev)], callbacks=[lgb.early_stopping(50, verbose=False)])
            its.append(int(m.best_iteration_))
        else:
            m.fit(X_tr, z_tr, sample_weight=w_tr)
        ps.append(np.clip(m.predict(X_ev), 0.0, None))
    preds["pred_v10_sch_lgb_dir"] = np.expm1(np.mean(ps, axis=0)).astype(np.float32)
    bi["lgb_dir"] = int(round(np.mean(its))) if its else n_ld

    # --- 2. LightGBM True Residual-Hurdle (3s) ---
    n_lc = 900 if has_ev else fi.get("lgb_clf", 250)
    n_lp = 1200 if has_ev else fi.get("lgb_rpos", 350)
    pc, pm, ic, ip = [], [], [], []
    for s in seeds:
        mc = lgb.LGBMClassifier(
            n_estimators=n_lc, learning_rate=0.03, num_leaves=31, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.0, reg_lambda=8.0, random_state=s + 1, n_jobs=-1, verbose=-1,
        )
        if has_ev:
            mc.fit(X_tr, pos_tr, sample_weight=w_tr, eval_set=[(X_ev, pos_ev)], callbacks=[lgb.early_stopping(50, verbose=False)])
            ic.append(int(mc.best_iteration_))
        else:
            mc.fit(X_tr, pos_tr, sample_weight=w_tr)
        pc.append(mc.predict_proba(X_ev)[:, 1])

        mp = lgb.LGBMRegressor(
            n_estimators=n_lp, learning_rate=0.03, num_leaves=31, min_child_samples=35,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=2.0, reg_lambda=12.0, random_state=s + 2, n_jobs=-1, verbose=-1,
        )
        if has_ev:
            mp.fit(X_tr[mp_tr], rpos_tr, sample_weight=w_tr[mp_tr], eval_set=[(X_ev[mp_ev], rpos_ev)], callbacks=[lgb.early_stopping(50, verbose=False)])
            ip.append(int(mp.best_iteration_))
        else:
            mp.fit(X_tr[mp_tr], rpos_tr, sample_weight=w_tr[mp_tr])
        pm.append(np.clip(bpos_ev + mp.predict(X_ev), 0.0, None))
    preds["pred_v10_sch_lgb_res_hur"] = np.expm1(np.clip(np.mean(pc, axis=0) * np.mean(pm, axis=0), 0.0, None)).astype(np.float32)
    bi["lgb_clf"] = int(round(np.mean(ic))) if ic else n_lc
    bi["lgb_rpos"] = int(round(np.mean(ip))) if ip else n_lp

    # --- 3. XGBoost-GPU Direct (3s) ---
    n_xd = 1200 if has_ev else fi.get("xgb_dir", 350)
    dtr = xgb.QuantileDMatrix(X_tr, label=z_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
    dpred = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
    dev = xgb.QuantileDMatrix(X_ev, label=z_ev, ref=dtr, enable_categorical=True, feature_types=ft) if has_ev else None
    xp_base = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 30,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 2.0, "reg_lambda": 12.0,
    }
    ps, its = [], []
    for s in seeds:
        p = dict(xp_base, seed=s)
        if has_ev:
            bst = xgb.train(p, dtr, num_boost_round=n_xd, evals=[(dev, "v")], early_stopping_rounds=50, verbose_eval=False)
            its.append(int(bst.best_iteration) + 1)
            ps.append(np.clip(bst.predict(dpred, iteration_range=(0, int(bst.best_iteration) + 1)), 0.0, None))
        else:
            bst = xgb.train(p, dtr, num_boost_round=n_xd, verbose_eval=False)
            ps.append(np.clip(bst.predict(dpred), 0.0, None))
    preds["pred_v10_sch_xgb_dir"] = np.expm1(np.mean(ps, axis=0)).astype(np.float32)
    bi["xgb_dir"] = int(round(np.mean(its))) if its else n_xd
    del dtr, dev

    # --- 4. XGBoost-GPU True Residual-Hurdle (3s) ---
    n_xc = 900 if has_ev else fi.get("xgb_clf", 250)
    n_xp = 1200 if has_ev else fi.get("xgb_rpos", 350)
    dtr_c = xgb.QuantileDMatrix(X_tr, label=pos_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
    dev_c = xgb.QuantileDMatrix(X_ev, label=pos_ev, ref=dtr_c, enable_categorical=True, feature_types=ft) if has_ev else None
    xc_p = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 8.0,
    }
    pc, ic = [], []
    for s in seeds:
        p = dict(xc_p, seed=s + 10)
        if has_ev:
            bst = xgb.train(p, dtr_c, num_boost_round=n_xc, evals=[(dev_c, "v")], early_stopping_rounds=50, verbose_eval=False)
            ic.append(int(bst.best_iteration) + 1)
            pc.append(bst.predict(dpred, iteration_range=(0, int(bst.best_iteration) + 1)))
        else:
            bst = xgb.train(p, dtr_c, num_boost_round=n_xc, verbose_eval=False)
            pc.append(bst.predict(dpred))
    del dtr_c, dev_c

    dtr_p = xgb.QuantileDMatrix(X_tr[mp_tr], label=rpos_tr, weight=w_tr[mp_tr], enable_categorical=True, feature_types=ft, max_bin=256)
    dev_p = xgb.QuantileDMatrix(X_ev[mp_ev], label=rpos_ev, ref=dtr_p, enable_categorical=True, feature_types=ft) if has_ev else None
    pm, ip = [], []
    for s in seeds:
        p = dict(xp_base, seed=s + 20)
        if has_ev:
            bst = xgb.train(p, dtr_p, num_boost_round=n_xp, evals=[(dev_p, "v")], early_stopping_rounds=50, verbose_eval=False)
            ip.append(int(bst.best_iteration) + 1)
            pm.append(np.clip(bpos_ev + bst.predict(dpred, iteration_range=(0, int(bst.best_iteration) + 1)), 0.0, None))
        else:
            bst = xgb.train(p, dtr_p, num_boost_round=n_xp, verbose_eval=False)
            pm.append(np.clip(bpos_ev + bst.predict(dpred), 0.0, None))
    preds["pred_v10_sch_xgb_res_hur"] = np.expm1(np.clip(np.mean(pc, axis=0) * np.mean(pm, axis=0), 0.0, None)).astype(np.float32)
    bi["xgb_clf"] = int(round(np.mean(ic))) if ic else n_xc
    bi["xgb_rpos"] = int(round(np.mean(ip))) if ip else n_xp
    del dtr_p, dev_p, dpred

    # --- 5. CatBoost-GPU Direct & True Residual-Hurdle (2s) ---
    X_tr_df = _make_df(X_tr, num_names, cat_names)
    X_ev_df = _make_df(X_ev, num_names, cat_names)
    ev_all_p = Pool(X_ev_df, cat_features=cat_names)

    n_cd = 1400 if has_ev else fi.get("cat_dir", 600)
    tr_cd = Pool(X_tr_df, label=z_tr, weight=w_tr, cat_features=cat_names)
    ev_cd = Pool(X_ev_df, label=z_ev, cat_features=cat_names) if has_ev else None
    ps, its = [], []
    for s in (42, 2024):
        m = CatBoostRegressor(
            iterations=n_cd, learning_rate=0.04, depth=7, l2_leaf_reg=10.0,
            max_ctr_complexity=1, random_seed=s + 30, task_type="GPU", verbose=False,
        )
        if has_ev:
            m.fit(tr_cd, eval_set=ev_cd, early_stopping_rounds=60, verbose=False)
            its.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_cd, verbose=False)
        ps.append(np.clip(m.predict(ev_all_p), 0.0, None))
    preds["pred_v10_sch_cat_dir"] = np.expm1(np.mean(ps, axis=0)).astype(np.float32)
    bi["cat_dir"] = int(round(np.mean(its))) if its else n_cd
    del tr_cd, ev_cd

    n_cc = 1000 if has_ev else fi.get("cat_clf", 400)
    n_cp = 1400 if has_ev else fi.get("cat_rpos", 600)
    tr_cc = Pool(X_tr_df, label=pos_tr, weight=w_tr, cat_features=cat_names)
    ev_cc = Pool(X_ev_df, label=pos_ev, cat_features=cat_names) if has_ev else None
    pc, ic = [], []
    for s in (42, 2024):
        m = CatBoostClassifier(
            iterations=n_cc, learning_rate=0.04, depth=6, l2_leaf_reg=8.0,
            max_ctr_complexity=1, random_seed=s + 40, task_type="GPU", eval_metric="Logloss", verbose=False,
        )
        if has_ev:
            m.fit(tr_cc, eval_set=ev_cc, early_stopping_rounds=55, verbose=False)
            ic.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_cc, verbose=False)
        pc.append(m.predict_proba(ev_all_p)[:, 1])
    del tr_cc, ev_cc

    tr_cp = Pool(X_tr_df.iloc[mp_tr], label=rpos_tr, weight=w_tr[mp_tr], cat_features=cat_names)
    ev_cp = Pool(X_ev_df.iloc[mp_ev], label=rpos_ev, cat_features=cat_names) if has_ev else None
    pm, ip = [], []
    for s in (42, 2024):
        m = CatBoostRegressor(
            iterations=n_cp, learning_rate=0.04, depth=7, l2_leaf_reg=12.0,
            max_ctr_complexity=1, random_seed=s + 50, task_type="GPU", verbose=False,
        )
        if has_ev:
            m.fit(tr_cp, eval_set=ev_cp, early_stopping_rounds=60, verbose=False)
            ip.append(int(m.get_best_iteration()) + 1)
        else:
            m.fit(tr_cp, verbose=False)
        pm.append(np.clip(bpos_ev + m.predict(ev_all_p), 0.0, None))
    preds["pred_v10_sch_cat_res_hur"] = np.expm1(np.clip(np.mean(pc, axis=0) * np.mean(pm, axis=0), 0.0, None)).astype(np.float32)
    bi["cat_clf"] = int(round(np.mean(ic))) if ic else n_cc
    bi["cat_rpos"] = int(round(np.mean(ip))) if ip else n_cp
    del tr_cp, ev_cp, ev_all_p, X_tr_df, X_ev_df
    gc.collect()
    return preds, bi


def main() -> None:
    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=True)
    num_names, cat_names = eng.get_feature_names()
    fam_name = "SCHOOL AND OFFICE SUPPLIES"
    fam_idx = eng.families.index(fam_name)
    folds = get_rolling_cv_folds(n_folds=4)
    print(f"CausalPanelEngineV3 ready | repaired={eng.repaired_dates} | feats={len(num_names)}+{len(cat_names)} | fam={fam_name} ({fam_idx})", flush=True)

    oof_rows = []
    fold_iters: dict[str, list[int]] = {}
    for fold in folds:
        ft0 = time.time()
        pref = eng.build_causal_prefix_tables(mask_after_date=fold.train_end)
        tr_end_idx = eng.date_to_idx[fold.train_end]
        val_start_idx = eng.date_to_idx[fold.val_start]
        full_o, part_o = build_school_origins(tr_end_idx)
        all_o = np.unique(np.concatenate([full_o, part_o]))

        X_tr, y_tr, w_tr, _, bpos_tr, _, _ = extract_school_rows(
            eng, pref, all_o, fam_idx, tr_end_idx, half_life=240.0, cutoff_idx=tr_end_idx, is_training=True
        )
        X_ev, y_ev, _, bz_ev, bpos_ev, id_ev, _ = extract_school_rows(
            eng, pref, np.array([val_start_idx - 1], dtype=np.int32), fam_idx, tr_end_idx,
            half_life=240.0, cutoff_idx=None, is_training=False
        )
        # Note: y_ev from pref is masked after train_end, grab true sales directly from raw_sales!
        _, _, _, meta_va = eng.extract_origin_horizon_batch(
            pref, np.array([val_start_idx - 1], dtype=np.int32), is_training=False
        )
        mf = meta_va["family_idx"] == fam_idx
        y_true = eng.raw_sales[meta_va["t_idx"][mf], meta_va["store_idx"][mf], meta_va["family_idx"][mf]]

        preds, bi = fit_predict_school(X_tr, y_tr, w_tr, bpos_tr, X_ev, y_true, bpos_ev, num_names, cat_names)
        for k, v in bi.items():
            fold_iters.setdefault(k, []).append(v)

        s_str = " | ".join(f"{k.replace('pred_v10_sch_','')}={rmsle(y_true, v):.5f}" for k, v in preds.items())
        print(f"Fold {fold.fold} (rows={len(X_tr):,}, {time.time()-ft0:.1f}s) | {s_str}", flush=True)
        oof_rows.append(pd.DataFrame({"id": id_ev, "fold": fold.fold, "sales": y_true, "base_z": bz_ev, **preds}))
        del pref, X_tr, X_ev
        gc.collect()

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v10 SCHOOL Specialist 4-Fold OOF Summary ===", flush=True)
    pcols = [c for c in oof_df.columns if c.startswith("pred_v10_sch_")]
    for c in pcols:
        f4 = oof_df["fold"] == 4
        b = float((np.log1p(np.clip(oof_df[c], 0, None)) - np.log1p(y_all)).mean())
        print(f"  {c:26s}: OOF={rmsle(y_all, oof_df[c]):.5f} | F4={rmsle(y_all[f4], oof_df.loc[f4, c]):.5f} | bias={b:+.4f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / "oof_school_v10.parquet"
    oof_df.to_parquet(oof_out, index=False)

    # Full-test with CV-aligned iterations
    aligned_iters = {k: _aligned(v) for k, v in fold_iters.items()}
    print(f"\nAligned full-test iters: {aligned_iters}", flush=True)
    last_train_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)
    full_o, part_o = build_school_origins(last_train_idx)
    all_o = np.unique(np.concatenate([full_o, part_o]))

    X_tr, y_tr, w_tr, _, bpos_tr, _, _ = extract_school_rows(
        eng, pref_full, all_o, fam_idx, last_train_idx, half_life=240.0, cutoff_idx=last_train_idx, is_training=True
    )
    X_te, _, _, bz_te, bpos_te, id_te, t_te = extract_school_rows(
        eng, pref_full, np.array([last_train_idx], dtype=np.int32), fam_idx, last_train_idx,
        half_life=240.0, cutoff_idx=None, is_training=False
    )
    te_preds, _ = fit_predict_school(X_tr, y_tr, w_tr, bpos_tr, X_te, None, bpos_te, num_names, cat_names, fixed_iters=aligned_iters)
    te_df = pd.DataFrame({"id": id_te, "base_z": bz_te, **te_preds})
    te_out = DATA_PROCESSED_DIR / "test_school_v10.parquet"
    te_df.to_parquet(te_out, index=False)

    # Sanity check on Sierra Top-7 stores (44..50) vs Aug 1..15 actual mean = 424.5
    te_raw = tables["test"].to_pandas()[["id", "store_nbr", "date", "onpromotion"]]
    chk = te_df.merge(te_raw, on="id")
    sierra7 = [44, 45, 46, 47, 48, 49, 50]
    sch7 = chk[chk["store_nbr"].isin(sierra7)]
    print("\nSierra Top-7 (Stores 44..50) test predictions (Aug 1-15 actual mean=424.5, st45=535.3, st47=538.4):", flush=True)
    for c in pcols:
        print(
            f"  {c:26s}: mean={sch7[c].mean():6.1f} | st45={sch7[sch7['store_nbr']==45][c].mean():6.1f} | st47={sch7[sch7['store_nbr']==47][c].mean():6.1f}",
            flush=True,
        )

    meta = {"fold_iters": fold_iters, "aligned_iters": aligned_iters, "elapsed_sec": round(time.time() - t0, 1)}
    (REPORTS_DIR / "school_v10_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved -> {oof_out}, {te_out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
