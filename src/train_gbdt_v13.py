"""Step 4 (v13): Fine 8-Horizon-Bucket Direct + Hurdle + ETS-Margin GBDT Suite.

Trains 4 genuinely diverse GBDT models across ALL 6 strict folds + TEST, saving to `data/processed/v13/`:
  1. `gbdt_xgb_hurdle_8b_v13`: XGB-GPU 2-stage Hurdle (`binary:logistic` x positive `reg:squarederror`), 2 seeds
  2. `gbdt_xgb_ets_8b_v13`   : XGB-GPU `base_margin = ets_level` residual `reg:squarederror`, 2 seeds
  3. `gbdt_lgb_dir_8b_v13`   : LightGBM Direct `log1p(y)` RMSE (`force_col_wise=True`, `max_bin=127`), 2 seeds
  4. `gbdt_cat_dir_8b_v13`   : CatBoost-GPU Direct `log1p(y)` RMSE (native `series_id`), 1 seed

Key fixes over v12:
  - 8 fine horizon buckets (`H1:1, H2:2, H3:3..4, H4:5..6, H5:7..8, H6:9..10, H7:11..13, H8:14..16`).
  - Dense `stride=1` recent origins + mid-history back to `ref_cutoff - 760` + FULL `yoy_stride=1`
    August anniversary windows (`365-28..365+24`, `730-28..730+24`).
  - Origin-exact `pred_log_tx_3b` (paired with `CausalPanelEngineV3`'s own origin-exact `tx_dow4`),
    origin-exact `local_13w_dw` / `local_39w_dw`, and 7 causal rolling quantiles + 2 derived ratios.
  - Strictly leak-free internal 16-day holdout ES on `H1, H3, H5, H7` (reused for paired `H2, H4, H6, H8`).

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.train_gbdt_v13`.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    evaluate_oof_v11,
    load_panel_v11,
    save_model_preds,
)
from src.data_utils import load_raw_tables
from src.features_v12 import load_promos_v12
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import (
    apply_promos_to_engine,
    compute_causal_series_te,
    compute_v11_intermittent_arrays,
    patch_exact_sierra_dates,
)
from src.train_gbdt_v12 import _build_cat_df, anniversary_weights

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"

HORIZON_BUCKETS_V13: tuple[tuple[str, int, int, int, int, int], ...] = (
    # (name, h_min, h_max, rec_days_stride1, mid_stride, yoy_stride)
    ("H1", 1, 1, 240, 3, 1),
    ("H2", 2, 2, 240, 3, 1),
    ("H3", 3, 4, 160, 4, 1),
    ("H4", 5, 6, 150, 4, 1),
    ("H5", 7, 8, 140, 5, 1),
    ("H6", 9, 10, 130, 5, 1),
    ("H7", 11, 13, 105, 6, 1),
    ("H8", 14, 16, 105, 6, 1),
)
ES_PAIR_MAP = {"H2": "H1", "H4": "H3", "H6": "H5", "H8": "H7"}


def build_bucket_origins_v13(
    max_origin_inclusive: int,
    h_min: int,
    rec_days: int,
    mid_stride: int,
    yoy_stride: int,
    ref_cutoff: int,
) -> np.ndarray:
    """Dense `stride=1` recent + mid-history back to 760d + FULL `yoy_stride=1` August windows."""
    lo_min = 90
    hi_excl = max_origin_inclusive - h_min + 1
    if hi_excl <= lo_min:
        return np.array([max(56, hi_excl - 1)], dtype=np.int32)

    parts = []
    # 1. Dense recent stride=1 origins
    r_a = max(lo_min, ref_cutoff - rec_days)
    if hi_excl > r_a:
        parts.append(np.arange(r_a, hi_excl, 1, dtype=np.int32))
    # 2. Mid-range origins back to ref_cutoff - 760 (fixes v12's 420d cutoff!)
    m_a = max(lo_min, ref_cutoff - 760)
    m_b = min(hi_excl, max(lo_min, ref_cutoff - rec_days))
    if m_b > m_a:
        parts.append(np.arange(m_a, m_b, mid_stride, dtype=np.int32))
    # 3. Full yoy_stride=1 prior-year August anniversary windows
    for lag in (365, 730):
        y_a = max(lo_min, ref_cutoff - lag - 28)
        y_b = min(hi_excl, ref_cutoff - lag + 24)
        if y_b > y_a:
            parts.append(np.arange(y_a, y_b, yoy_stride, dtype=np.int32))
    # 4. Freshest partial-horizon origins
    p_a = max(lo_min, hi_excl - 15)
    if hi_excl > p_a:
        parts.append(np.arange(p_a, hi_excl, 1, dtype=np.int32))

    origins = np.unique(np.concatenate(parts))
    return origins[(origins >= lo_min) & (origins + h_min <= max_origin_inclusive)]


def extract_v13_matrix(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    h_min: int,
    h_max: int,
    time_idx_pos: int,
    tx_dow4_after_drop: int,
    adi91: np.ndarray,
    ds_nz: np.ndarray,
    last_nz: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    feats_f: dict[str, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    ref_idx: int,
    cutoff_inclusive: int,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extract origin-exact float32 matrix for one fine horizon bucket with all v13 features."""
    pred_3b = feats_f["pred_log_tx_3b"]
    eb_vel = feats_f["eb_vel"]
    ets_level = feats_f["ets_level"]
    l13_dw = feats_f["local_13w_dw"]
    l39_dw = feats_f["local_39w_dw"]
    beta_promo = feats_f["beta_promo"]
    promo_life = feats_f["promo_life"]
    q50_14 = feats_f["q50_14"]
    q50_28 = feats_f["q50_28"]
    q20_28 = feats_f["q20_28"]
    q80_28 = feats_f["q80_28"]
    q50_91 = feats_f["q50_91"]
    q80_91 = feats_f["q80_91"]
    max_28 = feats_f["max_28"]
    T_p = pred_3b.shape[0]
    T_e = eb_vel.shape[0]
    T_pl = promo_life.shape[0]

    Xp, cp, yp, etsp, tp, sp, fp, hp = [], [], [], [], [], [], [], []
    chunk = 10
    for i in range(0, len(origins), chunk):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(
            pref,
            origins[i : i + chunk],
            is_training=is_training,
            h_min=h_min,
            h_max=h_max,
            cutoff_idx=cutoff_inclusive if is_training else None,
        )
        if len(yb) == 0:
            continue
        Xb = np.delete(Xb, time_idx_pos, axis=1)
        o_i = mb["origin_idx"]
        t_i = mb["t_idx"]
        s_i = mb["store_idx"]
        f_i = mb["family_idx"]
        h_i = mb["horizon"]

        o_e = np.clip(o_i + 1, 0, T_e - 1)
        t_tx = np.clip(t_i, 0, T_p - 1)
        t_pl = np.clip(t_i, 0, T_pl - 1)

        # Origin-exact tx_dow4 from CausalPanelEngineV3 + horizon-matched pred_log_tx_3b channel
        td4 = Xb[:, tx_dow4_after_drop]
        ch = np.where(h_i <= 4, 0, np.where(h_i <= 10, 1, 2))
        pl_tx = pred_3b[t_tx, s_i, ch]
        tx_sh = np.where(td4 > 0.5, np.clip(pl_tx - td4, -0.5, 0.5), 0.0).astype(np.float32)

        # Origin-exact local_13w_dw / local_39w_dw lookup
        dw = np.clip((t_i // 7) - ((o_i + 1) // 7), 0, 3) if is_training else np.zeros_like(t_i)
        l13 = l13_dw[t_tx, s_i, f_i, dw].astype(np.float32)
        l39 = l39_dw[t_tx, s_i, f_i, dw].astype(np.float32)

        ets_v = ets_level[o_e, s_i, f_i].astype(np.float32)
        te_m = te_mean[s_i, f_i]
        conv = te_m - td4

        q50_14_v = q50_14[o_e, s_i, f_i].astype(np.float32)
        q50_28_v = q50_28[o_e, s_i, f_i].astype(np.float32)
        q20_28_v = q20_28[o_e, s_i, f_i].astype(np.float32)
        q80_28_v = q80_28[o_e, s_i, f_i].astype(np.float32)
        q50_91_v = q50_91[o_e, s_i, f_i].astype(np.float32)
        q80_91_v = q80_91[o_e, s_i, f_i].astype(np.float32)
        max_28_v = max_28[o_e, s_i, f_i].astype(np.float32)

        extra = np.column_stack(
            [
                np.log1p(adi91[o_e, s_i, f_i]),
                np.log1p(ds_nz[o_e, s_i, f_i]),
                last_nz[o_e, s_i, f_i],
                te_m,
                te_std[s_i, f_i],
                pl_tx,
                tx_sh,
                conv,
                l13,
                l39,
                beta_promo[o_e, s_i, f_i].astype(np.float32),
                eb_vel[o_e, s_i, f_i].astype(np.float32),
                ets_v,
                q50_14_v,
                q50_28_v,
                q20_28_v,
                q80_28_v,
                q50_91_v,
                q80_91_v,
                max_28_v,
                q50_14_v - q50_91_v,
                q80_28_v - q20_28_v,
            ]
        ).astype(np.float32)

        Xp.append(
            np.concatenate(
                [
                    Xb,
                    extra,
                    promo_life[t_pl, s_i, f_i].astype(np.float32),
                    cal_v12[t_i, 18:22],
                    hol_v12[t_i, s_i, 5:11],
                ],
                axis=1,
            )
        )
        ser_id = (s_i * N_FAMILIES + f_i).astype(np.float32)[:, None]
        cp.append(np.concatenate([cb.astype(np.float32), ser_id], axis=1))
        yp.append(yb)
        etsp.append(ets_v)
        tp.append(t_i)
        sp.append(s_i)
        fp.append(f_i)
        hp.append(h_i)

    X_num = np.concatenate(Xp, axis=0)
    X_cat = np.concatenate(cp, axis=0)
    X_mat = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)
    del Xp, cp, X_num, X_cat
    y = np.concatenate(yp, axis=0).astype(np.float32)
    ets_arr = np.concatenate(etsp, axis=0).astype(np.float32)
    t_idx = np.concatenate(tp, axis=0)
    w = anniversary_weights(ref_idx, t_idx)
    meta = {
        "t_idx": t_idx,
        "store_idx": np.concatenate(sp, axis=0),
        "family_idx": np.concatenate(fp, axis=0),
        "horizon": np.concatenate(hp, axis=0),
    }
    return X_mat, y, w, ets_arr, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="F1,F2,F3,F4,S15,S16,TEST")
    parser.add_argument("--models", type=str, default="xgb_hur,xgb_ets,lgb_dir,cat_dir")
    args = parser.parse_args()
    sel_folds = {x.strip() for x in args.folds.split(",") if x.strip()}
    sel_mods = {x.strip() for x in args.models.split(",") if x.strip()}

    key_to_name = {
        "xgb_hur": "gbdt_xgb_hurdle_8b_v13",
        "xgb_ets": "gbdt_xgb_ets_8b_v13",
        "lgb_dir": "gbdt_lgb_dir_8b_v13",
        "cat_dir": "gbdt_cat_dir_8b_v13",
    }
    active_keys = [k for k in ("xgb_hur", "xgb_ets", "lgb_dir", "cat_dir") if k in sel_mods]
    names = [key_to_name[k] for k in active_keys]

    t0 = time.time()
    V13_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)

    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    orig_num, orig_cat = eng.get_feature_names()
    time_idx_pos = orig_num.index("time_idx")
    tx_dow4_col = orig_num.index("tx_dow4")
    tx_dow4_after_drop = tx_dow4_col - (1 if time_idx_pos < tx_dow4_col else 0)

    extra_num = [
        "log_adi91", "log_ds_nz", "last_nz_log", "series_te_mean", "series_te_std",
        "pred_log_tx", "pred_tx_shock", "tx_conv_ratio",
        "local_13w", "local_39w", "beta_promo", "eb_vel_7_28", "ets_level",
        "q50_14", "q50_28", "q20_28", "q80_28", "q50_91", "q80_91", "max_28",
        "q50_14_minus_91", "q_iqr_28",
        "p_run_len", "p_just_start", "p_dip1", "p_dip2", "p_rel7",
        "is_eff_payday", "d_since_eff_pd", "d_to_eff_pd", "is_quake_v12",
        "loc_lead1", "loc_lag1", "loc_lead2", "loc_lag2", "comm_event", "major_event",
    ]
    num_names = [n for i, n in enumerate(orig_num) if i != time_idx_pos] + extra_num
    cat_names = orig_cat + ["series_id"]
    cat_idx = list(range(len(num_names), len(num_names) + len(cat_names)))
    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)
    print(f"[train_gbdt_v13] models={names} | num={len(num_names)}, cat={len(cat_names)}, buckets={len(HORIZON_BUCKETS_V13)}", flush=True)

    oofs = {n: np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}
    tests = {n: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}

    xgb_clf_p = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0,
    }
    xgb_pos_p = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.032, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    xgb_ets_p = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.032, "max_depth": 8, "min_child_weight": 30,
        "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0,
    }
    lgb_p = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.055,
        "num_leaves": 63, "min_child_samples": 45, "max_bin": 127,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.6,
        "reg_alpha": 2.0, "reg_lambda": 10.0, "force_col_wise": True, "n_jobs": -1, "verbose": -1,
    }

    for fs in ALL_FOLDS_AND_TEST:
        if fs.name not in sel_folds:
            continue
        ft0 = time.time()
        print(f"\n=== Fold {fs.name} (tr_end={fs.train_end}, {fs.expected_val_start}..{fs.expected_val_end}) ===", flush=True)
        promos_f = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)
        pref = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref["valid_store"], fs.cutoff)
        feats_f = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        fold_grids = {n: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}
        es_cache: dict[str, dict[str, int]] = {}

        for bname, h_lo, h_hi, rec_d, mid_s, yoy_s in HORIZON_BUCKETS_V13:
            bt0 = time.time()
            # --- 1. Inner leak-free ES on H1, H3, H5, H7 (reused for paired H2, H4, H6, H8) ---
            if bname in ES_PAIR_MAP and ES_PAIR_MAP[bname] in es_cache:
                its = es_cache[ES_PAIR_MAP[bname]]
            else:
                o_in_tr = build_bucket_origins_v13(inner_origin, h_lo, max(45, rec_d // 2), mid_s * 2, yoy_s * 2, inner_origin)
                X_itr, y_itr, w_itr, ets_itr, meta_itr = extract_v13_matrix(
                    eng, pref, o_in_tr, h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                    adi91, ds_nz, last_nz, te_mean, te_std, feats_f, cal_v12, hol_v12,
                    ref_idx=inner_origin, cutoff_inclusive=inner_origin, is_training=True,
                )
                X_ies, y_ies, _, ets_ies, meta_ies = extract_v13_matrix(
                    eng, pref, np.array([inner_origin], dtype=np.int32), h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                    adi91, ds_nz, last_nz, te_mean, te_std, feats_f, cal_v12, hol_v12,
                    ref_idx=tr_end, cutoff_inclusive=tr_end, is_training=True,
                )
                assert int(meta_itr["t_idx"].max()) <= inner_origin
                assert int(meta_ies["t_idx"].max()) <= tr_end

                z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
                z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)
                p_itr = (y_itr > 0.0).astype(np.float32)
                p_ies = (y_ies > 0.0).astype(np.float32)
                mp_itr = y_itr > 0.0
                mp_ies = y_ies > 0.0

                its = {}
                if "xgb_hur" in sel_mods:
                    dtr = xgb.QuantileDMatrix(X_itr, label=p_itr, weight=w_itr, enable_categorical=True, feature_types=ft, max_bin=256)
                    des = xgb.QuantileDMatrix(X_ies, label=p_ies, ref=dtr, enable_categorical=True, feature_types=ft)
                    bc = xgb.train(dict(xgb_clf_p, seed=42), dtr, num_boost_round=750, evals=[(des, "v")], early_stopping_rounds=40, verbose_eval=False)
                    its["xc"] = int(np.clip(round((bc.best_iteration + 1) * 1.05), 140, 750))
                    del bc, dtr, des

                    dtr = xgb.QuantileDMatrix(X_itr[mp_itr], label=z_itr[mp_itr], weight=w_itr[mp_itr], enable_categorical=True, feature_types=ft, max_bin=256)
                    des = xgb.QuantileDMatrix(X_ies[mp_ies], label=z_ies[mp_ies], ref=dtr, enable_categorical=True, feature_types=ft)
                    bp = xgb.train(dict(xgb_pos_p, seed=42), dtr, num_boost_round=950, evals=[(des, "v")], early_stopping_rounds=45, verbose_eval=False)
                    its["xp"] = int(np.clip(round((bp.best_iteration + 1) * 1.05), 160, 950))
                    del bp, dtr, des

                if "xgb_ets" in sel_mods:
                    dtr = xgb.QuantileDMatrix(X_itr, label=z_itr, weight=w_itr, base_margin=ets_itr, enable_categorical=True, feature_types=ft, max_bin=256)
                    des = xgb.QuantileDMatrix(X_ies, label=z_ies, ref=dtr, base_margin=ets_ies, enable_categorical=True, feature_types=ft)
                    be = xgb.train(dict(xgb_ets_p, seed=42), dtr, num_boost_round=850, evals=[(des, "v")], early_stopping_rounds=40, verbose_eval=False)
                    its["xe"] = int(np.clip(round((be.best_iteration + 1) * 1.05), 150, 850))
                    del be, dtr, des

                if "lgb_dir" in sel_mods:
                    dl_tr = lgb.Dataset(X_itr, label=z_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
                    dl_es = lgb.Dataset(X_ies, label=z_ies, reference=dl_tr, categorical_feature=cat_idx, free_raw_data=True)
                    ml_es = lgb.train(dict(lgb_p, seed=42), dl_tr, num_boost_round=600, valid_sets=[dl_es], callbacks=[lgb.early_stopping(40, verbose=False)])
                    its["lgb"] = int(np.clip(round((ml_es.best_iteration or 260) * 1.05), 150, 600))
                    del ml_es, dl_tr, dl_es

                if "cat_dir" in sel_mods:
                    df_itr = _build_cat_df(X_itr, num_names, cat_names)
                    df_ies = _build_cat_df(X_ies, num_names, cat_names)
                    pc_tr = Pool(df_itr, label=z_itr, weight=w_itr, cat_features=cat_names)
                    pc_es = Pool(df_ies, label=z_ies, cat_features=cat_names)
                    mc_es = CatBoostRegressor(iterations=850, learning_rate=0.06, depth=7, l2_leaf_reg=8.0, max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False)
                    mc_es.fit(pc_tr, eval_set=pc_es, early_stopping_rounds=45, verbose=False)
                    its["cat"] = int(np.clip(round((int(mc_es.get_best_iteration()) + 1) * 1.05), 180, 850))
                    del mc_es, pc_tr, pc_es, df_itr, df_ies

                es_cache[bname] = its
                del X_itr, y_itr, w_itr, ets_itr, X_ies, y_ies, ets_ies
                gc.collect()

            # --- 2. Full dense stride=1 refit on 100% <= tr_end ---
            o_full = build_bucket_origins_v13(tr_end, h_lo, rec_d, mid_s, yoy_s, tr_end)
            X_tr, y_tr, w_tr, ets_tr, meta_tr = extract_v13_matrix(
                eng, pref, o_full, h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                adi91, ds_nz, last_nz, te_mean, te_std, feats_f, cal_v12, hol_v12,
                ref_idx=tr_end, cutoff_inclusive=tr_end, is_training=True,
            )
            X_ev, _, _, ets_ev, meta_ev = extract_v13_matrix(
                eng, pref, np.array([tr_end], dtype=np.int32), h_lo, h_hi, time_idx_pos, tx_dow4_after_drop,
                adi91, ds_nz, last_nz, te_mean, te_std, feats_f, cal_v12, hol_v12,
                ref_idx=tr_end, cutoff_inclusive=tr_end, is_training=False,
            )
            assert int(meta_tr["t_idx"].max()) <= tr_end
            assert int(meta_ev["t_idx"].min()) == fs.val_start + h_lo - 1
            assert int(meta_ev["t_idx"].max()) == fs.val_start + h_hi - 1

            z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
            p_tr = (y_tr > 0.0).astype(np.float32)
            mp_tr = y_tr > 0.0
            preds_map: dict[str, np.ndarray] = {}

            if "xgb_hur" in sel_mods:
                dev = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
                dtr_c = xgb.QuantileDMatrix(X_tr, label=p_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
                pc = np.mean([xgb.train(dict(xgb_clf_p, seed=s), dtr_c, num_boost_round=its["xc"], verbose_eval=False).predict(dev) for s in (42, 2024)], axis=0)
                del dtr_c
                dtr_p = xgb.QuantileDMatrix(X_tr[mp_tr], label=z_tr[mp_tr], weight=w_tr[mp_tr], enable_categorical=True, feature_types=ft, max_bin=256)
                pm = np.mean([np.clip(xgb.train(dict(xgb_pos_p, seed=s), dtr_p, num_boost_round=its["xp"], verbose_eval=False).predict(dev), 0.0, None) for s in (142, 2124)], axis=0)
                del dtr_p, dev
                preds_map["gbdt_xgb_hurdle_8b_v13"] = np.clip(pc * pm, 0.0, 18.0)

            if "xgb_ets" in sel_mods:
                dtr_e = xgb.QuantileDMatrix(X_tr, label=z_tr, weight=w_tr, base_margin=ets_tr, enable_categorical=True, feature_types=ft, max_bin=256)
                dev_e = xgb.DMatrix(X_ev, base_margin=ets_ev, enable_categorical=True, feature_types=ft)
                p_xe = np.mean([xgb.train(dict(xgb_ets_p, seed=s), dtr_e, num_boost_round=its["xe"], verbose_eval=False).predict(dev_e) for s in (42, 2024)], axis=0)
                del dtr_e, dev_e
                assert abs(float(p_xe.mean()) - float(z_tr.mean())) < 0.8, f"ETS base_margin sanity failed: p_xe={p_xe.mean():.3f} vs z_tr={z_tr.mean():.3f}"
                preds_map["gbdt_xgb_ets_8b_v13"] = np.clip(p_xe, 0.0, 18.0)

            if "lgb_dir" in sel_mods:
                dl_tr = lgb.Dataset(X_tr, label=z_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
                p_lgb = np.mean([lgb.train(dict(lgb_p, seed=s), dl_tr, num_boost_round=its["lgb"]).predict(X_ev) for s in (42, 2024)], axis=0)
                del dl_tr
                preds_map["gbdt_lgb_dir_8b_v13"] = np.clip(p_lgb, 0.0, 18.0)
                gc.collect()

            if "cat_dir" in sel_mods:
                df_tr = _build_cat_df(X_tr, num_names, cat_names)
                df_ev = _build_cat_df(X_ev, num_names, cat_names)
                pc_tr = Pool(df_tr, label=z_tr, weight=w_tr, cat_features=cat_names)
                pc_ev = Pool(df_ev, cat_features=cat_names)
                p_cat = CatBoostRegressor(
                    iterations=its["cat"], learning_rate=0.06, depth=7, l2_leaf_reg=8.0,
                    max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False,
                ).fit(pc_tr, verbose=False).predict(pc_ev)
                del pc_tr, pc_ev, df_tr, df_ev
                preds_map["gbdt_cat_dir_8b_v13"] = np.clip(p_cat, 0.0, 18.0)

            del X_tr, y_tr, w_tr, ets_tr, X_ev, ets_ev
            gc.collect()

            hh = meta_ev["horizon"] - 1
            ss = meta_ev["store_idx"]
            ff_i = meta_ev["family_idx"]
            for nm in names:
                fold_grids[nm][hh, ss, ff_i] = preds_map[nm].astype(np.float32)

            print(
                f"  [{bname} h={h_lo}..{h_hi}] origins={len(o_full)} rows={len(z_tr):,} it={its} ({time.time()-bt0:.1f}s)",
                flush=True,
            )

        if fs.index >= 0:
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            parts = []
            for nm in names:
                oofs[nm][fs.index] = fold_grids[nm]
                r = float(np.sqrt(np.mean((fold_grids[nm][op] - yt[op]) ** 2)))
                parts.append(f"{nm.replace('gbdt_', '').replace('_v13', '')}={r:.5f}")
            print(f"  {fs.name} open-RMSLE ({time.time()-ft0:.1f}s): " + " ".join(parts), flush=True)
        else:
            for nm in names:
                tests[nm] = fold_grids[nm]
            print(f"  TEST done ({time.time()-ft0:.1f}s): " + " ".join(f"{nm}={fold_grids[nm].mean():.4f}" for nm in names), flush=True)

        del feats_f
        gc.collect()

    print("\n================ STRICT 6-FOLD GBDT v13 RESULTS ================")
    for nm in names:
        m = evaluate_oof_v11(oofs[nm], panel, label=nm)
        y_f4 = panel.log_sales[1624:1688].reshape(4, 16, N_STORES, N_FAMILIES)
        hs = [float(np.sqrt(np.mean((oofs[nm][:4, h] - y_f4[:, h]) ** 2))) for h in range(16)]
        print(f"    Horizon: h1={hs[0]:.5f} h2={hs[1]:.5f} h3={hs[2]:.5f} h4-8={np.mean(hs[3:8]):.5f} h9-16={np.mean(hs[8:]):.5f}")
        save_model_preds(nm, oofs[nm], tests[nm], {"family": "gbdt_v13", "buckets": HORIZON_BUCKETS_V13, "metrics": m}, out_dir=V13_DIR)

    if len(names) > 1:
        eq = sum(oofs[nm] for nm in names) / float(len(names))
        evaluate_oof_v11(eq, panel, label="gbdt_v13_eq")
    print(f"\nSaved {len(names)} v13 GBDT models to {V13_DIR} in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
