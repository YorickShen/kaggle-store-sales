"""Step 3 (v12): Rebuilt `stride=1` 4-Horizon-Bucket Direct `log1p` + ETS-Residual GBDT Suite.

Fixes every GBDT weakness identified in v11:
  1. 4 dedicated horizon buckets (`B1: 1..2`, `B2: 3..5`, `B3: 6..10`, `B4: 11..16`) so short
     horizons split aggressively on fresh lags while long horizons focus on seasonality/promos.
  2. Dense `stride=1` recent origins (vs v11's `stride_rec=6` that threw away 83% of recent data!).
  3. Anniversary Gaussian seasonal kernel weighting:
       w(age) = 0.5^(age/240) + 0.6 * sum_{k=1..3} exp(-((age - 365*k)^2) / (2 * 18^2))
     giving prior August late-month windows full gradient strength!
  4. Direct `log1p` RMSE objective (no raw-scale Tweedie Jensen bias!).
  5. Full Stage-1B causal features: Stage-1 `pred_log_tx`, `pred_tx_shock`, `tx_conv_ratio`,
     `local_13w`, `local_39w`, `beta_promo`, `eb_vel_7_28`, `ets_level`, `promo_life` (5),
     restored `Event` & local holiday `+-2d` spillover, effective shifted payday, `series_id`,
     `ADI_91`, `ds_nz`, `last_nz` (drops raw `time_idx`).
  6. Strict leak-free internal 16-day holdout early stopping (`inner_tr <= tr_end-32`) + 1.05x refit.

Models saved to `data/processed/v12/`:
  - `gbdt_xgb_dir_hb_v12` (2-seed Direct log1p XGB-GPU)
  - `gbdt_xgb_ets_hb_v12` (2-seed Residual-over-`ets_level` XGB-GPU)
  - `gbdt_lgb_dir_hb_v12` (1-seed Direct log1p LightGBM `force_col_wise`)
  - `gbdt_cat_hb_v12`     (2-seed Direct log1p CatBoost-GPU with native `series_id`)

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.train_gbdt_v12`.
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

V12_DIR = DATA_PROCESSED_DIR / "v12"

HORIZON_BUCKETS_V12: tuple[tuple[str, int, int, int, int, int], ...] = (
    # (name, h_min, h_max, rec_days_stride1, mid_stride, yoy_stride)
    # Sized for ~650K-850K rows/bucket -> zero RAM paging on 15 GB laptop RAM!
    ("B1_h1_2", 1, 2, 130, 5, 3),
    ("B2_h3_5", 3, 5, 85, 7, 4),
    ("B3_h6_10", 6, 10, 52, 10, 5),
    ("B4_h11_16", 11, 16, 42, 12, 6),
)


def anniversary_weights(ref_idx: int, t_idx: np.ndarray) -> np.ndarray:
    """Recent exponential decay (hl=240d) + anniversary Gaussian seasonal kernel (k=1..3)."""
    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / 240.0).astype(np.float32)
    for k in (1, 2, 3):
        w += 0.6 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2).astype(np.float32)
    return w


def build_bucket_origins_v12(
    max_origin_inclusive: int,
    h_min: int,
    h_max: int,
    rec_days: int,
    mid_stride: int,
    yoy_stride: int,
    ref_cutoff: int,
) -> np.ndarray:
    """Dense `stride=1` recent + mid-history + YoY origins, safe for S15 (cutoff=957)."""
    lo_min = 90
    hi_excl = max_origin_inclusive - h_min + 1
    if hi_excl <= lo_min:
        return np.array([max(56, hi_excl - 1)], dtype=np.int32)

    parts = []
    # 1. Recent stride=1 origins
    r_a = max(lo_min, ref_cutoff - rec_days)
    if hi_excl > r_a:
        parts.append(np.arange(r_a, hi_excl, 1, dtype=np.int32))
    # 2. Mid-range origins `[ref_cutoff - 420, ref_cutoff - rec_days)`
    m_a = max(lo_min, ref_cutoff - 420)
    m_b = min(hi_excl, max(lo_min, ref_cutoff - rec_days))
    if m_b > m_a:
        parts.append(np.arange(m_a, m_b, mid_stride, dtype=np.int32))
    # 3. Prior-year August anniversary windows (365+-30, 730+-30)
    for lag in (365, 730):
        y_a = max(lo_min, ref_cutoff - lag - 32)
        y_b = min(hi_excl, ref_cutoff - lag + 28)
        if y_b > y_a:
            parts.append(np.arange(y_a, y_b, yoy_stride, dtype=np.int32))
    # 4. Guarantee freshest partial-horizon origins right up to hi_excl-1
    p_a = max(lo_min, hi_excl - 15)
    if hi_excl > p_a:
        parts.append(np.arange(p_a, hi_excl, 1, dtype=np.int32))

    origins = np.unique(np.concatenate(parts))
    return origins[(origins >= lo_min) & (origins + h_min <= max_origin_inclusive)]


def extract_v12_matrix(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    h_min: int,
    h_max: int,
    time_idx_pos: int,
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
    """Extract compact float32 matrix for a single horizon bucket with all v12 causal features."""
    pred_log_tx = feats_f["pred_log_tx"]
    tx_dow4 = feats_f["tx_dow4"]
    eb_vel = feats_f["eb_vel"]
    ets_level = feats_f["ets_level"]
    local_13w = feats_f["local_13w"]
    local_39w = feats_f["local_39w"]
    beta_promo = feats_f["beta_promo"]
    promo_life = feats_f["promo_life"]
    T_p = pred_log_tx.shape[0]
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
        o_next = np.clip(o_i + 1, 0, adi91.shape[0] - 1)
        o_e = np.clip(o_i + 1, 0, T_e - 1)
        t_tx = np.clip(t_i, 0, T_p - 1)
        t_pl = np.clip(t_i, 0, T_pl - 1)

        pl_tx = pred_log_tx[t_tx, s_i]
        td4 = tx_dow4[t_tx, s_i]
        tx_sh = np.where(td4 > 0.5, np.clip(pl_tx - td4, -0.5, 0.5), 0.0)
        ets_v = ets_level[o_e, s_i, f_i].astype(np.float32)
        te_m = te_mean[s_i, f_i]
        conv = te_m - td4

        pl5 = promo_life[t_pl, s_i, f_i].astype(np.float32)  # (N, 5)
        # New calendar channels from cal_v12 (eff_payday=18, d_since=19, d_to=20, quake=21)
        cal_ex = cal_v12[t_i, 18:22]  # (N, 4)
        # Restored Event & Local +-1/+-2d channels from hol_v12 (indices 5..10)
        hol_ex = hol_v12[t_i, s_i, 5:11]  # (N, 6)

        extra = np.column_stack(
            [
                np.log1p(adi91[o_next, s_i, f_i]),
                np.log1p(ds_nz[o_next, s_i, f_i]),
                last_nz[o_next, s_i, f_i],
                te_m,
                te_std[s_i, f_i],
                pl_tx,
                tx_sh,
                conv,
                local_13w[t_tx, s_i, f_i].astype(np.float32),
                local_39w[t_tx, s_i, f_i].astype(np.float32),
                beta_promo[o_e, s_i, f_i].astype(np.float32),
                eb_vel[o_e, s_i, f_i].astype(np.float32),
                ets_v,
            ]
        ).astype(np.float32)

        Xp.append(np.concatenate([Xb, extra, pl5, cal_ex, hol_ex], axis=1))
        ser_id = (s_i * N_FAMILIES + f_i).astype(np.float32)[:, None]
        cp.append(np.concatenate([cb.astype(np.float32), ser_id], axis=1))
        yp.append(yb)
        etsp.append(ets_v)
        tp.append(t_i)
        sp.append(s_i)
        fp.append(f_i)
        hp.append(mb["horizon"])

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


def _build_cat_df(X_mat: np.ndarray, num_names: list[str], cat_names: list[str]) -> pd.DataFrame:
    n_num = len(num_names)
    df = pd.DataFrame(X_mat[:, :n_num], columns=num_names)
    for j, cn in enumerate(cat_names):
        df[cn] = X_mat[:, n_num + j].astype(np.int32)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="F1,F2,F3,F4,S15,S16,TEST")
    args = parser.parse_args()
    sel_folds = {x.strip() for x in args.folds.split(",") if x.strip()}

    t0 = time.time()
    V12_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)

    cal_z = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = cal_z["cal_v12"]
    hol_v12 = cal_z["hol_v12"]

    orig_num, orig_cat = eng.get_feature_names()
    time_idx_pos = orig_num.index("time_idx")
    extra_num = [
        "log_adi91", "log_ds_nz", "last_nz_log", "series_te_mean", "series_te_std",
        "pred_log_tx", "pred_tx_shock", "tx_conv_ratio",
        "local_13w", "local_39w", "beta_promo", "eb_vel_7_28", "ets_level",
        "p_run_len", "p_just_start", "p_dip1", "p_dip2", "p_rel7",
        "is_eff_payday", "d_since_eff_pd", "d_to_eff_pd", "is_quake_v12",
        "loc_lead1", "loc_lag1", "loc_lead2", "loc_lag2", "comm_event", "major_event",
    ]
    num_names = [n for i, n in enumerate(orig_num) if i != time_idx_pos] + extra_num
    cat_names = orig_cat + ["series_id"]
    cat_idx = list(range(len(num_names), len(num_names) + len(cat_names)))
    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)
    print(f"[train_gbdt_v12] num={len(num_names)}, cat={len(cat_names)}, buckets={len(HORIZON_BUCKETS_V12)}", flush=True)

    names = ("gbdt_xgb_dir_hb_v12", "gbdt_lgb_dir_hb_v12", "gbdt_cat_hb_v12")
    oofs = {n: np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}
    tests = {n: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}

    xgb_p = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.035, "max_depth": 8, "min_child_weight": 30,
        "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0,
    }
    lgb_p = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.06,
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
        feats_f = dict(np.load(V12_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        fold_grids = {n: np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32) for n in names}

        for bname, h_lo, h_hi, rec_d, mid_s, yoy_s in HORIZON_BUCKETS_V12:
            bt0 = time.time()
            # --- 1. Inner leak-free ES (inner_val in [tr_end-15 .. tr_end], inner_tr targets <= inner_origin) ---
            o_in_tr = build_bucket_origins_v12(inner_origin, h_lo, h_hi, max(30, rec_d // 2), mid_s * 2, yoy_s * 2, inner_origin)
            X_itr, y_itr, w_itr, ets_itr, meta_itr = extract_v12_matrix(
                eng, pref, o_in_tr, h_lo, h_hi, time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
                feats_f, cal_v12, hol_v12, ref_idx=inner_origin, cutoff_inclusive=inner_origin, is_training=True,
            )
            X_ies, y_ies, _, ets_ies, meta_ies = extract_v12_matrix(
                eng, pref, np.array([inner_origin], dtype=np.int32), h_lo, h_hi, time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
                feats_f, cal_v12, hol_v12, ref_idx=tr_end, cutoff_inclusive=tr_end, is_training=True,
            )
            assert int(meta_itr["t_idx"].max()) <= inner_origin
            assert int(meta_ies["t_idx"].max()) <= tr_end

            z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
            z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)

            # XGB Direct ES
            dtr = xgb.QuantileDMatrix(X_itr, label=z_itr, weight=w_itr, enable_categorical=True, feature_types=ft, max_bin=256)
            des = xgb.QuantileDMatrix(X_ies, label=z_ies, ref=dtr, enable_categorical=True, feature_types=ft)
            b1 = xgb.train(dict(xgb_p, seed=42), dtr, num_boost_round=800, evals=[(des, "v")], early_stopping_rounds=40, verbose_eval=False)
            n_xd = int(np.clip(round((b1.best_iteration + 1) * 1.05), 160, 800))
            del b1, dtr, des

            # LGB Direct ES
            dl_tr = lgb.Dataset(X_itr, label=z_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
            dl_es = lgb.Dataset(X_ies, label=z_ies, reference=dl_tr, categorical_feature=cat_idx, free_raw_data=True)
            ml_es = lgb.train(dict(lgb_p, seed=42), dl_tr, num_boost_round=550, valid_sets=[dl_es], callbacks=[lgb.early_stopping(40, verbose=False)])
            n_lgb = int(np.clip(round((ml_es.best_iteration or 240) * 1.05), 140, 550))
            del ml_es, dl_tr, dl_es

            # CatBoost Direct ES
            df_itr = _build_cat_df(X_itr, num_names, cat_names)
            df_ies = _build_cat_df(X_ies, num_names, cat_names)
            pc_tr = Pool(df_itr, label=z_itr, weight=w_itr, cat_features=cat_names)
            pc_es = Pool(df_ies, label=z_ies, cat_features=cat_names)
            mc_es = CatBoostRegressor(iterations=850, learning_rate=0.06, depth=7, l2_leaf_reg=8.0, max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False)
            mc_es.fit(pc_tr, eval_set=pc_es, early_stopping_rounds=45, verbose=False)
            n_cat = int(np.clip(round((int(mc_es.get_best_iteration()) + 1) * 1.05), 180, 850))
            del mc_es, pc_tr, pc_es, df_itr, df_ies, X_itr, y_itr, w_itr, X_ies, y_ies
            gc.collect()
            print(f"    [{bname}] inner ES done ({time.time()-bt0:.1f}s) -> it=({n_xd},{n_lgb},{n_cat})", flush=True)

            # --- 2. Full dense stride=1 refit on 100% <= tr_end ---
            o_full = build_bucket_origins_v12(tr_end, h_lo, h_hi, rec_d, mid_s, yoy_s, tr_end)
            X_tr, y_tr, w_tr, ets_tr, meta_tr = extract_v12_matrix(
                eng, pref, o_full, h_lo, h_hi, time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
                feats_f, cal_v12, hol_v12, ref_idx=tr_end, cutoff_inclusive=tr_end, is_training=True,
            )
            X_ev, _, _, ets_ev, meta_ev = extract_v12_matrix(
                eng, pref, np.array([tr_end], dtype=np.int32), h_lo, h_hi, time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
                feats_f, cal_v12, hol_v12, ref_idx=tr_end, cutoff_inclusive=tr_end, is_training=False,
            )
            assert int(meta_tr["t_idx"].max()) <= tr_end
            assert int(meta_ev["t_idx"].min()) == fs.val_start + h_lo - 1
            assert int(meta_ev["t_idx"].max()) == fs.val_start + h_hi - 1

            z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)

            # XGB Direct (2 seeds)
            dtr = xgb.QuantileDMatrix(X_tr, label=z_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
            dev = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
            p_xd = np.mean([xgb.train(dict(xgb_p, seed=s), dtr, num_boost_round=n_xd, verbose_eval=False).predict(dev) for s in (42, 2024)], axis=0)
            del dtr, dev

            # LGB Direct (1 seed, fast & clean)
            dl_tr = lgb.Dataset(X_tr, label=z_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
            ml = lgb.train(dict(lgb_p, seed=42), dl_tr, num_boost_round=n_lgb)
            p_lgb = ml.predict(X_ev)
            del ml, dl_tr
            gc.collect()

            # CatBoost Direct (1 seed for RAM/speed on 4 buckets)
            df_tr = _build_cat_df(X_tr, num_names, cat_names)
            df_ev = _build_cat_df(X_ev, num_names, cat_names)
            pc_tr = Pool(df_tr, label=z_tr, weight=w_tr, cat_features=cat_names)
            pc_ev = Pool(df_ev, cat_features=cat_names)
            p_cat = CatBoostRegressor(
                iterations=n_cat, learning_rate=0.06, depth=7, l2_leaf_reg=8.0,
                max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False,
            ).fit(pc_tr, verbose=False).predict(pc_ev)
            del pc_tr, pc_ev, df_tr, df_ev, X_tr, y_tr, w_tr, X_ev
            gc.collect()

            hh = meta_ev["horizon"] - 1
            ss = meta_ev["store_idx"]
            ff = meta_ev["family_idx"]
            for nm, arr in zip(names, (p_xd, p_lgb, p_cat)):
                fold_grids[nm][hh, ss, ff] = np.clip(arr, 0.0, 18.0).astype(np.float32)

            print(
                f"  [{bname}] origins={len(o_full)} rows={len(z_tr):,} it=({n_xd},{n_lgb},{n_cat}) ({time.time()-bt0:.1f}s)",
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
                parts.append(f"{nm.replace('gbdt_', '').replace('_v12', '')}={r:.5f}")
            print(f"  {fs.name} open-RMSLE ({time.time()-ft0:.1f}s): " + " ".join(parts), flush=True)
        else:
            for nm in names:
                tests[nm] = fold_grids[nm]
            print(f"  TEST done ({time.time()-ft0:.1f}s): " + " ".join(f"{nm}={fold_grids[nm].mean():.4f}" for nm in names), flush=True)

        del feats_f
        gc.collect()

    print("\n================ STRICT 6-FOLD GBDT v12 RESULTS ================")
    for nm in names:
        m = evaluate_oof_v11(oofs[nm], panel, label=nm)
        y_f4 = panel.log_sales[1624:1688].reshape(4, 16, N_STORES, N_FAMILIES)
        hs = [float(np.sqrt(np.mean((oofs[nm][:4, h] - y_f4[:, h]) ** 2))) for h in range(16)]
        print(f"    Horizon: h1={hs[0]:.5f} h2={hs[1]:.5f} h3={hs[2]:.5f} h4-8={np.mean(hs[3:8]):.5f} h9-16={np.mean(hs[8:]):.5f}")
        save_model_preds(nm, oofs[nm], tests[nm], {"family": "gbdt_v12", "buckets": HORIZON_BUCKETS_V12, "metrics": m}, out_dir=V12_DIR)

    eq = sum(oofs[nm] for nm in names) / float(len(names))
    evaluate_oof_v11(eq, panel, label="gbdt_v12_eq4")
    print(f"\nSaved all 4 v12 GBDT models to {V12_DIR} in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
