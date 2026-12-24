"""Step 3 (v11): Clean leak-free GBDT baseline across ALL 6 strict folds + TEST.

Fixes every validation flaw identified in v10:
  1. NO outer validation fold used for early stopping! Each fold finds `best_iter` on a
     strictly non-overlapping internal 16-day holdout (`inner_val = [cutoff-16 .. cutoff-1]`,
     training origins `<= cutoff-32`), then refits on 100% of data `< cutoff` with
     `int(round(best_iter * 1.05))` rounds.
  2. Uses per-fold causally repaired promotions from `promos_repaired_v11.npz`.
  3. DROPS raw `time_idx` (prevents tree extrapolation cliff & Fold 4 upward drift).
  4. Replaces fixed `days_to_sept1` with exact per-year Sierra school start dates
     (`2017-09-04`, `2016-09-05`, `2015-09-07`, ...).
  5. Adds explicit `series_id = store * 33 + family` (native cat for CatBoost, causal shrunk
     mean/std for XGB/LGB) + intermittent-demand features (`ADI_91`, `days_since_nz`,
     `last_nz_log`).
  6. Faster recency decay (`half_life = 200` days) and safe `S15` (`cutoff=957`) origin bounds.

Trains 3 genuinely diverse GBDT families:
  - `gbdt_xgb_hurdle_v11`: XGB GPU two-stage hurdle (`P(y>0) * E[z|y>0]`)
  - `gbdt_lgb_tweedie_v11`: LightGBM Tweedie regression (`p=1.25` on raw sales -> log1p)
  - `gbdt_cat_series_v11`: CatBoost GPU RMSE on log1p(sales) with native `series_id`

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.train_gbdt_v11`.
"""

from __future__ import annotations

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
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    SIERRA_SCHOOL_START_DATES,
    evaluate_oof_v11,
    get_repaired_promos_for_fold,
    load_panel_v11,
    save_model_preds,
)
from src.data_utils import load_raw_tables
from src.panel_features_v3 import PROMO_BIN_EDGES, CausalPanelEngineV3


def apply_promos_to_engine(eng: CausalPanelEngineV3, promos: np.ndarray) -> None:
    """Replace engine's promo tensors with fold-specific causally repaired promos."""
    p = np.asarray(promos, dtype=np.float32)
    eng.promos = p
    eng.promo_log = np.log1p(np.clip(p, 0.0, None)).astype(np.float32)
    eng.promo_bins = np.digitize(p, PROMO_BIN_EDGES).astype(np.int8)
    p_df = pd.DataFrame(eng.promo_log.reshape(eng.T, -1))
    eng.promo_ma7 = p_df.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(eng.T, eng.n_stores, eng.n_families)
    eng.promo_ma28 = p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(eng.T, eng.n_stores, eng.n_families)
    eng.promo_rmean90 = p_df.rolling(90, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(eng.T, eng.n_stores, eng.n_families)
    eng.promo_rstd90 = p_df.rolling(90, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float32).reshape(eng.T, eng.n_stores, eng.n_families)
    eng.promo_diff1 = np.zeros_like(eng.promo_log)
    eng.promo_diff1[1:] = eng.promo_log[1:] - eng.promo_log[:-1]
    eng.promo_store_sum = eng.promo_log.sum(axis=2)
    eng.promo_fam_mean = eng.promo_log.mean(axis=1)


def patch_exact_sierra_dates(eng: CausalPanelEngineV3) -> None:
    """Replace fixed `days_to_sept1` inside `eng.exog_day` with exact per-year Sierra school start dates."""
    if "days_to_sept1" in eng.exog_day_names:
        col_idx = eng.exog_day_names.index("days_to_sept1")
        vals = np.empty(eng.T, dtype=np.float32)
        for i, dt in enumerate(eng.full_dates):
            s_str = SIERRA_SCHOOL_START_DATES.get(dt.year, f"{dt.year}-09-01")
            vals[i] = float((pd.Timestamp(s_str) - dt).days) / 30.0
        eng.exog_day[:, col_idx] = vals
        eng.days_to_sept1_arr = vals


def compute_v11_intermittent_arrays(raw_sales: np.ndarray, valid_store: np.ndarray, cutoff: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal intermittent-demand state indexed by origin `o` (sees only days `< o`)."""
    T, S, F = raw_sales.shape
    sales_c = raw_sales[:cutoff]
    valid_c = np.broadcast_to(valid_store[:cutoff, :, None], sales_c.shape)
    pos_c = (sales_c > 0.0) & valid_c

    ds_nz = np.full((cutoff + 1, S, F), 120.0, dtype=np.float32)
    last_nz = np.zeros((cutoff + 1, S, F), dtype=np.float32)
    cur_ds = np.full((S, F), 120.0, dtype=np.float32)
    cur_val = np.zeros((S, F), dtype=np.float32)
    log_c = np.log1p(np.clip(sales_c, 0.0, None)).astype(np.float32)
    for t in range(cutoff):
        ds_nz[t] = cur_ds
        last_nz[t] = cur_val
        pt = pos_c[t]
        vt = valid_c[t]
        cur_ds = np.where(pt, 0.0, np.where(vt, np.minimum(cur_ds + 1.0, 120.0), cur_ds))
        cur_val = np.where(pt, log_c[t], cur_val)
    ds_nz[cutoff] = cur_ds
    last_nz[cutoff] = cur_val

    # Prefix sums for ADI_91
    pref_pos = np.zeros((cutoff + 1, S, F), dtype=np.float32)
    pref_val = np.zeros((cutoff + 1, S, F), dtype=np.float32)
    np.cumsum(pos_c.astype(np.float32), axis=0, out=pref_pos[1:])
    np.cumsum(valid_c.astype(np.float32), axis=0, out=pref_val[1:])
    adi91 = np.full((cutoff + 1, S, F), 91.0, dtype=np.float32)
    for o in range(1, cutoff + 1):
        lo = max(0, o - 91)
        p_sum = pref_pos[o] - pref_pos[lo]
        v_sum = pref_val[o] - pref_val[lo]
        adi91[o] = np.clip(v_sum / np.maximum(p_sum, 0.5), 1.0, 91.0)
    return adi91, ds_nz, last_nz


def build_safe_origins(cutoff_idx: int, max_origin_exclusive: int | None = None, stride_bg: int = 38, stride_rec: int = 6) -> np.ndarray:
    """Compact RAM-safe origin list (~55 origins, ~1.2M rows) working cleanly even for S15 (cutoff=957)."""
    hi = cutoff_idx if max_origin_exclusive is None else min(cutoff_idx, max_origin_exclusive)
    lo_min = 90
    if hi <= lo_min + 1:
        return np.array([max(56, hi - 1)], dtype=np.int32)
    parts = []
    # Year-over-year windows (if history permits)
    for lag, step in ((730, 8), (365, 5)):
        a = max(lo_min, cutoff_idx - lag - 25)
        b = min(hi, cutoff_idx - lag + 25)
        if b > a:
            parts.append(np.arange(a, b, step, dtype=np.int32))
    # Background
    bg_a = max(lo_min, cutoff_idx - 760)
    bg_b = min(hi, max(lo_min, cutoff_idx - 105))
    if bg_b > bg_a:
        parts.append(np.arange(bg_a, bg_b, stride_bg, dtype=np.int32))
    # Recent
    rec_a = max(lo_min, cutoff_idx - 105)
    rec_b = min(hi, max(lo_min, cutoff_idx - 15))
    if rec_b > rec_a:
        parts.append(np.arange(rec_a, rec_b, stride_rec, dtype=np.int32))
    # Partial-horizon origins right up to hi-1 (every 2 days keeps RAM lean while covering final 2w)
    part_a = max(lo_min, hi - 15)
    if hi > part_a:
        parts.append(np.arange(part_a, hi, 2, dtype=np.int32))
    if not parts:
        return np.arange(lo_min, hi, 3, dtype=np.int32)
    origins = np.unique(np.concatenate(parts))
    return origins[(origins >= lo_min) & (origins < hi)]


def compute_causal_series_te(raw_sales: np.ndarray, valid_store: np.ndarray, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal global-shrunk series mean & std in log1p space computed strictly on days < cutoff."""
    log_c = np.log1p(np.clip(raw_sales[:cutoff], 0.0, None)).astype(np.float64)
    v_c = valid_store[:cutoff].astype(np.float64)[:, :, None]
    cnt = np.broadcast_to(v_c.sum(axis=0), (N_STORES, N_FAMILIES))
    s1 = (log_c * v_c).sum(axis=0)
    s2 = ((log_c ** 2) * v_c).sum(axis=0)
    fam_mean = (log_c * v_c).sum(axis=(0, 1)) / np.maximum(v_c.sum(axis=(0, 1)), 1.0)
    prior = np.broadcast_to(fam_mean[None, :], (N_STORES, N_FAMILIES))
    alpha = 20.0
    te_mean = (s1 + alpha * prior) / (cnt + alpha)
    raw_var = np.maximum(0.0, s2 / np.maximum(cnt, 1.0) - (s1 / np.maximum(cnt, 1.0)) ** 2)
    te_std = np.sqrt(raw_var)
    return te_mean.astype(np.float32), te_std.astype(np.float32)


def extract_v11_matrix(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    drop_num_idx: int,
    adi91: np.ndarray,
    ds_nz: np.ndarray,
    last_nz: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    ref_idx: int,
    half_life: float,
    cutoff_idx: int,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Extract matrix with `time_idx` dropped and `ADI`/`ds_nz`/`last_nz`/`series_te`/`series_id` added."""
    Xp, cp, yp, tp, sp, fp, op = [], [], [], [], [], [], []
    hp = []
    chunk = 8
    for i in range(0, len(origins), chunk):
        Xb, cb, yb, mb = eng.extract_origin_horizon_batch(
            pref,
            origins[i : i + chunk],
            is_training=is_training,
            h_min=1,
            h_max=HORIZON,
            cutoff_idx=cutoff_idx if is_training else None,
        )
        if len(yb) == 0:
            continue
        # Drop time_idx column
        Xb = np.delete(Xb, drop_num_idx, axis=1)
        o_i = mb["origin_idx"]
        s_i = mb["store_idx"]
        f_i = mb["family_idx"]
        # origin_idx is inclusive last observed day; intermittent arrays at idx `k` observe days `< k`, so use `o_i + 1`
        o_next = np.clip(o_i + 1, 0, adi91.shape[0] - 1)
        extra = np.column_stack(
            [
                np.log1p(adi91[o_next, s_i, f_i]),
                np.log1p(ds_nz[o_next, s_i, f_i]),
                last_nz[o_next, s_i, f_i],
                te_mean[s_i, f_i],
                te_std[s_i, f_i],
            ]
        ).astype(np.float32)
        Xp.append(np.concatenate([Xb, extra], axis=1))
        # Add series_id = s * 33 + f as last categorical column
        ser_id = (s_i * N_FAMILIES + f_i).astype(np.float32)[:, None]
        cp.append(np.concatenate([cb.astype(np.float32), ser_id], axis=1))
        yp.append(yb)
        tp.append(mb["t_idx"])
        sp.append(s_i)
        fp.append(f_i)
        op.append(o_i)
        hp.append(mb["horizon"])

    X_num = np.concatenate(Xp, axis=0)
    X_cat = np.concatenate(cp, axis=0)
    X_mat = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)
    del Xp, cp, X_num, X_cat
    y = np.concatenate(yp, axis=0).astype(np.float32)
    t_idx = np.concatenate(tp, axis=0)
    age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
    w = np.power(0.5, age / half_life).astype(np.float32)
    meta = {
        "t_idx": t_idx,
        "store_idx": np.concatenate(sp, axis=0),
        "family_idx": np.concatenate(fp, axis=0),
        "origin_idx": np.concatenate(op, axis=0),
        "horizon": np.concatenate(hp, axis=0),
    }
    return X_mat, y, w, meta


def _to_grid(preds: np.ndarray, meta: dict[str, np.ndarray]) -> np.ndarray:
    """Convert flat 16-day horizon predictions to (16, 54, 33) grid."""
    grid = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    h = meta["horizon"] - 1
    s = meta["store_idx"]
    f = meta["family_idx"]
    grid[h, s, f] = preds.astype(np.float32)
    return grid


def _fit_xgb_es(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray,
    X_es: np.ndarray, y_es: np.ndarray,
    ft: list[str], params: dict, max_rounds: int = 1200, early_stop: int = 50,
) -> int:
    dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
    des = xgb.QuantileDMatrix(X_es, label=y_es, ref=dtr, enable_categorical=True, feature_types=ft)
    bst = xgb.train(dict(params, seed=42), dtr, num_boost_round=max_rounds, evals=[(des, "v")], early_stopping_rounds=early_stop, verbose_eval=False)
    bi = int(bst.best_iteration) + 1
    del bst, dtr, des
    gc.collect()
    return bi


def _fit_xgb_refit(
    X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_pred: np.ndarray,
    ft: list[str], params: dict, n_rounds: int, seeds: tuple[int, ...] = (42, 2024),
) -> np.ndarray:
    dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
    dpred = xgb.DMatrix(X_pred, enable_categorical=True, feature_types=ft)
    preds = []
    for s in seeds:
        bst = xgb.train(dict(params, seed=s), dtr, num_boost_round=n_rounds, verbose_eval=False)
        preds.append(bst.predict(dpred))
        del bst
    del dtr, dpred
    gc.collect()
    return np.mean(preds, axis=0).astype(np.float32)


def _build_cat_df(X_mat: np.ndarray, num_names: list[str], cat_names: list[str]) -> pd.DataFrame:
    n_num = len(num_names)
    df = pd.DataFrame(X_mat[:, :n_num], columns=num_names)
    for j, cn in enumerate(cat_names):
        df[cn] = X_mat[:, n_num + j].astype(np.int32)
    return df


def main() -> None:
    t0 = time.time()
    panel = load_panel_v11(verify_dates=True)
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)

    orig_num, orig_cat = eng.get_feature_names()
    time_idx_pos = orig_num.index("time_idx")
    num_names = [n for i, n in enumerate(orig_num) if i != time_idx_pos] + [
        "log_adi91", "log_ds_nz", "last_nz_log", "series_te_mean", "series_te_std"
    ]
    cat_names = orig_cat + ["series_id"]
    ft = ["q"] * len(num_names) + ["c"] * len(cat_names)
    print(f"[train_gbdt_v11] dropped time_idx@{time_idx_pos} | num={len(num_names)}, cat={len(cat_names)}", flush=True)

    half_life = 200.0
    oof_xgb = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    oof_lgb = np.zeros_like(oof_xgb)
    oof_cat = np.zeros_like(oof_xgb)
    test_xgb = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test_lgb = np.zeros_like(test_xgb)
    test_cat = np.zeros_like(test_xgb)

    iter_log: dict[str, dict[str, int]] = {}

    xgb_clf_p = {
        "tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.04, "max_depth": 7, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0,
    }
    xgb_reg_p = {
        "tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse",
        "learning_rate": 0.03, "max_depth": 8, "min_child_weight": 25,
        "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.5, "reg_lambda": 8.0,
    }
    lgb_tw_p = {
        "objective": "tweedie", "tweedie_variance_power": 1.25, "metric": "tweedie",
        "learning_rate": 0.06, "num_leaves": 63, "min_child_samples": 40, "max_bin": 127,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.6,
        "reg_alpha": 2.0, "reg_lambda": 8.0, "force_col_wise": True, "n_jobs": -1, "verbose": -1,
    }

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        print(f"\n=== Fold {fs.name} (cutoff={fs.cutoff}, {fs.expected_val_start}..{fs.expected_val_end}) ===", flush=True)
        # Swap in per-fold causally repaired promotions
        promos_f = get_repaired_promos_for_fold(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)

        # Prefix tables strictly masked at train_end (date `cutoff - 1`)
        mask_date = panel.dates[fs.train_end].date()
        pref = eng.build_causal_prefix_tables(mask_after_date=mask_date)
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref["valid_store"], fs.cutoff)

        # Inner leak-free holdout: inner_val = [train_end-15 .. train_end], inner_tr origins <= train_end-32
        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        o_inner_tr = build_safe_origins(inner_origin, max_origin_exclusive=inner_origin - HORIZON + 1)
        X_in_tr, y_in_tr, w_in_tr, _ = extract_v11_matrix(
            eng, pref, o_inner_tr, time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
            ref_idx=inner_origin, half_life=half_life, cutoff_idx=inner_origin, is_training=True,
        )
        X_in_es, y_in_es, _, meta_in_es = extract_v11_matrix(
            eng, pref, np.array([inner_origin], dtype=np.int32), time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
            ref_idx=tr_end, half_life=half_life, cutoff_idx=tr_end, is_training=True,
        )
        assert int(meta_in_es["t_idx"].max()) <= tr_end, "Inner ES leaked past train_end!"
        z_in_tr = np.log1p(np.clip(y_in_tr, 0.0, None)).astype(np.float32)
        z_in_es = np.log1p(np.clip(y_in_es, 0.0, None)).astype(np.float32)
        p_in_tr = (y_in_tr > 0.0).astype(np.float32)
        p_in_es = (y_in_es > 0.0).astype(np.float32)
        mp_in_tr = y_in_tr > 0.0
        mp_in_es = y_in_es > 0.0

        # Inner early stopping (NEVER touches outer validation fold!)
        bi_xc = _fit_xgb_es(X_in_tr, p_in_tr, w_in_tr, X_in_es, p_in_es, ft, xgb_clf_p, max_rounds=800, early_stop=45)
        bi_xr = _fit_xgb_es(X_in_tr[mp_in_tr], z_in_tr[mp_in_tr], w_in_tr[mp_in_tr], X_in_es[mp_in_es], z_in_es[mp_in_es], ft, xgb_reg_p, max_rounds=1100, early_stop=50)
        n_xc = int(np.clip(round(bi_xc * 1.05), 150, 900))
        n_xr = int(np.clip(round(bi_xr * 1.05), 180, 1200))

        # 2. LGB Tweedie (fast RAM-safe histogram)
        cat_idx = list(range(len(num_names), len(num_names) + len(cat_names)))
        dtr_l = lgb.Dataset(X_in_tr, label=y_in_tr, weight=w_in_tr, categorical_feature=cat_idx, free_raw_data=True)
        des_l = lgb.Dataset(X_in_es, label=y_in_es, reference=dtr_l, categorical_feature=cat_idx, free_raw_data=True)
        ml_es = lgb.train(
            dict(lgb_tw_p, seed=42), dtr_l, num_boost_round=650,
            valid_sets=[des_l], callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        n_lgb = int(np.clip(round((ml_es.best_iteration or 300) * 1.05), 150, 650))
        del ml_es, dtr_l, des_l

        # Inner early stop for CatBoost GPU
        df_itr = _build_cat_df(X_in_tr, num_names, cat_names)
        df_ies = _build_cat_df(X_in_es, num_names, cat_names)
        p_ctr = Pool(df_itr, label=z_in_tr, weight=w_in_tr, cat_features=cat_names)
        p_ces = Pool(df_ies, label=z_in_es, cat_features=cat_names)
        mc_es = CatBoostRegressor(
            iterations=1100, learning_rate=0.055, depth=7, l2_leaf_reg=7.0,
            max_ctr_complexity=1, random_seed=42, task_type="GPU", verbose=False,
        )
        mc_es.fit(p_ctr, eval_set=p_ces, early_stopping_rounds=55, verbose=False)
        n_cat = int(np.clip(round((int(mc_es.get_best_iteration()) + 1) * 1.05), 200, 1100))
        del mc_es, p_ctr, p_ces, df_itr, df_ies, X_in_tr, y_in_tr, w_in_tr, X_in_es, y_in_es
        gc.collect()

        iter_log[fs.name] = {"xgb_clf": n_xc, "xgb_pos": n_xr, "lgb_tw": n_lgb, "cat_ser": n_cat}
        print(f"  Inner ES -> refit iters: xgb=({n_xc},{n_xr}), lgb_tw={n_lgb}, cat_ser={n_cat}", flush=True)

        # Full refit on 100% of data <= train_end (strictly < cutoff)
        o_full = build_safe_origins(tr_end)
        X_tr, y_tr, w_tr, meta_tr = extract_v11_matrix(
            eng, pref, o_full, time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
            ref_idx=tr_end, half_life=half_life, cutoff_idx=tr_end, is_training=True,
        )
        assert int(meta_tr["t_idx"].max()) <= tr_end, "Training leaked past train_end!"
        X_ev, _, _, meta_ev = extract_v11_matrix(
            eng, pref, np.array([tr_end], dtype=np.int32), time_idx_pos, adi91, ds_nz, last_nz, te_mean, te_std,
            ref_idx=tr_end, half_life=half_life, cutoff_idx=tr_end, is_training=False,
        )
        assert int(meta_ev["t_idx"].min()) == fs.val_start and int(meta_ev["t_idx"].max()) == fs.val_end, (
            f"Eval date mismatch: got {meta_ev['t_idx'].min()}..{meta_ev['t_idx'].max()}, expected {fs.val_start}..{fs.val_end}"
        )
        z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
        p_tr = (y_tr > 0.0).astype(np.float32)
        mp_tr = y_tr > 0.0
        print(f"  Refit origins={len(o_full)} rows={len(X_tr):,} ev_rows={len(X_ev):,}", flush=True)

        # 1. XGB Hurdle (2 seeds)
        pc = _fit_xgb_refit(X_tr, p_tr, w_tr, X_ev, ft, xgb_clf_p, n_rounds=n_xc, seeds=(42, 2024))
        pm = _fit_xgb_refit(X_tr[mp_tr], z_tr[mp_tr], w_tr[mp_tr], X_ev, ft, xgb_reg_p, n_rounds=n_xr, seeds=(142, 2124))
        pred_xgb_log = np.clip(pc * np.clip(pm, 0.0, None), 0.0, 18.0)

        # 2. LGB Tweedie (1 seed on RAM-safe matrix, fast & low-variance with colsample=0.6)
        dtr_f = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        ml = lgb.train(dict(lgb_tw_p, seed=42), dtr_f, num_boost_round=n_lgb)
        pred_lgb_log = np.clip(np.log1p(np.clip(ml.predict(X_ev), 0.0, None)), 0.0, 18.0).astype(np.float32)
        del ml, dtr_f
        gc.collect()

        # 3. CatBoost GPU with native series_id (2 seeds, max_ctr_complexity=1 for RAM/speed)
        df_tr = _build_cat_df(X_tr, num_names, cat_names)
        df_ev = _build_cat_df(X_ev, num_names, cat_names)
        p_tr_c = Pool(df_tr, label=z_tr, weight=w_tr, cat_features=cat_names)
        p_ev_c = Pool(df_ev, cat_features=cat_names)
        pc_list = []
        for s in (42, 2024):
            mc = CatBoostRegressor(
                iterations=n_cat, learning_rate=0.055, depth=7, l2_leaf_reg=7.0,
                max_ctr_complexity=1, random_seed=s, task_type="GPU", verbose=False,
            )
            mc.fit(p_tr_c, verbose=False)
            pc_list.append(np.clip(mc.predict(p_ev_c), 0.0, 18.0))
            del mc
        pred_cat_log = np.mean(pc_list, axis=0).astype(np.float32)
        del df_tr, df_ev, p_tr_c, p_ev_c, X_tr, y_tr, w_tr, X_ev
        gc.collect()

        gx = _to_grid(pred_xgb_log, meta_ev)
        gl = _to_grid(pred_lgb_log, meta_ev)
        gc_ = _to_grid(pred_cat_log, meta_ev)

        if fs.index >= 0:
            oof_xgb[fs.index] = gx
            oof_lgb[fs.index] = gl
            oof_cat[fs.index] = gc_
            y_true_f = panel.log_sales[fs.val_start : fs.val_end + 1]
            op_f = panel.opened[fs.val_start : fs.val_end + 1, :, None]
            op_b = np.broadcast_to(op_f, y_true_f.shape)
            r_x = float(np.sqrt(np.mean((gx[op_b] - y_true_f[op_b]) ** 2)))
            r_l = float(np.sqrt(np.mean((gl[op_b] - y_true_f[op_b]) ** 2)))
            r_c = float(np.sqrt(np.mean((gc_[op_b] - y_true_f[op_b]) ** 2)))
            print(f"  {fs.name} open-RMSLE ({time.time()-ft0:.1f}s): xgb_hur={r_x:.5f} lgb_tw={r_l:.5f} cat_ser={r_c:.5f}", flush=True)
        else:
            test_xgb = gx
            test_lgb = gl
            test_cat = gc_
            print(f"  TEST done ({time.time()-ft0:.1f}s): logmean xgb={gx.mean():.4f} lgb={gl.mean():.4f} cat={gc_.mean():.4f}", flush=True)

    print("\n================ STRICT 6-FOLD GBDT v11 BASELINE ================")
    m_x = evaluate_oof_v11(oof_xgb, panel, label="gbdt_xgb_hurdle_v11")
    m_l = evaluate_oof_v11(oof_lgb, panel, label="gbdt_lgb_tweedie_v11")
    m_c = evaluate_oof_v11(oof_cat, panel, label="gbdt_cat_series_v11")
    m_avg = evaluate_oof_v11((oof_xgb + oof_lgb + oof_cat) / 3.0, panel, label="gbdt_eq3_v11")

    save_model_preds("gbdt_xgb_hurdle_v11", oof_xgb, test_xgb, {"family": "gbdt", "half_life": half_life, "iters": iter_log, "metrics": m_x})
    save_model_preds("gbdt_lgb_tweedie_v11", oof_lgb, test_lgb, {"family": "gbdt", "half_life": half_life, "iters": iter_log, "metrics": m_l})
    save_model_preds("gbdt_cat_series_v11", oof_cat, test_cat, {"family": "gbdt", "half_life": half_life, "iters": iter_log, "metrics": m_c})
    print(f"\nSaved all 3 clean GBDT v11 models in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
