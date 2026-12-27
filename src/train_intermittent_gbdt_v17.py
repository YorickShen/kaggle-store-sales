"""Direction B / Round 7 (v17): Intermittent-Aware Two-Stage Calibrated Hurdle LightGBM.

Zero LightGBM weight existed in v16! This adds a genuine tree-based intermittent specialist:
  - Features: `_extract_v14_matrix` + 6 NEW strictly-causal intermittency/Croston-SBA features
    computed strictly `< origin`:
      * `zrate_14, zrate_28, zrate_91, zrate_180` (open-day zero fractions)
      * `cur_zero_streak` (log1p consecutive open days with y==0 ending at origin-1)
      * `croston_sba_log` (Croston-SBA smoothed demand rate log1p(z/p * (1 - alpha/2)))
  - Stage 1: 8-horizon-bucket LightGBM binary classifier `P(y > 0 | X)` + inner-holdout Platt calibration
  - Stage 2: 8-horizon-bucket LightGBM conditional positive regressor `E[log1p(y) | y > 0, X]`
  - Final prediction: `P_cal(y > 0 | X) * clip(E_pos, 0, 18)`
  - Strictly leak-free inner 16-day holdout ES (never touches outer validation fold).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_intermittent_gbdt_v17 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_intermittent_gbdt_v17 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_intermittent_gbdt_v17
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    evaluate_oof_v11,
    get_fold_ground_truth,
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
from src.train_gbdt_v13 import ES_PAIR_MAP, HORIZON_BUCKETS_V13, build_bucket_origins_v13
from src.train_gbdt_v14 import _extract_v14_matrix

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V17_DIR = DATA_PROCESSED_DIR / "v17"


def compute_croston_interm_arrays(
    raw_sales: np.ndarray,
    opened: np.ndarray,
    cutoff: int,
    alpha: float = 0.15,
) -> np.ndarray:
    """Strictly causal `(cutoff + 1, 54, 33, 6)` array indexed by exclusive origin `o`.

    Channels: [zrate_14, zrate_28, zrate_91, zrate_180, log_zero_streak, croston_sba_log].
    Every entry at `o` strictly reads days `< o`.
    """
    raw = raw_sales[:cutoff].astype(np.float32)
    op = opened[:cutoff, :, None].astype(np.float64)
    is_z = ((raw == 0.0) & (op > 0.5)).astype(np.float64)
    is_pos = (raw > 0.0) & (op > 0.5)

    cs_z = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_o = np.zeros((cutoff + 1, N_STORES, 1), dtype=np.float64)
    cs_z[1:] = np.cumsum(is_z, axis=0)
    cs_o[1:] = np.cumsum(op, axis=0)
    o = np.arange(cutoff + 1)

    out = np.zeros((cutoff + 1, N_STORES, N_FAMILIES, 6), dtype=np.float32)
    for ci, w in enumerate((14, 28, 91, 180)):
        lo = np.maximum(0, o - w)
        oc = np.maximum(cs_o[o] - cs_o[lo], 1.0)
        out[..., ci] = np.clip((cs_z[o] - cs_z[lo]) / oc, 0.0, 1.0).astype(np.float32)

    streak = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    z_hat = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    p_hat = np.ones((N_STORES, N_FAMILIES), dtype=np.float32)
    q_gap = np.ones((N_STORES, N_FAMILIES), dtype=np.float32)
    seen = np.zeros((N_STORES, N_FAMILIES), dtype=bool)
    sba_mult = 1.0 - 0.5 * alpha

    for ti in range(cutoff):
        out[ti, :, :, 4] = np.log1p(streak)
        out[ti, :, :, 5] = np.log1p(np.maximum(z_hat / np.maximum(p_hat, 1.0) * sba_mult, 0.0))

        op_t = op[ti, :, 0] > 0.5
        if not op_t.any():
            continue
        pos_t = is_pos[ti]
        zero_t = op_t[:, None] & (~pos_t)
        first_pos = pos_t & (~seen)
        upd_pos = pos_t & seen

        z_hat[first_pos] = raw[ti][first_pos]
        p_hat[first_pos] = q_gap[first_pos]
        z_hat[upd_pos] = (1.0 - alpha) * z_hat[upd_pos] + alpha * raw[ti][upd_pos]
        p_hat[upd_pos] = (1.0 - alpha) * p_hat[upd_pos] + alpha * q_gap[upd_pos]
        seen |= pos_t

        q_gap[pos_t] = 1.0
        q_gap[zero_t] = np.minimum(q_gap[zero_t] + 1.0, 180.0)
        streak[pos_t] = 0.0
        streak[zero_t] = np.minimum(streak[zero_t] + 1.0, 180.0)

    out[cutoff, :, :, 4] = np.log1p(streak)
    out[cutoff, :, :, 5] = np.log1p(np.maximum(z_hat / np.maximum(p_hat, 1.0) * sba_mult, 0.0))
    return out


def _extract_v17_interm_matrix(
    eng, pref, origins, h_min, h_max, time_idx_pos, tx_dow4_after_drop,
    adi91, ds_nz, last_nz, te_mean, te_std, feats_13, feats_14, cal_v12, hol_v12,
    croston_arr: np.ndarray, ref_idx: int, cutoff_inclusive: int, n_cat: int, is_training: bool = True,
):
    X14, y, w, meta = _extract_v14_matrix(
        eng, pref, origins, h_min, h_max, time_idx_pos, tx_dow4_after_drop,
        adi91, ds_nz, last_nz, te_mean, te_std, feats_13, feats_14, cal_v12, hol_v12,
        ref_idx=ref_idx, cutoff_inclusive=cutoff_inclusive, n_cat=n_cat, is_training=is_training,
    )
    t_i = meta["t_idx"]
    h_i = meta["horizon"]
    s_i = meta["store_idx"]
    f_i = meta["family_idx"]
    o_e = np.clip(t_i - h_i + 1, 0, croston_arr.shape[0] - 1)
    c6 = croston_arr[o_e, s_i, f_i]
    X_out = np.concatenate([X14[:, :-n_cat], c6, X14[:, -n_cat:]], axis=1).astype(np.float32)
    del X14, c6
    return X_out, y, w, meta


def _fit_platt(p_raw: np.ndarray, y_bin: np.ndarray) -> LogisticRegression:
    eps = 1e-6
    p_c = np.clip(p_raw, eps, 1.0 - eps)
    logit = np.log(p_c / (1.0 - p_c))[:, None]
    lr = LogisticRegression(C=1.0, max_iter=200)
    lr.fit(logit, y_bin.astype(np.int32))
    return lr


def _apply_platt(lr: LogisticRegression, p_raw: np.ndarray) -> np.ndarray:
    eps = 1e-6
    p_c = np.clip(p_raw, eps, 1.0 - eps)
    logit = np.log(p_c / (1.0 - p_c))[:, None]
    return lr.predict_proba(logit)[:, 1].astype(np.float32)


def _self_test(panel: PanelV11) -> None:
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, orig_cat = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    td4 = orig_num.index("tx_dow4") - (1 if tip < orig_num.index("tx_dow4") else 0)
    n_cat = len(orig_cat) + 1
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    fs = FOLDS_V11[3]
    cut = fs.cutoff
    promos_f = load_promos_v12(panel, fs.name)
    f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

    def _run(pan: PanelV11) -> np.ndarray:
        ec = copy.copy(eng)
        ec.raw_sales = pan.raw_sales.copy()
        ec.log_sales = pan.log_sales.copy()
        ec.raw_tx = pan.raw_tx.copy()
        ec.tx_present = pan.tx_present.copy()
        ec.opened = pan.opened.copy()
        apply_promos_to_engine(ec, promos_f)
        pref = ec.build_causal_prefix_tables(mask_after_date=pan.dates[fs.train_end].date())
        a, d, l = compute_v11_intermittent_arrays(ec.raw_sales, pref["valid_store"], cut)
        tm, ts = compute_causal_series_te(ec.raw_sales, pref["valid_store"], cut)
        cr = compute_croston_interm_arrays(ec.raw_sales, pref["valid_store"], cut)
        X, _, _, _ = _extract_v17_interm_matrix(
            ec, pref, np.array([fs.train_end], dtype=np.int32), 1, 16, tip, td4,
            a, d, l, tm, ts, f13, f14, cal_v12, hol_v12, cr, fs.train_end, fs.train_end, n_cat, is_training=False,
        )
        return X

    xc = _run(panel)
    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.tx_present = panel.tx_present.copy()
    mut.opened = panel.opened.copy()
    mut.raw_sales[cut:] = 1e6
    mut.log_sales[cut:] = np.log1p(1e6)
    mut.raw_tx[cut:] = 1e6
    mut.tx_present[cut:] = True
    mut.opened[cut:] = True
    xm = _run(mut)

    diff = float(np.max(np.abs(xc.astype(np.float64) - xm.astype(np.float64))))
    assert np.isfinite(xc).all(), "Non-finite features in gbdt_lgb_hurdle_v17!"
    assert diff == 0.0, f"LEAKAGE DETECTED in gbdt_lgb_hurdle_v17: {diff}"
    print(f"[gbdt_lgb_hurdle_v17] Zero-leakage counterfactual self-test PASSED (shape={xc.shape}, max_abs_diff={diff:.1f})")


def _print_f4_smoke_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16_f4 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
    z_m = yraw == 0.0
    z_mse = float(sq[z_m].sum() / (sq.sum() + 1e-12))
    z_bias = float(err[z_m].mean())
    corr32 = float(np.corrcoef(err[:, :, m32].ravel(), (v16_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
    w3 = ["LINGERIE", "GROCERY II", "CELEBRATION"]
    w3_str = " ".join(
        f"{k[:4]}={np.sqrt(np.mean(sq[:,:,panel.family_to_idx[k]])):.4f}(v16={np.sqrt(np.mean(((v16_f4-yt)**2)[:,:,panel.family_to_idx[k]])):.4f})"
        for k in w3
    )
    print(
        f"[smoke-test] {name} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} (v16=0.37391) | F4_32f={r_32:.5f} (v16=0.36624)\n"
        f"  corr_f4_32f_vs_v16={corr32:.4f} | z_mse={z_mse:.4f} | z_bias={z_bias:+.4f} | bias={err.mean():+.4f}\n"
        f"  Worst3: {w3_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--buckets", choices=["4", "8"], default="8")
    parser.add_argument("--unified", action="store_true", help="Single unified multi-horizon Hurdle LightGBM (fast: ~2-8 min/fold)")
    parser.add_argument("--uni-stride-mult", type=int, default=1, help="Multiply unified origin strides to control RAM/runtime")
    parser.add_argument("--name", type=str, default="gbdt_lgb_hurdle_v17")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _self_test(panel)
        return

    t0 = time.time()
    V17_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    orig_num, orig_cat = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    td4 = orig_num.index("tx_dow4") - (1 if tip < orig_num.index("tx_dow4") else 0)
    n_num = (len(orig_num) - 1) + 37 + 15 + 6
    n_cat = len(orig_cat) + 1
    cat_idx = list(range(n_num, n_num + n_cat))

    clf_p = {
        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.045,
        "num_leaves": 63, "min_child_samples": 50, "max_bin": 127,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
        "reg_alpha": 2.0, "reg_lambda": 10.0, "force_col_wise": True, "n_jobs": args.n_jobs, "verbose": -1,
    }
    pos_p = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.045,
        "num_leaves": 63, "min_child_samples": 45, "max_bin": 127,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.55,
        "reg_alpha": 2.0, "reg_lambda": 10.0, "force_col_wise": True, "n_jobs": args.n_jobs, "verbose": -1,
    }

    def _run_fold(fs) -> np.ndarray:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)
        pref = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref["valid_store"], fs.cutoff)
        cr = compute_croston_interm_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        grid = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
        es_cache: dict[str, tuple[int, int, LogisticRegression | None]] = {}

        def _run_unified() -> np.ndarray:
            # Build compact multi-horizon origin grid with `horizon` appended as numeric feature
            lo_min = 90
            sm = max(1, int(args.uni_stride_mult))
            o_parts = []
            r_a = max(lo_min, tr_end - 240)
            if tr_end > r_a:
                o_parts.append(np.arange(r_a, tr_end, 4 * sm, dtype=np.int32))
            m_a = max(lo_min, tr_end - 760)
            m_b = max(lo_min, tr_end - 240)
            if m_b > m_a:
                o_parts.append(np.arange(m_a, m_b, 14 * sm, dtype=np.int32))
            for lag in (365, 730):
                y_a = max(lo_min, tr_end - lag - 28)
                y_b = min(tr_end, tr_end - lag + 24)
                if y_b > y_a:
                    o_parts.append(np.arange(y_a, y_b, 6 * sm, dtype=np.int32))
            o_all = np.unique(np.concatenate(o_parts))
            o_all = o_all[o_all + 1 <= tr_end]
            # Split latest 1 origin block strictly before inner_origin for ES
            o_es_tr = o_all[o_all + HORIZON <= inner_origin]
            if len(o_es_tr) < 5:
                o_es_tr = o_all[:-2]

            def _extract_uni(o_arr, ref_i, cut_i, is_tr):
                Xu, yu, wu, mu = _extract_v17_interm_matrix(
                    eng, pref, o_arr, 1, HORIZON, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                    f13, f14, cal_v12, hol_v12, cr, ref_i, cut_i, n_cat, is_tr,
                )
                h_col = mu["horizon"].astype(np.float32)[:, None]
                X_out = np.concatenate([Xu[:, :-n_cat], h_col, Xu[:, -n_cat:]], axis=1).astype(np.float32)
                del Xu
                return X_out, yu, wu, mu

            # Shift cat_idx by +1 for inserted horizon numeric feature
            cat_idx_u = [c + 1 for c in cat_idx]
            X_itr, y_itr, w_itr, _ = _extract_uni(o_es_tr, inner_origin, inner_origin, True)
            X_ies, y_ies, _, _ = _extract_uni(np.array([inner_origin], dtype=np.int32), tr_end, tr_end, True)
            p_itr, p_ies = (y_itr > 0.0).astype(np.float32), (y_ies > 0.0).astype(np.float32)
            z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
            z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)
            mp_itr, mp_ies = y_itr > 0.0, y_ies > 0.0

            dc_tr = lgb.Dataset(X_itr, label=p_itr, weight=w_itr, categorical_feature=cat_idx_u, free_raw_data=True)
            dc_es = lgb.Dataset(X_ies, label=p_ies, reference=dc_tr, categorical_feature=cat_idx_u, free_raw_data=True)
            mc = lgb.train(dict(clf_p, seed=42), dc_tr, num_boost_round=700, valid_sets=[dc_es], callbacks=[lgb.early_stopping(45, verbose=False)])
            it_c = int(np.clip(round((mc.best_iteration or 220) * 1.05), 100, 700))
            platt = _fit_platt(mc.predict(X_ies), p_ies) if len(np.unique(p_ies)) > 1 else None
            del mc, dc_tr, dc_es

            dp_tr = lgb.Dataset(X_itr[mp_itr], label=z_itr[mp_itr], weight=w_itr[mp_itr], categorical_feature=cat_idx_u, free_raw_data=True)
            dp_es = lgb.Dataset(X_ies[mp_ies], label=z_ies[mp_ies], reference=dp_tr, categorical_feature=cat_idx_u, free_raw_data=True)
            mp = lgb.train(dict(pos_p, seed=42), dp_tr, num_boost_round=800, valid_sets=[dp_es], callbacks=[lgb.early_stopping(45, verbose=False)])
            it_p = int(np.clip(round((mp.best_iteration or 280) * 1.05), 120, 800))
            del mp, dp_tr, dp_es, X_itr, y_itr, w_itr, X_ies, y_ies
            gc.collect()

            X_tr, y_tr, w_tr, _ = _extract_uni(o_all, tr_end, tr_end, True)
            X_ev, _, _, meta_ev = _extract_uni(np.array([tr_end], dtype=np.int32), tr_end, tr_end, False)
            p_tr = (y_tr > 0.0).astype(np.float32)
            z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
            mp_tr = y_tr > 0.0

            dc_f = lgb.Dataset(X_tr, label=p_tr, weight=w_tr, categorical_feature=cat_idx_u, free_raw_data=True)
            pc_raw = np.mean([lgb.train(dict(clf_p, seed=s), dc_f, num_boost_round=it_c).predict(X_ev) for s in (42, 2024)], axis=0)
            pc_cal = _apply_platt(platt, pc_raw) if platt is not None else pc_raw
            del dc_f

            dp_f = lgb.Dataset(X_tr[mp_tr], label=z_tr[mp_tr], weight=w_tr[mp_tr], categorical_feature=cat_idx_u, free_raw_data=True)
            pm = np.mean([np.clip(lgb.train(dict(pos_p, seed=s), dp_f, num_boost_round=it_p).predict(X_ev), 0.0, 18.0) for s in (142, 2124)], axis=0)
            del dp_f, X_tr, y_tr, w_tr, X_ev
            gc.collect()

            grid[meta_ev["horizon"] - 1, meta_ev["store_idx"], meta_ev["family_idx"]] = np.clip(pc_cal * pm, 0.0, 18.0).astype(np.float32)
            print(f"    [UNIFIED] origins={len(o_all)} rows={len(z_tr):,} it_c={it_c} it_p={it_p}", flush=True)
            return grid

        if args.unified:
            grid = _run_unified()
            del f13, f14, cr
            gc.collect()
            print(f"  [{args.name}] {fs.name:4s} done in {time.time()-ft0:.1f}s", flush=True)
            return grid

        buckets_4 = (
            ("B1", 1, 2, 220, 3, 1),
            ("B2", 3, 5, 160, 4, 1),
            ("B3", 6, 10, 130, 5, 1),
            ("B4", 11, 16, 105, 6, 1),
        )
        bucket_specs = buckets_4 if args.buckets == "4" else HORIZON_BUCKETS_V13
        for bname, h_lo, h_hi, rec_d, mid_s, yoy_s in bucket_specs:
            if args.buckets == "8" and bname in ES_PAIR_MAP and ES_PAIR_MAP[bname] in es_cache:
                it_c, it_p, platt = es_cache[ES_PAIR_MAP[bname]]
            else:
                o_in = build_bucket_origins_v13(inner_origin, h_lo, max(45, rec_d // 2), mid_s * 2, yoy_s * 2, inner_origin)
                X_itr, y_itr, w_itr, _ = _extract_v17_interm_matrix(
                    eng, pref, o_in, h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                    f13, f14, cal_v12, hol_v12, cr, inner_origin, inner_origin, n_cat, True,
                )
                X_ies, y_ies, _, _ = _extract_v17_interm_matrix(
                    eng, pref, np.array([inner_origin], dtype=np.int32), h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                    f13, f14, cal_v12, hol_v12, cr, tr_end, tr_end, n_cat, True,
                )
                p_itr = (y_itr > 0.0).astype(np.float32)
                p_ies = (y_ies > 0.0).astype(np.float32)
                z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
                z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)
                mp_itr = y_itr > 0.0
                mp_ies = y_ies > 0.0

                dc_tr = lgb.Dataset(X_itr, label=p_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
                dc_es = lgb.Dataset(X_ies, label=p_ies, reference=dc_tr, categorical_feature=cat_idx, free_raw_data=True)
                mc = lgb.train(dict(clf_p, seed=42), dc_tr, num_boost_round=650, valid_sets=[dc_es], callbacks=[lgb.early_stopping(40, verbose=False)])
                it_c = int(np.clip(round((mc.best_iteration or 220) * 1.05), 100, 650))
                p_es_raw = mc.predict(X_ies)
                platt = _fit_platt(p_es_raw, p_ies) if len(np.unique(p_ies)) > 1 else None
                del mc, dc_tr, dc_es

                dp_tr = lgb.Dataset(X_itr[mp_itr], label=z_itr[mp_itr], weight=w_itr[mp_itr], categorical_feature=cat_idx, free_raw_data=True)
                dp_es = lgb.Dataset(X_ies[mp_ies], label=z_ies[mp_ies], reference=dp_tr, categorical_feature=cat_idx, free_raw_data=True)
                mp = lgb.train(dict(pos_p, seed=42), dp_tr, num_boost_round=750, valid_sets=[dp_es], callbacks=[lgb.early_stopping(40, verbose=False)])
                it_p = int(np.clip(round((mp.best_iteration or 260) * 1.05), 120, 750))
                del mp, dp_tr, dp_es, X_itr, y_itr, w_itr, X_ies, y_ies
                gc.collect()
                es_cache[bname] = (it_c, it_p, platt)

            o_full = build_bucket_origins_v13(tr_end, h_lo, rec_d, mid_s, yoy_s, tr_end)
            X_tr, y_tr, w_tr, _ = _extract_v17_interm_matrix(
                eng, pref, o_full, h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, tr_end, tr_end, n_cat, True,
            )
            X_ev, _, _, meta_ev = _extract_v17_interm_matrix(
                eng, pref, np.array([tr_end], dtype=np.int32), h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, tr_end, tr_end, n_cat, False,
            )
            p_tr = (y_tr > 0.0).astype(np.float32)
            z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
            mp_tr = y_tr > 0.0

            dc_f = lgb.Dataset(X_tr, label=p_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
            pc_raw = np.mean([lgb.train(dict(clf_p, seed=s), dc_f, num_boost_round=it_c).predict(X_ev) for s in (42, 2024)], axis=0)
            pc_cal = _apply_platt(platt, pc_raw) if platt is not None else pc_raw
            del dc_f

            dp_f = lgb.Dataset(X_tr[mp_tr], label=z_tr[mp_tr], weight=w_tr[mp_tr], categorical_feature=cat_idx, free_raw_data=True)
            pm = np.mean([np.clip(lgb.train(dict(pos_p, seed=s), dp_f, num_boost_round=it_p).predict(X_ev), 0.0, 18.0) for s in (142, 2124)], axis=0)
            del dp_f, X_tr, y_tr, w_tr, X_ev
            gc.collect()

            grid[meta_ev["horizon"] - 1, meta_ev["store_idx"], meta_ev["family_idx"]] = np.clip(pc_cal * pm, 0.0, 18.0).astype(np.float32)
            print(f"    [{bname} h={h_lo}..{h_hi}] it_c={it_c} it_p={it_p}", flush=True)

        del f13, f14, cr
        gc.collect()
        print(f"  [{args.name}] {fs.name:4s} done in {time.time()-ft0:.1f}s", flush=True)
        return grid

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        _print_f4_smoke_diag(pred_f4, panel, args.name, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V17_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[op]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST mean={test.mean():.4f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=args.name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_v16 = (np.load(V16_DIR / "oof_ensemble_v16.npy")[:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, v16) = {np.corrcoef(e_new, e_v16)[0, 1]:.4f}")
    save_model_preds(args.name, oof, test, {"family": "lgb_hurdle_croston_v17", "metrics": m}, out_dir=V17_DIR)
    for p in V17_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[{args.name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
