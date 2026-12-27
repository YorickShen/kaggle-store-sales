"""H3 / v18_06: Promo-Transition & Medium-Count Specialist (Extra-Trees LightGBM).

Targets verified v16 error goldmines (zero Chronos-3 weight!):
  - `promo_started` (0 -> >0) bias = -0.0179 & `promo_ended` (>0 -> 0) bias = +0.0076
  - Medium-count occasional-zero band (`0 < zr91 < 0.40`, 51.4% of ALL MSE)
  - Bursty right-skewed families (`GROCERY II` pos_bias=-0.124, `LINGERIE`, `HARDWARE`)
  - Store 52 cold-start ramp (`bias = -0.0325`) & post-payday Aug 16 surge (`bias = -0.0641`)

Strict `< o` causality for EVERY row (both historical training origins and eval fold):
  - `promo_trans` (8 ch) & `cal18` (3 ch): strictly read `<= t` (known future promo/calendar).
  - `zr14/28/91/180`, `in_med_zr`, `sf_promo_lift_eb`, `fam_promo_lift`, `sf_prate91`,
    `store_age_log`, `is_young_store`, `store_ramp_vel`: exact O(1) prefix sums strictly `< o_e`.
  - `pos_q50_91, pos_q80_91, pos_skew_91, burst_ratio_91`: precomputed weekly strictly `< o_e`.
  - `croston_interm` (6 ch): exact sequential state strictly `< o_e`.

Supports `--objective regression` (`log1p` RMSE) and `--objective tweedie` (raw-sales Tweedie
with `tweedie_variance_power=1.35`, mapped back via `log1p`) for fast F4 smoke A/B.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_promo_lgb_v18 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_promo_lgb_v18 --smoke-test --objective regression
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_promo_lgb_v18 --objective regression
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
from src.features_v18 import (
    compute_causal_calendar_v18,
    compute_causal_promo_elasticity,
    compute_promo_transition_features,
)
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import (
    apply_promos_to_engine,
    compute_causal_series_te,
    compute_v11_intermittent_arrays,
    patch_exact_sierra_dates,
)
from src.train_gbdt_v12 import HORIZON_BUCKETS_V12
from src.train_gbdt_v13 import build_bucket_origins_v13
from src.train_gbdt_v14 import _extract_v14_matrix
from src.train_intermittent_gbdt_v17 import compute_croston_interm_arrays

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V18_DIR = DATA_PROCESSED_DIR / "v18"


def build_causal_v18_feature_bundle(
    panel: PanelV11,
    raw_sales: np.ndarray,
    log_sales: np.ndarray,
    opened: np.ndarray,
    promos_fold: np.ndarray,
    cutoff: int,
    min_origin_for_cache: int = 56,
) -> dict[str, np.ndarray]:
    """Precompute strictly causal v18 arrays up to `cutoff` (eval at `cutoff`, future up to `cutoff+H`)."""
    T_end = cutoff + HORIZON
    raw = np.asarray(raw_sales[:cutoff], dtype=np.float32)
    y = np.asarray(log_sales[:cutoff], dtype=np.float32)
    op = np.asarray(opened[:cutoff], dtype=bool)
    op_f = op.astype(np.float64)[:, :, None]
    pr_hist = (np.asarray(promos_fold[:cutoff], dtype=np.float32) > 0.0).astype(np.float64)

    # 1. Known promo-transition & calendar features (strictly <= t, truncated at T_end)
    promo_trans = compute_promo_transition_features(promos_fold[:T_end])  # (T_end, 54, 33, 8)
    cal18 = compute_causal_calendar_v18(panel, T_end)  # (T_end, 54, 3)

    # 2. Exact O(1) prefix-sum zero rates (14, 28, 91, 180) + promo rate 91
    is_z = ((raw == 0.0) & (op_f > 0.5)).astype(np.float64)
    cs_z = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_o = np.zeros((cutoff + 1, N_STORES, 1), dtype=np.float64)
    cs_pr = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_z[1:] = np.cumsum(is_z, axis=0)
    cs_o[1:] = np.cumsum(op_f, axis=0)
    cs_pr[1:] = np.cumsum(pr_hist * op_f, axis=0)

    o = np.arange(cutoff + 1)
    zr = np.zeros((cutoff + 1, N_STORES, N_FAMILIES, 4), dtype=np.float32)
    for ci, w in enumerate((14, 28, 91, 180)):
        lo = np.maximum(0, o - w)
        oc = np.maximum(cs_o[o] - cs_o[lo], 1.0)
        zr[..., ci] = np.clip((cs_z[o] - cs_z[lo]) / oc, 0.0, 1.0).astype(np.float32)

    lo91 = np.maximum(0, o - 91)
    sf_pr91 = np.clip((cs_pr[o] - cs_pr[lo91]) / np.maximum(cs_o[o] - cs_o[lo91], 1.0), 0.0, 1.0).astype(np.float32)

    # 3. Exact causal store age & ramp velocity (strictly < o)
    fo_idx = np.full(N_STORES, cutoff, dtype=np.int32)
    for s in range(N_STORES):
        idxs = np.flatnonzero(op[:, s])
        if len(idxs) > 0:
            fo_idx[s] = int(idxs[0])
    age = np.maximum(o[:, None] - fo_idx[None, :], 0).astype(np.float32)  # (cutoff+1, 54)
    store_age_log = np.log1p(age).astype(np.float32)
    is_young_store = (age < 180.0).astype(np.float32)

    s_day_mean = y.mean(axis=2).astype(np.float64)  # (cutoff, 54)
    cs_sm = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
    cs_sm[1:] = np.cumsum(s_day_mean * op.astype(np.float64), axis=0)
    lo14 = np.maximum(0, o - 14)
    lo56 = np.maximum(0, o - 56)
    mu14 = (cs_sm[o] - cs_sm[lo14]) / np.maximum(cs_o[o, :, 0] - cs_o[lo14, :, 0], 1.0)
    mu56 = (cs_sm[o] - cs_sm[lo56]) / np.maximum(cs_o[o, :, 0] - cs_o[lo56, :, 0], 1.0)
    store_ramp_vel = (mu14 - mu56).astype(np.float32)

    # 4. Exact O(1) prefix-sum EB promo elasticity (365d trailing window strictly < o)
    mp = ((op_f > 0.5) & (pr_hist > 0.5)).astype(np.float64)
    m0 = ((op_f > 0.5) & (pr_hist <= 0.5)).astype(np.float64)
    cs_np = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_n0 = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_sp = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_s0 = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    yd = y.astype(np.float64)
    cs_np[1:] = np.cumsum(mp, axis=0)
    cs_n0[1:] = np.cumsum(m0, axis=0)
    cs_sp[1:] = np.cumsum(yd * mp, axis=0)
    cs_s0[1:] = np.cumsum(yd * m0, axis=0)

    lo365 = np.maximum(0, o - 365)
    np_w = cs_np[o] - cs_np[lo365]
    n0_w = cs_n0[o] - cs_n0[lo365]
    sp_w = cs_sp[o] - cs_sp[lo365]
    s0_w = cs_s0[o] - cs_s0[lo365]

    fnp = np_w.sum(axis=1, keepdims=True)
    fn0 = n0_w.sum(axis=1, keepdims=True)
    fmp = np.where(fnp > 0, sp_w.sum(axis=1, keepdims=True) / np.maximum(fnp, 1.0), 0.0)
    fm0 = np.where(fn0 > 0, s0_w.sum(axis=1, keepdims=True) / np.maximum(fn0, 1.0), 0.0)
    fam_lift = np.where((fnp > 0) & (fn0 > 0), np.clip(fmp - fm0, -1.5, 2.5), 0.0)  # (cut+1, 1, 33)

    has_both = (np_w > 0) & (n0_w > 0)
    raw_lift = np.where(
        has_both,
        np.clip(sp_w / np.maximum(np_w, 1.0) - s0_w / np.maximum(n0_w, 1.0), -1.5, 2.5),
        fam_lift,
    )
    eff_n = np.where(has_both, (np_w * n0_w) / np.maximum(np_w + n0_w, 1.0), 0.0)
    eb_k = 15.0
    sf_lift_eb = ((eff_n * raw_lift + eb_k * fam_lift) / (eff_n + eb_k)).astype(np.float32)

    # 5. Weekly-grid bursty/right-skew quantiles strictly <= o (using exact cutoff at eval)
    # Build lookup index `week_grid[t] <= t` strictly causal!
    step = 28
    grid_pts = list(range(max(0, min_origin_for_cache), cutoff, step))
    if not grid_pts or grid_pts[-1] != cutoff:
        grid_pts.append(cutoff)
    grid_pts_arr = np.array(grid_pts, dtype=np.int32)
    n_g = len(grid_pts_arr)
    g_skew = np.zeros((n_g, N_STORES, N_FAMILIES, 2), dtype=np.float32)  # [pos_skew_91, burst_ratio_91]
    for gi, gp in enumerate(grid_pts):
        lo_g = max(0, gp - 91)
        if gp <= lo_g:
            continue
        pos_m = (raw[lo_g:gp] > 0.0) & op[lo_g:gp, :, None]
        yf = np.where(pos_m, y[lo_g:gp], np.nan).reshape(gp - lo_g, N_STORES * N_FAMILIES)
        hp = np.any(np.isfinite(yf), axis=0)
        if hp.any():
            ys = yf[:, hp]
            qs = np.nanquantile(ys, (0.50, 0.80), axis=0).astype(np.float32)
            q50, q80 = qs[0], qs[1]
            mx = np.nanmax(ys, axis=0).astype(np.float32)
            g_skew[gi, :, :, 0].reshape(-1)[hp] = np.clip(q80 - q50, 0.0, 10.0)
            g_skew[gi, :, :, 1].reshape(-1)[hp] = np.clip(mx / np.maximum(q50, 0.25), 0.0, 20.0)

    # Map every exclusive origin o -> largest grid_pt <= o
    g_map = np.clip(np.searchsorted(grid_pts_arr, o, side="right") - 1, 0, n_g - 1).astype(np.int32)

    return {
        "promo_trans": promo_trans,
        "cal18": cal18,
        "zr": zr,
        "sf_pr91": sf_pr91,
        "sf_lift_eb": sf_lift_eb,
        "fam_lift": fam_lift[:, 0, :].astype(np.float32),
        "store_age_log": store_age_log,
        "is_young_store": is_young_store,
        "store_ramp_vel": store_ramp_vel,
        "g_skew": g_skew,
        "g_map": g_map,
    }


def extract_v18_matrix(
    eng: CausalPanelEngineV3,
    pref: dict[str, np.ndarray],
    origins: np.ndarray,
    h_min: int,
    h_max: int,
    tip: int,
    td4: int,
    adi91: np.ndarray,
    ds_nz: np.ndarray,
    last_nz: np.ndarray,
    te_mean: np.ndarray,
    te_std: np.ndarray,
    feats_13: dict[str, np.ndarray],
    feats_14: dict[str, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    croston_arr: np.ndarray,
    v18_b: dict[str, np.ndarray],
    ref_idx: int,
    cutoff_inclusive: int,
    n_cat: int,
    is_training: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """`_extract_v14_matrix` + 6 Croston + 26 v18 promo-transition/medband/ramp/cal features."""
    X14, y, w, meta = _extract_v14_matrix(
        eng, pref, origins, h_min, h_max, tip, td4,
        adi91, ds_nz, last_nz, te_mean, te_std,
        feats_13, feats_14, cal_v12, hol_v12,
        ref_idx=ref_idx, cutoff_inclusive=cutoff_inclusive, n_cat=n_cat, is_training=is_training,
    )
    t_i = meta["t_idx"]
    h_i = meta["horizon"]
    s_i = meta["store_idx"]
    f_i = meta["family_idx"]
    o_e = np.clip(t_i - h_i + 1, 0, croston_arr.shape[0] - 1)
    gi = v18_b["g_map"][o_e]

    zr_row = v18_b["zr"][o_e, s_i, f_i]  # (N, 4)
    in_med_zr = ((zr_row[:, 2] > 0.0) & (zr_row[:, 2] < 0.40)).astype(np.float32)

    extra = np.column_stack(
        [
            # 6 Croston-SBA
            croston_arr[o_e, s_i, f_i],
            # 8 promo transitions (strictly <= t_i)
            v18_b["promo_trans"][t_i, s_i, f_i],
            # 3 causal promo elasticity (strictly < o_e)
            v18_b["sf_lift_eb"][o_e, s_i, f_i],
            v18_b["fam_lift"][o_e, f_i],
            v18_b["sf_pr91"][o_e, s_i, f_i],
            # 7 zero rates + medband + bursty skew (strictly < o_e)
            zr_row,
            in_med_zr,
            v18_b["g_skew"][gi, s_i, f_i],
            # 3 store cold-start ramp (strictly < o_e)
            v18_b["store_age_log"][o_e, s_i],
            v18_b["is_young_store"][o_e, s_i],
            v18_b["store_ramp_vel"][o_e, s_i],
            # 3 calendar v18
            v18_b["cal18"][t_i, s_i],
        ]
    ).astype(np.float32)

    X_out = np.concatenate([X14[:, :-n_cat], extra, X14[:, -n_cat:]], axis=1).astype(np.float32)
    del X14, extra
    return X_out, y, w, meta


def print_v18_f4_diag(pred_f4: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    y_raw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    err = pred_f4 - yt
    r_all = float(np.sqrt(np.mean(err ** 2)))
    r_32 = float(np.sqrt(np.mean(err[..., m32] ** 2)))
    z_mse = float(np.sum((err ** 2)[y_raw == 0.0]) / (np.sum(err ** 2) + 1e-12))

    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    c32 = float(np.corrcoef((err[..., m32]).ravel(), ((v16 - yt)[..., m32]).ravel())[0, 1])

    # Slice diagnostics: GROCERY II, LINGERIE, Store 52, promo_started/ended
    g2_i = panel.family_to_idx["GROCERY II"]
    li_i = panel.family_to_idx["LINGERIE"]
    g2_r = float(np.sqrt(np.mean(err[:, :, g2_i] ** 2)))
    li_r = float(np.sqrt(np.mean(err[:, :, li_i] ** 2)))
    s52_b = float(err[:, 51, :].mean())
    pf = load_promos_v12(panel, fs.name)[: fs.cutoff + HORIZON]
    pt = compute_promo_transition_features(pf)[fs.val_start : fs.val_end + 1]
    ps_m = pt[..., 0] > 0.5
    pe_m = pt[..., 1] > 0.5
    ps_b = float(err[ps_m].mean()) if ps_m.any() else 0.0
    pe_b = float(err[pe_m].mean()) if pe_m.any() else 0.0

    print(
        f"[smoke-test] {name} ({elapsed:.1f}s): F4_all33={r_all:.5f} F4_32f={r_32:.5f} "
        f"F4_bias={err.mean():+.5f} z_mse={z_mse:.4f} corr32={c32:.4f}\n"
        f"  Slices: GROCERY_II={g2_r:.4f} LINGERIE={li_r:.4f} S52_bias={s52_b:+.4f} "
        f"p_start_bias={ps_b:+.4f} p_end_bias={pe_b:+.4f}",
        flush=True,
    )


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

    fs = FOLDS_V11[3]  # F4
    cut = fs.cutoff
    promos_orig = load_promos_v12(panel, fs.name)
    f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

    def _run_at(pan: PanelV11, promos_in: np.ndarray, origin_incl: int, cut_lim: int, is_tr: bool) -> np.ndarray:
        ec = copy.copy(eng)
        ec.raw_sales = pan.raw_sales.copy()
        ec.log_sales = pan.log_sales.copy()
        ec.raw_tx = pan.raw_tx.copy()
        ec.tx_present = pan.tx_present.copy()
        ec.opened = pan.opened.copy()
        apply_promos_to_engine(ec, promos_in)
        pref = ec.build_causal_prefix_tables(mask_after_date=pan.dates[cut_lim - 1].date())
        a, d, l = compute_v11_intermittent_arrays(ec.raw_sales, pref["valid_store"], cut_lim)
        tm, ts = compute_causal_series_te(ec.raw_sales, pref["valid_store"], cut_lim)
        cr = compute_croston_interm_arrays(ec.raw_sales, pref["valid_store"], cut_lim)
        vb = build_causal_v18_feature_bundle(pan, ec.raw_sales, ec.log_sales, ec.opened, promos_in, cut_lim)
        X, _, _, _ = extract_v18_matrix(
            ec, pref, np.array([origin_incl], dtype=np.int32), 1, HORIZON, tip, td4,
            a, d, l, tm, ts, f13, f14, cal_v12, hol_v12, cr, vb,
            ref_idx=origin_incl, cutoff_inclusive=origin_incl, n_cat=n_cat, is_training=is_tr,
        )
        return X

    rng = np.random.default_rng(42)
    # 1. Eval origin counterfactual: perturb t >= fs.cutoff (sales/tx/opened) & t >= fs.cutoff+H (promos)
    pan_p = PanelV11(**{k: getattr(panel, k) for k in panel.__dataclass_fields__})
    rs = panel.raw_sales.copy(); rs[cut:] = rng.uniform(0.0, 500.0, size=rs[cut:].shape).astype(np.float32)
    tx = panel.raw_tx.copy(); tx[cut:] = rng.uniform(100.0, 5000.0, size=tx[cut:].shape).astype(np.float32)
    op = panel.opened.copy(); op[cut:] = ~op[cut:]
    pan_p.raw_sales, pan_p.log_sales, pan_p.raw_tx, pan_p.opened = rs, np.log1p(rs).astype(np.float32), tx, op
    pr_p = promos_orig.copy(); pr_p[cut + HORIZON:] = rng.uniform(0.0, 50.0, size=pr_p[cut + HORIZON:].shape).astype(np.float32)

    X1 = _run_at(panel, promos_orig, fs.train_end, cut, False)
    X2 = _run_at(pan_p, pr_p, fs.train_end, cut, False)
    d_ev = float(np.max(np.abs(np.nan_to_num(X1) - np.nan_to_num(X2))))
    assert d_ev == 0.0, f"Eval leak: max_abs_diff={d_ev}"

    # 2. Strict interior origin counterfactual (o = 1576 < fs.cutoff)
    o_in = 1576
    pan_pi = PanelV11(**{k: getattr(panel, k) for k in panel.__dataclass_fields__})
    rsi = panel.raw_sales.copy(); rsi[o_in:] = rng.uniform(0.0, 500.0, size=rsi[o_in:].shape).astype(np.float32)
    txi = panel.raw_tx.copy(); txi[o_in:] = rng.uniform(100.0, 5000.0, size=txi[o_in:].shape).astype(np.float32)
    opi = panel.opened.copy(); opi[o_in:] = ~opi[o_in:]
    pan_pi.raw_sales, pan_pi.log_sales, pan_pi.raw_tx, pan_pi.opened = rsi, np.log1p(rsi).astype(np.float32), txi, opi
    pr_pi = promos_orig.copy(); pr_pi[o_in + HORIZON:] = rng.uniform(0.0, 50.0, size=pr_pi[o_in + HORIZON:].shape).astype(np.float32)
    # Use eval=False so targets aren't masked by perturbed opened[t >= o_in]
    Xi1 = _run_at(panel, promos_orig, o_in - 1, o_in, False)
    Xi2 = _run_at(pan_pi, pr_pi, o_in - 1, o_in, False)
    d_in = float(np.max(np.abs(np.nan_to_num(Xi1) - np.nan_to_num(Xi2))))
    assert d_in == 0.0, f"Interior origin leak: max_abs_diff={d_in}"
    print(f"[self-test] promo_lgb_v18 PASSED: eval_diff={d_ev}, inner_1576_diff={d_in}, ncols={X1.shape[1]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", choices=["regression", "tweedie"], default="regression")
    parser.add_argument("--tweedie-power", type=float, default=1.35)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _self_test(panel)
        return

    t0 = time.time()
    V18_DIR.mkdir(parents=True, exist_ok=True)
    name = args.name or ("gbdt_lgb_promo_et_v18" if args.objective == "regression" else "gbdt_lgb_promo_tw_v18")

    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    orig_num, orig_cat = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    td4 = orig_num.index("tx_dow4") - (1 if tip < orig_num.index("tx_dow4") else 0)
    n_num = (len(orig_num) - 1) + 37 + 15 + 6 + 26
    n_cat = len(orig_cat) + 1
    cat_idx = list(range(n_num, n_num + n_cat))

    params = {
        "objective": args.objective,
        "metric": "rmse" if args.objective == "regression" else "tweedie",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 45,
        "max_bin": 127,
        "extra_trees": True,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.55,
        "reg_alpha": 2.0,
        "reg_lambda": 12.0,
        "force_col_wise": True,
        "n_jobs": args.n_jobs,
        "verbose": -1,
    }
    if args.objective == "tweedie":
        params["tweedie_variance_power"] = args.tweedie_power

    seed_list = [42 + 100 * i for i in range(args.seeds)]

    def _run_fold(fs) -> np.ndarray:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)
        pref = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        te_mean, te_std = compute_causal_series_te(eng.raw_sales, pref["valid_store"], fs.cutoff)
        cr = compute_croston_interm_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        v18_b = build_causal_v18_feature_bundle(panel, eng.raw_sales, panel.log_sales, pref["valid_store"], promos_f, fs.cutoff)
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        grid = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
        es_cache: dict[str, int] = {}

        for bname, h_lo, h_hi, rec_d, mid_s, yoy_s in HORIZON_BUCKETS_V12:
            o_in = build_bucket_origins_v13(inner_origin, h_lo, max(45, rec_d // 2), mid_s * 2, yoy_s * 2, inner_origin)
            X_itr, y_itr, w_itr, _ = extract_v18_matrix(
                eng, pref, o_in, h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, inner_origin, inner_origin, n_cat, True,
            )
            X_ies, y_ies, _, _ = extract_v18_matrix(
                eng, pref, np.array([inner_origin], dtype=np.int32), h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, tr_end, tr_end, n_cat, True,
            )
            yt_tr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32) if args.objective == "regression" else np.clip(y_itr, 0.0, None).astype(np.float32)
            yt_es = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32) if args.objective == "regression" else np.clip(y_ies, 0.0, None).astype(np.float32)

            dtr = lgb.Dataset(X_itr, label=yt_tr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
            des = lgb.Dataset(X_ies, label=yt_es, reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
            m_es = lgb.train(
                dict(params, seed=42), dtr, num_boost_round=1100, valid_sets=[des],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            best_it = int(np.clip(round((m_es.best_iteration or 300) * 1.05), 140, 1100))
            del m_es, dtr, des, X_itr, y_itr, w_itr, X_ies, y_ies
            gc.collect()

            o_full = build_bucket_origins_v13(tr_end, h_lo, rec_d, mid_s, yoy_s, tr_end)
            X_tr, y_tr, w_tr, _ = extract_v18_matrix(
                eng, pref, o_full, h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, tr_end, tr_end, n_cat, True,
            )
            X_ev, _, _, meta_ev = extract_v18_matrix(
                eng, pref, np.array([tr_end], dtype=np.int32), h_lo, h_hi, tip, td4, adi91, ds_nz, last_nz, te_mean, te_std,
                f13, f14, cal_v12, hol_v12, cr, v18_b, tr_end, tr_end, n_cat, False,
            )
            yt_f = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32) if args.objective == "regression" else np.clip(y_tr, 0.0, None).astype(np.float32)
            df = lgb.Dataset(X_tr, label=yt_f, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
            preds_s = []
            for sd in seed_list:
                p_raw = lgb.train(dict(params, seed=sd), df, num_boost_round=best_it).predict(X_ev)
                if args.objective == "tweedie":
                    p_log = np.log1p(np.clip(p_raw, 0.0, None))
                else:
                    p_log = np.clip(p_raw, 0.0, 18.0)
                preds_s.append(p_log)
            del df, X_tr, y_tr, w_tr, X_ev
            gc.collect()
            grid[meta_ev["horizon"] - 1, meta_ev["store_idx"], meta_ev["family_idx"]] = np.mean(preds_s, axis=0).astype(np.float32)
            print(f"    [{bname} h={h_lo}..{h_hi}] it={best_it}", flush=True)

        del f13, f14, cr, v18_b
        gc.collect()
        print(f"  [{name}] {fs.name:4s} done in {time.time()-ft0:.1f}s", flush=True)
        return grid

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        print_v18_f4_diag(pred_f4, panel, name, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V18_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded ckpt", flush=True)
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
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v16[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({name}, v16) = {c32:.4f}", flush=True)
    save_model_preds(name, oof, test, {"family": f"lgb_promo_{args.objective}_et_v18", "objective": args.objective, "metrics": m}, out_dir=V18_DIR)
    for p in V18_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[{name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
