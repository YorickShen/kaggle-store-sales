"""Strictly causal shared feature builders for Store Sales v18.

All builders enforce strict temporal causality:
  - Target/sales/opened-dependent features read ONLY indices `< cutoff` (exclusive).
  - Known-future promo/calendar features take `promos_trunc` sliced strictly to `[:T_end]`
    where `T_end = origin + HORIZON`, avoiding any right-boundary `lead1` cliff.

Includes `--self-test` verifying exact zero-leakage invariance (`max_abs_diff == 0.0`)
under counterfactual perturbation of `t >= cutoff` (sales/opened) and `t >= T_end` (promos).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    load_panel_v11,
)

PROMO_TRANS_NAMES: tuple[str, ...] = (
    "promo_started",
    "promo_ended",
    "delta_lpromo_1",
    "delta_lpromo_7",
    "promo_streak_log",
    "promo_gap_log",
    "promo_heavy",
    "lpromo_rel28",
)

PROMO_ELAST_NAMES: tuple[str, ...] = (
    "sf_promo_lift_eb",
    "fam_promo_lift",
    "sf_promo_rate_91",
)

MEDBAND_RAMP_NAMES: tuple[str, ...] = (
    "zr14",
    "zr28",
    "zr91",
    "zr180",
    "in_med_zr",
    "pos_q50_91",
    "pos_q80_91",
    "pos_skew_91",
    "burst_ratio_91",
    "store_age_log",
    "is_young_store",
    "store_ramp_vel",
)

CAL_V18_NAMES: tuple[str, ...] = (
    "is_post_payday_16",
    "is_payday_15_end",
    "is_ambato_local_hol",
)


def compute_promo_transition_features(promos_trunc: np.ndarray) -> np.ndarray:
    """Compute 8 causal promo-transition features over `promos_trunc` of shape `(T_end, 54, 33)`.

    Returns float32 array `(T_end, 54, 33, 8)` with channels matching `PROMO_TRANS_NAMES`:
      0: promo_started  = ((p[t] > 0) & (p[t-1] == 0))
      1: promo_ended    = ((p[t] == 0) & (p[t-1] > 0))
      2: delta_lpromo_1 = log1p(p[t]) - log1p(p[t-1])
      3: delta_lpromo_7 = log1p(p[t]) - log1p(p[t-7])
      4: promo_streak_log = log1p(consecutive days with p > 0 up to t, capped at 180)
      5: promo_gap_log    = log1p(consecutive days with p == 0 up to t, capped at 180)
      6: promo_heavy    = (p[t] >= 10.0)
      7: lpromo_rel28   = log1p(p[t]) - trailing_28d_mean(log1p(p)[max(0, t-28):t])
    """
    p = np.clip(np.asarray(promos_trunc, dtype=np.float32), 0.0, None)
    T, S, F = p.shape
    lp = np.log1p(p)
    pos = p > 0.0

    out = np.zeros((T, S, F, 8), dtype=np.float32)

    if T > 1:
        out[1:, :, :, 0] = (pos[1:] & (~pos[:-1])).astype(np.float32)
        out[1:, :, :, 1] = ((~pos[1:]) & pos[:-1]).astype(np.float32)
        out[1:, :, :, 2] = lp[1:] - lp[:-1]
    if T > 7:
        out[7:, :, :, 3] = lp[7:] - lp[:-7]
    else:
        for t in range(T):
            ref = max(0, t - 7)
            out[t, :, :, 3] = lp[t] - lp[ref]

    # Sequential streak/gap up to t (inclusive, strictly causal)
    streak = np.zeros((S, F), dtype=np.float32)
    gap = np.zeros((S, F), dtype=np.float32)
    for t in range(T):
        pt = pos[t]
        streak = np.where(pt, np.minimum(streak + 1.0, 180.0), 0.0)
        gap = np.where(~pt, np.minimum(gap + 1.0, 180.0), 0.0)
        out[t, :, :, 4] = np.log1p(streak)
        out[t, :, :, 5] = np.log1p(gap)

    out[:, :, :, 6] = (p >= 10.0).astype(np.float32)

    # Causal trailing 28-day mean strictly up to t-1
    cs = np.zeros((T + 1, S, F), dtype=np.float64)
    cs[1:] = np.cumsum(lp.astype(np.float64), axis=0)
    t_arr = np.arange(T)
    lo = np.maximum(0, t_arr - 28)
    cnt = np.maximum(t_arr - lo, 1).astype(np.float64)[:, None, None]
    mean28 = (cs[t_arr] - cs[lo]) / cnt
    # At t == 0, mean28 == 0 so rel28 == lp[0]
    out[:, :, :, 7] = (lp - mean28.astype(np.float32)).astype(np.float32)
    return out


def compute_causal_promo_elasticity(
    log_sales: np.ndarray,
    opened: np.ndarray,
    promos: np.ndarray,
    cutoff: int,
    window: int = 365,
    eb_k: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical-Bayes shrunk store x family promo lift strictly `< cutoff`.

    Returns:
      sf_lift_eb: (54, 33) float32
      fam_lift:   (33,) float32
      sf_prate91: (54, 33) float32
    """
    lo = max(0, cutoff - window)
    y = np.asarray(log_sales[lo:cutoff], dtype=np.float64)
    op = np.asarray(opened[lo:cutoff], dtype=bool)[:, :, None]
    pr = np.asarray(promos[lo:cutoff], dtype=np.float32) > 0.0

    mp = op & pr
    m0 = op & (~pr)

    n_p = mp.sum(axis=0).astype(np.float64)
    n_0 = m0.sum(axis=0).astype(np.float64)
    sum_p = (y * mp).sum(axis=0)
    sum_0 = (y * m0).sum(axis=0)

    # Family-level promo lift over open days in window
    fn_p = n_p.sum(axis=0)
    fn_0 = n_0.sum(axis=0)
    f_mu_p = np.where(fn_p > 0, sum_p.sum(axis=0) / np.maximum(fn_p, 1.0), 0.0)
    f_mu_0 = np.where(fn_0 > 0, sum_0.sum(axis=0) / np.maximum(fn_0, 1.0), 0.0)
    fam_lift = np.where((fn_p > 0) & (fn_0 > 0), np.clip(f_mu_p - f_mu_0, -1.5, 2.5), 0.0)

    # Store x family raw lift (only informative when both n_p > 0 and n_0 > 0)
    has_both = (n_p > 0) & (n_0 > 0)
    raw_lift = np.where(
        has_both,
        np.clip(sum_p / np.maximum(n_p, 1.0) - sum_0 / np.maximum(n_0, 1.0), -1.5, 2.5),
        fam_lift[None, :],
    )
    eff_n = np.where(has_both, (n_p * n_0) / np.maximum(n_p + n_0, 1.0), 0.0)
    sf_lift_eb = (eff_n * raw_lift + eb_k * fam_lift[None, :]) / (eff_n + eb_k)

    # Store x family trailing 91-day open-day promo rate
    lo91 = max(0, cutoff - 91)
    op91 = np.asarray(opened[lo91:cutoff], dtype=np.float64)[:, :, None]
    pr91 = (np.asarray(promos[lo91:cutoff], dtype=np.float32) > 0.0).astype(np.float64)
    den91 = np.maximum(op91.sum(axis=0), 1.0)
    sf_prate91 = np.clip((pr91 * op91).sum(axis=0) / den91, 0.0, 1.0)

    return (
        sf_lift_eb.astype(np.float32),
        fam_lift.astype(np.float32),
        sf_prate91.astype(np.float32),
    )


def compute_causal_medband_and_ramp_features(
    raw_sales: np.ndarray,
    log_sales: np.ndarray,
    opened: np.ndarray,
    first_open_idx: np.ndarray,
    cutoff: int,
) -> dict[str, np.ndarray]:
    """Compute strictly `< cutoff` zero-rate, bursty skew, and store cold-start ramp features.

    All returned arrays have shape `(54, 33)` except store-level arrays `(54,)`:
      zr14, zr28, zr91, zr180, in_med_zr, pos_q50_91, pos_q80_91, pos_skew_91, burst_ratio_91: (54, 33)
      store_age_log, is_young_store, store_ramp_vel: (54,)
    """
    raw = np.asarray(raw_sales[:cutoff], dtype=np.float32)
    y = np.asarray(log_sales[:cutoff], dtype=np.float32)
    op = np.asarray(opened[:cutoff], dtype=bool)
    S, F = raw.shape[1], raw.shape[2]

    out: dict[str, np.ndarray] = {}
    for w in (14, 28, 91, 180):
        lo = max(0, cutoff - w)
        op_w = op[lo:cutoff, :, None]
        is_z = (raw[lo:cutoff] == 0.0) & op_w
        den = np.maximum(op_w.sum(axis=0).astype(np.float32), 1.0)
        out[f"zr{w}"] = np.clip(is_z.sum(axis=0).astype(np.float32) / den, 0.0, 1.0)

    zr91 = out["zr91"]
    out["in_med_zr"] = ((zr91 > 0.0) & (zr91 < 0.40)).astype(np.float32)

    # Bursty / right-skew features over positive open days in trailing 91 days < cutoff
    lo91 = max(0, cutoff - 91)
    y91 = y[lo91:cutoff]
    op91 = op[lo91:cutoff, :, None]
    pos_m = (raw[lo91:cutoff] > 0.0) & op91
    y_pos = np.where(pos_m, y91, np.nan).astype(np.float32)

    pos_q50 = np.zeros((S, F), dtype=np.float32)
    pos_q80 = np.zeros((S, F), dtype=np.float32)
    pos_max = np.zeros((S, F), dtype=np.float32)
    # Vectorized per-series only over series that have at least one positive day
    y_flat = y_pos.reshape(y_pos.shape[0], S * F)
    has_pos = np.any(np.isfinite(y_flat), axis=0)
    if has_pos.any():
        yp_sub = y_flat[:, has_pos]
        pos_q50.reshape(-1)[has_pos] = np.nanquantile(yp_sub, 0.50, axis=0).astype(np.float32)
        pos_q80.reshape(-1)[has_pos] = np.nanquantile(yp_sub, 0.80, axis=0).astype(np.float32)
        pos_max.reshape(-1)[has_pos] = np.nanmax(yp_sub, axis=0).astype(np.float32)

    out["pos_q50_91"] = pos_q50
    out["pos_q80_91"] = pos_q80
    out["pos_skew_91"] = np.clip(pos_q80 - pos_q50, 0.0, 10.0).astype(np.float32)
    out["burst_ratio_91"] = np.clip(pos_max / np.maximum(pos_q50, 0.25), 0.0, 20.0).astype(np.float32)

    # Store cold-start ramp features (strictly < cutoff, derive first open from op[:cutoff] too)
    fo_causal = np.full(S, cutoff, dtype=np.int32)
    for s in range(S):
        idxs = np.flatnonzero(op[:, s])
        if len(idxs) > 0:
            fo_causal[s] = int(idxs[0])
        elif int(first_open_idx[s]) < cutoff:
            fo_causal[s] = int(first_open_idx[s])
    age = np.maximum(cutoff - fo_causal, 0).astype(np.float32)
    out["store_age_log"] = np.log1p(age).astype(np.float32)
    out["is_young_store"] = (age < 180.0).astype(np.float32)

    # Store ramp velocity: open-day mean log_sales over trailing 14d vs 56d
    lo14 = max(0, cutoff - 14)
    lo56 = max(0, cutoff - 56)
    s_day_mean = y.mean(axis=2)  # (cutoff, S)
    den14 = np.maximum(op[lo14:cutoff].sum(axis=0).astype(np.float32), 1.0)
    den56 = np.maximum(op[lo56:cutoff].sum(axis=0).astype(np.float32), 1.0)
    mu14 = (s_day_mean[lo14:cutoff] * op[lo14:cutoff]).sum(axis=0) / den14
    mu56 = (s_day_mean[lo56:cutoff] * op[lo56:cutoff]).sum(axis=0) / den56
    out["store_ramp_vel"] = (mu14 - mu56).astype(np.float32)
    return out


def compute_causal_calendar_v18(panel: PanelV11, T_end: int) -> np.ndarray:
    """Deterministic calendar indicators `(T_end, 54, 3)` matching `CAL_V18_NAMES`.

    0: is_post_payday_16   (day == 16)
    1: is_payday_15_end    (day == 15 or is_month_end)
    2: is_ambato_local_hol (Ambato local holiday, active on Ambato stores)
    """
    dates = panel.dates[:T_end]
    day = dates.day.to_numpy()
    is_me = dates.is_month_end
    out = np.zeros((T_end, N_STORES, 3), dtype=np.float32)
    out[:, :, 0] = (day == 16).astype(np.float32)[:, None]
    out[:, :, 1] = ((day == 15) | is_me).astype(np.float32)[:, None]

    # Ambato city stores from store_meta
    ambato_stores = np.asarray(panel.store_meta["city"].astype(str).to_numpy() == "Ambato", dtype=bool)
    if ambato_stores.any():
        hol_df = panel.holidays
        mask_amb = (
            hol_df["locale_name"].astype(str).str.contains("Ambato", case=False, na=False)
            & (~hol_df["transferred"].fillna(False).astype(bool))
        )
        amb_dates = set(hol_df.loc[mask_amb, "date"].dt.strftime("%Y-%m-%d").tolist())
        # Also catch Fundacion de Ambato if date appears as 08-24 in any year
        for ti, d in enumerate(dates):
            if d.strftime("%Y-%m-%d") in amb_dates or (d.month == 8 and d.day == 24):
                out[ti, ambato_stores, 2] = 1.0
    return out


def stack_static_v18_at_origin(
    elast: tuple[np.ndarray, np.ndarray, np.ndarray],
    mr: dict[str, np.ndarray],
    s_idx: np.ndarray,
    f_idx: np.ndarray,
) -> np.ndarray:
    """Gather the 15 static origin-level features `(N, 15)` for aligned `(s_idx, f_idx)`."""
    sf_lift, fam_lift, sf_pr91 = elast
    return np.column_stack(
        [
            sf_lift[s_idx, f_idx],
            fam_lift[f_idx],
            sf_pr91[s_idx, f_idx],
            mr["zr14"][s_idx, f_idx],
            mr["zr28"][s_idx, f_idx],
            mr["zr91"][s_idx, f_idx],
            mr["zr180"][s_idx, f_idx],
            mr["in_med_zr"][s_idx, f_idx],
            mr["pos_q50_91"][s_idx, f_idx],
            mr["pos_q80_91"][s_idx, f_idx],
            mr["pos_skew_91"][s_idx, f_idx],
            mr["burst_ratio_91"][s_idx, f_idx],
            mr["store_age_log"][s_idx],
            mr["is_young_store"][s_idx],
            mr["store_ramp_vel"][s_idx],
        ]
    ).astype(np.float32)


def _zero_leakage_self_test() -> None:
    panel = load_panel_v11(verify_dates=True)
    rng = np.random.default_rng(123)
    for label, cut in (("F4", FOLDS_V11[3].cutoff), ("inner_1576", 1576)):
        T_end = cut + HORIZON
        p_orig = panel.promos.copy()
        p_pert = panel.promos.copy()
        p_pert[T_end:] = rng.uniform(0.0, 50.0, size=p_pert[T_end:].shape).astype(np.float32)

        r_orig = panel.raw_sales.copy()
        r_pert = panel.raw_sales.copy()
        r_pert[cut:] = rng.uniform(0.0, 500.0, size=r_pert[cut:].shape).astype(np.float32)

        l_orig = panel.log_sales.copy()
        l_pert = panel.log_sales.copy()
        l_pert[cut:] = np.log1p(r_pert[cut:])

        o_orig = panel.opened.copy()
        o_pert = panel.opened.copy()
        o_pert[cut:] = ~o_pert[cut:]

        # 1. Promo transitions (strictly sliced [:T_end])
        pt1 = compute_promo_transition_features(p_orig[:T_end])
        pt2 = compute_promo_transition_features(p_pert[:T_end])
        d_pt = float(np.max(np.abs(pt1 - pt2)))
        assert d_pt == 0.0, f"{label}: promo_trans leaked: {d_pt}"

        # 2. Promo elasticity (strictly < cut)
        e1 = compute_causal_promo_elasticity(l_orig, o_orig, p_orig, cut)
        e2 = compute_causal_promo_elasticity(l_pert, o_pert, p_pert, cut)
        for a, b, nm in zip(e1, e2, PROMO_ELAST_NAMES):
            d = float(np.max(np.abs(a - b)))
            assert d == 0.0, f"{label}: {nm} leaked: {d}"

        # 3. Medband + ramp (strictly < cut)
        m1 = compute_causal_medband_and_ramp_features(r_orig, l_orig, o_orig, panel.first_open_idx, cut)
        m2 = compute_causal_medband_and_ramp_features(r_pert, l_pert, o_pert, panel.first_open_idx, cut)
        for k in MEDBAND_RAMP_NAMES:
            d = float(np.max(np.abs(m1[k] - m2[k])))
            assert d == 0.0, f"{label}: {k} leaked: {d}"

        # 4. Calendar (deterministic)
        c1 = compute_causal_calendar_v18(panel, T_end)
        assert c1.shape == (T_end, N_STORES, 3) and np.isfinite(c1).all()
        assert np.isfinite(pt1).all() and all(np.isfinite(x).all() for x in e1)
        assert all(np.isfinite(m1[k]).all() for k in MEDBAND_RAMP_NAMES)
        print(
            f"[self-test] {label} (cut={cut}, T_end={T_end}): max_abs_diff=0.0 | "
            f"med_zr_frac={m1['in_med_zr'].mean():.3f} | "
            f"s52_age_log={m1['store_age_log'][51]:.3f} | "
            f"s52_young={m1['is_young_store'][51]:.0f} | "
            f"s52_ramp={m1['store_ramp_vel'][51]:+.4f} | "
            f"p_start_rate={pt1[cut:T_end, :, :, 0].mean():.4f} | "
            f"p_end_rate={pt1[cut:T_end, :, :, 1].mean():.4f}"
        )
    print("[features_v18] Zero-leakage self-test PASSED (0.0 diff across all arrays).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _zero_leakage_self_test()
    else:
        print("Shared causal feature module for v18. Run with --self-test to verify.")


if __name__ == "__main__":
    main()
