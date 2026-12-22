"""Stage 10b (v10): Fast Per-Series Damped Exponential-Weighted Ridge Suite (Non-Tree Diversity).

Restores & upgrades the linear econometric paradigm (`ridge_econ` earned 13-18% ensemble weight
in v0.4 before being dropped in v0.5-v0.9!) with:
  - Repaired `2017-08-16` promotions (clean non-last-Wednesday median!)
  - Closed-store / pre-open / acute-earthquake exclusion strictly inside each fold
  - Long-weekend flags (`is_long_weekend`, `is_nat_lw_wknd`), `is_last_wed`, `semi_phase`,
    annual harmonics (k=1..4), `promo_log`, `has_promo`, `promo_ma7`, `promo_ratio_ma28`
  - Three diverse variants:
      1. `pred_v10_ridge_hl60`  (lookback=400d, half_life=60d — fast trend tracker)
      2. `pred_v10_ridge_hl180` (lookback=760d, half_life=180d — stable seasonality/holidays)
      3. `pred_v10_ridge_yoy`   (lookback=760d, half_life=180d + 3-wk centered YoY anchor)

Outputs:
  - data/processed/oof_ridge_v10.parquet
  - data/processed/test_ridge_v10.parquet
"""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, HORIZON, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.panel_features_v3 import CausalPanelEngineV3


def _build_design_tensor(eng: CausalPanelEngineV3, include_yoy: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return design tensor X `(T, S, F, D)` and diagonal penalty vector `(D,)`."""
    T, S, F_ = eng.T, eng.n_stores, eng.n_families
    dts = eng.full_dates
    dow = eng.dow_arr
    ex = eng.exog_day
    en = eng.exog_day_names
    hol = eng.hol_store
    hn = eng.hol_names

    def e_col(name: str) -> np.ndarray:
        return ex[:, en.index(name)]

    def h_col(name: str) -> np.ndarray:
        return hol[:, :, hn.index(name)]

    # Daily-only shared features (T, d_day)
    dow_oh = np.column_stack([(dow == k).astype(np.float32) for k in range(1, 7)])  # Mon ref
    day_feats = np.column_stack([
        np.ones(T, dtype=np.float32),               # 0: intercept
        np.zeros(T, dtype=np.float32),              # 1: placeholder for relative days
        dow_oh,                                     # 2..7: weekday effects
        e_col("sin_y_1"), e_col("cos_y_1"),         # 8..9
        e_col("sin_y_2"), e_col("cos_y_2"),         # 10..11
        e_col("sin_y_3"), e_col("cos_y_3"),         # 12..13
        e_col("sin_y_4"), e_col("cos_y_4"),         # 14..15
        e_col("is_payday"), e_col("is_post_payday"),# 16..17
        e_col("semi_phase"), e_col("is_last_wed"),  # 18..19
    ]).astype(np.float32)

    # Store-day holiday features (T, S, d_hol)
    st_feats = np.stack([
        h_col("is_active_holiday"),
        h_col("is_transfer_holiday"),
        h_col("is_additional_bridge"),
        h_col("is_long_weekend"),
        h_col("is_nat_lw_wknd"),
        h_col("holiday_lead1"),
        h_col("holiday_lag1"),
    ], axis=-1).astype(np.float32)

    # Series-day promo features (T, S, F, d_pr)
    p_log = eng.promo_log
    p_has = (eng.promos > 0.0).astype(np.float32)
    p_ma7 = eng.promo_ma7
    p_rat = np.clip(p_log - eng.promo_ma28, -3.0, 3.0).astype(np.float32)
    pr_list = [p_log, p_has, p_ma7, p_rat]

    if include_yoy:
        # Strictly causal YoY: 3-wk centered average 364d prior (uses raw sales only up to t-357 <= cutoff!)
        z_raw = np.log1p(np.clip(eng.raw_sales, 0.0, None)).astype(np.float32)
        idx = np.arange(T)
        y1 = np.maximum(idx - 364, 0)
        y2 = np.maximum(idx - 371, 0)
        y3 = np.maximum(idx - 357, 0)
        vs = (eng.raw_sales.sum(axis=2) > 0.0)[:, :, None].astype(np.float32)
        cnt = np.maximum(vs[y1] + vs[y2] + vs[y3], 1.0)
        yoy_z = (z_raw[y1] + z_raw[y2] + z_raw[y3]) / cnt
        pr_list.append(yoy_z.astype(np.float32))

    # Broadcast into (T, S, F, D) — kept float32 (~1.7GB? Wait: 1704*54*33*32*4 = 388MB! Super lean!)
    d_day = day_feats.shape[1]
    d_st = st_feats.shape[2]
    d_pr = len(pr_list)
    D = d_day + d_st + d_pr

    penalties = np.array(
        [0.0, 35.0]                    # intercept (unpenalized), damped linear trend
        + [3.0] * 6                    # weekday effects
        + [15.0] * 4 + [25.0] * 4      # annual harmonics k=1..4
        + [3.0, 3.0, 12.0, 8.0]        # payday, post_payday, semi_phase, is_last_wed
        + [5.0, 6.0, 6.0, 6.0, 8.0, 8.0, 8.0]  # holidays + long weekend
        + [3.0, 3.0, 6.0, 8.0]         # promo_log, has_promo, promo_ma7, promo_ratio_ma28
        + ([6.0] if include_yoy else []),
        dtype=np.float32,
    )
    assert len(penalties) == D

    # Pack cleanly without copying unnecessarily
    X = np.empty((T, S, F_, D), dtype=np.float32)
    X[:, :, :, :d_day] = day_feats[:, None, None, :]
    X[:, :, :, d_day : d_day + d_st] = st_feats[:, :, None, :]
    for k, arr in enumerate(pr_list):
        X[:, :, :, d_day + d_st + k] = arr
    return X, penalties


def solve_split_batched(
    X_full: np.ndarray,
    penalties: np.ndarray,
    z_sales: np.ndarray,
    valid_store: np.ndarray,
    first_open: np.ndarray,
    is_quake: np.ndarray,
    train_end_idx: int,
    eval_start_idx: int,
    eval_end_idx: int,
    lookback_days: int,
    half_life_days: float,
) -> np.ndarray:
    """Solve 1,782 weighted Ridge regressions in batched float64 `np.linalg.solve` (ultra fast & exact!)."""
    _, S, F_, D = X_full.shape
    start_t = max(0, train_end_idx - lookback_days + 1)
    t_idx = np.arange(start_t, train_end_idx + 1, dtype=np.int32)
    T_tr = len(t_idx)
    ev_idx = np.arange(eval_start_idx, eval_end_idx + 1, dtype=np.int32)
    H = len(ev_idx)

    # Relative time coordinate centered at train_end_idx
    rel_tr = ((t_idx - train_end_idx) / 365.0).astype(np.float32)
    rel_ev = ((ev_idx - train_end_idx) / 365.0).astype(np.float32)
    age_tr = np.maximum(train_end_idx - t_idx, 0).astype(np.float32)
    w_t = np.power(0.5, age_tr / half_life_days).astype(np.float32)

    out = np.zeros((H, S, F_), dtype=np.float32)
    reg = np.diag(penalties.astype(np.float64))

    for s in range(S):
        ok_t = valid_store[t_idx, s] & (~is_quake[t_idx]) & (t_idx >= first_open[s])
        if ok_t.sum() < 14:
            continue
        ts = t_idx[ok_t]
        ws = w_t[ok_t].astype(np.float64)
        rs = rel_tr[ok_t]

        # Extract store slice: (n_obs, F, D) -> (F, n_obs, D)
        Xs = X_full[ts, s].copy()
        Xs[:, :, 1] = rs[:, None]
        Xs = Xs.transpose(1, 0, 2).astype(np.float64)  # (F, n_obs, D)
        Ys = z_sales[ts, s].T.astype(np.float64)        # (F, n_obs)

        Xw = Xs * ws[None, :, None]
        lhs = np.einsum("fnd,fne->fde", Xw, Xs) + reg[None, :, :]
        rhs = np.einsum("fnd,fn->fd", Xw, Ys)
        beta = np.linalg.solve(lhs, rhs[:, :, None])[:, :, 0]  # (F, D)

        Xe = X_full[ev_idx, s].copy()
        Xe[:, :, 1] = rel_ev[:, None]
        pred_z = np.einsum("hfd,fd->hf", Xe.astype(np.float64), beta)

        max_hist = Ys.max(axis=1)  # (F,)
        is_all_zero = Ys.sum(axis=1) <= 1e-9
        # Damped clip: prevents crazy extrapolation while letting growing series rise +0.6 log units (~1.8x)
        pred_z = np.clip(pred_z, 0.0, max_hist[None, :] + 0.60)
        pred_z[:, is_all_zero] = 0.0
        out[:, s, :] = np.expm1(pred_z).astype(np.float32)

    return out


def main() -> None:
    t0 = time.time()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=True)
    folds = get_rolling_cv_folds(n_folds=4)
    print(f"CausalPanelEngineV3 ready | repaired={eng.repaired_dates}", flush=True)

    X_base, pen_base = _build_design_tensor(eng, include_yoy=False)
    X_yoy, pen_yoy = _build_design_tensor(eng, include_yoy=True)

    configs = [
        ("pred_v10_ridge_hl60", X_base, pen_base, 400, 60.0),
        ("pred_v10_ridge_hl180", X_base, pen_base, 760, 180.0),
        ("pred_v10_ridge_yoy", X_yoy, pen_yoy, 760, 180.0),
    ]

    oof_rows = []
    for fold in folds:
        pref = eng.build_causal_prefix_tables(mask_after_date=fold.train_end)
        tr_end = eng.date_to_idx[fold.train_end]
        va_s = eng.date_to_idx[fold.val_start]
        va_e = eng.date_to_idx[fold.val_end]
        y_va = eng.raw_sales[va_s : va_e + 1].ravel()
        id_va = eng.train_id_grid[va_s : va_e + 1].ravel()

        fd = {"id": id_va, "fold": fold.fold, "sales": y_va}
        s_parts = []
        for name, Xm, pen, lb, hl in configs:
            p = solve_split_batched(
                Xm, pen, pref["z_log"], pref["valid_store"], pref["first_open_idx"], eng.is_quake_acute,
                tr_end, va_s, va_e, lb, hl,
            ).ravel()
            fd[name] = p
            s_parts.append(f"{name.replace('pred_v10_','')}={rmsle(y_va, p):.5f}")
        oof_rows.append(pd.DataFrame(fd))
        print(f"Fold {fold.fold} | " + " | ".join(s_parts), flush=True)

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v10 Per-Series Ridge 4-Fold OOF Summary ===", flush=True)
    for name, *_ in configs:
        b = float((np.log1p(np.clip(oof_df[name], 0, None)) - np.log1p(y_all)).mean())
        print(f"  {name:24s}: OOF={rmsle(y_all, oof_df[name]):.5f} | bias={b:+.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / "oof_ridge_v10.parquet"
    oof_df.to_parquet(oof_out, index=False)

    # Full test
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)
    last_tr = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    te_id = eng.test_id_grid[last_tr + 1 : last_tr + 1 + HORIZON].ravel()
    td = {"id": te_id}
    for name, Xm, pen, lb, hl in configs:
        p = solve_split_batched(
            Xm, pen, pref_full["z_log"], pref_full["valid_store"], pref_full["first_open_idx"], eng.is_quake_acute,
            last_tr, last_tr + 1, last_tr + HORIZON, lb, hl,
        ).ravel()
        td[name] = p
        print(f"  Test {name:22s}: mean={p.mean():.2f}, zero_cnt={(p<=0).sum()}", flush=True)
    te_out = DATA_PROCESSED_DIR / "test_ridge_v10.parquet"
    pd.DataFrame(td).to_parquet(te_out, index=False)
    print(f"Saved -> {oof_out}, {te_out} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
