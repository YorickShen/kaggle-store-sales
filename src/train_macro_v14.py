"""Step 1b (v14): Zero-Jensen Two-Way Mean-Log Macro Forecasters.

Predicts three high-SNR macro targets directly in log1p mean space (zero Jensen gap!):
  1. Chain-Family Mean-Log (33 series):
       z_fam[t, f] = mean_{s open} log1p(sales[t, s, f])
  2. Store Mean-Log (54 series):
       z_store[t, s] = mean_{f in 0..32} log1p(sales[t, s, f])  (masked on closed store-days)
  3. Sierra Chain-Family Mean-Log (33 series):
       z_sierra_fam[t, f] = mean_{s in Sierra & open} log1p(sales[t, s, f])

For each target and each fold (F1..F4, S15, S16, TEST), trains horizon-bucketed Direct
LightGBM + XGBoost + Ridge ensemble (4 buckets: [1..2], [3..5], [6..10], [11..16], stride=1,
anniversary Gaussian seasonal weights, fixed tuned trees -> zero val-fold early-stopping leak!).

Saves `data/processed/v14/macro_preds_v14.npz` and compares OOF RMSLE vs `v13` bottom-up mean-log.

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -m src.train_macro_v14`.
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
import xgboost as xgb
from sklearn.linear_model import Ridge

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
    get_fold_ground_truth,
    load_panel_v11,
)
from src.features_v12 import V12_DIR, load_promos_v12

V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"

BUCKETS: tuple[tuple[int, int], ...] = ((1, 2), (3, 5), (6, 10), (11, 16))
LAGS_OBS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 20, 21, 27, 28, 35, 56, 84)


def _anniversary_weights(ref_idx: int, t_idx: np.ndarray, half_life: float = 240.0) -> np.ndarray:
    age = np.maximum(0.0, (ref_idx - t_idx).astype(np.float64))
    w = np.power(0.5, age / half_life)
    for k in (1, 2, 3):
        w += 0.65 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)
    return w.astype(np.float32)


def _causal_dow_stats(y: np.ndarray, ok: np.ndarray, cutoff: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dow_mean4, dow_ewma70, dow_ewma88) each (cutoff, K), using only same-DOW obs < t."""
    K = y.shape[1]
    d4 = np.zeros((cutoff, K), dtype=np.float32)
    e70 = np.zeros((cutoff, K), dtype=np.float32)
    e88 = np.zeros((cutoff, K), dtype=np.float32)
    for dow in range(7):
        idx = np.arange(dow, cutoff, 7)
        yv = y[idx].astype(np.float64)
        ov = ok[idx].astype(np.float64)
        cs_v = np.zeros((len(idx) + 1, K), dtype=np.float64)
        cs_c = np.zeros((len(idx) + 1, K), dtype=np.float64)
        cs_v[1:] = np.cumsum(yv * ov, axis=0)
        cs_c[1:] = np.cumsum(ov, axis=0)
        pos = np.arange(len(idx))
        lo = np.maximum(0, pos - 4)
        cnt = cs_c[pos] - cs_c[lo]
        d4[idx] = np.where(cnt > 0, (cs_v[pos] - cs_v[lo]) / np.maximum(cnt, 1.0), 0.0).astype(np.float32)

        s1 = np.zeros(K, dtype=np.float64)
        s2 = np.zeros(K, dtype=np.float64)
        seen = np.zeros(K, dtype=bool)
        for j, ti in enumerate(idx):
            e70[ti] = s1.astype(np.float32)
            e88[ti] = s2.astype(np.float32)
            m = ok[ti]
            if m.any():
                yt = y[ti]
                first = m & (~seen)
                upd = m & seen
                s1[first] = yt[first]
                s2[first] = yt[first]
                s1[upd] = 0.30 * s1[upd] + 0.70 * yt[upd]
                s2[upd] = 0.12 * s2[upd] + 0.88 * yt[upd]
                seen |= m
    return d4, e70, e88


def _compute_macro_series(panel: PanelV11, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_macro (1704, K), ok_mask (1704, K))."""
    log_y = panel.log_sales.astype(np.float64)
    op = panel.opened  # (1704, 54)
    if kind == "fam":
        num = np.where(op[:, :, None], log_y, 0.0).sum(axis=1)
        den = op.sum(axis=1, keepdims=True)
        y = (num / np.maximum(den, 1)).astype(np.float32)
        ok = np.broadcast_to(den > 0, y.shape).copy()
        return y, ok
    if kind == "sierra_fam":
        sm = op & (panel.is_sierra[None, :] > 0.5)
        num = np.where(sm[:, :, None], log_y, 0.0).sum(axis=1)
        den = sm.sum(axis=1, keepdims=True)
        y = (num / np.maximum(den, 1)).astype(np.float32)
        ok = np.broadcast_to(den > 0, y.shape).copy()
        return y, ok
    if kind == "store":
        y = log_y.mean(axis=2).astype(np.float32)
        ok = op.copy()
        return y, ok
    raise ValueError(f"Unknown macro kind: {kind}")


def _compute_macro_promos(panel: PanelV11, promos_full: np.ndarray, kind: str, T_end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (promo_mean, promo_frac, promo_log_sum), each (T_end, K)."""
    p = np.clip(promos_full[:T_end].astype(np.float64), 0.0, None)
    op = panel.opened[:T_end]  # wait: only use actual open for < cutoff; for future use all stores in mask
    if kind == "fam":
        pm = p.mean(axis=1)
        pf = (p > 0).mean(axis=1)
        ps = np.log1p(p.sum(axis=1))
    elif kind == "sierra_fam":
        sidx = panel.is_sierra > 0.5
        pm = p[:, sidx, :].mean(axis=1)
        pf = (p[:, sidx, :] > 0).mean(axis=1)
        ps = np.log1p(p[:, sidx, :].sum(axis=1))
    elif kind == "store":
        pm = p.mean(axis=2)
        pf = (p > 0).mean(axis=2)
        ps = np.log1p(p.sum(axis=2))
    else:
        raise ValueError(kind)
    return pm.astype(np.float32), pf.astype(np.float32), ps.astype(np.float32)


def _extract_macro_xy(
    y: np.ndarray,
    ok: np.ndarray,
    pm: np.ndarray,
    pf: np.ndarray,
    ps: np.ndarray,
    cal_v12: np.ndarray,
    hol_agg: np.ndarray,
    oil_f: np.ndarray,
    tx_feat: np.ndarray,
    payday_te: np.ndarray,
    dow4: np.ndarray,
    ew70: np.ndarray,
    ew88: np.ndarray,
    origins: np.ndarray,
    h_min: int,
    h_max: int,
    cutoff: int,
    is_train: bool,
    static_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized extraction of macro (X, y, t_idx, k_idx, h_arr) strictly causal relative to each origin."""
    K = y.shape[1]
    T_end = pm.shape[0]
    # Prefix sums of y & ok for fast rolling means (strictly < o_excl)
    cs_y = np.zeros((cutoff + 1, K), dtype=np.float64)
    cs_c = np.zeros((cutoff + 1, K), dtype=np.float64)
    cs_y[1:] = np.cumsum(np.where(ok[:cutoff], y[:cutoff], 0.0), axis=0)
    cs_c[1:] = np.cumsum(ok[:cutoff].astype(np.float64), axis=0)

    cs_pm = np.zeros((T_end + 1, K), dtype=np.float64)
    cs_pm[1:] = np.cumsum(pm, axis=0)

    X_list, y_list, t_list, k_list, h_list = [], [], [], [], []
    ks = np.arange(K, dtype=np.int32)

    for h in range(h_min, h_max + 1):
        # origins where t = o + h is valid
        valid_o = origins[(origins + h < cutoff)] if is_train else origins
        if len(valid_o) == 0:
            continue
        o_excl = valid_o + 1 if is_train else np.full_like(valid_o, cutoff)
        t_arr = valid_o + h if is_train else np.full_like(valid_o, cutoff + h - 1)
        n_o = len(t_arr)

        # Rolling means strictly before o_excl
        def _rm(w: int) -> np.ndarray:
            lo = np.maximum(0, o_excl - w)
            c = cs_c[o_excl] - cs_c[lo]
            return np.where(c > 0, (cs_y[o_excl] - cs_y[lo]) / np.maximum(c, 1.0), 0.0).astype(np.float32)

        rm7 = _rm(7)
        rm14 = _rm(14)
        rm28 = _rm(28)
        rm84 = _rm(84)
        vel_7_28 = rm7 - rm28
        vel_14_84 = rm14 - rm84

        # Historical promo 28d mean strictly < o_excl
        lo28 = np.maximum(0, o_excl - 28)
        pm28 = ((cs_pm[o_excl] - cs_pm[lo28]) / np.maximum(o_excl - lo28, 1)[:, None]).astype(np.float32)

        # Lags relative to o_excl - 1 (last observed day)
        obs_feats = []
        for l in LAGS_OBS:
            idx_l = np.clip(o_excl - 1 - l, 0, cutoff - 1)
            obs_feats.append(y[idx_l])

        # Exact same-DOW aligned historical obs strictly < o_excl
        t_obs = t_arr - 7 * (1 + np.maximum(t_arr - o_excl, 0) // 7)
        t_obs = np.clip(t_obs, 0, cutoff - 1)
        t_obs2 = np.clip(t_obs - 7, 0, cutoff - 1)
        t_yoy = np.clip(t_arr - 364, 0, cutoff - 1)
        t_yoy_m7 = np.clip(t_arr - 371, 0, cutoff - 1)
        t_yoy_p7 = np.clip(t_arr - 357, 0, cutoff - 1)
        yoy_ok = (t_arr - 364 >= 0)[:, None] & (t_arr - 364 < o_excl)[:, None]

        # Promo features at target day t (known future, truncated at T_end)
        pm_t = pm[t_arr]
        pf_t = pf[t_arr]
        ps_t = ps[t_arr]
        pm_d = np.log1p(pm_t) - np.log1p(pm28)
        pm_lead1 = np.log1p(pm[np.minimum(t_arr + 1, T_end - 1)])
        pm_lead2 = np.log1p(pm[np.minimum(t_arr + 2, T_end - 1)])
        pm_lag1 = np.log1p(pm[np.maximum(t_arr - 1, 0)])
        p3_next = np.log1p(np.maximum(cs_pm[np.minimum(t_arr + 4, T_end)] - cs_pm[np.minimum(t_arr + 1, T_end)], 0.0))

        # Shape (n_o, K, F_per_k)
        k_feats = [
            rm7, rm14, rm28, rm84, vel_7_28, vel_14_84,
            y[t_obs], y[t_obs2],
            dow4[t_obs], ew70[t_obs], ew88[t_obs],
            np.where(yoy_ok, y[t_yoy], rm28),
            np.where(yoy_ok, y[t_yoy_m7], rm28),
            np.where(yoy_ok, y[t_yoy_p7], rm28),
            np.log1p(pm_t), pf_t, ps_t, pm_d,
            pm_lead1, pm_lead2, pm_lag1, p3_next,
            np.log1p(pm28),
            payday_te[t_arr],  # (n_o, K)
        ] + obs_feats

        # Horizon-matched tx channel (scalar for fam/sierra_fam, per-store for store)
        tx_ch = 0 if h <= 4 else (1 if h <= 10 else 2)
        tx_t = tx_feat[t_arr, :, tx_ch]  # (n_o, K)

        # Broadcast day-level features (cal_v12, oil_f) and hol_agg
        cal_t = cal_v12[t_arr]  # (n_o, 22)
        oil_t = oil_f[t_arr]    # (n_o, 4)
        hol_t = hol_agg[t_arr]  # (n_o, K, 13)
        h_col = np.full((n_o, K, 1), float(h), dtype=np.float32)
        id_col = np.broadcast_to(ks[None, :, None].astype(np.float32), (n_o, K, 1))
        st_b = np.broadcast_to(static_cols[None, :, :], (n_o, K, static_cols.shape[1]))

        Xk = np.concatenate(
            [
                np.stack(k_feats, axis=-1).astype(np.float32),
                tx_t[:, :, None].astype(np.float32),
                hol_t.astype(np.float32),
                np.broadcast_to(cal_t[:, None, :], (n_o, K, cal_t.shape[1])).astype(np.float32),
                np.broadcast_to(oil_t[:, None, :], (n_o, K, oil_t.shape[1])).astype(np.float32),
                h_col,
                st_b,
                id_col,
            ],
            axis=-1,
        )  # (n_o, K, F)

        Xk = Xk.reshape(n_o * K, -1)
        t_flat = np.repeat(t_arr, K)
        k_flat = np.tile(ks, n_o)
        h_flat = np.full(n_o * K, h, dtype=np.int32)

        if is_train:
            yk = y[t_arr].reshape(-1)
            ok_k = ok[t_arr].reshape(-1)
            Xk = Xk[ok_k]
            yk = yk[ok_k]
            t_flat = t_flat[ok_k]
            k_flat = k_flat[ok_k]
            h_flat = h_flat[ok_k]
        else:
            yk = np.zeros(n_o * K, dtype=np.float32)

        X_list.append(Xk)
        y_list.append(yk)
        t_list.append(t_flat)
        k_list.append(k_flat)
        h_list.append(h_flat)

    return (
        np.concatenate(X_list, axis=0),
        np.concatenate(y_list, axis=0),
        np.concatenate(t_list, axis=0),
        np.concatenate(k_list, axis=0),
        np.concatenate(h_list, axis=0),
    )


def _train_macro_kind(
    panel: PanelV11,
    kind: str,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y, ok = _compute_macro_series(panel, kind)
    K = y.shape[1]
    oof = np.zeros((len(FOLDS_V11), HORIZON, K), dtype=np.float32)
    test = np.zeros((HORIZON, K), dtype=np.float32)

    # Static metadata columns per entity
    if kind == "store":
        import pandas as pd
        sm = panel.store_meta
        static_cols = np.column_stack([
            pd.Categorical(sm["type"]).codes,
            pd.Categorical(sm["cluster"]).codes,
            pd.Categorical(sm["city"]).codes,
            pd.Categorical(sm["state"]).codes,
            panel.is_sierra,
        ]).astype(np.float32)
    else:
        static_cols = np.zeros((K, 1), dtype=np.float32)
        if kind == "sierra_fam":
            static_cols[:, 0] = 1.0

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        cutoff = fs.cutoff
        T_end = cutoff + HORIZON
        promos_full = load_promos_v12(panel, fs.name)
        pm, pf, ps = _compute_macro_promos(panel, promos_full, kind, T_end)

        z13 = np.load(V13_DIR / f"feats_{fs.name}.npz")
        pred_tx_3b = z13["pred_log_tx_3b"].astype(np.float32)  # (T_end, 54, 3)
        z14 = np.load(V14_DIR / f"feats_{fs.name}.npz")
        pte_store = z14["payday_clock_tx_te"].astype(np.float32)  # (T_end, 54)

        if kind == "fam":
            tx_feat = np.broadcast_to(pred_tx_3b.mean(axis=1, keepdims=True), (T_end, K, 3))
            payday_te = np.broadcast_to(pte_store.mean(axis=1, keepdims=True), (T_end, K))
            hol_agg = np.broadcast_to(hol_v12[:T_end].mean(axis=1, keepdims=True), (T_end, K, 13))
        elif kind == "sierra_fam":
            sidx = panel.is_sierra > 0.5
            tx_feat = np.broadcast_to(pred_tx_3b[:, sidx, :].mean(axis=1, keepdims=True), (T_end, K, 3))
            payday_te = np.broadcast_to(pte_store[:, sidx].mean(axis=1, keepdims=True), (T_end, K))
            hol_agg = np.broadcast_to(hol_v12[:T_end, sidx, :].mean(axis=1, keepdims=True), (T_end, K, 13))
        else:
            tx_feat = pred_tx_3b
            payday_te = pte_store
            hol_agg = hol_v12[:T_end]

        dow4, ew70, ew88 = _causal_dow_stats(y[:cutoff], ok[:cutoff], cutoff)

        # Origins: stride=1 over last 800 days (macro only has 33-54 series -> super fast & rich!)
        o_start = max(90, cutoff - 800)
        origins_tr = np.arange(o_start, cutoff - 1, dtype=np.int32)
        origins_te = np.array([cutoff - 1], dtype=np.int32)

        fold_pred = np.zeros((HORIZON, K), dtype=np.float32)
        for h_min, h_max in BUCKETS:
            X_tr, y_tr, t_tr, k_tr, h_tr = _extract_macro_xy(
                y, ok, pm, pf, ps, cal_v12, hol_agg, oil_f, tx_feat, payday_te,
                dow4, ew70, ew88, origins_tr, h_min, h_max, cutoff, True, static_cols,
            )
            X_ev, _, _, k_ev, h_ev = _extract_macro_xy(
                y, ok, pm, pf, ps, cal_v12, hol_agg, oil_f, tx_feat, payday_te,
                dow4, ew70, ew88, origins_te, h_min, h_max, cutoff, False, static_cols,
            )
            w_tr = _anniversary_weights(cutoff, t_tr, half_life=240.0)

            # Anchor residual target against trailing same-DOW EWMA88 (col index 10) for Ridge & GBDT blend
            # Direct target for LGB + XGB + Residual Ridge
            m_lgb = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=550,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.75,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=42 + h_min,
                n_jobs=-1,
                verbose=-1,
            )
            cat_idx = [X_tr.shape[1] - 1]
            m_lgb.fit(X_tr, y_tr, sample_weight=w_tr, categorical_feature=cat_idx)
            p_lgb = np.clip(m_lgb.predict(X_ev), 0.0, 18.0)

            m_xgb = xgb.XGBRegressor(
                objective="reg:squarederror",
                tree_method="hist",
                n_estimators=550,
                learning_rate=0.03,
                max_depth=5,
                min_child_weight=25,
                subsample=0.8,
                colsample_bytree=0.75,
                reg_alpha=0.5,
                reg_lambda=5.0,
                random_state=142 + h_min,
                n_jobs=-1,
            )
            m_xgb.fit(X_tr, y_tr, sample_weight=w_tr)
            p_xgb = np.clip(m_xgb.predict(X_ev), 0.0, 18.0)

            # Residualized Ridge around rm28 (index 2) with standardized features
            anc_tr = X_tr[:, 2]
            anc_ev = X_ev[:, 2]
            mu = X_tr[:, :-1].mean(axis=0)
            sd = np.maximum(X_tr[:, :-1].std(axis=0), 1e-4)
            m_rid = Ridge(alpha=50.0)
            m_rid.fit((X_tr[:, :-1] - mu) / sd, y_tr - anc_tr, sample_weight=w_tr)
            p_rid = np.clip(anc_ev + m_rid.predict((X_ev[:, :-1] - mu) / sd), 0.0, 18.0)

            p_b = (0.45 * p_lgb + 0.45 * p_xgb + 0.10 * p_rid).astype(np.float32)
            for h in range(h_min, h_max + 1):
                hm = h_ev == h
                fold_pred[h - 1, k_ev[hm]] = p_b[hm]

            del X_tr, y_tr, X_ev, m_lgb, m_xgb, m_rid
        if fs.index >= 0:
            oof[fs.index] = fold_pred
            yt = y[fs.val_start : fs.val_end + 1]
            ot = ok[fs.val_start : fs.val_end + 1]
            if kind == "store":
                warm = panel.opened[: fs.cutoff].any(axis=0)
                ot = ot & warm[None, :]
            err = (fold_pred - yt)[ot]
            print(f"  [macro:{kind:10s}] {fs.name:4s} RMSLE={np.sqrt(np.mean(err**2)):.5f} bias={err.mean():+.5f} ({time.time()-tf:.1f}s)")
        else:
            test = fold_pred
            print(f"  [macro:{kind:10s}] TEST mean={fold_pred.mean():.4f} ({time.time()-tf:.1f}s)")
        gc.collect()

    return oof, test


def main() -> None:
    t0 = time.time()
    V14_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    fam_oof, fam_test = _train_macro_kind(panel, "fam", cal_v12, hol_v12, oil_f)
    store_oof, store_test = _train_macro_kind(panel, "store", cal_v12, hol_v12, oil_f)
    sierra_fam_oof, sierra_fam_test = _train_macro_kind(panel, "sierra_fam", cal_v12, hol_v12, oil_f)

    out_path = V14_DIR / "macro_preds_v14.npz"
    np.savez_compressed(
        out_path,
        fam_oof=fam_oof,
        fam_test=fam_test,
        store_oof=store_oof,
        store_test=store_test,
        sierra_fam_oof=sierra_fam_oof,
        sierra_fam_test=sierra_fam_test,
    )
    print(f"\n[train_macro_v14] Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")

    # Compare vs v13 bottom-up mean-log on F1-F4 and S15-S16!
    oof_v13 = np.load(V13_DIR / "oof_ensemble_v13.npy")
    y_log, _, opened = get_fold_ground_truth(panel)
    print("\n=== MACRO MEAN-LOG RMSLE: v14 Macro Model vs v13 Bottom-Up Mean-Log ===")
    for sl_name, idxs in [("F1-F4", [0, 1, 2, 3]), ("S15-S16", [4, 5])]:
        for label, mp, get_bu, get_true, get_m in [
            (
                "fam (33)",
                fam_oof[idxs],
                lambda ii: np.where(opened[ii, :, :, None], oof_v13[ii], 0.0).sum(2) / np.maximum(opened[ii].sum(2, keepdims=True), 1),
                lambda ii: np.where(opened[ii, :, :, None], y_log[ii], 0.0).sum(2) / np.maximum(opened[ii].sum(2, keepdims=True), 1),
                lambda ii: np.broadcast_to(opened[ii].sum(2, keepdims=True) > 0, (len(ii), HORIZON, N_FAMILIES)),
            ),
            (
                "store (54)",
                store_oof[idxs],
                lambda ii: oof_v13[ii].mean(3),
                lambda ii: y_log[ii].mean(3),
                lambda ii: np.stack([opened[i] & panel.opened[: FOLDS_V11[i].cutoff].any(0)[None, :] for i in ii]),
            ),
            (
                "sierra_fam",
                sierra_fam_oof[idxs],
                lambda ii: np.where((opened[ii] & (panel.is_sierra[None, None, :] > 0.5))[:, :, :, None], oof_v13[ii], 0.0).sum(2)
                / np.maximum((opened[ii] & (panel.is_sierra[None, None, :] > 0.5)).sum(2, keepdims=True), 1),
                lambda ii: np.where((opened[ii] & (panel.is_sierra[None, None, :] > 0.5))[:, :, :, None], y_log[ii], 0.0).sum(2)
                / np.maximum((opened[ii] & (panel.is_sierra[None, None, :] > 0.5)).sum(2, keepdims=True), 1),
                lambda ii: np.broadcast_to((opened[ii] & (panel.is_sierra[None, None, :] > 0.5)).sum(2, keepdims=True) > 0, (len(ii), HORIZON, N_FAMILIES)),
            ),
        ]:
            yt = get_true(idxs)
            bu = get_bu(idxs)
            mk = get_m(idxs)
            em = (mp - yt)[mk]
            eb = (bu - yt)[mk]
            r_m = float(np.sqrt(np.mean(em**2)))
            r_b = float(np.sqrt(np.mean(eb**2)))
            r_50 = float(np.sqrt(np.mean(((0.5 * mp + 0.5 * bu - yt)[mk]) ** 2)))
            print(
                f"  {sl_name:7s} {label:10s}: macro={r_m:.5f} (bias={em.mean():+.5f}) | v13_bu={r_b:.5f} (bias={eb.mean():+.5f}) | 50/50={r_50:.5f} (delta={r_50-r_b:+.5f})"
            )


if __name__ == "__main__":
    main()
