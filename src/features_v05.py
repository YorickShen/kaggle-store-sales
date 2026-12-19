"""Stage 4 (v0.5): Vectorized Per-Family Panel, Causal Closure Imputation, and Per-Series [0, 1] Scaling.

Key structural upgrades over v0.1-v0.4:
1. Causal Closure Imputation: identifies all post-opening store-closure days (store total sales == 0,
   including Dec 25, Jan 1, and Store 18/25 temporary closures) up to `cutoff_date`, sets them to NaN,
   and linearly interpolates per (store, family) strictly using data <= cutoff_date so fake zeros do not
   poison lag_364, rolling means, or training targets.
2. Per-Series log1p + MinMaxScaler([0, 1]) fit strictly on [hist_start, cutoff_date] per (store, family),
   allowing per-family models to focus 100% of split capacity on relative dynamics rather than scale.
3. Exact multi-scale autoregressive feature extraction + 16-step recursive rollout support.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
import pandas as pd
import polars as pl

from src.config import TEST_END, TRAIN_START
from src.features_v02 import (
    build_oil_features,
    build_payday_and_cyclical_calendar,
    build_store_holiday_features,
)


@dataclass
class FamilyContext:
    """Self-contained panel data for a single product family (54 stores x T days)."""

    family: str
    dates: np.ndarray            # shape (T,), datetime64[D]
    stores: np.ndarray           # shape (54,), int16
    raw_sales: np.ndarray        # shape (T, 54), float32 (exact raw sales, 0 on missing Dec 25)
    clean_sales: np.ndarray      # shape (T, 54), float32 (closure-interpolated <= cutoff)
    z_clean: np.ndarray          # shape (T, 54), float32 = log1p(clean_sales)
    z_scaled: np.ndarray         # shape (T, 54), float32 in [0, 1]
    z_min: np.ndarray            # shape (54,), float32
    z_range: np.ndarray          # shape (54,), float32
    valid_train: np.ndarray      # shape (T, 54), bool (open store & non-closed & non-quake)
    first_open_idx: np.ndarray   # shape (54,), int32
    promo_scaled: np.ndarray     # shape (T, 54), float32
    promo_ma7: np.ndarray        # shape (T, 54), float32
    promo_ma28: np.ndarray       # shape (T, 54), float32
    promo_raw: np.ndarray        # shape (T, 54), float32
    promo_store_sum: np.ndarray  # shape (T, 54), float32 (scaled)
    promo_fam_mean: np.ndarray   # shape (T,), float32 (scaled)
    tx_scaled: np.ndarray        # shape (T, 54), float32 (0 for > cutoff)
    exog_day: np.ndarray         # shape (T, D_day), float32 (oil + calendar)
    hol_store: np.ndarray        # shape (T, 54, D_hol), float32
    static_oh: np.ndarray        # shape (54, D_stat), float32
    test_ids: dict[tuple[int, int], int]  # (t_idx, store_idx) -> id (if needed)


class CompetitionPanel:
    """Loads raw tables once and constructs leak-free causal panels for any cutoff_date."""

    def __init__(self, tables: dict[str, pl.DataFrame]) -> None:
        self.train_pl = tables["train"]
        self.test_pl = tables["test"]
        self.stores_pd = (
            tables["stores"]
            .sort("store_nbr")
            .to_pandas()
        )
        self.store_nums = self.stores_pd["store_nbr"].to_numpy(dtype=np.int16)
        self.n_stores = len(self.store_nums)
        self.families = sorted(self.train_pl["family"].unique().to_list())
        self.n_families = len(self.families)

        self.full_dates = pd.date_range(TRAIN_START, TEST_END, freq="D")
        self.T = len(self.full_dates)
        self.date_to_idx = {d.date(): i for i, d in enumerate(self.full_dates)}

        # Static one-hot matrix for 54 stores (store_nbr one-hot + type + cluster + state + city)
        stat_df = pd.get_dummies(
            self.stores_pd[["store_nbr", "type", "cluster", "state", "city"]].astype(str),
            dtype=np.float32,
        )
        self.static_oh = stat_df.to_numpy(dtype=np.float32)

        # Build full calendar (T, 54, 33) raw sales & raw promos
        self._build_base_tensors(tables)

    def _build_base_tensors(self, tables: dict[str, pl.DataFrame]) -> None:
        s_map = {int(sn): i for i, sn in enumerate(self.store_nums)}
        f_map = {fm: i for i, fm in enumerate(self.families)}

        self.raw_sales = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        self.raw_promos = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        self.observed_train = np.zeros((self.T, self.n_stores, self.n_families), dtype=bool)
        self.raw_tx = np.full((self.T, self.n_stores), np.nan, dtype=np.float32)

        tr_pd = self.train_pl.select(["id", "date", "store_nbr", "family", "sales", "onpromotion"]).to_pandas()
        tr_t = pd.to_datetime(tr_pd["date"]).dt.date.map(self.date_to_idx).to_numpy(dtype=np.int32)
        tr_s = tr_pd["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        tr_f = tr_pd["family"].map(f_map).to_numpy(dtype=np.int32)
        self.raw_sales[tr_t, tr_s, tr_f] = np.clip(tr_pd["sales"].to_numpy(dtype=np.float32), 0.0, None)
        self.raw_promos[tr_t, tr_s, tr_f] = np.clip(tr_pd["onpromotion"].to_numpy(dtype=np.float32), 0.0, None)
        self.observed_train[tr_t, tr_s, tr_f] = True

        self.train_id_grid = np.full((self.T, self.n_stores, self.n_families), -1, dtype=np.int64)
        self.train_id_grid[tr_t, tr_s, tr_f] = tr_pd["id"].to_numpy(dtype=np.int64)

        te_pd = self.test_pl.select(["id", "date", "store_nbr", "family", "onpromotion"]).to_pandas()
        te_t = pd.to_datetime(te_pd["date"]).dt.date.map(self.date_to_idx).to_numpy(dtype=np.int32)
        te_s = te_pd["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        te_f = te_pd["family"].map(f_map).to_numpy(dtype=np.int32)
        self.raw_promos[te_t, te_s, te_f] = np.clip(te_pd["onpromotion"].to_numpy(dtype=np.float32), 0.0, None)
        self.test_id_grid = np.full((self.T, self.n_stores, self.n_families), -1, dtype=np.int64)
        self.test_id_grid[te_t, te_s, te_f] = te_pd["id"].to_numpy(dtype=np.int64)

        tx_pd = tables["transactions"].to_pandas()
        tx_t = pd.to_datetime(tx_pd["date"]).dt.date.map(self.date_to_idx).to_numpy(dtype=np.int32)
        tx_s = tx_pd["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        self.raw_tx[tx_t, tx_s] = np.clip(tx_pd["transactions"].to_numpy(dtype=np.float32), 0.0, None)

        # Exogenous daily oil & calendar features (known across full 2013-01-01..2017-08-31)
        oil_pl = build_oil_features(tables["oil"]).to_pandas().sort_values("date")
        cal_pl = build_payday_and_cyclical_calendar().to_pandas().sort_values("date")

        dts = self.full_dates
        oil_cols = ["oil_price", "oil_ma7", "oil_ma14", "oil_ma30", "oil_pct_14d", "oil_ratio_ma30"]
        oil_mat = oil_pl[oil_cols].to_numpy(dtype=np.float32)
        # Scale oil features into [0, 1] or z-scale cleanly
        oil_min = np.min(oil_mat, axis=0, keepdims=True)
        oil_rng = np.maximum(np.max(oil_mat, axis=0, keepdims=True) - oil_min, 1e-6)
        oil_scaled = (oil_mat - oil_min) / oil_rng

        cal_cols = [
            "is_payday_15",
            "is_payday",
            "is_post_payday",
            "days_since_payday",
            "days_until_payday",
            "sin_doy",
            "cos_doy",
            "sin_dow",
            "cos_dow",
            "sin_dom",
            "cos_dom",
        ]
        cal_mat = cal_pl[cal_cols].to_numpy(dtype=np.float32)
        cal_mat[:, 3] /= 16.0  # normalize days_since_payday
        cal_mat[:, 4] /= 16.0  # normalize days_until_payday

        dow_oh = np.eye(7, dtype=np.float32)[dts.dayofweek.to_numpy()]
        semi_phase = np.where(
            dts.day.to_numpy() < 16,
            (dts.day.to_numpy() - 1) / 15.0,
            (dts.day.to_numpy() - 16) / np.maximum(dts.days_in_month.to_numpy() - 15, 1),
        ).astype(np.float32)[:, None]

        day_norm = (dts.day.to_numpy(dtype=np.float32) / 31.0)[:, None]
        month_norm = (dts.month.to_numpy(dtype=np.float32) / 12.0)[:, None]
        time_norm = np.linspace(0.0, 1.0, self.T, dtype=np.float32)[:, None]
        is_wknd = (dts.dayofweek.to_numpy() >= 5).astype(np.float32)[:, None]
        is_dec25 = ((dts.month.to_numpy() == 12) & (dts.day.to_numpy() == 25)).astype(np.float32)[:, None]
        is_jan01 = ((dts.month.to_numpy() == 1) & (dts.day.to_numpy() == 1)).astype(np.float32)[:, None]

        self.exog_day = np.hstack(
            [oil_scaled, cal_mat, dow_oh, semi_phase, day_norm, month_norm, time_norm, is_wknd, is_dec25, is_jan01]
        ).astype(np.float32)

        # Store-aware deduplicated holidays (T, 54, D_hol)
        hol_pl = build_store_holiday_features(tables["holidays"], tables["stores"]).to_pandas()
        hol_pl["t_idx"] = pd.to_datetime(hol_pl["date"]).dt.date.map(self.date_to_idx).astype(np.int32)
        hol_pl["s_idx"] = hol_pl["store_nbr"].map(s_map).astype(np.int32)
        hol_cols = [
            "is_active_holiday",
            "is_national_holiday",
            "is_regional_local_holiday",
            "is_transfer_holiday",
            "is_additional_bridge",
            "is_transferred_workday",
            "is_makeup_workday",
            "is_commercial_event",
            "holiday_lead1",
            "holiday_lag1",
        ]
        self.hol_store = np.zeros((self.T, self.n_stores, len(hol_cols)), dtype=np.float32)
        self.hol_store[hol_pl["t_idx"].to_numpy(), hol_pl["s_idx"].to_numpy(), :] = hol_pl[hol_cols].to_numpy(
            dtype=np.float32
        )

        # Earthquake flag mask (2016-04-16 .. 2016-04-30)
        eq_start = self.date_to_idx[date(2016, 4, 16)]
        eq_end = self.date_to_idx[date(2016, 4, 30)]
        self.is_quake_acute = np.zeros(self.T, dtype=bool)
        self.is_quake_acute[eq_start : eq_end + 1] = True

    def build_causal_state(
        self,
        cutoff_date: date,
        hist_start_date: date,
        repair_promo_anomaly: bool = False,
    ) -> dict[str, np.ndarray]:
        """Build strictly causal imputed & scaled arrays using ONLY target/tx observations <= cutoff_date."""
        t0 = self.date_to_idx[cutoff_date]
        h0 = self.date_to_idx[hist_start_date]

        # 1. Sales up to t0: detect store opening and post-opening closures
        sales_hist = self.raw_sales[: t0 + 1].copy()  # (t0+1, 54, 33)
        st_tot = sales_hist.sum(axis=2)                # (t0+1, 54)

        first_open_idx = np.zeros(self.n_stores, dtype=np.int32)
        valid_train = np.zeros((t0 + 1, self.n_stores), dtype=bool)
        sales_clean_hist = sales_hist.copy()

        for s in range(self.n_stores):
            pos_t = np.where(st_tot[:, s] > 0.0)[0]
            fo = int(pos_t[0]) if len(pos_t) > 0 else (t0 + 1)
            first_open_idx[s] = fo
            if fo <= t0:
                closed_post_open = st_tot[fo : t0 + 1, s] <= 0.0
                valid_train[fo : t0 + 1, s] = (~closed_post_open) & (~self.is_quake_acute[fo : t0 + 1])

                # Linearly interpolate closed-store days (Dec 25, Jan 1, temporary closures)
                if np.any(closed_post_open):
                    closed_idx = fo + np.where(closed_post_open)[0]
                    sub_df = pd.DataFrame(sales_clean_hist[fo : t0 + 1, s, :])
                    sub_df.iloc[closed_idx - fo, :] = np.nan
                    sub_df = sub_df.interpolate(method="linear", axis=0, limit_direction="both").fillna(0.0)
                    sales_clean_hist[fo : t0 + 1, s, :] = sub_df.to_numpy(dtype=np.float32)

        # Extend sales_clean buffer to full T (future > t0 filled with 0.0, never read until rolled recursively)
        clean_sales_full = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        clean_sales_full[: t0 + 1] = sales_clean_hist
        z_clean = np.log1p(np.clip(clean_sales_full, 0.0, None)).astype(np.float32)

        # Per-(store, family) MinMax scaling strictly on [h0, t0]
        z_window = z_clean[h0 : t0 + 1]
        z_min = np.min(z_window, axis=0)  # (54, 33)
        z_max = np.max(z_window, axis=0)  # (54, 33)
        z_range = np.where((z_max - z_min) > 1e-6, z_max - z_min, 1.0).astype(np.float32)
        z_scaled = ((z_clean - z_min[None, :, :]) / z_range[None, :, :]).astype(np.float32)
        z_scaled[t0 + 1 :] = 0.0

        # 2. Transactions up to t0 (0 on closed days, linearly interpolated on missing open days)
        tx_hist = self.raw_tx[: t0 + 1].copy()
        for s in range(self.n_stores):
            tx_hist[st_tot[:, s] <= 0.0, s] = 0.0
        tx_df = pd.DataFrame(tx_hist).interpolate(method="linear", axis=0, limit_direction="both").fillna(0.0)
        tx_log_hist = np.log1p(np.clip(tx_df.to_numpy(dtype=np.float32), 0.0, None))
        tx_w = tx_log_hist[h0 : t0 + 1]
        tx_min = np.min(tx_w, axis=0, keepdims=True)
        tx_rng = np.maximum(np.max(tx_w, axis=0, keepdims=True) - tx_min, 1e-6)
        tx_scaled = np.zeros((self.T, self.n_stores), dtype=np.float32)
        tx_scaled[: t0 + 1] = ((tx_log_hist - tx_min) / tx_rng).astype(np.float32)

        # 3. Promotions across full [0..T-1], optionally repairing future chain-wide schedule anomalies
        promos = self.raw_promos.copy()
        if repair_promo_anomaly:
            for d in range(max(56, t0 + 1), self.T):
                ref = promos[d - 7 * np.arange(1, 9)]
                typ_sz = float(np.median(ref.sum(axis=(1, 2))))
                typ_sp = float(np.median(np.log1p(ref).std(axis=1).mean(axis=1)))
                obs = promos[d]
                obs_sp = float(np.log1p(obs).std(axis=0).mean())
                if typ_sz > 0.0 and float(obs.sum()) > 1.45 * typ_sz and obs_sp < 0.65 * typ_sp:
                    cand_idx = [d + off for off in (-14, -7, 7, 14) if 0 <= d + off < self.T]
                    promos[d] = np.median(promos[cand_idx], axis=0).astype(np.float32)

        p_log = np.log1p(promos).astype(np.float32)
        pw = p_log[h0 : t0 + 1]
        p_min = np.min(pw, axis=0, keepdims=True)
        p_rng = np.where((np.max(pw, axis=0, keepdims=True) - p_min) > 1e-6, np.max(pw, axis=0, keepdims=True) - p_min, 1.0)
        promo_scaled = ((p_log - p_min) / p_rng).astype(np.float32)

        # Causal rolling means on promo_scaled along axis=0
        p_df_flat = pd.DataFrame(promo_scaled.reshape(self.T, -1))
        promo_ma7 = p_df_flat.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        promo_ma28 = p_df_flat.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)

        # Store-total promo spillover (T, 54) and family promo mean (T, 33)
        st_p_sum = p_log.sum(axis=2)
        stp_min = np.min(st_p_sum[h0 : t0 + 1], axis=0, keepdims=True)
        stp_rng = np.maximum(np.max(st_p_sum[h0 : t0 + 1], axis=0, keepdims=True) - stp_min, 1e-6)
        promo_store_sum = ((st_p_sum - stp_min) / stp_rng).astype(np.float32)

        fam_p_mean = p_log.mean(axis=1)
        fp_min = np.min(fam_p_mean[h0 : t0 + 1], axis=0, keepdims=True)
        fp_rng = np.maximum(np.max(fam_p_mean[h0 : t0 + 1], axis=0, keepdims=True) - fp_min, 1e-6)
        promo_fam_mean = ((fam_p_mean - fp_min) / fp_rng).astype(np.float32)

        return {
            "t0": t0,
            "h0": h0,
            "clean_sales": clean_sales_full,
            "z_clean": z_clean,
            "z_scaled": z_scaled,
            "z_min": z_min,
            "z_range": z_range,
            "valid_train": valid_train,
            "first_open_idx": first_open_idx,
            "tx_scaled": tx_scaled,
            "promo_scaled": promo_scaled,
            "promo_ma7": promo_ma7,
            "promo_ma28": promo_ma28,
            "promo_raw": promos,
            "promo_store_sum": promo_store_sum,
            "promo_fam_mean": promo_fam_mean,
        }


def build_step_features_for_family(
    t_indices: np.ndarray,
    z_buf: np.ndarray,            # shape (T, 54)
    tx_scaled: np.ndarray,        # shape (T, 54)
    promo_scaled: np.ndarray,     # shape (T, 54)
    promo_ma7: np.ndarray,        # shape (T, 54)
    promo_ma28: np.ndarray,       # shape (T, 54)
    promo_store_sum: np.ndarray,  # shape (T, 54)
    promo_fam_mean: np.ndarray,   # shape (T,)
    exog_day: np.ndarray,         # shape (T, D_day)
    hol_store: np.ndarray,        # shape (T, 54, D_hol)
    static_oh: np.ndarray,        # shape (54, D_stat)
    lag_offsets: np.ndarray,      # negative offsets e.g. [-1, -2, ..., -63, -364, -728]
) -> np.ndarray:
    """Vectorized extraction of features at time indices `t_indices` across all 54 stores.

    Returns array of shape (len(t_indices) * 54, n_features) ordered by (t, store).
    Every target lag strictly reads `z_buf[t + off]` with `off <= -1` (1-step autoregressive),
    every transaction lag reads `tx_scaled[t - 16 .. t - 22]`, and future covariates read `[t-14..t]`.
    """
    n_t = len(t_indices)
    n_s = z_buf.shape[1]

    # 1. Target lags: shape (n_t, L, 54) -> transpose to (n_t, 54, L)
    z_lags = z_buf[t_indices[:, None] + lag_offsets[None, :]]  # (n_t, L, 54)
    z_lags = np.transpose(z_lags, (0, 2, 1))                   # (n_t, 54, L)

    # Multi-scale target rolling summaries (strictly <= t - 1)
    # Use vectorized slicing over recent 7, 14, 28, 56 days & same-dow 4w
    w7 = z_buf[t_indices[:, None] + np.arange(-7, 0)[None, :]]       # (n_t, 7, 54)
    w14 = z_buf[t_indices[:, None] + np.arange(-14, 0)[None, :]]
    w28 = z_buf[t_indices[:, None] + np.arange(-28, 0)[None, :]]
    w56 = z_buf[t_indices[:, None] + np.arange(-56, 0)[None, :]]
    sdow4 = z_buf[t_indices[:, None] + np.array([-7, -14, -21, -28])[None, :]]

    # Store-level & family-level lagged context (cross-store pooling signal at t-1 and t-7!)
    fam_m1 = z_buf[t_indices - 1].mean(axis=1, keepdims=True)        # (n_t, 1)
    fam_m7 = z_buf[t_indices - 7].mean(axis=1, keepdims=True)        # (n_t, 1)
    fam_m1_b = np.repeat(fam_m1[:, None, :], n_s, axis=1)            # (n_t, 54, 1)
    fam_m7_b = np.repeat(fam_m7[:, None, :], n_s, axis=1)

    summary_target = np.stack(
        [
            w7.mean(axis=1),
            w14.mean(axis=1),
            w28.mean(axis=1),
            w56.mean(axis=1),
            w7.std(axis=1),
            w28.std(axis=1),
            (0.4 * sdow4[:, 0] + 0.3 * sdow4[:, 1] + 0.2 * sdow4[:, 2] + 0.1 * sdow4[:, 3]),
            sdow4.std(axis=1),
            w7.mean(axis=1) - w28.mean(axis=1),
        ],
        axis=2,
    )  # (n_t, 54, 9)

    # 2. Past covariates: transactions lags [-16..-22] + mean
    tx_offs = np.array([-16, -17, -18, -19, -20, -21, -22], dtype=np.int32)
    tx_lags = np.transpose(tx_scaled[t_indices[:, None] + tx_offs[None, :]], (0, 2, 1))  # (n_t, 54, 7)
    tx_mean = tx_lags.mean(axis=2, keepdims=True)

    # 3. Future covariates: promotions [t, t-1, t-2, t-7, t-14] + ma7 + ma28 + store_promo_sum + fam_promo_mean
    p_offs = np.array([0, -1, -2, -3, -7, -14], dtype=np.int32)
    p_lags = np.transpose(promo_scaled[t_indices[:, None] + p_offs[None, :]], (0, 2, 1))  # (n_t, 54, 6)
    p_feats = np.stack(
        [
            promo_ma7[t_indices],
            promo_ma28[t_indices],
            promo_store_sum[t_indices],
            np.repeat(promo_fam_mean[t_indices, None], n_s, axis=1),
        ],
        axis=2,
    )  # (n_t, 54, 4)

    # 4. Daily exogenous (oil + calendar) & store-aware holidays & static store one-hot
    ex_b = np.repeat(exog_day[t_indices][:, None, :], n_s, axis=1)  # (n_t, 54, D_day)
    hol_t = hol_store[t_indices]                                    # (n_t, 54, D_hol)
    stat_b = np.repeat(static_oh[None, :, :], n_t, axis=0)          # (n_t, 54, D_stat)

    feat_3d = np.concatenate(
        [
            z_lags,
            summary_target,
            fam_m1_b,
            fam_m7_b,
            tx_lags,
            tx_mean,
            p_lags,
            p_feats,
            ex_b,
            hol_t,
            stat_b,
        ],
        axis=2,
    )
    return feat_3d.reshape(n_t * n_s, -1).astype(np.float32)
