"""Stage 4-5 (v0.5/v0.6): O(1) Causal Prefix-Sum Panel Engine (StoreHistory & Promo-Bin Conditioning).

Computes strictly leak-free origin-anchored features for any (origin t0, target t = t0 + h):
1. All target (`sales`) and `transactions` prefix sums are read at index <= t0 + 1 (i.e. strictly
   observations on dates <= t0), excluding closed-store days (`store_total_sales == 0`) from both
   numerators and denominators.
2. Computes exact multi-window means, same-weekday (stride-7) means, positive-probability P(y > 0),
   positive-magnitude E[log1p(y) | y > 0], consecutive trailing-zero streaks, Bayesian-smoothed
   promotion-bin conditional expectations E[log1p(y) | promo_bin], and peer-group averages.
3. Supports repairing chain-wide promotion logging anomalies (such as 2017-08-16) via same-weekday
   median schedules.
"""

from __future__ import annotations

from datetime import date
import math
import numpy as np
import pandas as pd
import polars as pl

from src.config import TEST_END, TRAIN_START
from src.features_calendar import (
    build_oil_features,
    build_payday_and_cyclical_calendar,
    build_store_holiday_features,
)

PROMO_BIN_EDGES = np.array([0.5, 1.5, 3.5, 7.5, 15.5, 31.5], dtype=np.float32)  # 7 bins: 0, 1, 2-3, 4-7, 8-15, 16-31, 32+
N_PROMO_BINS = len(PROMO_BIN_EDGES) + 1


def _cumsum_axis0(arr: np.ndarray, stride: int = 1) -> np.ndarray:
    """Exclusive prefix sum along axis 0: prefix[end] sums indices < end matching `end % stride`."""
    prefix = np.zeros((arr.shape[0] + stride, *arr.shape[1:]), dtype=np.float32)
    for off in range(stride):
        np.cumsum(arr[off::stride], axis=0, dtype=np.float32, out=prefix[off + stride :: stride])
    return prefix


class CausalPanelEngine:
    """Preloads raw tables and builds zero-leakage prefix-sum features for any origin set."""

    def __init__(self, tables: dict[str, pl.DataFrame], repair_promo_anomaly: bool = False) -> None:
        self.repair_promo_anomaly = repair_promo_anomaly
        self.stores_pd = tables["stores"].sort("store_nbr").to_pandas()
        self.store_nums = self.stores_pd["store_nbr"].to_numpy(dtype=np.int16)
        self.n_stores = len(self.store_nums)
        self.families = sorted(tables["train"]["family"].unique().to_list())
        self.n_families = len(self.families)
        self.n_series = self.n_stores * self.n_families

        self.full_dates = pd.date_range(TRAIN_START, TEST_END, freq="D")
        self.T = len(self.full_dates)
        self.date_to_idx = {d.date(): i for i, d in enumerate(self.full_dates)}

        # Store metadata integer codes & groups
        self.store_type_codes = pd.Categorical(self.stores_pd["type"]).codes.astype(np.int32)
        self.store_state_codes = pd.Categorical(self.stores_pd["state"]).codes.astype(np.int32)
        self.store_city_codes = pd.Categorical(self.stores_pd["city"]).codes.astype(np.int32)
        self.store_cluster_codes = pd.Categorical(self.stores_pd["cluster"]).codes.astype(np.int32)

        self._load_tensors(tables)

    def _load_tensors(self, tables: dict[str, pl.DataFrame]) -> None:
        s_map = {int(sn): i for i, sn in enumerate(self.store_nums)}
        f_map = {fm: i for i, fm in enumerate(self.families)}

        self.raw_sales = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        self.raw_promos = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        self.raw_tx = np.zeros((self.T, self.n_stores), dtype=np.float32)
        self.tx_present = np.zeros((self.T, self.n_stores), dtype=bool)
        self.train_id_grid = np.full((self.T, self.n_stores, self.n_families), -1, dtype=np.int64)
        self.test_id_grid = np.full((self.T, self.n_stores, self.n_families), -1, dtype=np.int64)

        tr_pd = tables["train"].select(["id", "date", "store_nbr", "family", "sales", "onpromotion"]).to_pandas()
        tr_t = pd.to_datetime(tr_pd["date"]).dt.date.map(self.date_to_idx).to_numpy(dtype=np.int32)
        tr_s = tr_pd["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        tr_f = tr_pd["family"].map(f_map).to_numpy(dtype=np.int32)
        self.raw_sales[tr_t, tr_s, tr_f] = np.clip(tr_pd["sales"].to_numpy(dtype=np.float32), 0.0, None)
        self.raw_promos[tr_t, tr_s, tr_f] = np.clip(tr_pd["onpromotion"].to_numpy(dtype=np.float32), 0.0, None)
        self.train_id_grid[tr_t, tr_s, tr_f] = tr_pd["id"].to_numpy(dtype=np.int64)

        te_pd = tables["test"].select(["id", "date", "store_nbr", "family", "onpromotion"]).to_pandas()
        te_t = pd.to_datetime(te_pd["date"]).dt.date.map(self.date_to_idx).to_numpy(dtype=np.int32)
        te_s = te_pd["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        te_f = te_pd["family"].map(f_map).to_numpy(dtype=np.int32)
        self.raw_promos[te_t, te_s, te_f] = np.clip(te_pd["onpromotion"].to_numpy(dtype=np.float32), 0.0, None)
        self.test_id_grid[te_t, te_s, te_f] = te_pd["id"].to_numpy(dtype=np.int64)

        tx_pd = tables["transactions"].to_pandas()
        tx_t = pd.to_datetime(tx_pd["date"]).dt.date.map(self.date_to_idx).to_numpy(dtype=np.int32)
        tx_s = tx_pd["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        self.raw_tx[tx_t, tx_s] = np.clip(tx_pd["transactions"].to_numpy(dtype=np.float32), 0.0, None)
        self.tx_present[tx_t, tx_s] = True

        # Optional promotion schedule anomaly repair (only triggers when sum > 1.45x & cross-store spread < 0.65x)
        self.repaired_dates: list[str] = []
        promos = self.raw_promos.copy()
        if self.repair_promo_anomaly:
            test_start_idx = self.date_to_idx[date(2017, 8, 16)]
            for d in range(test_start_idx, self.T):
                ref = promos[d - 7 * np.arange(1, 9)]
                typ_sz = float(np.median(ref.sum(axis=(1, 2))))
                typ_sp = float(np.median(np.log1p(ref).std(axis=1).mean(axis=1)))
                obs = promos[d]
                obs_sp = float(np.log1p(obs).std(axis=0).mean())
                if typ_sz > 0.0 and float(obs.sum()) > 1.45 * typ_sz and obs_sp < 0.65 * typ_sp:
                    cand_idx = [d + off for off in (-14, -7, 7, 14) if 0 <= d + off < self.T]
                    promos[d] = np.median(promos[cand_idx], axis=0).astype(np.float32)
                    self.repaired_dates.append(self.full_dates[d].strftime("%Y-%m-%d"))

        self.promos = promos
        self.promo_log = np.log1p(promos).astype(np.float32)
        self.promo_bins = np.digitize(promos, PROMO_BIN_EDGES).astype(np.int8)

        # Rolling promo dynamics (causal along time)
        p_df = pd.DataFrame(self.promo_log.reshape(self.T, -1))
        self.promo_ma7 = p_df.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        self.promo_ma28 = p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        self.promo_diff1 = np.zeros_like(self.promo_log)
        self.promo_diff1[1:] = self.promo_log[1:] - self.promo_log[:-1]
        self.promo_store_sum = self.promo_log.sum(axis=2)          # (T, 54)
        self.promo_fam_mean = self.promo_log.mean(axis=1)          # (T, 33)

        # Daily exogenous oil + calendar (known across full 2013-01-01..2017-08-31)
        oil_pl = build_oil_features(tables["oil"]).to_pandas().sort_values("date")
        cal_pl = build_payday_and_cyclical_calendar().to_pandas().sort_values("date")
        dts = self.full_dates

        self.oil_cols = ["oil_price", "oil_ma7", "oil_ma30", "oil_pct_14d", "oil_ratio_ma30"]
        oil_mat = oil_pl[self.oil_cols].to_numpy(dtype=np.float32)

        theta = 2.0 * np.pi * dts.dayofyear.to_numpy(dtype=np.float32) / 365.25
        harm_list = []
        self.harm_names: list[str] = []
        for k in (1, 2, 3, 4, 6, 9, 12):
            harm_list.append(np.sin(k * theta))
            harm_list.append(np.cos(k * theta))
            self.harm_names.extend([f"sin_y_{k}", f"cos_y_{k}"])
        harm_mat = np.column_stack(harm_list).astype(np.float32)

        semi_phase = np.where(
            dts.day.to_numpy() < 16,
            (dts.day.to_numpy() - 1) / 15.0,
            (dts.day.to_numpy() - 16) / np.maximum(dts.days_in_month.to_numpy() - 15, 1),
        ).astype(np.float32)[:, None]

        cal_cols = [
            "is_payday_15",
            "is_payday",
            "is_post_payday",
            "days_since_payday",
            "days_until_payday",
            "sin_dow",
            "cos_dow",
            "sin_dom",
            "cos_dom",
        ]
        cal_mat = cal_pl[cal_cols].to_numpy(dtype=np.float32)

        self.day_arr = dts.day.to_numpy(dtype=np.float32)[:, None]
        self.month_arr = dts.month.to_numpy(dtype=np.float32)[:, None]
        self.dow_arr = (dts.dayofweek.to_numpy(dtype=np.int32))  # 0..6
        self.doy_arr = dts.dayofyear.to_numpy(dtype=np.float32)[:, None]
        self.time_idx_arr = np.arange(self.T, dtype=np.float32)[:, None]
        self.is_wknd_arr = (self.dow_arr >= 5).astype(np.float32)[:, None]

        self.exog_day = np.hstack(
            [
                oil_mat,
                cal_mat,
                harm_mat,
                semi_phase,
                self.day_arr,
                self.month_arr,
                self.dow_arr[:, None].astype(np.float32),
                self.doy_arr,
                self.time_idx_arr,
                self.is_wknd_arr,
            ]
        ).astype(np.float32)
        self.exog_day_names = (
            self.oil_cols
            + cal_cols
            + self.harm_names
            + ["semi_phase", "day", "month", "dow", "dayofyear", "time_idx", "is_weekend"]
        )

        # Store-aware deduplicated holidays (T, 54, 10)
        hol_pl = build_store_holiday_features(tables["holidays"], tables["stores"]).to_pandas()
        hol_pl["t_idx"] = pd.to_datetime(hol_pl["date"]).dt.date.map(self.date_to_idx).astype(np.int32)
        hol_pl["s_idx"] = hol_pl["store_nbr"].map(s_map).astype(np.int32)
        self.hol_names = [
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
        self.hol_store = np.zeros((self.T, self.n_stores, len(self.hol_names)), dtype=np.float32)
        self.hol_store[hol_pl["t_idx"].to_numpy(), hol_pl["s_idx"].to_numpy(), :] = hol_pl[self.hol_names].to_numpy(
            dtype=np.float32
        )

        eq_start = self.date_to_idx[date(2016, 4, 16)]
        eq_end = self.date_to_idx[date(2016, 4, 30)]
        self.is_quake_acute = np.zeros(self.T, dtype=bool)
        self.is_quake_acute[eq_start : eq_end + 1] = True

    def build_causal_prefix_tables(self, mask_after_date: date | None = None) -> dict[str, np.ndarray]:
        """Precompute O(1) prefix-sum arrays bounded strictly at `mask_after_date` (for unit testing)."""
        sales = self.raw_sales.copy()
        tx = self.raw_tx.copy()
        tx_pres = self.tx_present.copy()

        if mask_after_date is not None:
            cut_idx = self.date_to_idx[mask_after_date]
            sales[cut_idx + 1 :] = 0.0
            tx[cut_idx + 1 :] = 0.0
            tx_pres[cut_idx + 1 :] = False

        st_tot = sales.sum(axis=2)          # (T, 54)
        valid_store = st_tot > 0.0          # (T, 54): False on unopened & closed days (Dec 25, Jan 1, Store 18/25 closed)
        valid_3d = valid_store[:, :, None]  # broadcastable (T, 54, 1)

        z_log = np.where(valid_3d, np.log1p(sales), 0.0).astype(np.float32)
        pos_mask = ((sales > 0.0) & valid_3d).astype(np.float32)
        val_f = valid_3d.astype(np.float32)

        # Prefix sums (stride=1 and stride=7 for exact weekday alignment)
        pref_z_1 = _cumsum_axis0(z_log, stride=1)
        pref_v_1 = _cumsum_axis0(val_f, stride=1)
        pref_pos_1 = _cumsum_axis0(pos_mask, stride=1)

        pref_z_7 = _cumsum_axis0(z_log, stride=7)
        pref_v_7 = _cumsum_axis0(val_f, stride=7)
        pref_pos_7 = _cumsum_axis0(pos_mask, stride=7)

        # Binned promotion conditional prefix sums: (N_PROMO_BINS, T+1, 54, 33)
        pref_bin_z = np.zeros((N_PROMO_BINS, self.T + 1, self.n_stores, self.n_families), dtype=np.float32)
        pref_bin_v = np.zeros((N_PROMO_BINS, self.T + 1, self.n_stores, self.n_families), dtype=np.float32)
        pref_bin_pos = np.zeros((N_PROMO_BINS, self.T + 1, self.n_stores, self.n_families), dtype=np.float32)
        for b in range(N_PROMO_BINS):
            inc = (self.promo_bins == b) & valid_3d
            inc_f = inc.astype(np.float32)
            pref_bin_z[b] = _cumsum_axis0(z_log * inc_f, stride=1)
            pref_bin_v[b] = _cumsum_axis0(inc_f, stride=1)
            pref_bin_pos[b] = _cumsum_axis0(pos_mask * inc_f, stride=1)

        # Store transactions prefix sums (stride=1 and stride=7)
        tx_valid = (valid_store & tx_pres).astype(np.float32)
        tx_log = np.where(tx_valid > 0.0, np.log1p(tx), 0.0).astype(np.float32)
        pref_tx_1 = _cumsum_axis0(tx_log, stride=1)
        pref_tx_v1 = _cumsum_axis0(tx_valid, stride=1)
        pref_tx_7 = _cumsum_axis0(tx_log, stride=7)
        pref_tx_v7 = _cumsum_axis0(tx_valid, stride=7)

        # Trailing zero-sales streak ending at each t (for t <= mask_after_date)
        zero_streak = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        cur_streak = np.zeros((self.n_stores, self.n_families), dtype=np.float32)
        for t in range(self.T):
            # Only increment streak on open store-days (or keep streak across 1-day holiday closure)
            is_zero = (sales[t] <= 0.0) & valid_store[t, :, None]
            is_pos = (sales[t] > 0.0) & valid_store[t, :, None]
            cur_streak = np.where(is_pos, 0.0, np.where(is_zero, cur_streak + 1.0, cur_streak))
            zero_streak[t] = np.minimum(cur_streak, 120.0)

        # First open day index per store
        first_open_idx = np.zeros(self.n_stores, dtype=np.int32)
        for s in range(self.n_stores):
            pos_t = np.where(valid_store[:, s])[0]
            first_open_idx[s] = int(pos_t[0]) if len(pos_t) > 0 else self.T

        return {
            "sales": sales,
            "z_log": z_log,
            "valid_store": valid_store,
            "first_open_idx": first_open_idx,
            "pref_z_1": pref_z_1,
            "pref_v_1": pref_v_1,
            "pref_pos_1": pref_pos_1,
            "pref_z_7": pref_z_7,
            "pref_v_7": pref_v_7,
            "pref_pos_7": pref_pos_7,
            "pref_bin_z": pref_bin_z,
            "pref_bin_v": pref_bin_v,
            "pref_bin_pos": pref_bin_pos,
            "tx_log": tx_log,
            "pref_tx_1": pref_tx_1,
            "pref_tx_v1": pref_tx_v1,
            "pref_tx_7": pref_tx_7,
            "pref_tx_v7": pref_tx_v7,
            "zero_streak": zero_streak,
        }

    def extract_origin_horizon_batch(
        self,
        prefix: dict[str, np.ndarray],
        origin_t0s: np.ndarray,
        is_training: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract exact zero-leakage feature matrix for a list of origins `origin_t0s` x 16 horizons.

        Every historical feature for target `t = t0 + h` reads strictly at prefix index <= `t0 + 1`
        (meaning dates <= `t0`, zero target leakage).
        Returns `(X_num, cat_codes, y_sales, meta)` where:
          - `X_num`: float32 `(N, D_num)`
          - `cat_codes`: int32 `(N, 6)` -> `[store_idx, family_idx, type_code, state_code, city_code, cluster_code]`
          - `y_sales`: float32 `(N,)` raw sales
          - `meta`: dict of `id`, `t_idx`, `origin_idx`, `horizon`, `store_idx`, `family_idx`
        """
        n_orig = len(origin_t0s)
        horizons = np.arange(1, 17, dtype=np.int32)
        t_mat = origin_t0s[:, None] + horizons[None, :]        # (O, 16)
        o_mat = np.repeat(origin_t0s[:, None], 16, axis=1)    # (O, 16)
        h_mat = np.repeat(horizons[None, :], n_orig, axis=0)  # (O, 16)

        t_flat = t_mat.ravel()
        o_flat = o_mat.ravel()
        h_flat = h_mat.ravel()
        n_pairs = len(t_flat)  # O * 16

        end_1 = o_flat + 1  # exclusive end index for prefix_*_1 (observations <= t0)
        pref_z_1 = prefix["pref_z_1"]
        pref_v_1 = prefix["pref_v_1"]
        pref_pos_1 = prefix["pref_pos_1"]
        pref_z_7 = prefix["pref_z_7"]
        pref_v_7 = prefix["pref_v_7"]
        pref_pos_7 = prefix["pref_pos_7"]
        z_log = prefix["z_log"]

        def _win1(w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            lo = np.maximum(end_1 - w, 0)
            cnt = np.maximum(pref_v_1[end_1] - pref_v_1[lo], 0.0)
            z_sum = pref_z_1[end_1] - pref_z_1[lo]
            p_sum = pref_pos_1[end_1] - pref_pos_1[lo]
            mean_z = z_sum / np.maximum(cnt, 1.0)
            pos_r = p_sum / np.maximum(cnt, 1.0)
            pos_mag = z_sum / np.maximum(p_sum, 1.0)
            return mean_z, pos_r, pos_mag

        # Multi-scale target history ending at t0
        m7, pr7, pm7 = _win1(7)
        m14, pr14, pm14 = _win1(14)
        m28, pr28, pm28 = _win1(28)
        m56, pr56, pm56 = _win1(56)
        m91, pr91, pm91 = _win1(91)
        m182, pr182, pm182 = _win1(182)
        m365, pr365, pm365 = _win1(365)

        # Same-weekday prefix sums ending <= t0 matching target weekday (t_flat % 7)
        # Largest index `end_7 <= t0 + 7` with `(end_7 - 7) % 7 == t_flat % 7` and `end_7 - 7 <= t0`:
        # Namely: last_same_dow_t = t_flat - 7 * ceil(h_flat / 7), so exclusive end_7 = last_same_dow_t + 7!
        last_same_dow = t_flat - 7 * ((h_flat + 6) // 7)
        end_7 = last_same_dow + 7
        # Assert strictly <= t0 + 7 (reads indices <= last_same_dow <= t0)
        assert np.all(last_same_dow <= o_flat)

        def _win7(n_weeks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            lo7 = np.maximum(end_7 - 7 * n_weeks, (end_7 % 7))
            cnt7 = np.maximum(pref_v_7[end_7] - pref_v_7[lo7], 0.0)
            z7 = pref_z_7[end_7] - pref_z_7[lo7]
            p7 = pref_pos_7[end_7] - pref_pos_7[lo7]
            return z7 / np.maximum(cnt7, 1.0), p7 / np.maximum(cnt7, 1.0), z7 / np.maximum(p7, 1.0)

        dow_m4, dow_pr4, dow_pm4 = _win7(4)
        dow_m8, dow_pr8, dow_pm8 = _win7(8)
        dow_m16, _, _ = _win7(16)
        dow_m52, dow_pr52, _ = _win7(52)

        # Recent 3 individual same-weekday lags (<= t0) & weighted combo
        sw1 = z_log[last_same_dow]
        sw2 = z_log[np.maximum(last_same_dow - 7, 0)]
        sw3 = z_log[np.maximum(last_same_dow - 14, 0)]
        sw_wmean = 0.45 * sw1 + 0.35 * sw2 + 0.20 * sw3

        # Latest observations at origin t0 and t0 - 1, plus trailing zero streak at t0
        z_at_t0 = z_log[o_flat]
        z_at_t0_m1 = z_log[np.maximum(o_flat - 1, 0)]
        streak_t0 = prefix["zero_streak"][o_flat]

        # Last-year window centered around t - 364 (mean of [t-371, t-364, t-357] strictly on open days)
        yoy_idx_1 = np.maximum(t_flat - 364, 0)
        yoy_idx_2 = np.maximum(t_flat - 371, 0)
        yoy_idx_3 = np.maximum(t_flat - 357, 0)
        vs = prefix["valid_store"][:, :, None].astype(np.float32)
        yoy_cnt = np.maximum(vs[yoy_idx_1] + vs[yoy_idx_2] + vs[yoy_idx_3], 1.0)
        yoy_z = (z_log[yoy_idx_1] + z_log[yoy_idx_2] + z_log[yoy_idx_3]) / yoy_cnt

        # Bayesian-smoothed Promotion-Bin conditional E[z | promo_bin] & P(sales > 0 | promo_bin)
        # Uses last 365 days ending at t0 (or full history ending at t0)
        pref_bz = prefix["pref_bin_z"]
        pref_bv = prefix["pref_bin_v"]
        pref_bp = prefix["pref_bin_pos"]
        lo_365 = np.maximum(end_1 - 365, 0)

        # Look up bin for target t_flat: shape (n_pairs, 54, 33)
        t_bins = self.promo_bins[t_flat]
        cond_bin_z = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)
        cond_bin_pr = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)
        cond_z0 = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)

        alpha_smooth = np.float32(3.0)
        # Zero-promo baseline (bin 0)
        bv0 = np.maximum(pref_bv[0, end_1] - pref_bv[0, lo_365], 0.0)
        bz0 = pref_bz[0, end_1] - pref_bz[0, lo_365]
        cond_z0[:] = (bz0 + alpha_smooth * m182) / (bv0 + alpha_smooth)

        for b in range(N_PROMO_BINS):
            mask_b = t_bins == b
            if not np.any(mask_b):
                continue
            bv = np.maximum(pref_bv[b, end_1] - pref_bv[b, lo_365], 0.0)
            bz = pref_bz[b, end_1] - pref_bz[b, lo_365]
            bp = pref_bp[b, end_1] - pref_bp[b, lo_365]
            cz = (bz + alpha_smooth * m182) / (bv + alpha_smooth)
            cpr = (bp + alpha_smooth * pr182) / (bv + alpha_smooth)
            cond_bin_z[mask_b] = cz[mask_b]
            cond_bin_pr[mask_b] = cpr[mask_b]

        promo_bin_lift = cond_bin_z - cond_z0

        # Cross-store family context & cluster x family context (at t0)
        fam_m28 = np.repeat(m28.mean(axis=1, keepdims=True), self.n_stores, axis=1)
        fam_dow4 = np.repeat(dow_m4.mean(axis=1, keepdims=True), self.n_stores, axis=1)

        # Store transactions history (<= t0)
        ptx1 = prefix["pref_tx_1"]
        ptxv1 = prefix["pref_tx_v1"]
        ptx7 = prefix["pref_tx_7"]
        ptxv7 = prefix["pref_tx_v7"]
        lo_tx14 = np.maximum(end_1 - 14, 0)
        lo_tx28 = np.maximum(end_1 - 28, 0)
        lo_tx7 = np.maximum(end_7 - 28, end_7 % 7)
        tx_m14 = np.repeat(((ptx1[end_1] - ptx1[lo_tx14]) / np.maximum(ptxv1[end_1] - ptxv1[lo_tx14], 1.0))[:, :, None], self.n_families, axis=2)
        tx_m28 = np.repeat(((ptx1[end_1] - ptx1[lo_tx28]) / np.maximum(ptxv1[end_1] - ptxv1[lo_tx28], 1.0))[:, :, None], self.n_families, axis=2)
        tx_dow4 = np.repeat(((ptx7[end_7] - ptx7[lo_tx7]) / np.maximum(ptxv7[end_7] - ptxv7[lo_tx7], 1.0))[:, :, None], self.n_families, axis=2)

        # Target-day known exogenous & promo dynamics
        p_t = self.promo_log[t_flat]
        p_t_m1 = self.promo_log[np.maximum(t_flat - 1, 0)]
        p_t_m7 = self.promo_log[np.maximum(t_flat - 7, 0)]
        p_t_p1 = self.promo_log[np.minimum(t_flat + 1, o_flat + 16)]
        p_ma7_t = self.promo_ma7[t_flat]
        p_ma28_t = self.promo_ma28[t_flat]
        p_diff1_t = self.promo_diff1[t_flat]
        p_has = (self.promos[t_flat] > 0.0).astype(np.float32)
        p_st_sum = np.repeat(self.promo_store_sum[t_flat][:, :, None], self.n_families, axis=2)
        p_fam_mean = np.repeat(self.promo_fam_mean[t_flat][:, None, :], self.n_stores, axis=1)

        # Broadcast daily exog & store holidays & horizon & days_since_open
        ex_t = np.broadcast_to(
            self.exog_day[t_flat][:, None, None, :],
            (n_pairs, self.n_stores, self.n_families, self.exog_day.shape[1]),
        )
        hol_t = np.broadcast_to(
            self.hol_store[t_flat][:, :, None, :],
            (n_pairs, self.n_stores, self.n_families, self.hol_store.shape[2]),
        )
        h_feat = np.broadcast_to(h_flat[:, None, None].astype(np.float32), (n_pairs, self.n_stores, self.n_families))

        days_open = np.maximum(t_flat[:, None] - prefix["first_open_idx"][None, :], 0).astype(np.float32)
        days_open_b = np.broadcast_to(days_open[:, :, None], (n_pairs, self.n_stores, self.n_families))

        # Assemble 3D feature tensor (n_pairs, 54, 33, F)
        per_sf_stack = np.stack(
            [
                m7, m14, m28, m56, m91, m182, m365,
                pr7, pr14, pr28, pr56, pr182,
                pm28, pm56, pm182,
                dow_m4, dow_m8, dow_m16, dow_m52,
                dow_pr4, dow_pr8, dow_pr52,
                dow_pm4, dow_pm8,
                sw1, sw2, sw3, sw_wmean,
                z_at_t0, z_at_t0_m1, streak_t0, yoy_z,
                m7 - m28, m28 - m91, dow_m4 - m28, dow_m4 - yoy_z,
                cond_bin_z, cond_bin_pr, cond_z0, promo_bin_lift,
                fam_m28, fam_dow4,
                tx_m14, tx_m28, tx_dow4,
                p_t, p_t_m1, p_t_m7, p_t_p1, p_ma7_t, p_ma28_t, p_diff1_t, p_has,
                p_st_sum, p_fam_mean,
                h_feat, days_open_b,
            ],
            axis=-1,
        ).astype(np.float32)

        feat_4d = np.concatenate([per_sf_stack, ex_t, hol_t], axis=-1)
        n_num = feat_4d.shape[-1]

        # Static category grids
        s_grid = np.broadcast_to(np.arange(self.n_stores, dtype=np.int32)[None, :, None], (n_pairs, self.n_stores, self.n_families))
        f_grid = np.broadcast_to(np.arange(self.n_families, dtype=np.int32)[None, None, :], (n_pairs, self.n_stores, self.n_families))
        tp_grid = np.broadcast_to(self.store_type_codes[None, :, None], (n_pairs, self.n_stores, self.n_families))
        st_grid = np.broadcast_to(self.store_state_codes[None, :, None], (n_pairs, self.n_stores, self.n_families))
        ct_grid = np.broadcast_to(self.store_city_codes[None, :, None], (n_pairs, self.n_stores, self.n_families))
        cl_grid = np.broadcast_to(self.store_cluster_codes[None, :, None], (n_pairs, self.n_stores, self.n_families))
        cats_4d = np.stack([s_grid, f_grid, tp_grid, st_grid, ct_grid, cl_grid], axis=-1)

        y_4d = prefix["sales"][t_flat]
        t_idx_4d = np.broadcast_to(t_flat[:, None, None], (n_pairs, self.n_stores, self.n_families))
        o_idx_4d = np.broadcast_to(o_flat[:, None, None], (n_pairs, self.n_stores, self.n_families))
        h_idx_4d = np.broadcast_to(h_flat[:, None, None], (n_pairs, self.n_stores, self.n_families))
        id_4d = (
            self.train_id_grid[t_flat]
            if is_training
            else np.where(self.test_id_grid[t_flat] >= 0, self.test_id_grid[t_flat], self.train_id_grid[t_flat])
        )

        if is_training:
            # Exclude unopened pre-start days, closed-store days, and acute earthquake window from training targets
            valid_t_s = prefix["valid_store"][t_flat] & (~self.is_quake_acute[t_flat][:, None])
            # Also require t >= first_open_idx[s]
            valid_t_s = valid_t_s & (t_flat[:, None] >= prefix["first_open_idx"][None, :])
            keep_mask = np.broadcast_to(valid_t_s[:, :, None], (n_pairs, self.n_stores, self.n_families)).ravel()
        else:
            keep_mask = slice(None)

        X_num = feat_4d.reshape(-1, n_num)[keep_mask]
        cats = cats_4d.reshape(-1, 6)[keep_mask]
        y_out = y_4d.ravel()[keep_mask]
        meta = {
            "id": id_4d.ravel()[keep_mask],
            "t_idx": t_idx_4d.ravel()[keep_mask],
            "origin_idx": o_idx_4d.ravel()[keep_mask],
            "horizon": h_idx_4d.ravel()[keep_mask],
            "store_idx": s_grid.ravel()[keep_mask],
            "family_idx": f_grid.ravel()[keep_mask],
        }
        return X_num, cats, y_out, meta

    def get_feature_names(self) -> tuple[list[str], list[str]]:
        """Return ordered numeric feature names and categorical column names."""
        num_names = [
            "m7", "m14", "m28", "m56", "m91", "m182", "m365",
            "pr7", "pr14", "pr28", "pr56", "pr182",
            "pm28", "pm56", "pm182",
            "dow_m4", "dow_m8", "dow_m16", "dow_m52",
            "dow_pr4", "dow_pr8", "dow_pr52",
            "dow_pm4", "dow_pm8",
            "sw1", "sw2", "sw3", "sw_wmean",
            "z_at_t0", "z_at_t0_m1", "streak_t0", "yoy_z",
            "diff_7_28", "diff_28_91", "dow_profile", "yoy_diff",
            "cond_bin_z", "cond_bin_pr", "cond_z0", "promo_bin_lift",
            "fam_m28", "fam_dow4",
            "tx_m14", "tx_m28", "tx_dow4",
            "p_t", "p_t_m1", "p_t_m7", "p_t_p1", "p_ma7_t", "p_ma28_t", "p_diff1_t", "p_has",
            "p_st_sum", "p_fam_mean",
            "horizon", "days_since_open",
        ] + self.exog_day_names + self.hol_names
        cat_names = ["store_idx", "family_idx", "type_code", "state_code", "city_code", "cluster_code"]
        return num_names, cat_names
