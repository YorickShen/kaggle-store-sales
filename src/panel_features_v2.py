"""Stage 9 (v0.9): CausalPanelEngineV2 — Rich O(1) Causal Features + Adaptive Residual Anchor.

Upgrades over CausalPanelEngine (v0.5/v0.8) addressing the biggest diagnosed error sources:
  1. 70.8% MSE sits in sales <= 20 (intermittent/low-volume): adds rolling std (28d/56d),
     same-weekday std (4w/8w), Croston-style EWM positive probability & magnitude, and
     exact short-term lags z_{t0-0..t0-6}, z_{t0-13} plus log1p(zero_streak).
  2. Regime shifts & Back-to-School (SCHOOL AND OFFICE SUPPLIES = +0.0185 RMSLE on Fold 4):
     adds causal EWMs (half-life 3d/7d/14d/28d/60d), log slopes, chain-wide family momentum
     (fam_m7 - fam_m28), and an adaptive current-level residual anchor `base_z` (NO stale YoY
     drag!) so trees/NNs can predict `delta = log1p(y) - base_z` and extrapolate cleanly.
  3. Cross-sectional hierarchy (Rank #8 in historical SHAP, missing in v0.5): adds
     cluster x family, type x family, and city x family means + relative ratios.
  4. Smarter promotion & calendar dynamics: adds 90d promo-bin conditional expectations,
     promo_share_store, promo_rel_family, promo_ratio_ma28, 2-day promo leads/lags,
     16-day horizon promo context (mean & diff), extreme-spike flag & is_last_wed_of_month
     (catches Store 10/16/33/35/36 monthly clearance anomalies like 2017-08-30),
     holiday_lead2, days_to_next_holiday, days_since_last_holiday, and days_to_sept1.
"""

from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import polars as pl

from src.config import TEST_END, TRAIN_START
from src.features_calendar import (
    build_oil_features,
    build_payday_and_cyclical_calendar,
    build_store_holiday_features,
)
from src.panel_features import N_PROMO_BINS, PROMO_BIN_EDGES, _cumsum_axis0


def _compute_causal_ewm(
    arr: np.ndarray,
    valid: np.ndarray,
    half_life: float,
) -> np.ndarray:
    """Strictly causal exponentially weighted mean ignoring closed days (`valid == False`).

    `arr`: (T, 54, 33), `valid`: (T, 54) or (T, 54, 33) float32/bool.
    Returns (T, 54, 33) float32 where output[t] only uses observations <= t.
    """
    decay = np.float32(0.5 ** (1.0 / half_life))
    T = arr.shape[0]
    out = np.zeros_like(arr, dtype=np.float32)
    num = np.zeros(arr.shape[1:], dtype=np.float32)
    den = np.zeros(arr.shape[1:], dtype=np.float32)
    v_is_2d = valid.ndim == 2
    for t in range(T):
        vt = valid[t, :, None].astype(np.float32) if v_is_2d else valid[t].astype(np.float32)
        num = decay * num + arr[t] * vt
        den = decay * den + vt
        out[t] = num / np.maximum(den, 1e-4)
    return out


class CausalPanelEngineV2:
    """Zero-leakage O(1) prefix-sum + causal EWM panel engine with adaptive residual anchor."""

    def __init__(self, tables: dict[str, pl.DataFrame], repair_promo_anomaly: bool = True) -> None:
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

        self.store_type_codes = pd.Categorical(self.stores_pd["type"]).codes.astype(np.int32)
        self.store_state_codes = pd.Categorical(self.stores_pd["state"]).codes.astype(np.int32)
        self.store_city_codes = pd.Categorical(self.stores_pd["city"]).codes.astype(np.int32)
        self.store_cluster_codes = pd.Categorical(self.stores_pd["cluster"]).codes.astype(np.int32)

        # Precompute store peer-group membership masks for fast cross-sectional averages
        self.cluster_groups = [np.where(self.store_cluster_codes == c)[0] for c in np.unique(self.store_cluster_codes)]
        self.type_groups = [np.where(self.store_type_codes == c)[0] for c in np.unique(self.store_type_codes)]
        self.city_groups = [np.where(self.store_city_codes == c)[0] for c in np.unique(self.store_city_codes)]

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

        # Chain-wide broadcast promotion logging anomaly repair (catches 2017-08-16 cleanly)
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

        # Rolling promo dynamics & cross-sectional promo ratios
        p_df = pd.DataFrame(self.promo_log.reshape(self.T, -1))
        self.promo_ma7 = p_df.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        self.promo_ma28 = p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        # Trailing 365d causal max of promo_log per (s, f) to detect extreme clearance spikes (e.g. Store 10/16/33/35/36)
        self.promo_rmean90 = p_df.rolling(90, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        self.promo_rstd90 = p_df.rolling(90, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float32).reshape(self.T, self.n_stores, self.n_families)
        self.promo_diff1 = np.zeros_like(self.promo_log)
        self.promo_diff1[1:] = self.promo_log[1:] - self.promo_log[:-1]
        self.promo_store_sum = self.promo_log.sum(axis=2)       # (T, 54)
        self.promo_fam_mean = self.promo_log.mean(axis=1)       # (T, 33)

        # Daily exogenous oil + calendar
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

        days = dts.day.to_numpy()
        dim = dts.days_in_month.to_numpy()
        semi_phase = np.where(days < 16, (days - 1) / 15.0, (days - 16) / np.maximum(dim - 15, 1)).astype(np.float32)[:, None]

        # Recurring monthly last-Wednesday clearance indicator (catches Store 10/16/33/35/36 promo spikes)
        dow = dts.dayofweek.to_numpy(dtype=np.int32)
        is_last_wed = ((dow == 2) & ((days + 7) > dim)).astype(np.float32)[:, None]

        # Distance to September 1st (Sierra back-to-school regime start)
        doy = dts.dayofyear.to_numpy(dtype=np.float32)
        days_to_sept1 = ((244.0 - doy) / 30.0).astype(np.float32)[:, None]
        is_bts = (((dts.month == 7) & (days >= 20)) | (dts.month == 8) | ((dts.month == 9) & (days <= 15))).astype(np.float32)[:, None]

        cal_cols = [
            "is_payday_15", "is_payday", "is_post_payday",
            "days_since_payday", "days_until_payday",
            "sin_dow", "cos_dow", "sin_dom", "cos_dom",
        ]
        cal_mat = cal_pl[cal_cols].to_numpy(dtype=np.float32)

        self.dow_arr = dow
        self.exog_day = np.hstack([
            oil_mat, cal_mat, harm_mat, semi_phase,
            days.astype(np.float32)[:, None],
            dts.month.to_numpy(dtype=np.float32)[:, None],
            dow.astype(np.float32)[:, None],
            doy[:, None],
            np.arange(self.T, dtype=np.float32)[:, None],
            (dow >= 5).astype(np.float32)[:, None],
            is_last_wed,
            days_to_sept1,
            is_bts,
        ]).astype(np.float32)
        self.exog_day_names = (
            self.oil_cols
            + cal_cols
            + self.harm_names
            + ["semi_phase", "day", "month", "dow", "dayofyear", "time_idx", "is_weekend",
               "is_last_wed", "days_to_sept1", "is_bts_window"]
        )

        # Store-aware deduplicated holidays (T, 54, 13) — includes holiday_lead2 & distance to holiday!
        hol_pl = build_store_holiday_features(tables["holidays"], tables["stores"]).to_pandas()
        hol_pl["t_idx"] = pd.to_datetime(hol_pl["date"]).dt.date.map(self.date_to_idx).astype(np.int32)
        hol_pl["s_idx"] = hol_pl["store_nbr"].map(s_map).astype(np.int32)
        base_hol = [
            "is_active_holiday", "is_national_holiday", "is_regional_local_holiday",
            "is_transfer_holiday", "is_additional_bridge", "is_transferred_workday",
            "is_makeup_workday", "is_commercial_event",
            "holiday_lead1", "holiday_lead2", "holiday_lag1",
        ]
        hol_raw = np.zeros((self.T, self.n_stores, len(base_hol)), dtype=np.float32)
        hol_raw[hol_pl["t_idx"].to_numpy(), hol_pl["s_idx"].to_numpy(), :] = hol_pl[base_hol].to_numpy(dtype=np.float32)

        # Days to next active holiday & days since last active holiday (capped 30d)
        act = hol_raw[:, :, 0] > 0.5
        d_next = np.full((self.T, self.n_stores), 30.0, dtype=np.float32)
        d_prev = np.full((self.T, self.n_stores), 30.0, dtype=np.float32)
        for s in range(self.n_stores):
            last = -999
            for t in range(self.T):
                if act[t, s]:
                    last = t
                d_prev[t, s] = min(float(t - last), 30.0) if last >= 0 else 30.0
            nxt = 99999
            for t in range(self.T - 1, -1, -1):
                if act[t, s]:
                    nxt = t
                d_next[t, s] = min(float(nxt - t), 30.0) if nxt < 9999 else 30.0
        self.hol_store = np.concatenate([hol_raw, d_next[:, :, None], d_prev[:, :, None]], axis=-1).astype(np.float32)
        self.hol_names = base_hol + ["days_to_next_hol", "days_since_last_hol"]

        eq_start = self.date_to_idx[date(2016, 4, 16)]
        eq_end = self.date_to_idx[date(2016, 4, 30)]
        self.is_quake_acute = np.zeros(self.T, dtype=bool)
        self.is_quake_acute[eq_start : eq_end + 1] = True

    def build_causal_prefix_tables(self, mask_after_date: date | None = None) -> dict[str, np.ndarray]:
        """Precompute O(1) prefix sums (mean, std, promo-bins, tx) + causal EWMs strictly <= mask_after_date."""
        sales = self.raw_sales.copy()
        tx = self.raw_tx.copy()
        tx_pres = self.tx_present.copy()

        if mask_after_date is not None:
            cut_idx = self.date_to_idx[mask_after_date]
            sales[cut_idx + 1 :] = 0.0
            tx[cut_idx + 1 :] = 0.0
            tx_pres[cut_idx + 1 :] = False

        st_tot = sales.sum(axis=2)
        valid_store = st_tot > 0.0
        valid_3d = valid_store[:, :, None]

        z_log = np.where(valid_3d, np.log1p(sales), 0.0).astype(np.float32)
        z_sq = (z_log * z_log).astype(np.float32)
        pos_mask = ((sales > 0.0) & valid_3d).astype(np.float32)
        val_f = valid_3d.astype(np.float32)

        pref_z_1 = _cumsum_axis0(z_log, stride=1)
        pref_z2_1 = _cumsum_axis0(z_sq, stride=1)
        pref_v_1 = _cumsum_axis0(val_f, stride=1)
        pref_pos_1 = _cumsum_axis0(pos_mask, stride=1)

        pref_z_7 = _cumsum_axis0(z_log, stride=7)
        pref_z2_7 = _cumsum_axis0(z_sq, stride=7)
        pref_v_7 = _cumsum_axis0(val_f, stride=7)
        pref_pos_7 = _cumsum_axis0(pos_mask, stride=7)

        # Strictly causal EWMs (regime-shift responsive + Croston intermittent features)
        ewm_3 = _compute_causal_ewm(z_log, valid_store, 3.0)
        ewm_7 = _compute_causal_ewm(z_log, valid_store, 7.0)
        ewm_14 = _compute_causal_ewm(z_log, valid_store, 14.0)
        ewm_28 = _compute_causal_ewm(z_log, valid_store, 28.0)
        ewm_60 = _compute_causal_ewm(z_log, valid_store, 60.0)
        ewm_pos14 = _compute_causal_ewm(pos_mask, valid_store, 14.0)
        ewm_pmag28 = _compute_causal_ewm(z_log, pos_mask, 28.0)

        # Promo-bin conditional prefix sums
        pref_bin_z = np.zeros((N_PROMO_BINS, self.T + 1, self.n_stores, self.n_families), dtype=np.float32)
        pref_bin_v = np.zeros((N_PROMO_BINS, self.T + 1, self.n_stores, self.n_families), dtype=np.float32)
        pref_bin_pos = np.zeros((N_PROMO_BINS, self.T + 1, self.n_stores, self.n_families), dtype=np.float32)
        for b in range(N_PROMO_BINS):
            inc_f = ((self.promo_bins == b) & valid_3d).astype(np.float32)
            pref_bin_z[b] = _cumsum_axis0(z_log * inc_f, stride=1)
            pref_bin_v[b] = _cumsum_axis0(inc_f, stride=1)
            pref_bin_pos[b] = _cumsum_axis0(pos_mask * inc_f, stride=1)

        # Store transactions & store total log sales prefix sums
        tx_valid = (valid_store & tx_pres).astype(np.float32)
        tx_log = np.where(tx_valid > 0.0, np.log1p(tx), 0.0).astype(np.float32)
        pref_tx_1 = _cumsum_axis0(tx_log, stride=1)
        pref_tx_v1 = _cumsum_axis0(tx_valid, stride=1)
        pref_tx_7 = _cumsum_axis0(tx_log, stride=7)
        pref_tx_v7 = _cumsum_axis0(tx_valid, stride=7)

        st_tot_log = np.where(valid_store, np.log1p(st_tot), 0.0).astype(np.float32)
        pref_st_1 = _cumsum_axis0(st_tot_log, stride=1)
        pref_st_v1 = _cumsum_axis0(valid_store.astype(np.float32), stride=1)

        # Trailing zero-sales streak ending at each t
        zero_streak = np.zeros((self.T, self.n_stores, self.n_families), dtype=np.float32)
        cur_streak = np.zeros((self.n_stores, self.n_families), dtype=np.float32)
        for t in range(self.T):
            is_zero = (sales[t] <= 0.0) & valid_store[t, :, None]
            is_pos = (sales[t] > 0.0) & valid_store[t, :, None]
            cur_streak = np.where(is_pos, 0.0, np.where(is_zero, cur_streak + 1.0, cur_streak))
            zero_streak[t] = np.minimum(cur_streak, 120.0)

        first_open_idx = np.zeros(self.n_stores, dtype=np.int32)
        for s in range(self.n_stores):
            pos_t = np.where(valid_store[:, s])[0]
            first_open_idx[s] = int(pos_t[0]) if len(pos_t) > 0 else self.T

        return {
            "sales": sales,
            "z_log": z_log,
            "valid_store": valid_store,
            "first_open_idx": first_open_idx,
            "pref_z_1": pref_z_1, "pref_z2_1": pref_z2_1, "pref_v_1": pref_v_1, "pref_pos_1": pref_pos_1,
            "pref_z_7": pref_z_7, "pref_z2_7": pref_z2_7, "pref_v_7": pref_v_7, "pref_pos_7": pref_pos_7,
            "ewm_3": ewm_3, "ewm_7": ewm_7, "ewm_14": ewm_14, "ewm_28": ewm_28, "ewm_60": ewm_60,
            "ewm_pos14": ewm_pos14, "ewm_pmag28": ewm_pmag28,
            "pref_bin_z": pref_bin_z, "pref_bin_v": pref_bin_v, "pref_bin_pos": pref_bin_pos,
            "pref_tx_1": pref_tx_1, "pref_tx_v1": pref_tx_v1, "pref_tx_7": pref_tx_7, "pref_tx_v7": pref_tx_v7,
            "pref_st_1": pref_st_1, "pref_st_v1": pref_st_v1,
            "zero_streak": zero_streak,
        }

    def _peer_mean(self, arr: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
        """Broadcast peer-group mean across axis 1 for shape `(N, 54, 33)`."""
        out = np.empty_like(arr, dtype=np.float32)
        for idx in groups:
            if len(idx) == 1:
                out[:, idx, :] = arr[:, idx, :]
            else:
                # Leave-one-out peer mean so series doesn't just echo itself!
                g_sum = arr[:, idx, :].sum(axis=1, keepdims=True)
                out[:, idx, :] = (g_sum - arr[:, idx, :]) / float(len(idx) - 1)
        return out

    def extract_origin_horizon_batch(
        self,
        prefix: dict[str, np.ndarray],
        origin_t0s: np.ndarray,
        is_training: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Extract strictly leak-free `(X_num, cat_codes, y_sales, meta)` including `meta['base_z']`."""
        n_orig = len(origin_t0s)
        horizons = np.arange(1, 17, dtype=np.int32)
        t_mat = origin_t0s[:, None] + horizons[None, :]
        o_mat = np.repeat(origin_t0s[:, None], 16, axis=1)
        h_mat = np.repeat(horizons[None, :], n_orig, axis=0)

        t_flat = t_mat.ravel()
        o_flat = o_mat.ravel()
        h_flat = h_mat.ravel()
        n_pairs = len(t_flat)
        end_1 = o_flat + 1

        pz1, pz21, pv1, pp1 = prefix["pref_z_1"], prefix["pref_z2_1"], prefix["pref_v_1"], prefix["pref_pos_1"]
        pz7, pz27, pv7, pp7 = prefix["pref_z_7"], prefix["pref_z2_7"], prefix["pref_v_7"], prefix["pref_pos_7"]
        z_log = prefix["z_log"]

        def _win1(w: int, need_std: bool = False):
            lo = np.maximum(end_1 - w, 0)
            cnt = np.maximum(pv1[end_1] - pv1[lo], 0.0)
            cnt_d = np.maximum(cnt, 1.0)
            z_sum = pz1[end_1] - pz1[lo]
            p_sum = pp1[end_1] - pp1[lo]
            mean_z = z_sum / cnt_d
            pos_r = p_sum / cnt_d
            pos_mag = z_sum / np.maximum(p_sum, 1.0)
            if not need_std:
                return mean_z, pos_r, pos_mag
            var = np.maximum((pz21[end_1] - pz21[lo]) / cnt_d - mean_z * mean_z, 0.0)
            return mean_z, pos_r, pos_mag, np.sqrt(var).astype(np.float32)

        m7, pr7, _ = _win1(7)
        m14, pr14, _ = _win1(14)
        m28, pr28, pm28, std28 = _win1(28, need_std=True)
        m56, pr56, pm56, std56 = _win1(56, need_std=True)
        m91, pr91, _ = _win1(91)
        m182, pr182, pm182 = _win1(182)
        m365, _, _ = _win1(365)

        # Same-weekday aligned stats ending strictly <= t0
        last_same_dow = t_flat - 7 * ((h_flat + 6) // 7)
        end_7 = last_same_dow + 7
        assert np.all(last_same_dow <= o_flat)

        def _win7(n_weeks: int, need_std: bool = False):
            lo7 = np.maximum(end_7 - 7 * n_weeks, end_7 % 7)
            cnt7 = np.maximum(pv7[end_7] - pv7[lo7], 0.0)
            cnt_d = np.maximum(cnt7, 1.0)
            z7 = pz7[end_7] - pz7[lo7]
            p7 = pp7[end_7] - pp7[lo7]
            mz = z7 / cnt_d
            pr = p7 / cnt_d
            pm = z7 / np.maximum(p7, 1.0)
            if not need_std:
                return mz, pr, pm
            var = np.maximum((pz27[end_7] - pz27[lo7]) / cnt_d - mz * mz, 0.0)
            return mz, pr, pm, np.sqrt(var).astype(np.float32)

        dow_m4, dow_pr4, dow_pm4, dow_std4 = _win7(4, need_std=True)
        dow_m8, dow_pr8, dow_pm8, dow_std8 = _win7(8, need_std=True)
        dow_m16, _, _ = _win7(16)
        dow_m52, dow_pr52, _ = _win7(52)

        # Exact short-term lags <= t0 + recent weekday lags
        sw1 = z_log[last_same_dow]
        sw2 = z_log[np.maximum(last_same_dow - 7, 0)]
        sw3 = z_log[np.maximum(last_same_dow - 14, 0)]
        sw4 = z_log[np.maximum(last_same_dow - 21, 0)]
        sw_wmean = 0.45 * sw1 + 0.30 * sw2 + 0.15 * sw3 + 0.10 * sw4

        zl0 = z_log[o_flat]
        zl1 = z_log[np.maximum(o_flat - 1, 0)]
        zl2 = z_log[np.maximum(o_flat - 2, 0)]
        zl3 = z_log[np.maximum(o_flat - 3, 0)]
        zl4 = z_log[np.maximum(o_flat - 4, 0)]
        zl5 = z_log[np.maximum(o_flat - 5, 0)]
        zl6 = z_log[np.maximum(o_flat - 6, 0)]
        zl13 = z_log[np.maximum(o_flat - 13, 0)]

        # EWMs & Croston intermittent features strictly at origin t0
        ewm3 = prefix["ewm_3"][o_flat]
        ewm7 = prefix["ewm_7"][o_flat]
        ewm14 = prefix["ewm_14"][o_flat]
        ewm28 = prefix["ewm_28"][o_flat]
        ewm60 = prefix["ewm_60"][o_flat]
        ewm_pos14 = prefix["ewm_pos14"][o_flat]
        ewm_pmag28 = prefix["ewm_pmag28"][o_flat]
        croston_z = ewm_pos14 * ewm_pmag28

        streak_t0 = prefix["zero_streak"][o_flat]
        log_streak = np.log1p(streak_t0)

        # Open-day 3-week centered YoY average
        vs = prefix["valid_store"][:, :, None].astype(np.float32)
        y1 = np.maximum(t_flat - 364, 0)
        y2 = np.maximum(t_flat - 371, 0)
        y3 = np.maximum(t_flat - 357, 0)
        yoy_cnt = np.maximum(vs[y1] + vs[y2] + vs[y3], 1.0)
        yoy_z = (z_log[y1] + z_log[y2] + z_log[y3]) / yoy_cnt

        # Promo-bin conditional expectations: BOTH 365d (stable) and 90d (recent adaptive!)
        pref_bz, pref_bv, pref_bp = prefix["pref_bin_z"], prefix["pref_bin_v"], prefix["pref_bin_pos"]
        lo_365 = np.maximum(end_1 - 365, 0)
        lo_90 = np.maximum(end_1 - 90, 0)
        t_bins = self.promo_bins[t_flat]
        alpha = np.float32(3.0)

        cond_bin_z = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)
        cond_bin_pr = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)
        cond_bin_z90 = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)
        cond_bin_pr90 = np.empty((n_pairs, self.n_stores, self.n_families), dtype=np.float32)

        bv0 = np.maximum(pref_bv[0, end_1] - pref_bv[0, lo_365], 0.0)
        cond_z0 = ((pref_bz[0, end_1] - pref_bz[0, lo_365]) + alpha * m182) / (bv0 + alpha)
        bv0_90 = np.maximum(pref_bv[0, end_1] - pref_bv[0, lo_90], 0.0)
        cond_z0_90 = ((pref_bz[0, end_1] - pref_bz[0, lo_90]) + alpha * m91) / (bv0_90 + alpha)

        for b in range(N_PROMO_BINS):
            mb = t_bins == b
            if not np.any(mb):
                continue
            bv = np.maximum(pref_bv[b, end_1] - pref_bv[b, lo_365], 0.0)
            cz = ((pref_bz[b, end_1] - pref_bz[b, lo_365]) + alpha * m182) / (bv + alpha)
            cpr = ((pref_bp[b, end_1] - pref_bp[b, lo_365]) + alpha * pr182) / (bv + alpha)
            cond_bin_z[mb] = cz[mb]
            cond_bin_pr[mb] = cpr[mb]

            bv9 = np.maximum(pref_bv[b, end_1] - pref_bv[b, lo_90], 0.0)
            cz9 = ((pref_bz[b, end_1] - pref_bz[b, lo_90]) + alpha * m91) / (bv9 + alpha)
            cpr9 = ((pref_bp[b, end_1] - pref_bp[b, lo_90]) + alpha * pr91) / (bv9 + alpha)
            cond_bin_z90[mb] = cz9[mb]
            cond_bin_pr90[mb] = cpr9[mb]

        promo_bin_lift = cond_bin_z - cond_z0
        promo_bin_lift90 = cond_bin_z90 - cond_z0_90

        # Adaptive current-level residual anchor (strictly NO stale YoY drag!)
        # Tracks 2017 regime shifts cleanly (e.g., Store 45/47 Back-to-School) + weekday seasonality
        base_z = (0.50 * dow_m4 + 0.30 * ewm7 + 0.20 * ewm28).astype(np.float32)

        # Cross-sectional hierarchy & LOO peer groups (all strictly <= t0)
        fam_m7 = np.repeat(m7.mean(axis=1, keepdims=True), self.n_stores, axis=1)
        fam_m28 = np.repeat(m28.mean(axis=1, keepdims=True), self.n_stores, axis=1)
        fam_dow4 = np.repeat(dow_m4.mean(axis=1, keepdims=True), self.n_stores, axis=1)
        fam_mom = fam_m7 - fam_m28

        cl_m28 = self._peer_mean(m28, self.cluster_groups)
        cl_dow4 = self._peer_mean(dow_m4, self.cluster_groups)
        tp_m28 = self._peer_mean(m28, self.type_groups)
        tp_dow4 = self._peer_mean(dow_m4, self.type_groups)
        ct_m28 = self._peer_mean(m28, self.city_groups)

        # Store total sales & transactions momentum (<= t0)
        ptx1, ptxv1 = prefix["pref_tx_1"], prefix["pref_tx_v1"]
        ptx7, ptxv7 = prefix["pref_tx_7"], prefix["pref_tx_v7"]
        pst1, pstv1 = prefix["pref_st_1"], prefix["pref_st_v1"]
        lo_tx7 = np.maximum(end_1 - 7, 0)
        lo_tx14 = np.maximum(end_1 - 14, 0)
        lo_tx28 = np.maximum(end_1 - 28, 0)
        lo_tx_sw = np.maximum(end_7 - 28, end_7 % 7)
        tx_m7 = np.repeat(((ptx1[end_1] - ptx1[lo_tx7]) / np.maximum(ptxv1[end_1] - ptxv1[lo_tx7], 1.0))[:, :, None], self.n_families, axis=2)
        tx_m14 = np.repeat(((ptx1[end_1] - ptx1[lo_tx14]) / np.maximum(ptxv1[end_1] - ptxv1[lo_tx14], 1.0))[:, :, None], self.n_families, axis=2)
        tx_m28 = np.repeat(((ptx1[end_1] - ptx1[lo_tx28]) / np.maximum(ptxv1[end_1] - ptxv1[lo_tx28], 1.0))[:, :, None], self.n_families, axis=2)
        tx_dow4 = np.repeat(((ptx7[end_7] - ptx7[lo_tx_sw]) / np.maximum(ptxv7[end_7] - ptxv7[lo_tx_sw], 1.0))[:, :, None], self.n_families, axis=2)
        st_m7 = np.repeat(((pst1[end_1] - pst1[lo_tx7]) / np.maximum(pstv1[end_1] - pstv1[lo_tx7], 1.0))[:, :, None], self.n_families, axis=2)
        st_m28 = np.repeat(((pst1[end_1] - pst1[lo_tx28]) / np.maximum(pstv1[end_1] - pstv1[lo_tx28], 1.0))[:, :, None], self.n_families, axis=2)

        # Target-day known promotion dynamics & 16-day horizon context
        p_t = self.promo_log[t_flat]
        p_t_m1 = self.promo_log[np.maximum(t_flat - 1, 0)]
        p_t_m2 = self.promo_log[np.maximum(t_flat - 2, 0)]
        p_t_m7 = self.promo_log[np.maximum(t_flat - 7, 0)]
        p_cap = o_flat + 16
        p_t_p1 = self.promo_log[np.minimum(t_flat + 1, p_cap)]
        p_t_p2 = self.promo_log[np.minimum(t_flat + 2, p_cap)]
        p_ma7_t = self.promo_ma7[t_flat]
        p_ma28_t = self.promo_ma28[t_flat]
        p_diff1_t = self.promo_diff1[t_flat]
        p_has = (self.promos[t_flat] > 0.0).astype(np.float32)
        p_st_sum = np.repeat(self.promo_store_sum[t_flat][:, :, None], self.n_families, axis=2)
        p_fam_mean = np.repeat(self.promo_fam_mean[t_flat][:, None, :], self.n_stores, axis=1)
        p_share_st = p_t / (p_st_sum + 1e-3)
        p_rel_fam = p_t - p_fam_mean
        p_ratio_ma28 = p_t - p_ma28_t
        p_zscore90 = (p_t - self.promo_rmean90[t_flat]) / np.maximum(self.promo_rstd90[t_flat], 0.25)
        p_is_spike = (self.promos[t_flat] > 200.0).astype(np.float32)

        # Horizon-level mean promo per (origin, s, f) strictly inside [o+1 .. o+16]
        p_fut_mean = np.empty((n_orig, self.n_stores, self.n_families), dtype=np.float32)
        for j, orig in enumerate(origin_t0s):
            p_fut_mean[j] = self.promo_log[orig + 1 : orig + 17].mean(axis=0)
        p_fut_b = np.repeat(p_fut_mean, 16, axis=0)
        p_vs_fut = p_t - p_fut_b

        ex_t = np.broadcast_to(self.exog_day[t_flat][:, None, None, :], (n_pairs, self.n_stores, self.n_families, self.exog_day.shape[1]))
        hol_t = np.broadcast_to(self.hol_store[t_flat][:, :, None, :], (n_pairs, self.n_stores, self.n_families, self.hol_store.shape[2]))
        h_feat = np.broadcast_to(h_flat[:, None, None].astype(np.float32), (n_pairs, self.n_stores, self.n_families))
        days_open = np.broadcast_to(np.maximum(t_flat[:, None] - prefix["first_open_idx"][None, :], 0).astype(np.float32)[:, :, None], (n_pairs, self.n_stores, self.n_families))

        per_sf_stack = np.stack([
            base_z,
            m7, m14, m28, m56, m91, m182, m365,
            pr7, pr14, pr28, pr56, pr91, pr182,
            pm28, pm56, pm182,
            std28, std56,
            dow_m4, dow_m8, dow_m16, dow_m52,
            dow_pr4, dow_pr8, dow_pr52,
            dow_pm4, dow_pm8, dow_std4, dow_std8,
            sw1, sw2, sw3, sw4, sw_wmean,
            zl0, zl1, zl2, zl3, zl4, zl5, zl6, zl13,
            ewm3, ewm7, ewm14, ewm28, ewm60, ewm_pos14, ewm_pmag28, croston_z,
            streak_t0, log_streak, yoy_z,
            m7 - m28, m14 - m56, m28 - m91, ewm3 - ewm14, ewm7 - ewm28,
            dow_m4 - m28, dow_m4 - dow_m16, dow_m4 - yoy_z, ewm14 - yoy_z,
            cond_bin_z, cond_bin_pr, cond_z0, promo_bin_lift,
            cond_bin_z90, cond_bin_pr90, cond_z0_90, promo_bin_lift90,
            cond_bin_z90 - base_z,
            fam_m7, fam_m28, fam_dow4, fam_mom,
            cl_m28, cl_dow4, m28 - cl_m28,
            tp_m28, tp_dow4, dow_m4 - tp_dow4,
            ct_m28,
            tx_m7, tx_m14, tx_m28, tx_dow4, tx_m7 - tx_m28,
            st_m7, st_m28, st_m7 - st_m28,
            p_t, p_t_m1, p_t_m2, p_t_m7, p_t_p1, p_t_p2,
            p_ma7_t, p_ma28_t, p_diff1_t, p_has,
            p_st_sum, p_fam_mean, p_share_st, p_rel_fam, p_ratio_ma28,
            p_zscore90, p_is_spike, p_fut_b, p_vs_fut,
            h_feat, days_open,
        ], axis=-1).astype(np.float32)

        feat_4d = np.concatenate([per_sf_stack, ex_t, hol_t], axis=-1)
        n_num = feat_4d.shape[-1]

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
            valid_t_s = prefix["valid_store"][t_flat] & (~self.is_quake_acute[t_flat][:, None])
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
            "base_z": base_z.ravel()[keep_mask],
        }
        return X_num, cats, y_out, meta

    def get_feature_names(self) -> tuple[list[str], list[str]]:
        num_names = [
            "base_z",
            "m7", "m14", "m28", "m56", "m91", "m182", "m365",
            "pr7", "pr14", "pr28", "pr56", "pr91", "pr182",
            "pm28", "pm56", "pm182",
            "std28", "std56",
            "dow_m4", "dow_m8", "dow_m16", "dow_m52",
            "dow_pr4", "dow_pr8", "dow_pr52",
            "dow_pm4", "dow_pm8", "dow_std4", "dow_std8",
            "sw1", "sw2", "sw3", "sw4", "sw_wmean",
            "zl0", "zl1", "zl2", "zl3", "zl4", "zl5", "zl6", "zl13",
            "ewm3", "ewm7", "ewm14", "ewm28", "ewm60", "ewm_pos14", "ewm_pmag28", "croston_z",
            "streak_t0", "log_streak", "yoy_z",
            "diff_7_28", "diff_14_56", "diff_28_91", "diff_ewm3_14", "diff_ewm7_28",
            "dow_profile", "dow_trend", "yoy_diff", "ewm_yoy_diff",
            "cond_bin_z", "cond_bin_pr", "cond_z0", "promo_bin_lift",
            "cond_bin_z90", "cond_bin_pr90", "cond_z0_90", "promo_bin_lift90",
            "cond90_vs_base",
            "fam_m7", "fam_m28", "fam_dow4", "fam_mom",
            "cl_m28", "cl_dow4", "store_vs_cl_m28",
            "tp_m28", "tp_dow4", "store_vs_tp_dow4",
            "ct_m28",
            "tx_m7", "tx_m14", "tx_m28", "tx_dow4", "tx_mom",
            "st_m7", "st_m28", "st_mom",
            "p_t", "p_t_m1", "p_t_m2", "p_t_m7", "p_t_p1", "p_t_p2",
            "p_ma7_t", "p_ma28_t", "p_diff1_t", "p_has",
            "p_st_sum", "p_fam_mean", "p_share_st", "p_rel_fam", "p_ratio_ma28",
            "p_zscore90", "p_is_spike", "p_fut_mean", "p_vs_fut",
            "horizon", "days_since_open",
        ] + self.exog_day_names + self.hol_names
        cat_names = ["store_idx", "family_idx", "type_code", "state_code", "city_code", "cluster_code"]
        return num_names, cat_names
