"""Step 4a (v11): Strictly causal Store x 33-Family PyTorch panel data builder.

All rolling sales statistics end strictly before `origin` (no label leakage!).
Closed store-days (including Christmas & pre-opening days on S15/S16) are masked via `valid`.
Adds exact per-year Sierra school start dates (`2017-09-04`, `2016-09-05`, `2015-09-07`, ...)
and intermittent-demand features:
  - ADI (average days between non-zero sales)
  - days since last non-zero sale (log1p-scaled)
  - last non-zero log1p(sales)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    HORIZON,
    SIERRA_SCHOOL_START_DATES,
    PanelV11,
    load_panel_v11,
)

STAPLE_FAMILIES = (
    "BEVERAGES",
    "GROCERY I",
    "PRODUCE",
    "DAIRY",
    "CLEANING",
    "BREAD/BAKERY",
    "PERSONAL CARE",
    "MEATS",
)


def cumulative(values: np.ndarray, stride: int = 1) -> np.ndarray:
    """Ordinary or same-weekday prefix sums; index `end` excludes day `end`."""
    arr = np.asarray(values, dtype=np.float32)
    prefix = np.zeros((len(arr) + stride, *arr.shape[1:]), dtype=np.float32)
    for off in range(stride):
        np.cumsum(arr[off::stride], axis=0, dtype=np.float32, out=prefix[off + stride :: stride])
    return prefix


def build_known_calendar_v11(panel: PanelV11) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic calendar (T, C) and store-specific holiday flags (T, S, 7)."""
    dates = panel.dates
    stores = panel.store_meta
    events = panel.holidays

    flags = np.zeros((len(dates), len(stores), 5), dtype=np.float32)
    for event in events.itertuples():
        day = dates.get_indexer([event.date])[0]
        if day < 0 or bool(event.transferred) or event.type == "Event":
            continue
        relevant = np.ones(len(stores), dtype=bool)
        if event.locale == "Local":
            relevant = stores["city"].to_numpy() == event.locale_name
        elif event.locale == "Regional":
            relevant = stores["state"].to_numpy() == event.locale_name
        feat = 2 if event.type == "Work Day" else (0 if event.locale == "National" else 1)
        flags[day, relevant, feat] = 1.0
    flags[1:, :, 3] = flags[:-1, :, 0]
    flags[:-1, :, 4] = flags[1:, :, 0]

    # Add Sierra school proximity interacted with Sierra region flag
    days_to_sierra = np.empty(len(dates), dtype=np.float32)
    for i, dt in enumerate(dates):
        start_str = SIERRA_SCHOOL_START_DATES.get(dt.year, f"{dt.year}-09-01")
        start_dt = pd.Timestamp(start_str)
        days_to_sierra[i] = np.clip((start_dt - dt).days / 30.0, -3.0, 6.0)
    sierra_col = panel.is_sierra[None, :]  # (1, S)
    sierra_bts = (((dates.month == 7) & (dates.day >= 20)) | (dates.month == 8) | ((dates.month == 9) & (dates.day <= 15))).astype(np.float32)
    extra_hol = np.stack(
        [
            np.broadcast_to(sierra_col, (len(dates), len(stores))),
            sierra_bts[:, None] * sierra_col,
        ],
        axis=-1,
    ).astype(np.float32)
    hol_all = np.concatenate([flags, extra_hol], axis=-1)

    day = dates.day.to_numpy(dtype=np.float32)
    length = dates.days_in_month.to_numpy(dtype=np.float32)
    dow = dates.dayofweek.to_numpy(dtype=np.int64)
    theta = 2.0 * np.pi * (dates.dayofyear.to_numpy(dtype=np.float32) - 1.0) / 365.25
    pay_distance = np.minimum.reduce([np.abs(day - 15.0), day, length - day])
    is_last_wed = ((dow == 2) & ((day + 7.0) > length)).astype(np.float32)
    is_costa_bts = ((dates.month == 4) | ((dates.month == 3) & (dates.day >= 20)) | ((dates.month == 5) & (dates.day <= 10))).astype(np.float32)
    is_sierra_pre = np.exp(-0.5 * ((days_to_sierra * 30.0 - 20.0) / 14.0) ** 2).astype(np.float32)

    cols = [
        day / 31.0,
        np.sin(theta),
        np.cos(theta),
        np.sin(2.0 * theta),
        np.cos(2.0 * theta),
        np.sin(2.0 * np.pi * day / 15.25),
        np.cos(2.0 * np.pi * day / 15.25),
        ((day == 15.0) | (day == length)).astype(np.float32),
        pay_distance / 8.0,
        (day <= 4.0).astype(np.float32),
        (day >= length - 3.0).astype(np.float32),
        ((dates.month == 12) & (dates.day >= 19)).astype(np.float32),
        ((dates.month == 1) & (dates.day < 4)).astype(np.float32),
        is_last_wed,
        days_to_sierra,
        sierra_bts,
        is_sierra_pre,
        is_costa_bts,
    ]
    return np.stack(cols, axis=1).astype(np.float32), hol_all.astype(np.float32)


def compute_intermittent_state(log_sales: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal per-day state STRICTLY BEFORE day `t` (index `t` observes days `< t`):

    Returns:
      - days_since_nz: float32 (T+1, S, F) clipped to [0, 120]
      - last_nz_log  : float32 (T+1, S, F)
    """
    T, S, F = log_sales.shape
    ds_nz = np.full((T + 1, S, F), 120.0, dtype=np.float32)
    last_nz = np.zeros((T + 1, S, F), dtype=np.float32)
    cur_ds = np.full((S, F), 120.0, dtype=np.float32)
    cur_val = np.zeros((S, F), dtype=np.float32)
    pos = (log_sales > 0.0) & valid
    for t in range(T):
        ds_nz[t] = cur_ds
        last_nz[t] = cur_val
        p_t = pos[t]
        v_t = valid[t]
        cur_ds = np.where(p_t, 0.0, np.where(v_t, np.minimum(cur_ds + 1.0, 120.0), cur_ds))
        cur_val = np.where(p_t, log_sales[t], cur_val)
    ds_nz[T] = cur_ds
    last_nz[T] = cur_val
    return ds_nz, last_nz


class StoreHistoryV11:
    """Strictly causal Store x 33-Family panel feature engine for StoreNet / HurdleNet."""

    def __init__(
        self,
        panel: PanelV11,
        cutoff: int,
        promos_repaired: np.ndarray | None = None,
        matched: bool = False,
        include_hurdle_feats: bool = True,
        horizon: int = HORIZON,
    ) -> None:
        self.cutoff = int(cutoff)
        self.horizon = int(horizon)
        self.nstore = int(len(panel.stores))
        self.nfam = int(len(panel.families))
        self.matched = bool(matched)
        self.include_hurdle_feats = bool(include_hurdle_feats)

        # Strictly truncate ALL sales at cutoff!
        sales = panel.raw_sales[: self.cutoff].copy()
        opened = np.nansum(sales, axis=-1) > 0.0
        self.opened = opened
        self.valid = np.isfinite(sales) & opened[:, :, None]
        self.log = np.where(self.valid, np.log1p(np.clip(sales, 0.0, None)), 0.0).astype(np.float32)

        promo_src = panel.promos if promos_repaired is None else promos_repaired
        self.schedule = np.log1p(np.clip(promo_src[: self.cutoff + self.horizon], 0.0, None)).astype(np.float32)
        self.schedule_family = self.schedule.mean(axis=1)
        self.schedule_rolling = cumulative(self.schedule, 1)

        self.sales_totals = {d: cumulative(self.log, d) for d in (1, 7)}
        self.counts = {d: cumulative(self.valid.astype(np.float32), d) for d in (1, 7)}
        self.promo_total = cumulative(self.schedule[: self.cutoff] * self.valid)
        promo_day = (self.schedule[: self.cutoff] > 0.0) & self.valid
        self.promo_sales = cumulative(self.log * promo_day)
        self.promo_count = cumulative(promo_day.astype(np.float32))
        self.square = cumulative(self.log * self.log)

        family_mean = self.log.sum(axis=1) / np.maximum(1.0, self.valid.sum(axis=1))
        self.family_total = cumulative(family_mean, 1)
        self.family_week = cumulative(family_mean, 7)

        self.calendar, self.holiday = build_known_calendar_v11(panel)
        dates = panel.dates
        self.dow = dates.dayofweek.to_numpy(dtype=np.int64)
        self.month = (dates.month.to_numpy(dtype=np.int64) - 1)
        self.store_kind = pd.Categorical(panel.store_meta["type"]).codes.copy().astype(np.int64)

        peer_d, peer_w = [], []
        for kind in sorted(set(self.store_kind.tolist())):
            sub = self.store_kind == kind
            ml = self.log[:, sub].sum(axis=1) / np.maximum(1.0, self.valid[:, sub].sum(axis=1))
            peer_d.append(cumulative(ml, 1))
            peer_w.append(cumulative(ml, 7))
        self.peer_daily = np.stack(peer_d, axis=0)
        self.peer_week = np.stack(peer_w, axis=0)

        # Positive & intermittent-demand prefix/state
        pos = (self.log > 0.0) & self.valid
        self.positive = {d: cumulative(pos.astype(np.float32), d) for d in (1, 7)}
        self.pos_stores = cumulative(pos.sum(axis=1).astype(np.float32), 1)
        self.pos_units = cumulative(self.log.sum(axis=1), 1)
        self.store_open = cumulative(self.opened.sum(axis=1).astype(np.float32), 1)
        self.ds_nz, self.last_nz = compute_intermittent_state(self.log, self.valid)

        # Promo-matched conditional bins (for matched=True variant)
        if self.matched:
            cuts = np.log1p(np.array([0.5, 1.5, 3.5, 7.5, 15.5, 31.5, 63.5], dtype=np.float32))
            self.bins = np.digitize(self.schedule, cuts).astype(np.uint8)
            self.count_in_bin = []
            self.sales_in_bin = []
            self.positive_in_bin = []
            for g in range(len(cuts) + 1):
                inc = (self.bins[: self.cutoff] == g) & self.valid
                self.count_in_bin.append(cumulative(inc.astype(np.float32), 1))
                self.sales_in_bin.append(cumulative(self.log * inc, 1))
                self.positive_in_bin.append(cumulative((pos & inc).astype(np.float32), 1))

        fams = [str(f) for f in panel.families]
        self.staple = np.array([fams.index(k) for k in STAPLE_FAMILIES], dtype=np.int64)

    def features(
        self,
        origin: np.ndarray,
        target: np.ndarray,
        store: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract (B, 33, F) numeric features, (B, C) calendar context, (B, 4) cat ids."""
        weekday_end = origin + (target - origin) % 7

        def difference(prefix: np.ndarray, end: np.ndarray, back: int) -> np.ndarray:
            return prefix[end, store] - prefix[np.maximum(end - back, 0), store]

        def mean(end: np.ndarray, n: int, stride: int = 1) -> np.ndarray:
            totals, counts = self.sales_totals[stride], self.counts[stride]
            left = np.maximum(end - stride * n, end % stride)
            return (totals[end, store] - totals[left, store]) / np.maximum(1.0, counts[end, store] - counts[left, store])

        daily = {n: mean(origin, n) for n in (3, 7, 14, 28, 56, 91, 182, 365)}
        weekly = {n: mean(weekday_end, n, 7) for n in (2, 4, 8, 13, 26)}
        mu = daily[28]

        p = self.schedule[target, store]
        family_p = self.schedule_family[target]
        prior = difference(self.promo_total, origin, 28) / np.maximum(1.0, difference(self.counts[1], origin, 28))

        # Index 0=mu, 1=daily[3]-mu, 10=weekly[8]-mu, 13=p (used by StoreNet/HurdleNet context)
        vec: list[np.ndarray] = [
            mu,
            *[daily[k] - mu for k in (3, 7, 14, 56, 91, 182, 365)],
            *[weekly[k] - mu for k in (2, 4, 8, 13, 26)],
            p,
            p - family_p,
            family_p,
            p - prior,
            prior,
        ]

        # Same-weekday lags 1..4 weeks
        for k in (1, 2, 3, 4):
            lag = np.maximum(weekday_end - 7 * k, 0)
            in_bounds = (weekday_end - 7 * k) >= 0
            v_lag = self.valid[lag, store] & in_bounds[:, None]
            vec.extend((np.where(v_lag, self.log[lag, store] - mu, 0.0), self.schedule[lag, store] - p))

        # Volatility, promo response, promo freq
        for n in (28, 91):
            count = difference(self.counts[1], origin, n)
            promo_n = difference(self.promo_count, origin, n)
            var = np.maximum(0.0, difference(self.square, origin, n) / np.maximum(count, 1.0) - daily[n] ** 2)
            vec.extend(
                (
                    np.sqrt(var),
                    (difference(self.promo_sales, origin, n) + 3.0 * daily[n]) / (promo_n + 3.0) - mu,
                    promo_n / np.maximum(count, 1.0),
                )
            )

        # Year-over-year local level
        for past in (364, 728):
            end = np.maximum(0, target - past + 8)
            vec.append(mean(end, 15) - mu)

        # Family-level rolling context
        o_m28 = np.maximum(origin - 28, 0)
        group = (self.family_total[origin] - self.family_total[o_m28]) / np.maximum(1.0, (origin - o_m28)[:, None])
        w_m56 = np.maximum(weekday_end - 56, 0)
        n_w56 = np.maximum(1.0, ((weekday_end - w_m56) // 7)[:, None])
        weekly_group = (self.family_week[weekday_end] - self.family_week[w_m56]) / n_w56
        vec.extend(
            (
                group,
                weekly_group - group,
                self.schedule[np.maximum(0, target - 1), store] - p,
                self.schedule[np.minimum(origin + self.horizon - 1, target + 1), store] - p,
            )
        )

        # Same-store-type peer context (helps School & regional seasonality!)
        kind = self.store_kind[store]
        peer = self.peer_daily
        peer_mu = (peer[kind, origin] - peer[kind, o_m28]) / np.maximum(1.0, (origin - o_m28)[:, None])
        peer_wk = (self.peer_week[kind, weekday_end] - self.peer_week[kind, w_m56]) / n_w56
        vec.extend((peer_mu, peer_wk - peer_mu))
        for age in (364, 728):
            for width in (7, 35):
                end = np.maximum(target - age + width // 2 + 1, 0)
                st = np.maximum(end - width, 0)
                peer_ly = (peer[kind, end] - peer[kind, st]) / float(width)
                vec.append(peer_ly - peer_mu)

        # Store activity rates
        for n in (7, 28):
            vec.append(difference(self.counts[1], origin, n) / float(n))

        # Intermittent-demand features (ADI, days since last non-zero, last non-zero value)
        c91 = difference(self.counts[1], origin, 91)
        pos91 = difference(self.positive[1], origin, 91)
        adi91 = np.clip(c91 / np.maximum(pos91, 0.5), 1.0, 91.0)
        vec.extend(
            (
                np.log1p(adi91),
                np.log1p(self.ds_nz[origin, store]) / 5.0,
                self.last_nz[origin, store] - mu,
            )
        )

        if self.include_hurdle_feats:
            for end_arr, n, step in ((origin, 7, 1), (origin, 28, 1), (origin, 91, 1), (weekday_end, 8, 7)):
                lo = np.maximum(end_arr - n * step, end_arr % step)
                cnt = self.positive[step][end_arr, store] - self.positive[step][lo, store]
                tot = self.sales_totals[step][end_arr, store] - self.sales_totals[step][lo, store]
                opn = self.counts[step][end_arr, store] - self.counts[step][lo, store]
                vec.extend((cnt / np.maximum(opn, 1.0), tot / np.maximum(cnt, 1.0)))
            for mid in (target - 364, target - 728):
                end_m = np.maximum(mid + 8, 0)
                start_m = np.maximum(mid - 7, 0)
                c = self.positive[1][end_m, store] - self.positive[1][start_m, store]
                n_m = self.counts[1][end_m, store] - self.counts[1][start_m, store]
                s_m = self.sales_totals[1][end_m, store] - self.sales_totals[1][start_m, store]
                vec.extend((c / np.maximum(n_m, 1.0), s_m / np.maximum(c, 1.0)))
            for off in (-7, -3, -1, 1, 3, 7):
                ix = np.minimum(np.maximum(target + off, 0), origin + self.horizon - 1)
                vec.append(self.schedule[ix, store] - p)
            for width in (4, 14, 28):
                end_r = np.minimum(target + 1 + width // 2, origin + self.horizon)
                st_r = np.maximum(end_r - width, 0)
                tot_r = self.schedule_rolling[end_r, store] - self.schedule_rolling[st_r, store]
                vec.append(tot_r / float(width) - p)
            weeks = np.maximum(weekday_end[:, None] - np.arange(1, 5) * 7, 0)
            same = self.schedule[weeks, store[:, None]]
            vec.extend((same.mean(axis=1) - p, same.std(axis=1)))
            for width in (7, 28):
                st_w = np.maximum(origin - width, 0)
                zn = self.store_open[origin] - self.store_open[st_w]
                cnt_w = self.pos_stores[origin] - self.pos_stores[st_w]
                amt_w = self.pos_units[origin] - self.pos_units[st_w]
                vec.extend((cnt_w / np.maximum(1.0, zn[:, None]), amt_w / np.maximum(1.0, cnt_w)))

        if self.matched:
            bins = self.bins[target, store]
            for days in (42, 182):
                n_b = np.zeros(bins.shape, dtype=np.float32)
                m_b = np.zeros_like(n_b)
                a_b = np.zeros_like(n_b)
                hi_b = np.zeros_like(n_b)
                lo_b = np.zeros_like(n_b)
                o_d = np.maximum(0, origin - days)
                for k in range(len(self.count_in_bin)):
                    nk = self.count_in_bin[k][origin, store] - self.count_in_bin[k][o_d, store]
                    mk = self.sales_in_bin[k][origin, store] - self.sales_in_bin[k][o_d, store]
                    ak = self.positive_in_bin[k][origin, store] - self.positive_in_bin[k][o_d, store]
                    eq = bins == k
                    n_b += nk * eq
                    m_b += mk * eq
                    a_b += ak * eq
                    hi_b += nk * (bins < k)
                    lo_b += nk * (bins > k)
                v_d = float(days)
                vec.extend((n_b / v_d, a_b / (n_b + 1.0), m_b / (a_b + 1.0), m_b / (n_b + 1.0) - mu, (hi_b - lo_b) / v_d))

        x = np.stack(vec, axis=-1).astype(np.float32)
        lead = ((target - origin + 1) / float(self.horizon)).astype(np.float32)[:, None]
        context = np.concatenate((self.calendar[target], self.holiday[target, store], lead), axis=1).astype(np.float32)
        ids = np.column_stack((store, self.dow[target], self.month[target], self.store_kind[store])).astype(np.int64)
        return x, context, ids

    def sampled_training(
        self,
        rng: np.random.Generator,
        n_samples: int = 90_000,
        half_life_days: float = 220.0,
        recency_floor: float = 0.30,
        recent_prob: float = 0.48,
        recent_window: int = 290,
        max_lookback: int = 1000,
    ) -> list[torch.Tensor]:
        """Sample (origin, target, store) strictly with target < cutoff, using float16 x to stay RAM-lean."""
        lo_all = max(120, self.cutoff - max_lookback)
        lo_rec = max(lo_all, self.cutoff - recent_window)
        # Recency-weighted sampling within [lo_all, cutoff)
        ages = np.arange(self.cutoff - 1, lo_all - 1, -1, dtype=np.float64)
        days_grid = np.arange(lo_all, self.cutoff, dtype=np.int64)
        age_vals = (self.cutoff - 1 - days_grid).astype(np.float64)
        w = recency_floor + (1.0 - recency_floor) * np.exp2(-age_vals / half_life_days)
        # Extra mass inside recent_window (mirrors reference ~48% recent oversampling)
        w_rec = np.where(days_grid >= lo_rec, 1.0, 0.0)
        p_base = w / w.sum()
        p_rec = w_rec / max(w_rec.sum(), 1.0)
        p_mix = (1.0 - recent_prob) * p_base + recent_prob * p_rec
        p_mix /= p_mix.sum()

        target = rng.choice(days_grid, size=n_samples, replace=True, p=p_mix)
        origin = target - rng.integers(0, self.horizon, size=n_samples)
        origin = np.maximum(origin, 56)
        store = rng.integers(0, self.nstore, size=n_samples)
        keep = self.opened[target, store]
        target, origin, store = target[keep], origin[keep], store[keep]

        first = self.features(origin[:1], target[:1], store[:1])
        x_buf = np.empty((len(store), *first[0].shape[1:]), dtype=np.float16)
        c_buf = np.empty((len(store), *first[1].shape[1:]), dtype=np.float32)
        i_buf = np.empty((len(store), *first[2].shape[1:]), dtype=np.int64)
        for left in range(0, len(store), 512):
            sl = slice(left, left + 512)
            xb, cb, ib = self.features(origin[sl], target[sl], store[sl])
            x_buf[sl] = np.clip(xb, -6e4, 6e4).astype(np.float16)
            c_buf[sl] = cb
            i_buf[sl] = ib

        return [
            torch.from_numpy(x_buf),
            torch.from_numpy(c_buf),
            torch.from_numpy(i_buf),
            torch.from_numpy(self.log[target, store]),
            torch.from_numpy(self.valid[target, store].astype(np.float32)),
        ]

    def horizon_features(self) -> list[torch.Tensor]:
        """Return features for target days [cutoff, cutoff+horizon) from origin=cutoff."""
        target = np.repeat(np.arange(self.cutoff, self.cutoff + self.horizon, dtype=np.int64), self.nstore)
        store = np.tile(np.arange(self.nstore, dtype=np.int64), self.horizon)
        origin = np.full_like(target, self.cutoff)
        x, c, i = self.features(origin, target, store)
        return [torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(i)]


def _self_test() -> None:
    panel = load_panel_v11(verify_dates=True)
    for cutoff in (957, 1688):
        h1 = StoreHistoryV11(panel, cutoff=cutoff, matched=True)
        t1 = h1.horizon_features()
        # Mutate future sales massively -> MUST produce 0.0 difference!
        backup = panel.raw_sales.copy()
        panel.raw_sales[cutoff:] = 1e6
        panel.log_sales[cutoff:] = np.log1p(1e6)
        h2 = StoreHistoryV11(panel, cutoff=cutoff, matched=True)
        t2 = h2.horizon_features()
        panel.raw_sales[:] = backup
        panel.log_sales[:] = np.log1p(backup)
        diffs = [float((a - b).abs().max()) for a, b in zip(t1, t2)]
        print(f"[Leakage Check] cutoff={cutoff} x_shape={tuple(t1[0].shape)} cal_shape={tuple(t1[1].shape)} max_diffs={diffs}")
        assert all(d == 0.0 for d in diffs), f"Leakage detected: {diffs}"
        assert torch.isfinite(t1[0]).all() and torch.isfinite(t1[1]).all(), "Non-finite features!"
    print("panel_data_v11 self-test PASSED.")


if __name__ == "__main__":
    _self_test()
