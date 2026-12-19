"""Stage 4 (v0.2): Macroeconomic, Payday, Store-Aware Holiday, and Promotion Feature Engineering."""

from __future__ import annotations

from datetime import date
import numpy as np
import pandas as pd
import polars as pl

from src.config import TEST_END, TRAIN_START


def build_oil_features(oil: pl.DataFrame) -> pl.DataFrame:
    """Impute weekend/holiday oil gaps causally and compute multi-horizon transmission features."""
    oil_pd = oil.to_pandas()
    oil_pd["date"] = pd.to_datetime(oil_pd["date"])

    cal = pd.DataFrame({"date": pd.date_range(TRAIN_START, TEST_END, freq="D")})
    df = cal.merge(oil_pd[["date", "dcoilwtico"]], on="date", how="left").sort_values("date")

    # Causal forward-fill; backfill only the single leading holiday 2013-01-01
    p = df["dcoilwtico"].ffill().bfill()
    df["oil_price"] = p.astype(np.float32)
    df["oil_ma7"] = p.rolling(7, min_periods=1).mean().astype(np.float32)
    df["oil_ma14"] = p.rolling(14, min_periods=1).mean().astype(np.float32)
    df["oil_ma30"] = p.rolling(30, min_periods=1).mean().astype(np.float32)
    df["oil_std7"] = p.rolling(7, min_periods=1).std().fillna(0.0).astype(np.float32)
    df["oil_std30"] = p.rolling(30, min_periods=1).std().fillna(0.0).astype(np.float32)

    df["oil_lag7"] = p.shift(7).bfill().astype(np.float32)
    df["oil_lag14"] = p.shift(14).bfill().astype(np.float32)
    df["oil_lag30"] = p.shift(30).bfill().astype(np.float32)

    df["oil_pct_7d"] = p.pct_change(7).fillna(0.0).astype(np.float32)
    df["oil_pct_14d"] = p.pct_change(14).fillna(0.0).astype(np.float32)
    df["oil_pct_30d"] = p.pct_change(30).fillna(0.0).astype(np.float32)
    df["oil_ratio_ma30"] = (p / df["oil_ma30"].clip(lower=1e-3)).astype(np.float32)

    df["date"] = df["date"].dt.date
    keep_cols = [
        "date",
        "oil_price",
        "oil_ma7",
        "oil_ma14",
        "oil_ma30",
        "oil_std7",
        "oil_std30",
        "oil_lag7",
        "oil_lag14",
        "oil_lag30",
        "oil_pct_7d",
        "oil_pct_14d",
        "oil_pct_30d",
        "oil_ratio_ma30",
    ]
    return pl.from_pandas(df[keep_cols]).with_columns(pl.col("date").cast(pl.Date))


def build_payday_and_cyclical_calendar() -> pl.DataFrame:
    """Build Ecuador bi-weekly payday distance features (15th & month-end) and Fourier seasonal terms."""
    ext_dates = pd.date_range("2012-12-15", "2017-09-16", freq="D")
    is_pay = (ext_dates.day == 15) | ext_dates.is_month_end
    pay_timestamps = ext_dates[is_pay].to_numpy()

    target_dates = pd.date_range(TRAIN_START, TEST_END, freq="D")
    t_arr = target_dates.to_numpy()

    # Exact days since most recent payday <= t and days until next payday >= t
    idx_right = np.searchsorted(pay_timestamps, t_arr, side="right") - 1
    last_pay = pay_timestamps[idx_right]
    days_since = ((t_arr - last_pay) / np.timedelta64(1, "D")).astype(np.int8)

    idx_left = np.searchsorted(pay_timestamps, t_arr, side="left")
    next_pay = pay_timestamps[idx_left]
    days_until = ((next_pay - t_arr) / np.timedelta64(1, "D")).astype(np.int8)

    doy = target_dates.dayofyear.to_numpy(dtype=np.float32)
    dow = (target_dates.dayofweek.to_numpy(dtype=np.float32) + 1.0)  # 1..7 matching Polars weekday
    dom = target_dates.day.to_numpy(dtype=np.float32)

    cal_df = pd.DataFrame(
        {
            "date": target_dates.date,
            "is_payday_15": (target_dates.day == 15).astype(np.int8),
            "is_payday": ((target_dates.day == 15) | target_dates.is_month_end).astype(np.int8),
            "is_post_payday": target_dates.day.isin([1, 16]).astype(np.int8),
            "days_since_payday": days_since,
            "days_until_payday": days_until,
            "sin_doy": np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "cos_doy": np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32),
            "sin_dow": np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32),
            "cos_dow": np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32),
            "sin_dom": np.sin(2.0 * np.pi * dom / 31.0).astype(np.float32),
            "cos_dom": np.cos(2.0 * np.pi * dom / 31.0).astype(np.float32),
        }
    )
    return pl.from_pandas(cal_df).with_columns(pl.col("date").cast(pl.Date))


def build_store_holiday_features(holidays: pl.DataFrame, stores: pl.DataFrame) -> pl.DataFrame:
    """Deduplicate holidays_events.csv per (date, store_nbr) respecting locale and transfer rules."""
    hol_pd = holidays.to_pandas()
    hol_pd["date"] = pd.to_datetime(hol_pd["date"])
    hol_pd = hol_pd[
        (hol_pd["date"] >= pd.Timestamp("2012-12-28"))
        & (hol_pd["date"] <= pd.Timestamp("2017-09-05"))
    ].copy()

    stores_pd = stores.select(["store_nbr", "city", "state"]).to_pandas()

    records: list[dict] = []
    for _, r in hol_pd.iterrows():
        loc = str(r["locale"])
        loc_name = str(r["locale_name"])
        htype = str(r["type"])
        transf = bool(r["transferred"])
        desc = str(r["description"])

        if loc == "National":
            matched_stores = stores_pd["store_nbr"].tolist()
        elif loc == "Regional":
            matched_stores = stores_pd.loc[stores_pd["state"] == loc_name, "store_nbr"].tolist()
        else:
            matched_stores = stores_pd.loc[stores_pd["city"] == loc_name, "store_nbr"].tolist()

        is_active = int(((htype == "Holiday") and (not transf)) or (htype in ("Transfer", "Bridge", "Additional")))
        is_nat = int(is_active == 1 and loc == "National")
        is_reg_loc = int(is_active == 1 and loc in ("Regional", "Local"))
        is_transfer = int(htype == "Transfer")
        is_add_bridge = int(htype in ("Additional", "Bridge"))
        is_transf_wd = int(transf)
        is_makeup_wd = int(htype == "Work Day")
        # Exclude earthquake rows from commercial/cultural events
        is_comm_event = int(htype == "Event" and ("Terremoto" not in desc))

        dt_val = r["date"]
        for sn in matched_stores:
            records.append(
                {
                    "date": dt_val,
                    "store_nbr": int(sn),
                    "is_active_holiday": is_active,
                    "is_national_holiday": is_nat,
                    "is_regional_local_holiday": is_reg_loc,
                    "is_transfer_holiday": is_transfer,
                    "is_additional_bridge": is_add_bridge,
                    "is_transferred_workday": is_transf_wd,
                    "is_makeup_workday": is_makeup_wd,
                    "is_commercial_event": is_comm_event,
                }
            )

    ext_dates = pd.date_range("2012-12-28", "2017-09-05", freq="D")
    grid = pd.MultiIndex.from_product(
        [stores_pd["store_nbr"].astype(int).tolist(), ext_dates],
        names=["store_nbr", "date"],
    ).to_frame(index=False)

    flag_cols = [
        "is_active_holiday",
        "is_national_holiday",
        "is_regional_local_holiday",
        "is_transfer_holiday",
        "is_additional_bridge",
        "is_transferred_workday",
        "is_makeup_workday",
        "is_commercial_event",
    ]

    if records:
        dedup = pd.DataFrame(records).groupby(["store_nbr", "date"], as_index=False)[flag_cols].max()
        grid = grid.merge(dedup, on=["store_nbr", "date"], how="left")
    else:
        for c in flag_cols:
            grid[c] = 0

    for c in flag_cols:
        grid[c] = grid[c].fillna(0).astype(np.int8)

    grid = grid.sort_values(["store_nbr", "date"]).reset_index(drop=True)
    grp = grid.groupby("store_nbr")["is_active_holiday"]
    grid["holiday_lead1"] = grp.shift(-1).fillna(0).astype(np.int8)
    grid["holiday_lead2"] = grp.shift(-2).fillna(0).astype(np.int8)
    grid["holiday_lag1"] = grp.shift(1).fillna(0).astype(np.int8)

    grid = grid[
        (grid["date"] >= pd.Timestamp(TRAIN_START))
        & (grid["date"] <= pd.Timestamp(TEST_END))
    ].copy()
    grid["date"] = grid["date"].dt.date
    grid["store_nbr"] = grid["store_nbr"].astype(np.int16)

    return pl.from_pandas(grid).with_columns(
        [
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
        ]
    )


def build_v02_domain_frame(
    tables: dict[str, pl.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Construct v0.2 dataset with 68 leak-free calendar, macro oil, payday, holiday, and promo features."""
    train = tables["train"]
    test = tables["test"]
    stores = tables["stores"].with_columns(
        [
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("cluster").cast(pl.Int16),
        ]
    )
    n_train_expected = train.height
    n_test_expected = test.height

    oil_feat = build_oil_features(tables["oil"])
    cal_feat = build_payday_and_cyclical_calendar()
    hol_feat = build_store_holiday_features(tables["holidays"], stores)

    tr_part = train.select(
        [
            pl.col("id").cast(pl.Int64),
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("family"),
            pl.col("onpromotion").cast(pl.Float32),
            pl.col("sales").cast(pl.Float64),
            pl.lit(0, dtype=pl.Int8).alias("is_test"),
        ]
    )
    te_part = test.select(
        [
            pl.col("id").cast(pl.Int64),
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("family"),
            pl.col("onpromotion").cast(pl.Float32),
            pl.lit(None, dtype=pl.Float64).alias("sales"),
            pl.lit(1, dtype=pl.Int8).alias("is_test"),
        ]
    )

    origin_dt = date.fromisoformat(TRAIN_START)
    full = (
        pl.concat([tr_part, te_part], how="vertical")
        .sort(["store_nbr", "family", "date"])
        .join(stores, on="store_nbr", how="left")
        .join(oil_feat, on="date", how="left")
        .join(cal_feat, on="date", how="left")
        .join(hol_feat, on=["date", "store_nbr"], how="left")
    )

    # Base calendar + promotion temporal dynamics & cross-sectional spillover
    full = full.with_columns(
        [
            (pl.col("date") - origin_dt).dt.total_days().cast(pl.Int32).alias("time_idx"),
            pl.col("date").dt.year().cast(pl.Int16).alias("year"),
            pl.col("date").dt.month().cast(pl.Int8).alias("month"),
            pl.col("date").dt.day().cast(pl.Int8).alias("day"),
            pl.col("date").dt.weekday().cast(pl.Int8).alias("dow"),
            pl.col("date").dt.ordinal_day().cast(pl.Int16).alias("dayofyear"),
            pl.col("date").dt.week().cast(pl.Int8).alias("weekofyear"),
            (pl.col("date").dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
            (pl.col("date").dt.day() == 1).cast(pl.Int8).alias("is_month_start"),
            (pl.col("date") == pl.col("date").dt.month_end()).cast(pl.Int8).alias("is_month_end"),
            (pl.col("onpromotion") + 1.0).log().cast(pl.Float32).alias("log_onpromotion"),
            (pl.col("onpromotion") > 0).cast(pl.Int8).alias("has_promo"),
            pl.col("onpromotion").shift(1).over(["store_nbr", "family"]).fill_null(0.0).cast(pl.Float32).alias("promo_lag1"),
            pl.col("onpromotion").shift(3).over(["store_nbr", "family"]).fill_null(0.0).cast(pl.Float32).alias("promo_lag3"),
            pl.col("onpromotion").shift(7).over(["store_nbr", "family"]).fill_null(0.0).cast(pl.Float32).alias("promo_lag7"),
            pl.col("onpromotion").shift(14).over(["store_nbr", "family"]).fill_null(0.0).cast(pl.Float32).alias("promo_lag14"),
            pl.col("onpromotion").rolling_mean(window_size=7, min_samples=1).over(["store_nbr", "family"]).cast(pl.Float32).alias("promo_ma7"),
            pl.col("onpromotion").rolling_mean(window_size=14, min_samples=1).over(["store_nbr", "family"]).cast(pl.Float32).alias("promo_ma14"),
            pl.col("onpromotion").rolling_mean(window_size=28, min_samples=1).over(["store_nbr", "family"]).cast(pl.Float32).alias("promo_ma28"),
            pl.col("onpromotion").sum().over(["date", "store_nbr"]).cast(pl.Float32).alias("store_promo_sum"),
            pl.col("onpromotion").mean().over(["date", "family"]).cast(pl.Float32).alias("family_promo_mean"),
            pl.col("onpromotion").mean().over(["date", "cluster", "family"]).cast(pl.Float32).alias("cluster_fam_promo_mean"),
        ]
    ).with_columns(
        [
            (pl.col("onpromotion") - pl.col("promo_lag1")).cast(pl.Float32).alias("promo_diff1"),
            ((pl.col("onpromotion") + 1.0) / (pl.col("promo_ma28") + 1.0)).cast(pl.Float32).alias("promo_ratio_ma28"),
            (pl.col("onpromotion") / (pl.col("store_promo_sum") + 1.0)).cast(pl.Float32).alias("promo_share_store"),
            ((pl.col("onpromotion") + 1.0) / (pl.col("family_promo_mean") + 1.0)).cast(pl.Float32).alias("promo_rel_family"),
        ]
    )

    tr_pl = full.filter(pl.col("is_test") == 0).sort("id")
    te_pl = full.filter(pl.col("is_test") == 1).sort("id")

    if tr_pl.height != n_train_expected or te_pl.height != n_test_expected:
        raise RuntimeError(
            f"Row count changed after feature joins! train={tr_pl.height} (expected {n_train_expected}), "
            f"test={te_pl.height} (expected {n_test_expected})"
        )

    tr_pd = tr_pl.to_pandas()
    te_pd = te_pl.to_pandas()

    cat_cols = ["family", "city", "state", "type", "store_nbr", "cluster"]
    for col in cat_cols:
        cats = sorted(tr_pd[col].dropna().unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        tr_pd[col] = tr_pd[col].astype(dtype)
        te_pd[col] = te_pd[col].astype(dtype)

    feature_cols = [
        # Base 17 features (identical to v0.1)
        "store_nbr",
        "family",
        "city",
        "state",
        "type",
        "cluster",
        "onpromotion",
        "time_idx",
        "year",
        "month",
        "day",
        "dow",
        "dayofyear",
        "weekofyear",
        "is_weekend",
        "is_month_start",
        "is_month_end",
        # Macro oil transmission (13)
        "oil_price",
        "oil_ma7",
        "oil_ma14",
        "oil_ma30",
        "oil_std7",
        "oil_std30",
        "oil_lag7",
        "oil_lag14",
        "oil_lag30",
        "oil_pct_7d",
        "oil_pct_14d",
        "oil_pct_30d",
        "oil_ratio_ma30",
        # Payday & cyclical Fourier seasonality (11)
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
        # Store-aware deduplicated holidays & lead/lag (11)
        "is_active_holiday",
        "is_national_holiday",
        "is_regional_local_holiday",
        "is_transfer_holiday",
        "is_additional_bridge",
        "is_transferred_workday",
        "is_makeup_workday",
        "is_commercial_event",
        "holiday_lead1",
        "holiday_lead2",
        "holiday_lag1",
        # Promotion elasticity & cross-sectional spillover (16)
        "log_onpromotion",
        "has_promo",
        "promo_lag1",
        "promo_lag3",
        "promo_lag7",
        "promo_lag14",
        "promo_ma7",
        "promo_ma14",
        "promo_ma28",
        "promo_diff1",
        "promo_ratio_ma28",
        "store_promo_sum",
        "family_promo_mean",
        "cluster_fam_promo_mean",
        "promo_share_store",
        "promo_rel_family",
    ]

    return tr_pd, te_pd, feature_cols, cat_cols
