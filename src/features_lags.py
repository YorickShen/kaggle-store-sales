"""Stage 4 (v0.3): Calendar-Exact Autoregressive Lags (k >= 16), Store Transactions Lags,
Pre-Opening Leading-Zero Filtering, and Earthquake Outlier Filtering.

All target (`sales`) and `transactions` features strictly use lags >= 16 calendar days on a
complete daily calendar grid (including Dec 25 closed-store zeros), guaranteeing:
1. Exact weekday alignment for weekly lags (21, 28, 35, 42, 56, 364 days);
2. Zero future information leakage across all 16 forecast horizon days.
"""

from __future__ import annotations

from datetime import date, timedelta
import numpy as np
import pandas as pd
import polars as pl

from src.config import HORIZON, TEST_END, TRAIN_START
from src.features_calendar import (
    build_oil_features,
    build_payday_and_cyclical_calendar,
    build_store_holiday_features,
)


def compute_store_open_dates(train: pl.DataFrame, cutoff_date: date | None = None) -> pl.DataFrame:
    """Compute each store's first positive-sales date (causally bounded by cutoff_date if given)."""
    df = train
    if cutoff_date is not None:
        df = df.filter(pl.col("date") <= cutoff_date)
    return (
        df.filter(pl.col("sales") > 0)
        .group_by("store_nbr")
        .agg(pl.col("date").min().alias("first_open_date"))
        .with_columns(pl.col("store_nbr").cast(pl.Int16))
    )


def build_v03_lag_frame(
    tables: dict[str, pl.DataFrame],
    train_start_filter: str = "2015-01-01",
    mask_sales_after: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Build v0.3 dataset (108 features) on a complete daily calendar grid.

    Parameters
    ----------
    tables : dict[str, pl.DataFrame]
        Raw competition tables from `load_raw_tables()`.
    train_start_filter : str
        Earliest date retained in returned training DataFrame (after computing full-history lags
        such as `lag_364`).
    mask_sales_after : date | None
        Optional cutoff for unit-testing zero-leakage invariance: masks all `sales` and
        `transactions` with `date > mask_sales_after` to null before computing any lag features.
    """
    train = tables["train"]
    test = tables["test"]
    stores = tables["stores"].with_columns(
        [
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("cluster").cast(pl.Int16),
        ]
    )
    transactions = tables["transactions"].with_columns(
        [
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("transactions").cast(pl.Float32),
        ]
    )

    if mask_sales_after is not None:
        train = train.with_columns(
            pl.when(pl.col("date") > mask_sales_after)
            .then(None)
            .otherwise(pl.col("sales"))
            .alias("sales")
        )
        transactions = transactions.with_columns(
            pl.when(pl.col("date") > mask_sales_after)
            .then(None)
            .otherwise(pl.col("transactions"))
            .alias("transactions")
        )

    store_open_df = compute_store_open_dates(train, cutoff_date=mask_sales_after)

    # 1. Build complete unbroken daily calendar grid: 54 stores x 33 families x 1,704 days
    # Filling the 4 missing Christmas dates (Dec 25) with 0 sales/promo preserves exact 7-day multiples.
    all_dates = pl.date_range(
        date.fromisoformat(TRAIN_START),
        date.fromisoformat(TEST_END),
        interval="1d",
        eager=True,
    ).alias("date")
    series_keys = (
        train.select([pl.col("store_nbr").cast(pl.Int16), pl.col("family")])
        .unique()
        .sort(["store_nbr", "family"])
    )
    grid = series_keys.join(pl.DataFrame({"date": all_dates}), how="cross")

    tr_obs = train.select(
        [
            pl.col("id").cast(pl.Int64),
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("family"),
            pl.col("onpromotion").cast(pl.Float32),
            pl.col("sales").cast(pl.Float64),
            pl.lit(0, dtype=pl.Int8).alias("row_split"),  # 0 = train
        ]
    )
    te_obs = test.select(
        [
            pl.col("id").cast(pl.Int64),
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("family"),
            pl.col("onpromotion").cast(pl.Float32),
            pl.lit(None, dtype=pl.Float64).alias("sales"),
            pl.lit(1, dtype=pl.Int8).alias("row_split"),  # 1 = test
        ]
    )
    obs = pl.concat([tr_obs, te_obs], how="vertical")

    full = (
        grid.join(obs, on=["store_nbr", "family", "date"], how="left")
        .with_columns(
            [
                # Synthetic closed-Christmas rows have row_split == null -> mark -1, sales=0, promo=0
                pl.col("row_split").fill_null(-1).cast(pl.Int8),
                pl.col("onpromotion").fill_null(0.0).cast(pl.Float32),
                pl.when(pl.col("row_split").is_null())
                .then(0.0)
                .otherwise(pl.col("sales"))
                .alias("sales_grid"),
            ]
        )
        .join(stores, on="store_nbr", how="left")
        .join(store_open_df, on="store_nbr", how="left")
        .sort(["store_nbr", "family", "date"])
    )

    # Log-transformed target on grid (null on test or masked future dates)
    full = full.with_columns(
        [
            (pl.col("sales_grid").clip(lower_bound=0.0) + 1.0)
            .log()
            .cast(pl.Float32)
            .alias("y_log_grid"),
            (pl.col("sales_grid") == 0.0).cast(pl.Float32).alias("is_zero_grid"),
        ]
    )

    # 2. Series-level calendar-exact lags (all lags >= HORIZON = 16 days!)
    grp_sf = ["store_nbr", "family"]
    lag_days = [16, 17, 18, 20, 21, 28, 35, 42, 56, 364]
    lag_exprs = [
        pl.col("y_log_grid")
        .shift(k)
        .over(grp_sf)
        .fill_null(0.0)
        .cast(pl.Float32)
        .alias(f"sales_log_lag{k}")
        for k in lag_days
    ]

    # Base 16-day shifted series for rolling windows (strictly <= t - 16)
    full = full.with_columns(
        lag_exprs
        + [
            pl.col("y_log_grid").shift(HORIZON).over(grp_sf).alias("_y_shift16"),
            pl.col("is_zero_grid").shift(HORIZON).over(grp_sf).alias("_z_shift16"),
        ]
    )

    full = full.with_columns(
        [
            pl.col("_y_shift16").rolling_mean(window_size=7, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_7_lag16"),
            pl.col("_y_shift16").rolling_mean(window_size=14, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_14_lag16"),
            pl.col("_y_shift16").rolling_mean(window_size=28, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_28_lag16"),
            pl.col("_y_shift16").rolling_mean(window_size=56, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_56_lag16"),
            pl.col("_y_shift16").rolling_mean(window_size=91, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_91_lag16"),
            pl.col("_y_shift16").rolling_std(window_size=14, min_samples=2).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rstd_14_lag16"),
            pl.col("_y_shift16").rolling_std(window_size=28, min_samples=2).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rstd_28_lag16"),
            pl.col("_y_shift16").rolling_max(window_size=28, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmax_28_lag16"),
            pl.col("_y_shift16").rolling_min(window_size=28, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmin_28_lag16"),
            pl.col("_z_shift16").rolling_mean(window_size=28, min_samples=1).over(grp_sf).fill_null(1.0).cast(pl.Float32).alias("sales_zero_rate_28_lag16"),
            pl.col("_z_shift16").rolling_mean(window_size=56, min_samples=1).over(grp_sf).fill_null(1.0).cast(pl.Float32).alias("sales_zero_rate_56_lag16"),
        ]
    )

    # Same-weekday 4-week averages, std, momentum, and weekday profile
    full = full.with_columns(
        [
            (
                (
                    pl.col("sales_log_lag21")
                    + pl.col("sales_log_lag28")
                    + pl.col("sales_log_lag35")
                    + pl.col("sales_log_lag42")
                )
                * 0.25
            )
            .cast(pl.Float32)
            .alias("sales_dow_mean_4w"),
            (
                0.40 * pl.col("sales_log_lag21")
                + 0.30 * pl.col("sales_log_lag28")
                + 0.20 * pl.col("sales_log_lag35")
                + 0.10 * pl.col("sales_log_lag42")
            )
            .cast(pl.Float32)
            .alias("sales_dow_wmean_4w"),
        ]
    ).with_columns(
        [
            (
                (
                    (pl.col("sales_log_lag21") - pl.col("sales_dow_mean_4w")).pow(2)
                    + (pl.col("sales_log_lag28") - pl.col("sales_dow_mean_4w")).pow(2)
                    + (pl.col("sales_log_lag35") - pl.col("sales_dow_mean_4w")).pow(2)
                    + (pl.col("sales_log_lag42") - pl.col("sales_dow_mean_4w")).pow(2)
                )
                * 0.25
            )
            .sqrt()
            .cast(pl.Float32)
            .alias("sales_dow_std_4w"),
            (pl.col("sales_rmean_7_lag16") - pl.col("sales_rmean_28_lag16"))
            .cast(pl.Float32)
            .alias("sales_diff_7_28"),
            (pl.col("sales_rmean_28_lag16") - pl.col("sales_rmean_91_lag16"))
            .cast(pl.Float32)
            .alias("sales_diff_28_91"),
            (pl.col("sales_dow_mean_4w") - pl.col("sales_rmean_28_lag16"))
            .cast(pl.Float32)
            .alias("sales_dow_profile"),
            (pl.col("sales_dow_mean_4w") - pl.col("sales_log_lag364"))
            .cast(pl.Float32)
            .alias("sales_yoy_diff"),
        ]
    )

    # 3. Hierarchical Store, Family, ClusterxFamily lagged context + Transactions lags (k >= 16)
    store_daily = (
        full.group_by(["store_nbr", "date"])
        .agg(
            [
                pl.col("sales_grid").is_not_null().any().alias("_has_sales"),
                pl.col("sales_grid").sum().alias("_st_sum"),
            ]
        )
        .with_columns(
            pl.when(pl.col("_has_sales")).then(pl.col("_st_sum")).otherwise(None).alias("st_sales")
        )
        .join(transactions, on=["store_nbr", "date"], how="left")
        .sort(["store_nbr", "date"])
        .with_columns(
            [
                (pl.col("st_sales").clip(lower_bound=0.0) + 1.0).log().cast(pl.Float32).alias("_st_log"),
                # Distinguish unknown future transactions (null when st_sales is null) from closed-day 0
                pl.when(pl.col("st_sales").is_null())
                .then(None)
                .otherwise((pl.col("transactions").fill_null(0.0).clip(lower_bound=0.0) + 1.0).log())
                .cast(pl.Float32)
                .alias("_tx_log"),
            ]
        )
        .with_columns(
            [
                pl.col("_st_log").shift(16).over("store_nbr").alias("_st_s16"),
                pl.col("_st_log").shift(21).over("store_nbr").fill_null(0.0).alias("_st_l21"),
                pl.col("_st_log").shift(28).over("store_nbr").fill_null(0.0).alias("_st_l28"),
                pl.col("_st_log").shift(35).over("store_nbr").fill_null(0.0).alias("_st_l35"),
                pl.col("_st_log").shift(42).over("store_nbr").fill_null(0.0).alias("_st_l42"),
                pl.col("_tx_log").shift(16).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_log_lag16"),
                pl.col("_tx_log").shift(21).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_log_lag21"),
                pl.col("_tx_log").shift(28).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_log_lag28"),
                pl.col("_tx_log").shift(35).over("store_nbr").fill_null(0.0).alias("_tx_l35"),
                pl.col("_tx_log").shift(42).over("store_nbr").fill_null(0.0).alias("_tx_l42"),
                pl.col("_tx_log").shift(16).over("store_nbr").alias("_tx_s16"),
            ]
        )
        .with_columns(
            [
                pl.col("_st_s16").rolling_mean(window_size=14, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("store_sales_rmean14_lag16"),
                ((pl.col("_st_l21") + pl.col("_st_l28") + pl.col("_st_l35") + pl.col("_st_l42")) * 0.25).cast(pl.Float32).alias("store_sales_dow_mean4w"),
                pl.col("_tx_s16").rolling_mean(window_size=14, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_rmean14_lag16"),
                pl.col("_tx_s16").rolling_mean(window_size=28, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_rmean28_lag16"),
                ((pl.col("tx_log_lag21") + pl.col("tx_log_lag28") + pl.col("_tx_l35") + pl.col("_tx_l42")) * 0.25).cast(pl.Float32).alias("tx_dow_mean4w"),
            ]
        )
        .select(
            [
                "store_nbr",
                "date",
                "store_sales_rmean14_lag16",
                "store_sales_dow_mean4w",
                "tx_log_lag16",
                "tx_log_lag21",
                "tx_log_lag28",
                "tx_rmean14_lag16",
                "tx_rmean28_lag16",
                "tx_dow_mean4w",
            ]
        )
    )

    family_daily = (
        full.group_by(["family", "date"])
        .agg(
            [
                pl.col("sales_grid").is_not_null().any().alias("_has_sales"),
                pl.col("sales_grid").mean().alias("_fam_avg"),
            ]
        )
        .with_columns(
            pl.when(pl.col("_has_sales")).then(pl.col("_fam_avg")).otherwise(None).alias("fam_mean_sales")
        )
        .sort(["family", "date"])
        .with_columns(
            (pl.col("fam_mean_sales").clip(lower_bound=0.0) + 1.0).log().cast(pl.Float32).alias("_fam_log")
        )
        .with_columns(
            [
                pl.col("_fam_log").shift(16).over("family").alias("_fam_s16"),
                pl.col("_fam_log").shift(21).over("family").fill_null(0.0).alias("_fam_l21"),
                pl.col("_fam_log").shift(28).over("family").fill_null(0.0).alias("_fam_l28"),
                pl.col("_fam_log").shift(35).over("family").fill_null(0.0).alias("_fam_l35"),
                pl.col("_fam_log").shift(42).over("family").fill_null(0.0).alias("_fam_l42"),
            ]
        )
        .with_columns(
            [
                pl.col("_fam_s16").rolling_mean(window_size=14, min_samples=1).over("family").fill_null(0.0).cast(pl.Float32).alias("family_sales_rmean14_lag16"),
                ((pl.col("_fam_l21") + pl.col("_fam_l28") + pl.col("_fam_l35") + pl.col("_fam_l42")) * 0.25).cast(pl.Float32).alias("family_sales_dow_mean4w"),
            ]
        )
        .select(["family", "date", "family_sales_rmean14_lag16", "family_sales_dow_mean4w"])
    )

    cluster_fam_daily = (
        full.group_by(["cluster", "family", "date"])
        .agg(
            [
                pl.col("sales_grid").is_not_null().any().alias("_has_sales"),
                pl.col("sales_grid").mean().alias("_cf_avg"),
            ]
        )
        .with_columns(
            pl.when(pl.col("_has_sales")).then(pl.col("_cf_avg")).otherwise(None).alias("cf_mean_sales")
        )
        .sort(["cluster", "family", "date"])
        .with_columns(
            (pl.col("cf_mean_sales").clip(lower_bound=0.0) + 1.0).log().cast(pl.Float32).alias("_cf_log")
        )
        .with_columns(
            [
                pl.col("_cf_log").shift(21).over(["cluster", "family"]).fill_null(0.0).alias("_cf_l21"),
                pl.col("_cf_log").shift(28).over(["cluster", "family"]).fill_null(0.0).alias("_cf_l28"),
                pl.col("_cf_log").shift(35).over(["cluster", "family"]).fill_null(0.0).alias("_cf_l35"),
                pl.col("_cf_log").shift(42).over(["cluster", "family"]).fill_null(0.0).alias("_cf_l42"),
            ]
        )
        .with_columns(
            ((pl.col("_cf_l21") + pl.col("_cf_l28") + pl.col("_cf_l35") + pl.col("_cf_l42")) * 0.25)
            .cast(pl.Float32)
            .alias("cluster_fam_sales_dow_mean4w")
        )
        .select(["cluster", "family", "date", "cluster_fam_sales_dow_mean4w"])
    )

    # 4. Join v0.2 exogenous/domain tables + promo dynamics + hierarchical lags
    oil_feat = build_oil_features(tables["oil"])
    cal_feat = build_payday_and_cyclical_calendar()
    hol_feat = build_store_holiday_features(tables["holidays"], stores)

    origin_dt = date.fromisoformat(TRAIN_START)
    full = (
        full.drop(["_y_shift16", "_z_shift16"])
        .join(store_daily, on=["store_nbr", "date"], how="left")
        .join(family_daily, on=["family", "date"], how="left")
        .join(cluster_fam_daily, on=["cluster", "family", "date"], how="left")
        .join(oil_feat, on="date", how="left")
        .join(cal_feat, on="date", how="left")
        .join(hol_feat, on=["date", "store_nbr"], how="left")
        .with_columns(
            [
                (pl.col("date") - origin_dt).dt.total_days().cast(pl.Int32).alias("time_idx"),
                (pl.col("date") - pl.col("first_open_date")).dt.total_days().clip(lower_bound=0).fill_null(0).cast(pl.Int32).alias("days_since_open"),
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
                pl.col("onpromotion").shift(1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("promo_lag1"),
                pl.col("onpromotion").shift(3).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("promo_lag3"),
                pl.col("onpromotion").shift(7).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("promo_lag7"),
                pl.col("onpromotion").shift(14).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("promo_lag14"),
                pl.col("onpromotion").rolling_mean(window_size=7, min_samples=1).over(grp_sf).cast(pl.Float32).alias("promo_ma7"),
                pl.col("onpromotion").rolling_mean(window_size=14, min_samples=1).over(grp_sf).cast(pl.Float32).alias("promo_ma14"),
                pl.col("onpromotion").rolling_mean(window_size=28, min_samples=1).over(grp_sf).cast(pl.Float32).alias("promo_ma28"),
                pl.col("onpromotion").sum().over(["date", "store_nbr"]).cast(pl.Float32).alias("store_promo_sum"),
                pl.col("onpromotion").mean().over(["date", "family"]).cast(pl.Float32).alias("family_promo_mean"),
                pl.col("onpromotion").mean().over(["date", "cluster", "family"]).cast(pl.Float32).alias("cluster_fam_promo_mean"),
            ]
        )
        .with_columns(
            [
                (pl.col("onpromotion") - pl.col("promo_lag1")).cast(pl.Float32).alias("promo_diff1"),
                ((pl.col("onpromotion") + 1.0) / (pl.col("promo_ma28") + 1.0)).cast(pl.Float32).alias("promo_ratio_ma28"),
                (pl.col("onpromotion") / (pl.col("store_promo_sum") + 1.0)).cast(pl.Float32).alias("promo_share_store"),
                ((pl.col("onpromotion") + 1.0) / (pl.col("family_promo_mean") + 1.0)).cast(pl.Float32).alias("promo_rel_family"),
                # Clean training row flag: post-opening & outside the 15-day acute earthquake panic window
                (
                    (pl.col("date") >= pl.col("first_open_date"))
                    & ~((pl.col("date") >= date(2016, 4, 16)) & (pl.col("date") <= date(2016, 4, 30)))
                )
                .cast(pl.Int8)
                .alias("is_clean_train_row"),
            ]
        )
    )

    # Filter out synthetic Dec-25 helper rows and filter train to >= train_start_filter to save RAM
    start_dt = date.fromisoformat(train_start_filter)
    tr_pl = full.filter((pl.col("row_split") == 0) & (pl.col("date") >= start_dt)).sort("id")
    te_pl = full.filter(pl.col("row_split") == 1).sort("id")

    if te_pl.height != test.height:
        raise RuntimeError(f"Test row count mismatch: {te_pl.height} vs expected {test.height}")

    tr_pd = tr_pl.to_pandas()
    te_pd = te_pl.to_pandas()

    cat_cols = ["family", "city", "state", "type", "store_nbr", "cluster"]
    for col in cat_cols:
        cats = sorted(tr_pd[col].dropna().unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        tr_pd[col] = tr_pd[col].astype(dtype)
        te_pd[col] = te_pd[col].astype(dtype)

    feature_cols = [
        # Base 17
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
        # Macro Oil (13)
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
        # Payday & Cyclical Fourier (11)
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
        # Store-Aware Holidays (11)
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
        # Promotion Elasticity & Spillover (16)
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
        # v0.3 Autoregressive Series Lags & Rolling Stats (28)
        "sales_log_lag16",
        "sales_log_lag17",
        "sales_log_lag18",
        "sales_log_lag20",
        "sales_log_lag21",
        "sales_log_lag28",
        "sales_log_lag35",
        "sales_log_lag42",
        "sales_log_lag56",
        "sales_log_lag364",
        "sales_rmean_7_lag16",
        "sales_rmean_14_lag16",
        "sales_rmean_28_lag16",
        "sales_rmean_56_lag16",
        "sales_rmean_91_lag16",
        "sales_rstd_14_lag16",
        "sales_rstd_28_lag16",
        "sales_rmax_28_lag16",
        "sales_rmin_28_lag16",
        "sales_zero_rate_28_lag16",
        "sales_zero_rate_56_lag16",
        "sales_dow_mean_4w",
        "sales_dow_wmean_4w",
        "sales_dow_std_4w",
        "sales_diff_7_28",
        "sales_diff_28_91",
        "sales_dow_profile",
        "sales_yoy_diff",
        # v0.3 Hierarchical & Store Transactions Lags + Lifecycle (12)
        "store_sales_rmean14_lag16",
        "store_sales_dow_mean4w",
        "family_sales_rmean14_lag16",
        "family_sales_dow_mean4w",
        "cluster_fam_sales_dow_mean4w",
        "tx_log_lag16",
        "tx_log_lag21",
        "tx_log_lag28",
        "tx_rmean14_lag16",
        "tx_rmean28_lag16",
        "tx_dow_mean4w",
        "days_since_open",
    ]
    return tr_pd, te_pd, feature_cols, cat_cols


def get_inactive_zero_series(
    raw_train: pl.DataFrame,
    cutoff_date: date,
    lookback_days: int = 60,
) -> set[tuple[int, str]]:
    """Identify (store_nbr, family) pairs with zero total sales over [cutoff_date - lookback_days + 1, cutoff_date]."""
    start_dt = cutoff_date - timedelta(days=lookback_days - 1)
    inactive = (
        raw_train.filter((pl.col("date") >= start_dt) & (pl.col("date") <= cutoff_date))
        .group_by(["store_nbr", "family"])
        .agg(pl.col("sales").sum().alias("recent_sum"))
        .filter(pl.col("recent_sum") == 0.0)
    )
    return set(
        zip(
            inactive["store_nbr"].cast(pl.Int64).to_list(),
            inactive["family"].cast(pl.Utf8).to_list(),
        )
    )


def apply_zero_postprocessing(
    df_eval: pd.DataFrame,
    preds: np.ndarray,
    inactive_pairs: set[tuple[int, str]],
) -> np.ndarray:
    """Zero out predictions for inactive series when the target day has no active promotion."""
    out = np.clip(np.asarray(preds, dtype=np.float64).copy(), 0.0, None)
    if not inactive_pairs:
        return out
    keys = list(
        zip(
            df_eval["store_nbr"].astype(int).tolist(),
            df_eval["family"].astype(str).tolist(),
        )
    )
    is_inactive = np.fromiter((k in inactive_pairs for k in keys), dtype=bool, count=len(keys))
    no_promo = df_eval["onpromotion"].to_numpy(dtype=np.float32) <= 0.0
    out[is_inactive & no_promo] = 0.0
    return out
