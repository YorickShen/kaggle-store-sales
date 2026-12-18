"""Stage 4 (v0.4): Multi-Horizon Origin-Aligned Feature Engine (L in {2, 7, 14, 16}).

Eliminates the 15-day information gap of fixed lag>=16 models by partitioning the 16-day
forecast horizon into 4 disjoint causal buckets:
  - Bucket h01_02 (horizons 1..2,  min_lag L=2,  weekly same-dow w1=7)
  - Bucket h03_07 (horizons 3..7,  min_lag L=7,  weekly same-dow w1=7)
  - Bucket h08_14 (horizons 8..14, min_lag L=14, weekly same-dow w1=14)
  - Bucket h15_16 (horizons 15..16,min_lag L=16, weekly same-dow w1=21)

In bucket L, every target/transaction shift is strictly >= L, so for any target date
t <= T_0 + L, t - shift <= T_0 (100% bitwise zero future leakage).
"""

from __future__ import annotations

from datetime import date
import math
import pandas as pd
import polars as pl

from src.config import TEST_END, TRAIN_START
from src.features_v02 import (
    build_oil_features,
    build_payday_and_cyclical_calendar,
    build_store_holiday_features,
)
from src.features_v03 import compute_store_open_dates

HORIZON_BUCKETS: tuple[dict[str, int | str], ...] = (
    {"name": "h01_02", "h_min": 1, "h_max": 2, "min_lag": 2},
    {"name": "h03_07", "h_min": 3, "h_max": 7, "min_lag": 7},
    {"name": "h08_14", "h_min": 8, "h_max": 14, "min_lag": 14},
    {"name": "h15_16", "h_min": 15, "h_max": 16, "min_lag": 16},
)


def build_base_exogenous_grid(
    tables: dict[str, pl.DataFrame],
    mask_sales_after: date | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Precompute the complete 1,704-day x 1,782-series grid with all exogenous & promo features."""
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
            pl.lit(0, dtype=pl.Int8).alias("row_split"),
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
            pl.lit(1, dtype=pl.Int8).alias("row_split"),
        ]
    )
    obs = pl.concat([tr_obs, te_obs], how="vertical")

    oil_feat = build_oil_features(tables["oil"])
    cal_feat = build_payday_and_cyclical_calendar()
    hol_feat = build_store_holiday_features(tables["holidays"], stores)
    origin_dt = date.fromisoformat(TRAIN_START)
    grp_sf = ["store_nbr", "family"]

    base = (
        grid.join(obs, on=["store_nbr", "family", "date"], how="left")
        .with_columns(
            [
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
        .join(oil_feat, on="date", how="left")
        .join(cal_feat, on="date", how="left")
        .join(hol_feat, on=["date", "store_nbr"], how="left")
        .sort(["store_nbr", "family", "date"])
        .with_columns(
            [
                (pl.col("sales_grid").clip(lower_bound=0.0) + 1.0).log().cast(pl.Float32).alias("y_log_grid"),
                (pl.col("sales_grid") == 0.0).cast(pl.Float32).alias("is_zero_grid"),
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
                (
                    (pl.col("date") >= pl.col("first_open_date"))
                    & ~((pl.col("date") >= date(2016, 4, 16)) & (pl.col("date") <= date(2016, 4, 30)))
                )
                .cast(pl.Int8)
                .alias("is_clean_train_row"),
            ]
        )
    )
    return base, transactions


def build_bucket_features_from_grid(
    base_grid: pl.DataFrame,
    transactions: pl.DataFrame,
    min_lag: int,
    train_start_filter: str = "2015-08-01",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Derive 112 horizon-specific causal features where every target/tx lag is strictly >= min_lag."""
    L = int(min_lag)
    w1 = int(7 * math.ceil(L / 7.0))
    w2, w3, w4 = w1 + 7, w1 + 14, w1 + 21
    grp_sf = ["store_nbr", "family"]

    full = base_grid.with_columns(
        [
            # Boundary causal lags (>= L)
            pl.col("y_log_grid").shift(L).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_lag_L0"),
            pl.col("y_log_grid").shift(L + 1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_lag_L1"),
            pl.col("y_log_grid").shift(L + 2).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_lag_L2"),
            pl.col("y_log_grid").shift(L + 4).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_lag_L4"),
            # Exact same-weekday weekly lags (>= w1 >= L)
            pl.col("y_log_grid").shift(w1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_dow_lag1"),
            pl.col("y_log_grid").shift(w2).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_dow_lag2"),
            pl.col("y_log_grid").shift(w3).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_dow_lag3"),
            pl.col("y_log_grid").shift(w4).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_dow_lag4"),
            pl.col("y_log_grid").shift(56).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_log_lag56"),
            pl.col("y_log_grid").shift(364).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_log_lag364"),
            # Base shifted series for rolling windows
            pl.col("y_log_grid").shift(L).over(grp_sf).alias("_y_sL"),
            pl.col("is_zero_grid").shift(L).over(grp_sf).alias("_z_sL"),
        ]
    ).with_columns(
        [
            pl.col("_y_sL").rolling_mean(window_size=3, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_3_lagL"),
            pl.col("_y_sL").rolling_mean(window_size=7, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_7_lagL"),
            pl.col("_y_sL").rolling_mean(window_size=14, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_14_lagL"),
            pl.col("_y_sL").rolling_mean(window_size=28, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_28_lagL"),
            pl.col("_y_sL").rolling_mean(window_size=56, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_56_lagL"),
            pl.col("_y_sL").rolling_mean(window_size=91, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmean_91_lagL"),
            pl.col("_y_sL").rolling_std(window_size=14, min_samples=2).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rstd_14_lagL"),
            pl.col("_y_sL").rolling_std(window_size=28, min_samples=2).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rstd_28_lagL"),
            pl.col("_y_sL").rolling_max(window_size=28, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmax_28_lagL"),
            pl.col("_y_sL").rolling_min(window_size=28, min_samples=1).over(grp_sf).fill_null(0.0).cast(pl.Float32).alias("sales_rmin_28_lagL"),
            pl.col("_z_sL").rolling_mean(window_size=14, min_samples=1).over(grp_sf).fill_null(1.0).cast(pl.Float32).alias("sales_zero_rate_14_lagL"),
            pl.col("_z_sL").rolling_mean(window_size=28, min_samples=1).over(grp_sf).fill_null(1.0).cast(pl.Float32).alias("sales_zero_rate_28_lagL"),
            pl.col("_z_sL").rolling_mean(window_size=56, min_samples=1).over(grp_sf).fill_null(1.0).cast(pl.Float32).alias("sales_zero_rate_56_lagL"),
        ]
    ).with_columns(
        [
            (
                (
                    pl.col("sales_dow_lag1")
                    + pl.col("sales_dow_lag2")
                    + pl.col("sales_dow_lag3")
                    + pl.col("sales_dow_lag4")
                )
                * 0.25
            )
            .cast(pl.Float32)
            .alias("sales_dow_mean_4w"),
            (
                0.40 * pl.col("sales_dow_lag1")
                + 0.30 * pl.col("sales_dow_lag2")
                + 0.20 * pl.col("sales_dow_lag3")
                + 0.10 * pl.col("sales_dow_lag4")
            )
            .cast(pl.Float32)
            .alias("sales_dow_wmean_4w"),
        ]
    ).with_columns(
        [
            (
                (
                    (pl.col("sales_dow_lag1") - pl.col("sales_dow_mean_4w")).pow(2)
                    + (pl.col("sales_dow_lag2") - pl.col("sales_dow_mean_4w")).pow(2)
                    + (pl.col("sales_dow_lag3") - pl.col("sales_dow_mean_4w")).pow(2)
                    + (pl.col("sales_dow_lag4") - pl.col("sales_dow_mean_4w")).pow(2)
                )
                * 0.25
            )
            .sqrt()
            .cast(pl.Float32)
            .alias("sales_dow_std_4w"),
            (pl.col("sales_rmean_3_lagL") - pl.col("sales_rmean_14_lagL")).cast(pl.Float32).alias("sales_diff_3_14"),
            (pl.col("sales_rmean_7_lagL") - pl.col("sales_rmean_28_lagL")).cast(pl.Float32).alias("sales_diff_7_28"),
            (pl.col("sales_rmean_28_lagL") - pl.col("sales_rmean_91_lagL")).cast(pl.Float32).alias("sales_diff_28_91"),
            (pl.col("sales_dow_mean_4w") - pl.col("sales_rmean_28_lagL")).cast(pl.Float32).alias("sales_dow_profile"),
            (pl.col("sales_dow_mean_4w") - pl.col("sales_log_lag364")).cast(pl.Float32).alias("sales_yoy_diff"),
        ]
    )

    # Hierarchical lags (Store, Family, Cluster x Family) & Store Transactions lags (>= L and >= w1)
    store_daily = (
        base_grid.group_by(["store_nbr", "date"])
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
                pl.when(pl.col("st_sales").is_null())
                .then(None)
                .otherwise((pl.col("transactions").fill_null(0.0).clip(lower_bound=0.0) + 1.0).log())
                .cast(pl.Float32)
                .alias("_tx_log"),
            ]
        )
        .with_columns(
            [
                pl.col("_st_log").shift(L).over("store_nbr").alias("_st_sL"),
                pl.col("_st_log").shift(w1).over("store_nbr").fill_null(0.0).alias("_st_w1"),
                pl.col("_st_log").shift(w2).over("store_nbr").fill_null(0.0).alias("_st_w2"),
                pl.col("_st_log").shift(w3).over("store_nbr").fill_null(0.0).alias("_st_w3"),
                pl.col("_st_log").shift(w4).over("store_nbr").fill_null(0.0).alias("_st_w4"),
                pl.col("_tx_log").shift(L).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_log_lagL"),
                pl.col("_tx_log").shift(w1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_dow_lag1"),
                pl.col("_tx_log").shift(w2).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_dow_lag2"),
                pl.col("_tx_log").shift(w3).over("store_nbr").fill_null(0.0).alias("_tx_w3"),
                pl.col("_tx_log").shift(w4).over("store_nbr").fill_null(0.0).alias("_tx_w4"),
                pl.col("_tx_log").shift(L).over("store_nbr").alias("_tx_sL"),
            ]
        )
        .with_columns(
            [
                pl.col("_st_sL").rolling_mean(window_size=7, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("store_sales_rmean7_lagL"),
                pl.col("_st_sL").rolling_mean(window_size=14, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("store_sales_rmean14_lagL"),
                ((pl.col("_st_w1") + pl.col("_st_w2") + pl.col("_st_w3") + pl.col("_st_w4")) * 0.25).cast(pl.Float32).alias("store_sales_dow_mean4w"),
                pl.col("_tx_sL").rolling_mean(window_size=7, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_rmean7_lagL"),
                pl.col("_tx_sL").rolling_mean(window_size=14, min_samples=1).over("store_nbr").fill_null(0.0).cast(pl.Float32).alias("tx_rmean14_lagL"),
                ((pl.col("tx_dow_lag1") + pl.col("tx_dow_lag2") + pl.col("_tx_w3") + pl.col("_tx_w4")) * 0.25).cast(pl.Float32).alias("tx_dow_mean4w"),
            ]
        )
        .select(
            [
                "store_nbr",
                "date",
                "store_sales_rmean7_lagL",
                "store_sales_rmean14_lagL",
                "store_sales_dow_mean4w",
                "tx_log_lagL",
                "tx_dow_lag1",
                "tx_dow_lag2",
                "tx_rmean7_lagL",
                "tx_rmean14_lagL",
                "tx_dow_mean4w",
            ]
        )
    )

    family_daily = (
        base_grid.group_by(["family", "date"])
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
                pl.col("_fam_log").shift(L).over("family").alias("_fam_sL"),
                pl.col("_fam_log").shift(w1).over("family").fill_null(0.0).alias("_fam_w1"),
                pl.col("_fam_log").shift(w2).over("family").fill_null(0.0).alias("_fam_w2"),
                pl.col("_fam_log").shift(w3).over("family").fill_null(0.0).alias("_fam_w3"),
                pl.col("_fam_log").shift(w4).over("family").fill_null(0.0).alias("_fam_w4"),
            ]
        )
        .with_columns(
            [
                pl.col("_fam_sL").rolling_mean(window_size=7, min_samples=1).over("family").fill_null(0.0).cast(pl.Float32).alias("family_sales_rmean7_lagL"),
                pl.col("_fam_sL").rolling_mean(window_size=14, min_samples=1).over("family").fill_null(0.0).cast(pl.Float32).alias("family_sales_rmean14_lagL"),
                ((pl.col("_fam_w1") + pl.col("_fam_w2") + pl.col("_fam_w3") + pl.col("_fam_w4")) * 0.25).cast(pl.Float32).alias("family_sales_dow_mean4w"),
            ]
        )
        .select(
            [
                "family",
                "date",
                "family_sales_rmean7_lagL",
                "family_sales_rmean14_lagL",
                "family_sales_dow_mean4w",
            ]
        )
    )

    cluster_fam_daily = (
        base_grid.group_by(["cluster", "family", "date"])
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
                pl.col("_cf_log").shift(w1).over(["cluster", "family"]).fill_null(0.0).alias("_cf_w1"),
                pl.col("_cf_log").shift(w2).over(["cluster", "family"]).fill_null(0.0).alias("_cf_w2"),
                pl.col("_cf_log").shift(w3).over(["cluster", "family"]).fill_null(0.0).alias("_cf_w3"),
                pl.col("_cf_log").shift(w4).over(["cluster", "family"]).fill_null(0.0).alias("_cf_w4"),
            ]
        )
        .with_columns(
            ((pl.col("_cf_w1") + pl.col("_cf_w2") + pl.col("_cf_w3") + pl.col("_cf_w4")) * 0.25)
            .cast(pl.Float32)
            .alias("cluster_fam_sales_dow_mean4w")
        )
        .select(["cluster", "family", "date", "cluster_fam_sales_dow_mean4w"])
    )

    full = (
        full.drop(["_y_sL", "_z_sL"])
        .join(store_daily, on=["store_nbr", "date"], how="left")
        .join(family_daily, on=["family", "date"], how="left")
        .join(cluster_fam_daily, on=["cluster", "family", "date"], how="left")
    )

    start_dt = date.fromisoformat(train_start_filter)
    tr_pl = full.filter((pl.col("row_split") == 0) & (pl.col("date") >= start_dt)).sort("id")
    te_pl = full.filter(pl.col("row_split") == 1).sort("id")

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
        # Horizon-Specific Autoregressive Lags >= L (30)
        "sales_lag_L0",
        "sales_lag_L1",
        "sales_lag_L2",
        "sales_lag_L4",
        "sales_dow_lag1",
        "sales_dow_lag2",
        "sales_dow_lag3",
        "sales_dow_lag4",
        "sales_log_lag56",
        "sales_log_lag364",
        "sales_rmean_3_lagL",
        "sales_rmean_7_lagL",
        "sales_rmean_14_lagL",
        "sales_rmean_28_lagL",
        "sales_rmean_56_lagL",
        "sales_rmean_91_lagL",
        "sales_rstd_14_lagL",
        "sales_rstd_28_lagL",
        "sales_rmax_28_lagL",
        "sales_rmin_28_lagL",
        "sales_zero_rate_14_lagL",
        "sales_zero_rate_28_lagL",
        "sales_zero_rate_56_lagL",
        "sales_dow_mean_4w",
        "sales_dow_wmean_4w",
        "sales_dow_std_4w",
        "sales_diff_3_14",
        "sales_diff_7_28",
        "sales_diff_28_91",
        "sales_dow_profile",
        "sales_yoy_diff",
        # Hierarchical & Transactions Lags >= L + Lifecycle (13)
        "store_sales_rmean7_lagL",
        "store_sales_rmean14_lagL",
        "store_sales_dow_mean4w",
        "family_sales_rmean7_lagL",
        "family_sales_rmean14_lagL",
        "family_sales_dow_mean4w",
        "cluster_fam_sales_dow_mean4w",
        "tx_log_lagL",
        "tx_dow_lag1",
        "tx_dow_lag2",
        "tx_rmean7_lagL",
        "tx_rmean14_lagL",
        "tx_dow_mean4w",
        "days_since_open",
    ]
    return tr_pd, te_pd, feature_cols, cat_cols
