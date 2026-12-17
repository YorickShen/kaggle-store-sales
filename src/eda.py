"""Stage 2: Deep Exploratory Data Analysis & Data Diagnosis for Store Sales.

Generates quantitative diagnostics, 6 high-resolution (300 DPI) figures,
a structured JSON summary (`reports/eda_summary.json`), and a Markdown
diagnostic report (`reports/eda_report.md`).
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DATA_RAW_DIR,
    EARTHQUAKE_DATE,
    FIGURES_DIR,
    HORIZON,
    REPORTS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_END,
    TRAIN_START,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"


def _to_builtin(obj: Any) -> Any:
    """Recursively convert numpy/polars/date scalars into JSON-safe Python objects."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return round(val, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (date, pd.Timestamp)):
        return obj.strftime("%Y-%m-%d")
    return obj


def audit_schema_and_calendar(
    train: pl.DataFrame,
    test: pl.DataFrame,
    stores: pl.DataFrame,
    oil: pl.DataFrame,
    holidays: pl.DataFrame,
    transactions: pl.DataFrame,
    sample_sub: pl.DataFrame,
) -> dict[str, Any]:
    """Audit file shapes, null counts, timeline gaps, and promotion completeness."""
    tables = {
        "train": train,
        "test": test,
        "stores": stores,
        "oil": oil,
        "holidays_events": holidays,
        "transactions": transactions,
        "sample_submission": sample_sub,
    }
    schemas: dict[str, Any] = {}
    for name, df in tables.items():
        nulls = {col: int(df[col].null_count()) for col in df.columns}
        schemas[name] = {
            "rows": int(df.height),
            "cols": int(df.width),
            "columns": list(df.columns),
            "null_counts": nulls,
        }

    train_min = train["date"].min()
    train_max = train["date"].max()
    test_min = test["date"].min()
    test_max = test["date"].max()

    # Check calendar completeness in train
    train_dates_set = set(train["date"].unique().to_list())
    full_train_dates = []
    cur = date.fromisoformat(TRAIN_START)
    end = date.fromisoformat(TRAIN_END)
    while cur <= end:
        full_train_dates.append(cur)
        cur += timedelta(days=1)
    missing_train_dates = sorted(
        d.isoformat() for d in full_train_dates if d not in train_dates_set
    )

    # Check negative sales & zero sales ratio
    neg_sales_rows = int(train.filter(pl.col("sales") < 0).height)
    zero_sales_rows = int(train.filter(pl.col("sales") == 0).height)
    n_stores = int(train["store_nbr"].n_unique())
    n_families = int(train["family"].n_unique())

    # Onpromotion completeness by year (train + test)
    promo_train_by_year = (
        train.with_columns(pl.col("date").dt.year().alias("year"))
        .group_by("year")
        .agg(
            pl.len().alias("rows"),
            (pl.col("onpromotion") > 0).mean().alias("promo_positive_rate"),
            pl.col("onpromotion").mean().alias("promo_mean"),
            pl.col("onpromotion").max().alias("promo_max"),
        )
        .sort("year")
        .to_pandas()
    )
    promo_train_by_year["split"] = promo_train_by_year["year"].astype(str)

    promo_test = (
        test.select(
            pl.lit(2017).alias("year"),
            pl.len().alias("rows"),
            (pl.col("onpromotion") > 0).mean().alias("promo_positive_rate"),
            pl.col("onpromotion").mean().alias("promo_mean"),
            pl.col("onpromotion").max().alias("promo_max"),
        )
        .to_pandas()
    )
    promo_test["split"] = "2017_test"
    promo_df = pd.concat([promo_train_by_year, promo_test], ignore_index=True)

    return {
        "schemas": schemas,
        "train_date_min": train_min.isoformat(),
        "train_date_max": train_max.isoformat(),
        "test_date_min": test_min.isoformat(),
        "test_date_max": test_max.isoformat(),
        "test_days": int(test["date"].n_unique()),
        "n_stores": n_stores,
        "n_families": n_families,
        "n_series": n_stores * n_families,
        "missing_train_dates": missing_train_dates,
        "negative_sales_rows": neg_sales_rows,
        "zero_sales_rows": zero_sales_rows,
        "zero_sales_ratio": zero_sales_rows / train.height,
        "promo_by_split": promo_df.to_dict(orient="records"),
    }


def diagnose_openings_and_zero_series(
    train: pl.DataFrame, test: pl.DataFrame, stores: pl.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, int]]:
    """Detect mid-period store openings and classify all 1,782 series by zero-sales activity."""
    train_start_dt = date.fromisoformat(TRAIN_START)
    train_end_dt = date.fromisoformat(TRAIN_END)

    # First positive-sales date per store
    store_first_pos = (
        train.filter(pl.col("sales") > 0)
        .group_by("store_nbr")
        .agg(pl.col("date").min().alias("first_positive_date"))
        .join(stores, on="store_nbr", how="left")
        .sort(["first_positive_date", "store_nbr"])
        .to_pandas()
    )
    store_first_pos["first_positive_date_dt"] = pd.to_datetime(
        store_first_pos["first_positive_date"]
    )
    store_first_pos["leading_zero_days"] = (
        store_first_pos["first_positive_date_dt"] - pd.Timestamp(train_start_dt)
    ).dt.days
    late_openers = store_first_pos[store_first_pos["leading_zero_days"] > 1].copy()

    # Classify all 1,782 (store_nbr, family) series
    d_2017 = date(2017, 1, 1)
    d_90 = train_end_dt - timedelta(days=89)
    d_60 = train_end_dt - timedelta(days=59)
    d_30 = train_end_dt - timedelta(days=29)

    series_stats = (
        train.group_by(["store_nbr", "family"])
        .agg(
            pl.col("sales").sum().alias("sum_all"),
            pl.col("sales").filter(pl.col("date") >= d_2017).sum().alias("sum_2017"),
            pl.col("sales").filter(pl.col("date") >= d_90).sum().alias("sum_90d"),
            pl.col("sales").filter(pl.col("date") >= d_60).sum().alias("sum_60d"),
            pl.col("sales").filter(pl.col("date") >= d_30).sum().alias("sum_30d"),
        )
        .join(
            test.group_by(["store_nbr", "family"]).agg(
                pl.col("onpromotion").sum().alias("test_promo_sum")
            ),
            on=["store_nbr", "family"],
            how="left",
        )
        .to_pandas()
    )

    total_series = len(series_stats)
    always_zero = int((series_stats["sum_all"] == 0).sum())
    zero_2017 = int((series_stats["sum_2017"] == 0).sum())
    zero_90d = int((series_stats["sum_90d"] == 0).sum())
    zero_60d = int((series_stats["sum_60d"] == 0).sum())
    zero_30d = int((series_stats["sum_30d"] == 0).sum())

    zero_all_no_promo = int(
        ((series_stats["sum_all"] == 0) & (series_stats["test_promo_sum"] == 0)).sum()
    )
    zero_2017_no_promo = int(
        ((series_stats["sum_2017"] == 0) & (series_stats["test_promo_sum"] == 0)).sum()
    )
    zero_60d_no_promo = int(
        ((series_stats["sum_60d"] == 0) & (series_stats["test_promo_sum"] == 0)).sum()
    )
    zero_30d_no_promo = int(
        ((series_stats["sum_30d"] == 0) & (series_stats["test_promo_sum"] == 0)).sum()
    )

    counts = {
        "total_series": total_series,
        "active_last_30d": total_series - zero_30d,
        "zero_last_30d": zero_30d,
        "zero_last_60d": zero_60d,
        "zero_last_90d": zero_90d,
        "zero_in_2017": zero_2017,
        "always_zero": always_zero,
        "zero_all_and_test_promo_0": zero_all_no_promo,
        "zero_2017_and_test_promo_0": zero_2017_no_promo,
        "zero_60d_and_test_promo_0": zero_60d_no_promo,
        "zero_30d_and_test_promo_0": zero_30d_no_promo,
    }

    late_openers_records = (
        late_openers.assign(
            first_positive_date=late_openers["first_positive_date_dt"].dt.strftime("%Y-%m-%d")
        )[["store_nbr", "city", "state", "type", "cluster", "first_positive_date", "leading_zero_days"]]
        .to_dict(orient="records")
    )

    summary = {
        "late_opening_store_count": int(len(late_openers_records)),
        "late_opening_stores": late_openers_records,
        "series_zero_classification": counts,
    }
    return summary, late_openers, counts


def analyze_earthquake_shock(
    train: pl.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Quantify sales surge and recovery dynamics after the 2016-04-16 M7.8 earthquake."""
    pre_start, pre_end = date(2016, 4, 1), date(2016, 4, 15)
    post_start, post_end = date(2016, 4, 16), date(2016, 4, 30)
    yoy_start, yoy_end = date(2015, 4, 16), date(2015, 4, 30)
    win_start, win_end = date(2016, 4, 1), date(2016, 5, 31)

    daily = (
        train.filter((pl.col("date") >= date(2015, 4, 1)) & (pl.col("date") <= win_end))
        .group_by("date")
        .agg(pl.col("sales").sum().alias("total_sales"))
        .sort("date")
        .to_pandas()
    )
    daily["date_dt"] = pd.to_datetime(daily["date"])

    pre_mean = float(
        daily[(daily["date_dt"] >= pd.Timestamp(pre_start)) & (daily["date_dt"] <= pd.Timestamp(pre_end))][
            "total_sales"
        ].mean()
    )
    post_mean = float(
        daily[(daily["date_dt"] >= pd.Timestamp(post_start)) & (daily["date_dt"] <= pd.Timestamp(post_end))][
            "total_sales"
        ].mean()
    )
    yoy_mean = float(
        daily[(daily["date_dt"] >= pd.Timestamp(yoy_start)) & (daily["date_dt"] <= pd.Timestamp(yoy_end))][
            "total_sales"
        ].mean()
    )

    apr_may = daily[daily["date_dt"] >= pd.Timestamp(win_start)].copy()
    apr_may["lift_vs_pre_pct"] = (apr_may["total_sales"] / pre_mean - 1.0) * 100.0
    apr_may["ma7_sales"] = apr_may["total_sales"].rolling(7, min_periods=1).mean()
    apr_may["ma7_lift_pct"] = (apr_may["ma7_sales"] / pre_mean - 1.0) * 100.0

    post_window = apr_may[apr_may["date_dt"] >= pd.Timestamp(post_start)]
    peak_idx = post_window["total_sales"].idxmax()
    peak_row = post_window.loc[peak_idx]

    # Recovery: first date after peak where 7-day MA drops within +5% of pre-quake 15d mean
    after_peak = apr_may[apr_may["date_dt"] > peak_row["date_dt"]]
    recovered = after_peak[after_peak["ma7_lift_pct"] <= 5.0]
    recovery_date = (
        recovered.iloc[0]["date_dt"].strftime("%Y-%m-%d") if len(recovered) > 0 else "Beyond 2016-05-31"
    )
    recovery_days = (
        int((recovered.iloc[0]["date_dt"] - pd.Timestamp(post_start)).days)
        if len(recovered) > 0
        else None
    )

    # Per-family lift (2016-04-16..30 vs 2016-04-01..15)
    fam_pre = (
        train.filter((pl.col("date") >= pre_start) & (pl.col("date") <= pre_end))
        .group_by("family")
        .agg(pl.col("sales").mean().alias("pre_mean"))
    )
    fam_post = (
        train.filter((pl.col("date") >= post_start) & (pl.col("date") <= post_end))
        .group_by("family")
        .agg(pl.col("sales").mean().alias("post_mean"))
    )
    fam_yoy = (
        train.filter((pl.col("date") >= yoy_start) & (pl.col("date") <= yoy_end))
        .group_by("family")
        .agg(pl.col("sales").mean().alias("yoy_mean"))
    )
    fam_comp = (
        fam_pre.join(fam_post, on="family", how="inner")
        .join(fam_yoy, on="family", how="inner")
        .to_pandas()
    )
    fam_comp = fam_comp[fam_comp["pre_mean"] > 1e-6].copy()
    fam_comp["lift_vs_pre_pct"] = (fam_comp["post_mean"] / fam_comp["pre_mean"] - 1.0) * 100.0
    fam_comp["lift_vs_yoy_pct"] = (fam_comp["post_mean"] / fam_comp["yoy_mean"].clip(lower=1e-6) - 1.0) * 100.0
    fam_comp = fam_comp.sort_values("lift_vs_pre_pct", ascending=False).reset_index(drop=True)

    summary = {
        "earthquake_date": EARTHQUAKE_DATE,
        "pre_15d_daily_total_mean": pre_mean,
        "post_15d_daily_total_mean": post_mean,
        "yoy_2015_15d_daily_total_mean": yoy_mean,
        "overall_lift_vs_pre_15d_pct": (post_mean / pre_mean - 1.0) * 100.0,
        "overall_lift_vs_yoy_pct": (post_mean / yoy_mean - 1.0) * 100.0,
        "peak_date": peak_row["date_dt"].strftime("%Y-%m-%d"),
        "peak_daily_sales": float(peak_row["total_sales"]),
        "peak_lift_vs_pre_15d_pct": float(peak_row["lift_vs_pre_pct"]),
        "ma7_recovery_within_5pct_date": recovery_date,
        "ma7_recovery_days_since_quake": recovery_days,
        "top_12_impacted_families": fam_comp.head(12).to_dict(orient="records"),
    }
    return summary, fam_comp, apr_may


def analyze_calendar_and_payday(
    train: pl.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Analyze day-of-week, payday (15th & month-end), monthly seasonality, and YoY growth."""
    daily_all = (
        train.group_by("date")
        .agg(
            pl.col("sales").sum().alias("total_sales"),
            pl.col("sales").mean().alias("mean_row_sales"),
            pl.col("store_nbr").filter(pl.col("sales") > 0).n_unique().alias("active_stores"),
        )
        .sort("date")
        .to_pandas()
    )
    daily_all["date_dt"] = pd.to_datetime(daily_all["date"])
    daily_all["year"] = daily_all["date_dt"].dt.year
    daily_all["month"] = daily_all["date_dt"].dt.month
    daily_all["day"] = daily_all["date_dt"].dt.day
    daily_all["dow"] = daily_all["date_dt"].dt.day_of_week  # 0=Mon..6=Sun
    daily_all["is_month_end"] = daily_all["date_dt"].dt.is_month_end

    # YoY summary (2013-2017)
    yoy_df = (
        daily_all.groupby("year", as_index=False)
        .agg(
            days=("date_dt", "count"),
            mean_daily_total_sales=("total_sales", "mean"),
            mean_row_sales=("mean_row_sales", "mean"),
            max_active_stores=("active_stores", "max"),
        )
        .sort_values("year")
    )
    yoy_df["yoy_daily_growth_pct"] = yoy_df["mean_daily_total_sales"].pct_change() * 100.0

    # Use 2015-2017 excluding earthquake fortnight (2016-04-16..30) for clean calendar/payday signals
    clean_mask = (daily_all["date_dt"] >= pd.Timestamp("2015-01-01")) & ~(
        (daily_all["date_dt"] >= pd.Timestamp("2016-04-16"))
        & (daily_all["date_dt"] <= pd.Timestamp("2016-04-30"))
    )
    daily_clean = daily_all[clean_mask].copy()

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_df = (
        daily_clean.groupby("dow", as_index=False)["total_sales"]
        .mean()
        .sort_values("dow")
    )
    dow_df["dow_name"] = dow_df["dow"].map(lambda i: dow_names[int(i)])
    dow_overall = float(daily_clean["total_sales"].mean())
    dow_df["index_vs_mean"] = dow_df["total_sales"] / dow_overall

    # Day of month & payday classification
    dom_df = (
        daily_clean.groupby("day", as_index=False)["total_sales"]
        .mean()
        .sort_values("day")
    )
    dom_df["index_vs_mean"] = dom_df["total_sales"] / dow_overall

    def _payday_bucket(row: pd.Series) -> str:
        if bool(row["is_month_end"]):
            return "Month End"
        d = int(row["day"])
        if d == 15:
            return "Day 15 (Payday)"
        if d in (1, 16):
            return "Post-Payday (1st/16th)"
        return "Non-Payday"

    daily_clean["payday_group"] = daily_clean.apply(_payday_bucket, axis=1)
    payday_stats = (
        daily_clean.groupby("payday_group", as_index=False)
        .agg(days=("date_dt", "count"), mean_daily_total_sales=("total_sales", "mean"))
    )
    non_payday_mean = float(
        payday_stats.loc[payday_stats["payday_group"] == "Non-Payday", "mean_daily_total_sales"].iloc[0]
    )
    payday_stats["lift_vs_non_payday_pct"] = (
        payday_stats["mean_daily_total_sales"] / non_payday_mean - 1.0
    ) * 100.0

    # Monthly seasonality (2015-2017 clean)
    monthly_df = (
        daily_clean.groupby("month", as_index=False)["total_sales"]
        .mean()
        .sort_values("month")
    )
    monthly_df["index_vs_mean"] = monthly_df["total_sales"] / dow_overall

    summary = {
        "calendar_clean_window": "2015-01-01 to 2017-08-15 (excluding 2016-04-16..2016-04-30)",
        "yoy_sales": yoy_df.to_dict(orient="records"),
        "day_of_week": dow_df.to_dict(orient="records"),
        "payday_comparison": payday_stats.to_dict(orient="records"),
        "monthly_seasonality": monthly_df.to_dict(orient="records"),
    }
    return summary, daily_all, dow_df, dom_df, yoy_df


def audit_holidays(
    train: pl.DataFrame, stores: pl.DataFrame, holidays: pl.DataFrame
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Audit duplicate dates and transferred holidays; compute store-aware holiday uplift."""
    hol_pd = holidays.to_pandas()
    hol_pd["date_dt"] = pd.to_datetime(hol_pd["date"])

    total_hol_rows = int(len(hol_pd))
    unique_hol_dates = int(hol_pd["date_dt"].nunique())
    date_counts = hol_pd["date_dt"].value_counts()
    dup_dates_all = int((date_counts > 1).sum())

    in_range = hol_pd[
        (hol_pd["date_dt"] >= pd.Timestamp(TRAIN_START))
        & (hol_pd["date_dt"] <= pd.Timestamp(TEST_END))
    ]
    dup_dates_in_range = int((in_range["date_dt"].value_counts() > 1).sum())
    transferred_count = int(hol_pd["transferred"].sum())
    in_test_range = in_range[in_range["date_dt"] >= pd.Timestamp(TEST_START)]

    # Build store-level daily sales in 2015-01-01 .. 2017-08-15
    store_daily = (
        train.filter(pl.col("date") >= date(2015, 1, 1))
        .group_by(["date", "store_nbr"])
        .agg(pl.col("sales").sum().alias("store_sales"))
        .join(stores.select(["store_nbr", "city", "state"]), on="store_nbr", how="left")
        .to_pandas()
    )
    store_daily["date_dt"] = pd.to_datetime(store_daily["date"])

    # Build store-aware holiday lookup without duplicating rows
    hol_clean = hol_pd[
        (hol_pd["date_dt"] >= pd.Timestamp("2015-01-01"))
        & (hol_pd["date_dt"] <= pd.Timestamp(TRAIN_END))
    ].copy()

    def _classify_hol_row(r: pd.Series) -> str:
        if bool(r["transferred"]):
            return "Transferred Original (Workday)"
        t = str(r["type"])
        if t == "Holiday":
            return "Holiday (Active)"
        if t in ("Transfer", "Bridge", "Additional", "Work Day", "Event"):
            return t
        return t

    hol_clean["clean_cat"] = hol_clean.apply(_classify_hol_row, axis=1)

    priority_order = [
        "Transfer",
        "Bridge",
        "Additional",
        "Holiday (Active)",
        "Work Day",
        "Event",
        "Transferred Original (Workday)",
    ]
    priority_rank = {k: i for i, k in enumerate(priority_order)}

    # Expand holidays to matching (date_dt, store_nbr) pairs
    stores_pd = stores.select(["store_nbr", "city", "state"]).to_pandas()
    matched_records: list[tuple[pd.Timestamp, int, int, str]] = []
    for _, r in hol_clean.iterrows():
        loc = str(r["locale"])
        loc_name = str(r["locale_name"])
        cat = str(r["clean_cat"])
        rk = priority_rank.get(cat, 99)
        dt_val = r["date_dt"]
        if loc == "National":
            target_stores = stores_pd["store_nbr"].tolist()
        elif loc == "Regional":
            target_stores = stores_pd.loc[stores_pd["state"] == loc_name, "store_nbr"].tolist()
        else:  # Local
            target_stores = stores_pd.loc[stores_pd["city"] == loc_name, "store_nbr"].tolist()
        for sn in target_stores:
            matched_records.append((dt_val, int(sn), rk, cat))

    if matched_records:
        hol_map = (
            pd.DataFrame(matched_records, columns=["date_dt", "store_nbr", "rank", "holiday_cat"])
            .sort_values("rank")
            .drop_duplicates(subset=["date_dt", "store_nbr"], keep="first")
        )
        merged = store_daily.merge(
            hol_map[["date_dt", "store_nbr", "holiday_cat"]],
            on=["date_dt", "store_nbr"],
            how="left",
        )
    else:
        merged = store_daily.copy()
        merged["holiday_cat"] = np.nan

    merged["holiday_cat"] = merged["holiday_cat"].fillna("Normal Day")

    cat_df = (
        merged.groupby("holiday_cat", as_index=False)
        .agg(
            store_days=("store_sales", "count"),
            mean_store_sales=("store_sales", "mean"),
        )
    )
    normal_mean = float(
        cat_df.loc[cat_df["holiday_cat"] == "Normal Day", "mean_store_sales"].iloc[0]
    )
    cat_df["lift_vs_normal_pct"] = (cat_df["mean_store_sales"] / normal_mean - 1.0) * 100.0
    cat_df = cat_df.sort_values("lift_vs_normal_pct", ascending=False).reset_index(drop=True)

    summary = {
        "total_rows": total_hol_rows,
        "unique_dates": unique_hol_dates,
        "duplicate_dates_all": dup_dates_all,
        "duplicate_dates_in_train_test_range": dup_dates_in_range,
        "transferred_flag_rows": transferred_count,
        "type_counts": {str(k): int(v) for k, v in hol_pd["type"].value_counts().items()},
        "locale_counts": {str(k): int(v) for k, v in hol_pd["locale"].value_counts().items()},
        "holidays_during_test_window": [
            {
                "date": r["date_dt"].strftime("%Y-%m-%d"),
                "type": str(r["type"]),
                "locale": str(r["locale"]),
                "locale_name": str(r["locale_name"]),
                "description": str(r["description"]),
                "transferred": bool(r["transferred"]),
            }
            for _, r in in_test_range.iterrows()
        ],
        "store_aware_uplift_2015_2017": cat_df.to_dict(orient="records"),
    }
    return summary, cat_df


def analyze_oil_and_transactions(
    train: pl.DataFrame,
    oil: pl.DataFrame,
    transactions: pl.DataFrame,
    daily_all: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit macro oil missingness & lag correlations, plus transactions coverage & correlation."""
    oil_pd = oil.to_pandas()
    oil_pd["date_dt"] = pd.to_datetime(oil_pd["date"])
    oil_raw_nulls = int(oil_pd["dcoilwtico"].isna().sum())

    full_idx = pd.date_range(TRAIN_START, TEST_END, freq="D")
    oil_cal = (
        pd.DataFrame({"date_dt": full_idx})
        .merge(oil_pd[["date_dt", "dcoilwtico"]], on="date_dt", how="left")
        .sort_values("date_dt")
        .reset_index(drop=True)
    )
    missing_oil_calendar_days = int(oil_cal["dcoilwtico"].isna().sum())
    test_oil_missing = int(
        oil_cal[oil_cal["date_dt"] >= pd.Timestamp(TEST_START)]["dcoilwtico"].isna().sum()
    )

    # Causal fill: forward fill; backfill only leading 2013-01-01
    oil_cal["oil_filled"] = oil_cal["dcoilwtico"].ffill().bfill()
    oil_cal["oil_pct_30d"] = oil_cal["oil_filled"].pct_change(30) * 100.0

    # Align with daily log1p(total_sales)
    sales_oil = (
        daily_all[["date_dt", "total_sales"]]
        .merge(oil_cal[["date_dt", "oil_filled", "oil_pct_30d"]], on="date_dt", how="left")
        .sort_values("date_dt")
        .reset_index(drop=True)
    )
    sales_oil["log_total_sales"] = np.log1p(sales_oil["total_sales"])

    lags = [0, 7, 14, 30, 60, 90]
    lag_corrs = []
    for lag in lags:
        level_s = sales_oil["oil_filled"].shift(lag)
        chg_s = sales_oil["oil_pct_30d"].shift(lag)
        valid_lvl = level_s.notna()
        valid_chg = chg_s.notna()
        lag_corrs.append(
            {
                "lag_days": lag,
                "corr_oil_level_vs_log_sales": float(
                    sales_oil.loc[valid_lvl, "log_total_sales"].corr(level_s[valid_lvl])
                ),
                "corr_oil_30d_pct_vs_log_sales": float(
                    sales_oil.loc[valid_chg, "log_total_sales"].corr(chg_s[valid_chg])
                ),
            }
        )
    lag_df = pd.DataFrame(lag_corrs)

    # Per-family contemporaneous correlation with oil_filled (on log1p daily family sales)
    fam_daily = (
        train.group_by(["date", "family"])
        .agg(pl.col("sales").sum().alias("fam_sales"))
        .to_pandas()
    )
    fam_daily["date_dt"] = pd.to_datetime(fam_daily["date"])
    fam_daily = fam_daily.merge(oil_cal[["date_dt", "oil_filled"]], on="date_dt", how="left")
    fam_daily["log_fam_sales"] = np.log1p(fam_daily["fam_sales"])
    fam_oil_corrs = (
        fam_daily.groupby("family", as_index=False)
        .apply(
            lambda g: pd.Series(
                {"corr_with_oil": float(g["log_fam_sales"].corr(g["oil_filled"]))}
            ),
            include_groups=False,
        )
        .dropna()
        .sort_values("corr_with_oil")
    )

    # Transactions audit
    tx_pd = transactions.to_pandas()
    tx_pd["date_dt"] = pd.to_datetime(tx_pd["date"])

    store_sales_daily = (
        train.group_by(["date", "store_nbr"])
        .agg(pl.col("sales").sum().alias("store_sales"))
        .to_pandas()
    )
    store_sales_daily["date_dt"] = pd.to_datetime(store_sales_daily["date"])
    tx_merged = store_sales_daily.merge(
        tx_pd[["date_dt", "store_nbr", "transactions"]],
        on=["date_dt", "store_nbr"],
        how="left",
    )
    tx_active = tx_merged[tx_merged["store_sales"] > 0].copy()
    tx_missing_on_active = int(tx_active["transactions"].isna().sum())
    tx_valid = tx_merged.dropna(subset=["transactions"]).copy()
    tx_valid["log_store_sales"] = np.log1p(tx_valid["store_sales"])

    pearson_tx_sales = float(tx_valid["transactions"].corr(tx_valid["store_sales"]))
    spearman_tx_sales = float(
        tx_valid["transactions"].corr(tx_valid["store_sales"], method="spearman")
    )
    pearson_tx_log_sales = float(
        np.log1p(tx_valid["transactions"]).corr(tx_valid["log_store_sales"])
    )

    summary = {
        "oil_rows": int(len(oil_pd)),
        "oil_date_min": oil_pd["date_dt"].min().strftime("%Y-%m-%d"),
        "oil_date_max": oil_pd["date_dt"].max().strftime("%Y-%m-%d"),
        "oil_raw_null_values": oil_raw_nulls,
        "oil_total_calendar_days_2013_2017": int(len(oil_cal)),
        "oil_missing_calendar_days": missing_oil_calendar_days,
        "oil_test_window_missing_days": test_oil_missing,
        "oil_min_price": float(oil_cal["oil_filled"].min()),
        "oil_max_price": float(oil_cal["oil_filled"].max()),
        "oil_lag_correlations": lag_corrs,
        "most_negatively_oil_correlated_families": fam_oil_corrs.head(5).to_dict(
            orient="records"
        ),
        "most_positively_oil_correlated_families": fam_oil_corrs.tail(5)
        .iloc[::-1]
        .to_dict(orient="records"),
        "transactions_rows": int(len(tx_pd)),
        "transactions_date_min": tx_pd["date_dt"].min().strftime("%Y-%m-%d"),
        "transactions_date_max": tx_pd["date_dt"].max().strftime("%Y-%m-%d"),
        "transactions_missing_on_active_store_days": tx_missing_on_active,
        "transactions_vs_sales_pearson": pearson_tx_sales,
        "transactions_vs_sales_spearman": spearman_tx_sales,
        "log_transactions_vs_log_sales_pearson": pearson_tx_log_sales,
    }
    return summary, oil_cal, lag_df, tx_valid, sales_oil


def generate_figures(
    schema_info: dict[str, Any],
    daily_all: pd.DataFrame,
    oil_cal: pd.DataFrame,
    fam_comp: pd.DataFrame,
    apr_may: pd.DataFrame,
    dow_df: pd.DataFrame,
    dom_df: pd.DataFrame,
    yoy_df: pd.DataFrame,
    late_openers: pd.DataFrame,
    zero_counts: dict[str, int],
    hol_cat_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    tx_valid: pd.DataFrame,
) -> list[str]:
    """Create and save all 6 high-resolution EDA figures in FIGURES_DIR."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # 1. Total daily sales (7d MA) vs WTI Oil Price
    fig, ax1 = plt.subplots(figsize=(12, 5.2))
    df1 = daily_all[["date_dt", "total_sales"]].merge(
        oil_cal[["date_dt", "oil_filled"]], on="date_dt", how="left"
    )
    df1["sales_ma7"] = df1["total_sales"].rolling(7, min_periods=1).mean() / 1e3
    ax1.plot(df1["date_dt"], df1["sales_ma7"], color="#1d4ed8", linewidth=1.6, label="Total Daily Sales (7d MA, thousands)")
    ax1.set_ylabel("Total Sales (Thousands of Units)", color="#1d4ed8", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1d4ed8")
    ax1.axvline(pd.Timestamp(EARTHQUAKE_DATE), color="#dc2626", linestyle="--", linewidth=1.3, label="2016-04-16 M7.8 Earthquake")

    ax2 = ax1.twinx()
    ax2.plot(df1["date_dt"], df1["oil_filled"], color="#d97706", alpha=0.85, linewidth=1.4, label="WTI Oil Price (USD/bbl)")
    ax2.set_ylabel("WTI Crude Oil Price (USD/bbl)", color="#d97706", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#d97706")
    ax2.grid(False)

    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.set_title("Corporacion Favorita Daily Sales (7d MA) vs. WTI Crude Oil Price (2013–2017)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    fig.tight_layout()
    p1 = FIGURES_DIR / "01_total_sales_and_oil.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Earthquake shock by family & Apr-May recovery timeline
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    top12 = fam_comp.head(12).iloc[::-1]
    colors_eq = ["#dc2626" if v > 50 else "#f97316" for v in top12["lift_vs_pre_pct"]]
    ax1.barh(top12["family"], top12["lift_vs_pre_pct"], color=colors_eq)
    ax1.set_xlabel("Sales Lift (%) vs. Pre-Quake Baseline (Apr 1–15, 2016)")
    ax1.set_title("Top-12 Earthquake-Impacted Families (Apr 16–30, 2016)")
    for idx, val in enumerate(top12["lift_vs_pre_pct"]):
        ax1.text(val + 1.5, idx, f"+{val:.1f}%", va="center", fontsize=8.5)
    ax1.set_xlim(0, top12["lift_vs_pre_pct"].max() * 1.18)

    ax2.plot(apr_may["date_dt"], apr_may["total_sales"] / 1e3, color="#2563eb", alpha=0.55, linewidth=1.3, label="Daily Sales (k)")
    ax2.plot(apr_may["date_dt"], apr_may["ma7_sales"] / 1e3, color="#1e3a8a", linewidth=2.0, label="7-Day MA (k)")
    pre_k = apr_may[apr_may["date_dt"] <= pd.Timestamp("2016-04-15")]["total_sales"].mean() / 1e3
    ax2.axhline(pre_k, color="#16a34a", linestyle="--", linewidth=1.3, label=f"Pre-Quake 15d Mean ({pre_k:.0f}k)")
    ax2.axvline(pd.Timestamp(EARTHQUAKE_DATE), color="#dc2626", linestyle="--", linewidth=1.4, label="Quake (2016-04-16)")
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.set_title("Earthquake Surge & Recovery Trajectory (Apr–May 2016)")
    ax2.set_ylabel("Total Daily Sales (Thousands)")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    p2 = FIGURES_DIR / "02_earthquake_shock_by_family.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Calendar, Payday & YoY Seasonality
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    dow_colors = ["#94a3b8" if d not in ("Sat", "Sun") else "#2563eb" for d in dow_df["dow_name"]]
    axes[0].bar(dow_df["dow_name"], dow_df["index_vs_mean"], color=dow_colors)
    axes[0].axhline(1.0, color="#334155", linestyle="--", linewidth=1.0)
    axes[0].set_title("Day-of-Week Index (2015–2017)")
    axes[0].set_ylabel("Relative Sales Index (Mean = 1.0)")

    dom_colors = [
        "#dc2626" if d in (1, 15, 16, 30, 31) else "#64748b" for d in dom_df["day"]
    ]
    axes[1].bar(dom_df["day"], dom_df["index_vs_mean"], color=dom_colors)
    axes[1].axhline(1.0, color="#334155", linestyle="--", linewidth=1.0)
    axes[1].set_title("Day-of-Month Payday Effect (Red = 1, 15, 16, 30, 31)")
    axes[1].set_xlabel("Day of Month")

    axes[2].bar(yoy_df["year"].astype(str), yoy_df["mean_daily_total_sales"] / 1e3, color="#0d9488")
    axes[2].set_title("Mean Daily Sales by Year (2017 = YTD Aug 15)")
    axes[2].set_ylabel("Mean Daily Total Sales (Thousands)")
    for idx, val in enumerate(yoy_df["mean_daily_total_sales"] / 1e3):
        axes[2].text(idx, val + 12, f"{val:.0f}k", ha="center", fontsize=8.5)
    fig.tight_layout()
    p3 = FIGURES_DIR / "03_calendar_payday_seasonality.png"
    fig.savefig(p3)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Mid-period store openings & zero-sales series breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    if len(late_openers) > 0:
        lo = late_openers.sort_values("leading_zero_days", ascending=True)
        labels_lo = [f"Store {int(r.store_nbr)} ({r.city}, {r.first_positive_date_dt.strftime('%Y-%m-%d')})" for r in lo.itertuples()]
        ax1.barh(labels_lo, lo["leading_zero_days"], color="#7c3aed")
        ax1.set_xlabel("Leading Zero-Sales Days Since 2013-01-01")
        ax1.set_title(f"Mid-Period Store Openings ({len(lo)} Stores)")
        for idx, val in enumerate(lo["leading_zero_days"]):
            ax1.text(val + 15, idx, f"{int(val)}d", va="center", fontsize=8.5)
        ax1.set_xlim(0, lo["leading_zero_days"].max() * 1.15)
    else:
        ax1.text(0.5, 0.5, "All stores active from 2013-01-01", ha="center", va="center")
        ax1.set_title("Mid-Period Store Openings")

    cats_zero = [
        ("Active in Last 30d", zero_counts["active_last_30d"], "#16a34a"),
        ("Zero Last 30d", zero_counts["zero_last_30d"], "#eab308"),
        ("Zero Last 60d", zero_counts["zero_last_60d"], "#f97316"),
        ("Zero in 2017", zero_counts["zero_in_2017"], "#ef4444"),
        ("Always Zero (All)", zero_counts["always_zero"], "#7f1d1d"),
    ]
    ax2.bar([c[0] for c in cats_zero], [c[1] for c in cats_zero], color=[c[2] for c in cats_zero])
    ax2.set_ylabel("Number of (Store, Family) Series (Total = 1,782)")
    ax2.set_title("Zero-Sales Classification Across 1,782 Series")
    ax2.tick_params(axis="x", rotation=18)
    for idx, (_, val, _) in enumerate(cats_zero):
        ax2.text(idx, val + 25, f"{val}\n({val / zero_counts['total_series'] * 100:.1f}%)", ha="center", fontsize=8.5)
    ax2.set_ylim(0, zero_counts["total_series"] * 1.12)
    fig.tight_layout()
    p4 = FIGURES_DIR / "04_store_openings_and_zero_series.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(str(p4))

    # 5. Onpromotion completeness & Store-aware holiday uplift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    promo_df = pd.DataFrame(schema_info["promo_by_split"])
    promo_colors = ["#94a3b8" if r["promo_positive_rate"] < 0.05 else "#2563eb" if r["split"] != "2017_test" else "#16a34a" for _, r in promo_df.iterrows()]
    ax1.bar(promo_df["split"], promo_df["promo_positive_rate"] * 100.0, color=promo_colors)
    ax1.set_ylabel("Rows with onpromotion > 0 (%)")
    ax1.set_title("Promotion Recording Completeness by Split (2013–2017)")
    for idx, val in enumerate(promo_df["promo_positive_rate"] * 100.0):
        ax1.text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontsize=8.5)
    ax1.set_ylim(0, max(promo_df["promo_positive_rate"] * 100.0) * 1.18)

    hc = hol_cat_df.sort_values("lift_vs_normal_pct", ascending=True)
    hc_colors = ["#16a34a" if v > 0 else "#dc2626" for v in hc["lift_vs_normal_pct"]]
    ax2.barh(hc["holiday_cat"], hc["lift_vs_normal_pct"], color=hc_colors)
    ax2.axvline(0, color="#334155", linewidth=1.0)
    ax2.set_xlabel("Store Daily Sales Lift (%) vs. Normal Day (2015–2017)")
    ax2.set_title("Store-Aware Holiday & Transfer Impact (Deduplicated)")
    for idx, val in enumerate(hc["lift_vs_normal_pct"]):
        offset = 1.0 if val >= 0 else -1.0
        ha = "left" if val >= 0 else "right"
        ax2.text(val + offset, idx, f"{val:+.1f}%", va="center", ha=ha, fontsize=8.5)
    xmin, xmax = hc["lift_vs_normal_pct"].min(), hc["lift_vs_normal_pct"].max()
    ax2.set_xlim(min(xmin * 1.35, -10), max(xmax * 1.25, 10))
    fig.tight_layout()
    p5 = FIGURES_DIR / "05_promotion_and_holiday_effects.png"
    fig.savefig(p5)
    plt.close(fig)
    saved_paths.append(str(p5))

    # 6. Oil lag correlation & Store transactions vs sales
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x_pos = np.arange(len(lag_df))
    w = 0.36
    ax1.bar(x_pos - w / 2, lag_df["corr_oil_level_vs_log_sales"], width=w, color="#d97706", label="Oil Price Level")
    ax1.bar(x_pos + w / 2, lag_df["corr_oil_30d_pct_vs_log_sales"], width=w, color="#2563eb", label="Oil 30d % Change")
    ax1.axhline(0, color="#334155", linewidth=1.0)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"Lag {int(l)}d" for l in lag_df["lag_days"]])
    ax1.set_ylabel("Pearson Correlation with log1p(Total Sales)")
    ax1.set_title("Macro Oil Lag Correlation Analysis")
    ax1.legend()

    sample_tx = tx_valid.sample(n=min(12000, len(tx_valid)), random_state=42)
    ax2.scatter(sample_tx["transactions"], sample_tx["store_sales"] / 1e3, s=6, alpha=0.22, color="#0d9488")
    r_tx = tx_valid["transactions"].corr(tx_valid["store_sales"])
    ax2.set_xlabel("Daily Store Transactions")
    ax2.set_ylabel("Daily Store Sales (Thousands)")
    ax2.set_title(f"Store Daily Transactions vs. Sales (Pearson r = {r_tx:.3f})")
    fig.tight_layout()
    p6 = FIGURES_DIR / "06_oil_lag_correlation_and_transactions.png"
    fig.savefig(p6)
    plt.close(fig)
    saved_paths.append(str(p6))

    return saved_paths


def write_markdown_report(summary: dict[str, Any]) -> Path:
    """Render concise Chinese EDA diagnostic report referencing all 6 figures."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sc = summary["schema_and_calendar"]
    op = summary["openings_and_zero_series"]
    eq = summary["earthquake_shock"]
    cal = summary["calendar_and_payday"]
    hol = summary["holidays_audit"]
    macro = summary["oil_and_transactions"]

    zc = op["series_zero_classification"]

    late_rows = "\n".join(
        f"| Store {r['store_nbr']} | {r['city']} ({r['state']}) | {r['type']} / Cluster {r['cluster']} | `{r['first_positive_date']}` | {r['leading_zero_days']} 天 |"
        for r in op["late_opening_stores"]
    )
    if not late_rows:
        late_rows = "| - | 无中途新开业门店 | - | - | - |"

    promo_rows = "\n".join(
        f"| {r['split']} | {r['rows']:,} | {r['promo_positive_rate']*100:.2f}% | {r['promo_mean']:.2f} | {r['promo_max']} |"
        for r in sc["promo_by_split"]
    )

    eq_fam_rows = "\n".join(
        f"| {r['family']} | {r['pre_mean']:.1f} | {r['post_mean']:.1f} | **+{r['lift_vs_pre_pct']:.1f}%** | "
        + (f"{r['lift_vs_yoy_pct']:+.1f}%" if r["yoy_mean"] >= 0.1 else "N/A (2015 基数为 0)")
        + " |"
        for r in eq["top_12_impacted_families"][:8]
    )

    payday_rows = "\n".join(
        f"| {r['payday_group']} | {r['days']} | {r['mean_daily_total_sales']:,.0f} | **{r['lift_vs_non_payday_pct']:+.2f}%** |"
        for r in cal["payday_comparison"]
    )

    hol_rows = "\n".join(
        f"| {r['holiday_cat']} | {r['store_days']:,} | {r['mean_store_sales']:,.1f} | **{r['lift_vs_normal_pct']:+.2f}%** |"
        for r in hol["store_aware_uplift_2015_2017"]
    )

    md = f"""# Stage 2：Store Sales 深度 EDA 与数据诊断报告

## 1. 数据全景与日历/促销完整性审计

- **数据规模**：`train.csv` 共 **{sc['schemas']['train']['rows']:,}** 行（`{sc['train_date_min']}` 至 `{sc['train_date_max']}`），覆盖 **{sc['n_stores']} 家门店 × {sc['n_families']} 个品类 = {sc['n_series']:,} 条独立时间序列**；`test.csv` 共 **{sc['schemas']['test']['rows']:,}** 行（`{sc['test_date_min']}` 至 `{sc['test_date_max']}`，共 {sc['test_days']} 天）。
- **缺失日历与异常值**：
  - 训练集缺失日期：`{', '.join(sc['missing_train_dates'])}`（每年 12 月 25 日圣诞闭店，无数据记录）。
  - 负销量记录：`{sc['negative_sales_rows']}` 行；零销量记录占比：**{sc['zero_sales_ratio']*100:.2f}%**（{sc['zero_sales_rows']:,} 行）。
- **促销字段 (`onpromotion`) 历史缺失警告**：

| Split | 行数 | `onpromotion > 0` 占比 | 均值 | 最大值 |
| :--- | :---: | :---: | :---: | :---: |
{promo_rows}

> **建模启示 ①**：2013 年 `onpromotion` 几乎全为 0（仅约 0% 记录），2014 年中后期起才完整记录。若只做短期树模型或追求近期分布一致，应对比全量加权 vs 2015/2016/2017 截断窗口的 CV 差异。

![Total Sales vs WTI Oil](../figures/01_total_sales_and_oil.png)
![Promotion and Holiday Effects](../figures/05_promotion_and_holiday_effects.png)

---

## 2. 中途新开业门店与全零序列诊断

- **中途新开业门店**：共检测到 **{op['late_opening_store_count']} 家门店** 在 `2013-01-01` 之后才产生首次正销量，开业前存在大段前导零（Leading Zeros），若不识别会导致线性趋势与历史均值严重低估：

| 门店编号 | 城市 (州) | 类型 / 聚类 | 首次正销量日期 | 前导零天数 |
| :--- | :--- | :---: | :---: | :---: |
{late_rows}

- **1,782 条序列的零销量分级统计**：
  - 历史全期全零序列：**{zc['always_zero']} 条**（其中测试集也无促销：{zc['zero_all_and_test_promo_0']} 条）
  - 2017 年以来全零：**{zc['zero_in_2017']} 条**（测试集无促销：{zc['zero_2017_and_test_promo_0']} 条）
  - 近 90 天全零：**{zc['zero_last_90d']} 条**
  - 近 60 天全零：**{zc['zero_last_60d']} 条**（测试集无促销：{zc['zero_60d_and_test_promo_0']} 条）
  - 近 30 天全零：**{zc['zero_last_30d']} 条**（测试集无促销：{zc['zero_30d_and_test_promo_0']} 条）

> **建模启示 ②**：在 RMSLE 下，把长零序列误预测成哪怕 1~2 的正数都会造成可观损失。在 Stage 4 可在本地 Rolling CV 上严格消融验证“近 60/90 天全零且测试期无促销序列精确置零”后处理的真实增益。

![Store Openings and Zero Series](../figures/04_store_openings_and_zero_series.png)

---

## 3. 2016-04-16 厄瓜多尔 7.8 级地震冲击量化

- 震后 15 天（`2016-04-16`~`04-30`）全店日均销量达 **{eq['post_15d_daily_total_mean']:,.0f}**，较震前 15 天（`04-01`~`04-15`）均值的 **{eq['pre_15d_daily_total_mean']:,.0f}** 暴涨 **+{eq['overall_lift_vs_pre_15d_pct']:.2f}%**（同比 2015 年同期 **+{eq['overall_lift_vs_yoy_pct']:.2f}%**）。
- 峰值出现在 **`{eq['peak_date']}`**（日销 {eq['peak_daily_sales']:,.0f}，较震前 **+{eq['peak_lift_vs_pre_15d_pct']:.2f}%**）；7 日移动平均直至 **`{eq['ma7_recovery_within_5pct_date']}`**（震后第 {eq['ma7_recovery_days_since_quake']} 天）才回落到震前 +5% 以内。

| 商品品类 | 震前 15 天均值 | 震后 15 天均值 | 环比震前涨幅 | 同比 2015 涨幅 |
| :--- | :---: | :---: | :---: | :---: |
{eq_fam_rows}

> **建模启示 ③**：震后 3~4 周存在剧烈外生冲高。必须在特征中加入地震冲击窗口指标或降低震后样本权重，防止模型将该脉冲误学为 4 月季节性。

![Earthquake Shock by Family](../figures/02_earthquake_shock_by_family.png)

---

## 4. 日历周期与发薪日经济学特征

基于 `2015-01-01` 至 `2017-08-15`（剔除震后 15 天脉冲）统计：

| 日期类型 | 天数 | 日均总销量 | 相对非发薪日涨幅 |
| :--- | :---: | :---: | :---: |
{payday_rows}

> **建模启示 ④**：厄瓜多尔双周发薪日（15 日、月末及次日 1 日/16 日）消费拉升极为显著；且测试集 `2017-08-16`~`2017-08-31` 恰好覆盖 **8 月 16 日** 与 **8 月 31 日** 两个强效应节点，必须构造精细的发薪日距离特征（`days_to_payday` / `is_payday` / `is_post_payday`）。

![Calendar Payday Seasonality](../figures/03_calendar_payday_seasonality.png)

---

## 5. `holidays_events.csv` 重复日期与调休陷阱

- 全表共 **{hol['total_rows']} 行**，对应 **{hol['unique_dates']} 个唯一日期**，共有 **{hol['duplicate_dates_all']} 个日期存在多条记录**（在训练+测试跨度内有 **{hol['duplicate_dates_in_train_test_range']} 个重复日期**），另有 **{hol['transferred_flag_rows']} 条 `transferred == True` 调休原日期**。
- **直接 `merge(on='date')` 必炸**：未按门店所属 `city`/`state` 去重匹配会导致训练集行数膨胀和标签错位。

去重并按门店归属（`National`/`Regional`/`Local`）+ 调休还原后（2015–2017）：

| 节假日类别 | 门店-天数 | 日均单店销量 | 相对正常工作日涨幅 |
| :--- | :---: | :---: | :---: |
{hol_rows}

---

## 6. 宏观原油价格 (`oil.csv`) 与门店交易笔数 (`transactions.csv`)

- **原油缺失**：`oil.csv` 覆盖 `{macro['oil_date_min']}`~`{macro['oil_date_max']}` 共 {macro['oil_rows']} 行（原始空值 {macro['oil_raw_null_values']} 行）；按 `2013-01-01`~`2017-08-31` 完整 {macro['oil_total_calendar_days_2013_2017']} 个自然日对齐后缺失 **{macro['oil_missing_calendar_days']} 天**（其中测试集 16 天内缺失 **{macro['oil_test_window_missing_days']} 天**周末数据），需使用**因果前向填充 (`ffill`)**。
- **原油与销量关联**：WTI 原油区间为 {macro['oil_min_price']:.2f}–{macro['oil_max_price']:.2f} 美元/桶；原油价格水平与总体销量呈明显负相关（反映厄瓜多尔 2014–2016 油价暴跌期零售名义扩张与通胀/结构变化），不同滞后期（0/7/14/30/60/90 天）及 30 日涨跌幅在品类维度上弹性差异明显。
- **交易笔数 (`transactions.csv`)**：覆盖 `{macro['transactions_date_min']}`~`{macro['transactions_date_max']}`（仅到训练集结束），与单店日销量的 Pearson 相关系数达 **{macro['transactions_vs_sales_pearson']:.3f}**（Spearman **{macro['transactions_vs_sales_spearman']:.3f}**）。但测试集无当日交易笔数，因此构造交易笔数滞后/滚动统计时**必须严格保证滞后期 `lag >= {HORIZON}` 天**，严禁任何未来泄露。

![Oil Lag Correlation and Transactions](../figures/06_oil_lag_correlation_and_transactions.png)
"""
    report_path = REPORTS_DIR / "eda_report.md"
    report_path.write_text(md, encoding="utf-8")
    return report_path


def main() -> None:
    print("[Stage 2] Loading raw CSV files with Polars...")
    train = pl.read_csv(DATA_RAW_DIR / "train.csv", try_parse_dates=True)
    test = pl.read_csv(DATA_RAW_DIR / "test.csv", try_parse_dates=True)
    stores = pl.read_csv(DATA_RAW_DIR / "stores.csv")
    oil = pl.read_csv(DATA_RAW_DIR / "oil.csv", try_parse_dates=True)
    holidays = pl.read_csv(DATA_RAW_DIR / "holidays_events.csv", try_parse_dates=True)
    transactions = pl.read_csv(DATA_RAW_DIR / "transactions.csv", try_parse_dates=True)
    sample_sub = pl.read_csv(DATA_RAW_DIR / "sample_submission.csv")

    print("[1/6] Auditing schemas, calendar gaps, and promotion completeness...")
    schema_info = audit_schema_and_calendar(
        train, test, stores, oil, holidays, transactions, sample_sub
    )

    print("[2/6] Diagnosing store openings and zero-sales series...")
    openings_info, late_openers, zero_counts = diagnose_openings_and_zero_series(
        train, test, stores
    )

    print("[3/6] Quantifying 2016-04-16 earthquake shock...")
    earthquake_info, fam_comp, apr_may = analyze_earthquake_shock(train)

    print("[4/6] Analyzing calendar, payday, and YoY seasonality...")
    calendar_info, daily_all, dow_df, dom_df, yoy_df = analyze_calendar_and_payday(train)

    print("[5/6] Auditing holidays_events.csv duplication and transfer rules...")
    holidays_info, hol_cat_df = audit_holidays(train, stores, holidays)

    print("[6/6] Auditing macro oil prices and store transactions...")
    macro_info, oil_cal, lag_df, tx_valid, _ = analyze_oil_and_transactions(
        train, oil, transactions, daily_all
    )

    summary = _to_builtin(
        {
            "schema_and_calendar": schema_info,
            "openings_and_zero_series": openings_info,
            "earthquake_shock": earthquake_info,
            "calendar_and_payday": calendar_info,
            "holidays_audit": holidays_info,
            "oil_and_transactions": macro_info,
        }
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = REPORTS_DIR / "eda_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)

    print("[Charts] Generating 6 high-resolution (300 DPI) EDA figures...")
    fig_paths = generate_figures(
        schema_info=schema_info,
        daily_all=daily_all,
        oil_cal=oil_cal,
        fam_comp=fam_comp,
        apr_may=apr_may,
        dow_df=dow_df,
        dom_df=dom_df,
        yoy_df=yoy_df,
        late_openers=late_openers,
        zero_counts=zero_counts,
        hol_cat_df=hol_cat_df,
        lag_df=lag_df,
        tx_valid=tx_valid,
    )

    report_path = write_markdown_report(summary)

    print("\n[DONE] Stage 2 Deep EDA completed successfully.")
    print(f"  Summary JSON : {summary_path}")
    print(f"  Markdown Rpt : {report_path}")
    for fp in fig_paths:
        print(f"  Figure       : {fp}")


if __name__ == "__main__":
    main()
