"""Shared data loading, rolling time-series CV splits, metrics, and submission checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.config import DATA_RAW_DIR, HORIZON, TRAIN_END, TRAIN_START


@dataclass(frozen=True)
class RollingFold:
    """Single 16-day rolling-origin validation fold."""

    fold: int
    train_end: date
    val_start: date
    val_end: date


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Logarithmic Error with non-negative clipping."""
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def get_rolling_cv_folds(
    train_end_str: str = TRAIN_END,
    horizon: int = HORIZON,
    n_folds: int = 4,
) -> list[RollingFold]:
    """Build `n_folds` contiguous non-overlapping 16-day validation folds ending at `train_end`."""
    end_dt = date.fromisoformat(train_end_str)
    folds: list[RollingFold] = []
    for k in range(n_folds):
        # Build chronological order: Fold 1 earliest, Fold n_folds latest
        offset = n_folds - 1 - k
        val_end = end_dt - timedelta(days=offset * horizon)
        val_start = val_end - timedelta(days=horizon - 1)
        tr_end = val_start - timedelta(days=1)
        folds.append(
            RollingFold(
                fold=k + 1,
                train_end=tr_end,
                val_start=val_start,
                val_end=val_end,
            )
        )
    return folds


def load_raw_tables() -> dict[str, pl.DataFrame]:
    """Load all 7 raw competition tables with parsed date columns."""
    return {
        "train": pl.read_csv(DATA_RAW_DIR / "train.csv", try_parse_dates=True),
        "test": pl.read_csv(DATA_RAW_DIR / "test.csv", try_parse_dates=True),
        "stores": pl.read_csv(DATA_RAW_DIR / "stores.csv"),
        "oil": pl.read_csv(DATA_RAW_DIR / "oil.csv", try_parse_dates=True),
        "holidays": pl.read_csv(DATA_RAW_DIR / "holidays_events.csv", try_parse_dates=True),
        "transactions": pl.read_csv(DATA_RAW_DIR / "transactions.csv", try_parse_dates=True),
        "sample_submission": pl.read_csv(DATA_RAW_DIR / "sample_submission.csv"),
    }


def build_baseline_frame(
    train: pl.DataFrame,
    test: pl.DataFrame,
    stores: pl.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Create minimal baseline features (store metadata + calendar + onpromotion)."""
    origin_dt = date.fromisoformat(TRAIN_START)

    def _featurize(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.join(stores, on="store_nbr", how="left")
            .with_columns(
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
                    pl.col("onpromotion").cast(pl.Float32),
                    pl.col("store_nbr").cast(pl.Int16),
                    pl.col("cluster").cast(pl.Int16),
                ]
            )
        )

    tr_pd = _featurize(train).to_pandas()
    te_pd = _featurize(test).to_pandas()

    cat_cols = ["family", "city", "state", "type", "store_nbr", "cluster"]
    for col in cat_cols:
        cats = sorted(tr_pd[col].dropna().unique().tolist())
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        tr_pd[col] = tr_pd[col].astype(dtype)
        te_pd[col] = te_pd[col].astype(dtype)

    feature_cols = [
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
    ]
    return tr_pd, te_pd, feature_cols, cat_cols


def validate_and_save_submission(
    test_ids: np.ndarray | pd.Series,
    preds: np.ndarray,
    sample_sub: pl.DataFrame,
    out_path: Path,
) -> Path:
    """Validate submission integrity against sample_submission and write CSV."""
    preds_clean = np.clip(np.asarray(preds, dtype=np.float64), 0.0, None)
    if np.isnan(preds_clean).any() or np.isinf(preds_clean).any():
        raise ValueError("Submission contains NaN or Inf values.")

    sub = pd.DataFrame({"id": np.asarray(test_ids, dtype=np.int64), "sales": preds_clean})
    expected_ids = sample_sub["id"].to_numpy()
    if len(sub) != len(expected_ids):
        raise ValueError(f"Row count mismatch: got {len(sub)}, expected {len(expected_ids)}.")
    if not np.array_equal(sub["id"].to_numpy(), expected_ids):
        raise ValueError("ID alignment mismatch with sample_submission.csv.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_path, index=False)
    return out_path
