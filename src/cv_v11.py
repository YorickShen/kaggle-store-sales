"""Strict 6-fold leak-free CV harness and uniform prediction artifact schema for v11.

Pure NumPy/Pandas so both `store-sales` and `bupt_dl` Conda environments can import it directly.

Folds (exact indices on the 1704-day grid from 2013-01-01 [0] to 2017-08-31 [1703]):
  - F1..F4 : 4 contiguous 16-day recent validation folds (2017-06-13 .. 2017-08-15)
  - S15    : Seasonal pseudo-test 2015-08-16 .. 2015-08-31 (closed store-days masked)
  - S16    : Seasonal pseudo-test 2016-08-16 .. 2016-08-31 (closed store-days masked)
  - TEST   : Competition test window 2017-08-16 .. 2017-08-31

All stored predictions use log1p(sales) space:
  - oof  : float32 (6, 16, 54, 33)
  - test : float32 (16, 54, 33)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
V11_DIR = DATA_PROCESSED_DIR / "v11"
REPORTS_DIR = PROJECT_ROOT / "reports"
PANEL_NPZ_PATH = DATA_PROCESSED_DIR / "panel_tensors_v10.npz"

HORIZON = 16
N_STORES = 54
N_FAMILIES = 33
N_DAYS = 1704


@dataclass(frozen=True)
class FoldSpec:
    name: str
    index: int  # 0..5 for CV folds, -1 for TEST
    train_end: int  # inclusive index of last observed training day
    cutoff: int  # exclusive training cutoff == first target day index
    val_start: int  # inclusive
    val_end: int  # inclusive
    expected_train_end: str
    expected_val_start: str
    expected_val_end: str


FOLDS_V11: tuple[FoldSpec, ...] = (
    FoldSpec("F1", 0, 1623, 1624, 1624, 1639, "2017-06-12", "2017-06-13", "2017-06-28"),
    FoldSpec("F2", 1, 1639, 1640, 1640, 1655, "2017-06-28", "2017-06-29", "2017-07-14"),
    FoldSpec("F3", 2, 1655, 1656, 1656, 1671, "2017-07-14", "2017-07-15", "2017-07-30"),
    FoldSpec("F4", 3, 1671, 1672, 1672, 1687, "2017-07-30", "2017-07-31", "2017-08-15"),
    FoldSpec("S15", 4, 956, 957, 957, 972, "2015-08-15", "2015-08-16", "2015-08-31"),
    FoldSpec("S16", 5, 1322, 1323, 1323, 1338, "2016-08-15", "2016-08-16", "2016-08-31"),
)

TEST_FOLD_V11 = FoldSpec(
    "TEST", -1, 1687, 1688, 1688, 1703, "2017-08-15", "2017-08-16", "2017-08-31"
)

ALL_FOLDS_AND_TEST: tuple[FoldSpec, ...] = FOLDS_V11 + (TEST_FOLD_V11,)
FOLD_NAMES: tuple[str, ...] = tuple(f.name for f in FOLDS_V11)

# Official Sierra-Amazonía school start dates (first Monday of September)
SIERRA_SCHOOL_START_DATES: dict[int, str] = {
    2013: "2013-09-02",
    2014: "2014-09-01",
    2015: "2015-09-07",
    2016: "2016-09-05",
    2017: "2017-09-04",
}

SCHOOL_FAMILY_NAME = "SCHOOL AND OFFICE SUPPLIES"


@dataclass
class PanelV11:
    dates: pd.DatetimeIndex  # (1704,)
    raw_sales: np.ndarray  # float32 (1704, 54, 33)
    log_sales: np.ndarray  # float32 (1704, 54, 33)
    opened: np.ndarray  # bool (1704, 54)
    valid_store: np.ndarray  # bool (1704, 54)
    promos: np.ndarray  # float32 (1704, 54, 33)
    raw_tx: np.ndarray  # float32 (1704, 54)
    tx_present: np.ndarray  # bool (1704, 54)
    stores: np.ndarray  # int64 (54,)
    families: np.ndarray  # str (33,)
    family_to_idx: dict[str, int]
    school_idx: int
    is_sierra: np.ndarray  # float32 (54,)
    store_meta: pd.DataFrame  # indexed by store_nbr in `stores` order
    holidays: pd.DataFrame
    hol_store: np.ndarray  # float32 (1704, 54, 16)
    hol_names: np.ndarray
    oil: np.ndarray  # float32 (1704,) forward-filled causally
    train_id_grid: np.ndarray  # int64 (1704, 54, 33)
    test_id_grid: np.ndarray  # int64 (1704, 54, 33)
    first_open_idx: np.ndarray  # int32 (54,)
    is_quake_acute: np.ndarray  # bool (1704,)


def _load_sorted_stores_and_families() -> tuple[np.ndarray, np.ndarray]:
    stores_df = pd.read_csv(DATA_RAW_DIR / "stores.csv")
    stores = np.sort(stores_df["store_nbr"].unique()).astype(np.int64)
    fam_df = pd.read_csv(DATA_RAW_DIR / "test.csv", usecols=["family"])
    families = np.sort(fam_df["family"].unique()).astype(str)
    if len(stores) != N_STORES or len(families) != N_FAMILIES:
        raise ValueError(f"Unexpected dimensions: stores={len(stores)}, families={len(families)}")
    return stores, families


def _load_causal_oil(dates: pd.DatetimeIndex) -> np.ndarray:
    oil_df = pd.read_csv(DATA_RAW_DIR / "oil.csv")
    oil_df["date"] = pd.to_datetime(oil_df["date"])
    s = oil_df.set_index("date")["dcoilwtico"].reindex(dates)
    s = s.ffill().bfill()
    return s.to_numpy(dtype=np.float32)


def load_panel_v11(verify_dates: bool = True) -> PanelV11:
    """Load canonical aligned (1704, 54, 33) panel for all v11 experiments."""
    z = np.load(PANEL_NPZ_PATH, allow_pickle=True)
    dates = pd.date_range("2013-01-01", "2017-08-31", freq="D")
    if len(dates) != N_DAYS:
        raise ValueError(f"Expected {N_DAYS} dates, got {len(dates)}")

    raw_sales = np.asarray(z["raw_sales"], dtype=np.float32)
    raw_sales_clean = np.where(np.isfinite(raw_sales), np.clip(raw_sales, 0.0, None), 0.0).astype(np.float32)
    log_sales = np.log1p(raw_sales_clean).astype(np.float32)
    opened = raw_sales_clean.sum(axis=2) > 0.0
    valid_store = np.asarray(z["valid_store"], dtype=bool)

    stores, families = _load_sorted_stores_and_families()
    family_to_idx = {str(f): i for i, f in enumerate(families)}
    school_idx = family_to_idx[SCHOOL_FAMILY_NAME]

    # Always load TRUE raw onpromotion from train.csv/test.csv (panel_tensors_v10.npz pre-repaired 2017-08-16!)
    s_map = {int(sn): i for i, sn in enumerate(stores)}
    date_to_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(dates)}
    promos = np.zeros((N_DAYS, N_STORES, N_FAMILIES), dtype=np.float32)
    for fn in ("train.csv", "test.csv"):
        df_p = pd.read_csv(DATA_RAW_DIR / fn, usecols=["date", "store_nbr", "family", "onpromotion"])
        ti = df_p["date"].map(date_to_idx).to_numpy(dtype=np.int32)
        si = df_p["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
        fi = df_p["family"].map(family_to_idx).to_numpy(dtype=np.int32)
        promos[ti, si, fi] = np.clip(df_p["onpromotion"].to_numpy(dtype=np.float32), 0.0, None)

    store_meta = pd.read_csv(DATA_RAW_DIR / "stores.csv").set_index("store_nbr").loc[stores].copy()
    holidays = pd.read_csv(DATA_RAW_DIR / "holidays_events.csv")
    holidays["date"] = pd.to_datetime(holidays["date"])
    oil = _load_causal_oil(dates)

    if verify_dates:
        for f in ALL_FOLDS_AND_TEST:
            d_tr = dates[f.train_end].strftime("%Y-%m-%d")
            d_vs = dates[f.val_start].strftime("%Y-%m-%d")
            d_ve = dates[f.val_end].strftime("%Y-%m-%d")
            assert d_tr == f.expected_train_end, f"{f.name} train_end {d_tr} != {f.expected_train_end}"
            assert d_vs == f.expected_val_start, f"{f.name} val_start {d_vs} != {f.expected_val_start}"
            assert d_ve == f.expected_val_end, f"{f.name} val_end {d_ve} != {f.expected_val_end}"

    return PanelV11(
        dates=dates,
        raw_sales=raw_sales_clean,
        log_sales=log_sales,
        opened=opened,
        valid_store=valid_store,
        promos=promos,
        raw_tx=np.asarray(z["raw_tx"], dtype=np.float32),
        tx_present=np.asarray(z["tx_present"], dtype=bool),
        stores=stores,
        families=families,
        family_to_idx=family_to_idx,
        school_idx=school_idx,
        is_sierra=np.asarray(z["is_sierra"], dtype=np.float32),
        store_meta=store_meta,
        holidays=holidays,
        hol_store=np.asarray(z["hol_store"], dtype=np.float32),
        hol_names=np.asarray(z["hol_names"]),
        oil=oil,
        train_id_grid=np.asarray(z["train_id_grid"], dtype=np.int64),
        test_id_grid=np.asarray(z["test_id_grid"], dtype=np.int64),
        first_open_idx=np.asarray(z["first_open_idx"], dtype=np.int32),
        is_quake_acute=np.asarray(z["is_quake_acute"], dtype=bool),
    )


def get_repaired_promos_for_fold(
    panel: PanelV11,
    fold_name: str,
    promos_cache_path: Path | None = None,
) -> np.ndarray:
    """Return full (1704, 54, 33) promos where historical < cutoff and target horizon are repaired.

    Days >= cutoff + HORIZON are copied from raw promos (never accessed by causal models).
    """
    cache = promos_cache_path or (V11_DIR / "promos_repaired_v11.npz")
    if not cache.is_file():
        return panel.promos.copy()
    z = np.load(cache, allow_pickle=True)
    fold_map = {f.name: f for f in ALL_FOLDS_AND_TEST}
    fs = fold_map[fold_name]
    out = panel.promos.copy()
    hist_key = f"{fold_name}_hist"
    if hist_key in z:
        out[: fs.cutoff] = z[hist_key].astype(np.float32)
    out[fs.val_start : fs.val_end + 1] = z[fold_name].astype(np.float32)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_preds(
    name: str,
    oof_log: np.ndarray,
    test_log: np.ndarray,
    meta: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Save model predictions in canonical log1p(sales) layout."""
    target_dir = out_dir or V11_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    oof = np.clip(np.asarray(oof_log, dtype=np.float32), 0.0, 18.0)
    test = np.clip(np.asarray(test_log, dtype=np.float32), 0.0, 18.0)
    assert oof.shape == (len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), f"Bad oof shape: {oof.shape}"
    assert test.shape == (HORIZON, N_STORES, N_FAMILIES), f"Bad test shape: {test.shape}"
    if not np.isfinite(oof).all():
        raise ValueError(f"{name}: non-finite values in oof")
    if not np.isfinite(test).all():
        raise ValueError(f"{name}: non-finite values in test")

    out_path = target_dir / f"{name}.npz"
    meta_str = json.dumps(meta or {}, ensure_ascii=False, indent=2)
    np.savez_compressed(out_path, oof=oof, test=test, meta_json=np.array(meta_str))
    return out_path


def load_model_preds(name: str, in_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load canonical (oof, test, meta) from data/processed/v11/<name>.npz."""
    path = (in_dir or V11_DIR) / f"{name}.npz"
    z = np.load(path, allow_pickle=True)
    oof = np.asarray(z["oof"], dtype=np.float32)
    test = np.asarray(z["test"], dtype=np.float32)
    meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
    return oof, test, meta


def _rmsle_masked(pred_log: np.ndarray, true_log: np.ndarray, mask: np.ndarray) -> float:
    m = mask.astype(bool)
    if not m.any():
        return float("nan")
    diff = np.clip(pred_log, 0.0, None)[m] - np.clip(true_log, 0.0, None)[m]
    return float(np.sqrt(np.mean(diff * diff)))


def get_fold_ground_truth(panel: PanelV11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true_log, y_true_raw, opened_mask) with shape (6, 16, 54, 33) / (6, 16, 54)."""
    y_log = np.empty((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    y_raw = np.empty_like(y_log)
    opened = np.empty((len(FOLDS_V11), HORIZON, N_STORES), dtype=bool)
    for f in FOLDS_V11:
        y_log[f.index] = panel.log_sales[f.val_start : f.val_end + 1]
        y_raw[f.index] = panel.raw_sales[f.val_start : f.val_end + 1]
        opened[f.index] = panel.opened[f.val_start : f.val_end + 1]
    return y_log, y_raw, opened


def evaluate_oof_v11(
    oof_log: np.ndarray,
    panel: PanelV11,
    label: str = "",
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate predictions across all 6 strict folds with full-33 primary metric and diagnostics."""
    oof = np.clip(np.asarray(oof_log, dtype=np.float64), 0.0, None)
    y_log, y_raw, opened = get_fold_ground_truth(panel)
    y_log = y_log.astype(np.float64)
    opened_3d = np.broadcast_to(opened[:, :, :, None], y_log.shape)

    sch = panel.school_idx
    non_sch_mask = np.ones(N_FAMILIES, dtype=bool)
    non_sch_mask[sch] = False

    fold_full: dict[str, float] = {}
    fold_open: dict[str, float] = {}
    fold_bias: dict[str, float] = {}
    warm_opened_3d = np.zeros_like(opened_3d, dtype=bool)
    for f in FOLDS_V11:
        i = f.index
        # Mask closed store-days AND cold-start stores with zero pre-cutoff sales (e.g., Store 42 in S15)
        warm_store = panel.opened[: f.cutoff].any(axis=0)  # (54,)
        wm = opened[i] & warm_store[None, :]
        wm3 = np.broadcast_to(wm[:, :, None], y_log[i].shape)
        warm_opened_3d[i] = wm3
        fold_full[f.name] = float(np.sqrt(np.mean((oof[i] - y_log[i]) ** 2)))
        fold_open[f.name] = _rmsle_masked(oof[i], y_log[i], wm3)
        fold_bias[f.name] = float(np.mean((oof[i] - y_log[i])[wm3]))

    # Primary: F1..F4 full 33-family RMSLE
    err_f4 = oof[:4] - y_log[:4]
    f4_all33 = float(np.sqrt(np.mean(err_f4 ** 2)))
    f4_32f = float(np.sqrt(np.mean(err_f4[:, :, :, non_sch_mask] ** 2)))
    f4_school = float(np.sqrt(np.mean(err_f4[:, :, :, sch] ** 2)))
    f4_bias = float(np.mean(err_f4))
    f4_32f_bias = float(np.mean(err_f4[:, :, :, non_sch_mask]))

    # Seasonal pseudo-tests (open-store & warm-store masked!)
    s15_open = fold_open["S15"]
    s16_open = fold_open["S16"]
    seasonal_open = _rmsle_masked(oof[4:], y_log[4:], warm_opened_3d[4:])
    all6_open = _rmsle_masked(oof, y_log, warm_opened_3d)

    # Zero-row & horizon diagnostics on F1..F4
    y4_raw = y_raw[:4]
    zero_m = y4_raw == 0.0
    pos_m = ~zero_m
    sq_f4 = err_f4 ** 2
    total_sq = float(np.sum(sq_f4)) + 1e-12
    zero_share = float(np.mean(zero_m))
    zero_mse_share = float(np.sum(sq_f4[zero_m]) / total_sq)
    zero_bias = float(np.mean(err_f4[zero_m])) if zero_m.any() else 0.0
    pos_bias = float(np.mean(err_f4[pos_m])) if pos_m.any() else 0.0

    h1_3 = float(np.sqrt(np.mean(sq_f4[:, :3])))
    h4_8 = float(np.sqrt(np.mean(sq_f4[:, 3:8])))
    h9_16 = float(np.sqrt(np.mean(sq_f4[:, 8:])))

    # Per-family RMSLE on F1..F4
    fam_rmsle = {}
    for fi, fname in enumerate(panel.families):
        fam_rmsle[str(fname)] = float(np.sqrt(np.mean(sq_f4[:, :, :, fi])))
    worst_fams = sorted(fam_rmsle.items(), key=lambda kv: kv[1], reverse=True)[:8]

    metrics: dict[str, Any] = {
        "label": label,
        "f4_all33": f4_all33,
        "f4_32f": f4_32f,
        "f4_school": f4_school,
        "f4_bias": f4_bias,
        "f4_32f_bias": f4_32f_bias,
        "folds_full": fold_full,
        "folds_open": fold_open,
        "folds_bias": fold_bias,
        "s15_open": s15_open,
        "s16_open": s16_open,
        "seasonal_open": seasonal_open,
        "all6_open": all6_open,
        "zero_row_share": zero_share,
        "zero_mse_share": zero_mse_share,
        "zero_bias": zero_bias,
        "pos_bias": pos_bias,
        "h1_3": h1_3,
        "h4_8": h4_8,
        "h9_16": h9_16,
        "worst_families": dict(worst_fams),
        "family_rmsle": fam_rmsle,
    }

    if verbose:
        hdr = f"[{label}]" if label else "[EVAL]"
        print(
            f"{hdr} F4_all33={f4_all33:.5f} (32f={f4_32f:.5f}, SCH={f4_school:.5f}) | "
            f"S15o={s15_open:.5f} S16o={s16_open:.5f} SeasO={seasonal_open:.5f} All6o={all6_open:.5f}"
        )
        print(
            f"    Folds: F1={fold_full['F1']:.5f} F2={fold_full['F2']:.5f} "
            f"F3={fold_full['F3']:.5f} F4={fold_full['F4']:.5f} (F4_bias={fold_bias['F4']:+.4f}, 32f_bias={f4_32f_bias:+.4f})"
        )
        print(
            f"    Zero: share={zero_share:.3f} mse_share={zero_mse_share:.3f} "
            f"zero_bias={zero_bias:+.4f} pos_bias={pos_bias:+.4f} | "
            f"H: 1-3={h1_3:.5f} 4-8={h4_8:.5f} 9-16={h9_16:.5f}"
        )
        print(
            "    Worst8: "
            + ", ".join(f"{k[:10]}={v:.4f}" for k, v in worst_fams)
        )
    return metrics


def _self_test() -> None:
    panel = load_panel_v11(verify_dates=True)
    print("Loaded PanelV11 successfully:")
    print(f"  raw_sales={panel.raw_sales.shape}, opened={panel.opened.shape}, promos={panel.promos.shape}")
    for f in FOLDS_V11:
        closed_sd = int((~panel.opened[f.val_start : f.val_end + 1]).sum())
        promo_mean = float(panel.promos[f.val_start : f.val_end + 1].mean())
        print(
            f"  {f.name:3s} | train_end={f.train_end} ({panel.dates[f.train_end].strftime('%Y-%m-%d')}) | "
            f"val={f.val_start}..{f.val_end} ({panel.dates[f.val_start].strftime('%Y-%m-%d')}.."
            f"{panel.dates[f.val_end].strftime('%Y-%m-%d')}) | closed_store_days={closed_sd:3d} | promo_mean={promo_mean:.3f}"
        )
    f = TEST_FOLD_V11
    print(
        f"  {f.name:3s} | train_end={f.train_end} ({panel.dates[f.train_end].strftime('%Y-%m-%d')}) | "
        f"val={f.val_start}..{f.val_end} ({panel.dates[f.val_start].strftime('%Y-%m-%d')}.."
        f"{panel.dates[f.val_end].strftime('%Y-%m-%d')}) | promo_mean={float(panel.promos[f.val_start:f.val_end+1].mean()):.3f}"
    )

    # Assert exact train.csv date alignment and closed store counts
    s15_closed = int((~panel.opened[FOLDS_V11[4].val_start : FOLDS_V11[4].val_end + 1]).sum())
    s16_closed = int((~panel.opened[FOLDS_V11[5].val_start : FOLDS_V11[5].val_end + 1]).sum())
    f4_closed = sum(
        int((~panel.opened[f.val_start : f.val_end + 1]).sum()) for f in FOLDS_V11[:4]
    )
    assert f4_closed == 0, f"Expected 0 closed store-days in F1..F4, got {f4_closed}"
    print(f"Verified closed store-days: F1..F4={f4_closed}, S15={s15_closed}, S16={s16_closed}")

    # Cross-check exact date strings on a sample from train.csv
    df_dates = pd.read_csv(DATA_RAW_DIR / "train.csv", usecols=["date"])["date"].unique()
    train_date_set = set(df_dates)
    for f in FOLDS_V11:
        assert f.expected_train_end in train_date_set
        assert f.expected_val_start in train_date_set
        assert f.expected_val_end in train_date_set
    # Confirm Aug 16 raw test promo anomaly is present (>15) before imputation
    assert float(panel.promos[1688].mean()) > 15.0, f"Expected raw 2017-08-16 promo anomaly, got {panel.promos[1688].mean():.2f}"
    print(
        "  TEST RAW promo mean by day (Aug 16..31): "
        + " ".join(f"{panel.dates[t].strftime('%m-%d')}:{panel.promos[t].mean():.2f}" for t in range(1688, 1704))
    )
    print("cv_v11 self-test PASSED.")


if __name__ == "__main__":
    _self_test()
