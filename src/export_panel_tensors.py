"""Export compact NumPy panel tensors from CausalPanelEngine for PyTorch CUDA (bupt_dl)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables
from src.panel_features import CausalPanelEngine


def main() -> None:
    tables = load_raw_tables()
    eng = CausalPanelEngine(tables, repair_promo_anomaly=True)
    folds = get_rolling_cv_folds(n_folds=4)

    # Valid store mask on full training history (t <= train_end)
    train_end_idx = eng.date_to_idx[date.fromisoformat(TRAIN_END)]
    pref_full = eng.build_causal_prefix_tables(mask_after_date=None)

    store_meta = np.stack(
        [
            eng.store_type_codes,
            eng.store_state_codes,
            eng.store_city_codes,
            eng.store_cluster_codes,
        ],
        axis=1,
    ).astype(np.int32)

    out_path = DATA_PROCESSED_DIR / "panel_tensors.npz"
    np.savez_compressed(
        out_path,
        raw_sales=eng.raw_sales.astype(np.float32),
        valid_store=pref_full["valid_store"].astype(np.bool_),
        first_open_idx=pref_full["first_open_idx"].astype(np.int32),
        is_quake_acute=eng.is_quake_acute.astype(np.bool_),
        promos=eng.promos.astype(np.float32),
        promo_log=eng.promo_log.astype(np.float32),
        promo_ma7=eng.promo_ma7.astype(np.float32),
        promo_diff1=eng.promo_diff1.astype(np.float32),
        promo_store_sum=eng.promo_store_sum.astype(np.float32),
        exog_day=eng.exog_day.astype(np.float32),
        hol_store=eng.hol_store.astype(np.float32),
        store_meta=store_meta,
        train_id_grid=eng.train_id_grid.astype(np.int64),
        test_id_grid=eng.test_id_grid.astype(np.int64),
        train_end_idx=np.int32(train_end_idx),
        fold_ids=np.array([f.fold for f in folds], dtype=np.int32),
        fold_train_ends=np.array([eng.date_to_idx[f.train_end] for f in folds], dtype=np.int32),
        fold_val_starts=np.array([eng.date_to_idx[f.val_start] for f in folds], dtype=np.int32),
        fold_val_ends=np.array([eng.date_to_idx[f.val_end] for f in folds], dtype=np.int32),
    )
    print(f"Exported panel tensors -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
