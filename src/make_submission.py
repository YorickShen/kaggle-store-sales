"""Step 6b (v11): Single deterministic, hash-verified submission builder.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -m src.make_submission ^
      --manifest reports/ensemble_summary_v11.json --out submissions/sub_v11.csv

Verifies:
  1. SHA256 integrity of every referenced model `.npz` artifact in `data/processed/v11/`.
  2. Recomputes exact 6-fold strict CV metrics and prints summary.
  3. Builds test predictions in exact `sample_submission.csv` ID order (zero NaN/Inf/negatives).
  4. Logs distribution diagnostics (`mean`, `logm`, Sierra7 SCHOOL, Aug 16/30/31) and output SHA256
     to `reports/submission_receipt_v11.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    DATA_RAW_DIR,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    REPORTS_DIR,
    V11_DIR,
    evaluate_oof_v11,
    load_model_preds,
    load_panel_v11,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=str(REPORTS_DIR / "ensemble_summary_v11.json"))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent.parent / "submissions" / "sub_v11.csv"))
    parser.add_argument("--receipt", type=str, default=str(REPORTS_DIR / "submission_receipt_v11.json"))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names: list[str] = manifest["models"]
    expected_hashes: dict[str, str] = manifest["model_sha256"]
    weights = np.asarray(manifest["weights"], dtype=np.float64)

    panel = load_panel_v11(verify_dates=True)
    assert [str(f) for f in panel.families] == manifest["families"], "Family ordering mismatch!"

    # Verify SHA256 of every model artifact
    test_list = []
    for nm in names:
        p = V11_DIR / f"{nm}.npz"
        actual = sha256_file(p)
        if actual != expected_hashes[nm]:
            raise RuntimeError(f"SHA256 mismatch for {p}: expected {expected_hashes[nm]}, got {actual}")
        _, test_m, _ = load_model_preds(nm)
        test_list.append(test_m)
    print(f"[make_submission] Verified SHA256 for all {len(names)} model artifacts.")

    test_stack = np.stack(test_list, axis=0).astype(np.float64)  # (M, 16, 54, 33)
    if weights.ndim == 1:
        pred_log = np.tensordot(weights, test_stack, axes=(0, 0))
    else:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        for fi in range(N_FAMILIES):
            pred_log[:, :, fi] = np.tensordot(weights[fi], test_stack[:, :, :, fi], axes=(0, 0))

    if manifest.get("use_bias_cal") and manifest.get("bias_table") is not None:
        bt = np.asarray(manifest["bias_table"], dtype=np.float64)
        for bi, (lo, hi) in enumerate(manifest["bias_bands"]):
            for fi in range(N_FAMILIES):
                pred_log[lo:hi, :, fi] -= bt[bi, fi]

    pred_log = np.clip(pred_log, 0.0, 18.0)
    pred_sales = np.expm1(pred_log)

    # Align exactly to sample_submission.csv via test_id_grid
    test_ids = panel.test_id_grid[1688:1704].ravel()
    assert (test_ids >= 0).all(), "Missing test IDs in test_id_grid!"
    order = np.argsort(test_ids)
    sub_df = pd.DataFrame({"id": test_ids[order].astype(np.int64), "sales": pred_sales.ravel()[order].astype(np.float64)})

    sample_ids = pd.read_csv(DATA_RAW_DIR / "sample_submission.csv", usecols=["id"])["id"].to_numpy(dtype=np.int64)
    assert len(sub_df) == len(sample_ids) == 28512, f"Bad row count: {len(sub_df)}"
    assert np.array_equal(sub_df["id"].to_numpy(), sample_ids), "ID alignment mismatch with sample_submission.csv!"
    assert np.isfinite(sub_df["sales"].to_numpy()).all(), "NaN/Inf in submission!"
    assert (sub_df["sales"].to_numpy() >= 0.0).all(), "Negative predictions in submission!"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False, float_format="%.6f")
    out_hash = sha256_file(out_path)

    # Verify saved OOF diagnostics if present
    oof_ens_path = V11_DIR / "oof_ensemble_v11.npy"
    oof_metrics = None
    if oof_ens_path.is_file():
        oof_ens = np.load(oof_ens_path)
        oof_metrics = evaluate_oof_v11(oof_ens, panel, label="v11_final_oof")

    # Key sanity diagnostics on test window
    sch_idx = panel.school_idx
    sierra_stores = np.where(panel.is_sierra > 0.5)[0]
    # Top-7 Sierra SCHOOL stores by historical Aug 1-15 sales
    hist_sch = panel.raw_sales[1673:1688, :, sch_idx].mean(axis=0)
    top7 = np.argsort(hist_sch)[-7:]
    sch7_mean = float(pred_sales[:, top7, sch_idx].mean())

    daily_mean = {
        panel.dates[1688 + k].strftime("%Y-%m-%d"): round(float(pred_sales[k].mean()), 2)
        for k in (0, 14, 15)
    }
    receipt = {
        "version": manifest["version"],
        "mode": manifest["mode"],
        "reg_family": manifest["reg_family"],
        "use_bias_cal": bool(manifest.get("use_bias_cal", False)),
        "models": names,
        "model_sha256": expected_hashes,
        "output_path": str(out_path),
        "output_sha256": out_hash,
        "rows": int(len(sub_df)),
        "test_sales_mean": round(float(sub_df["sales"].mean()), 4),
        "test_log1p_mean": round(float(np.log1p(sub_df["sales"]).mean()), 5),
        "test_zero_lt_0_1": round(float((sub_df["sales"] < 0.1).mean()), 4),
        "sierra_top7_school_mean": round(sch7_mean, 2),
        "key_days_mean": daily_mean,
        "oof_f4_all33": round(float(oof_metrics["f4_all33"]), 5) if oof_metrics else None,
        "oof_seasonal_open": round(float(oof_metrics["seasonal_open"]), 5) if oof_metrics else None,
        "oof_all6_open": round(float(oof_metrics["all6_open"]), 5) if oof_metrics else None,
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[make_submission] WROTE {out_path} ({len(sub_df)} rows, sha256={out_hash[:12]}...)\n"
        f"  mean={receipt['test_sales_mean']:.2f} | logm={receipt['test_log1p_mean']:.5f} | "
        f"SCH7={sch7_mean:.1f} | key_days={daily_mean}"
    )


if __name__ == "__main__":
    main()
