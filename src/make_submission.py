"""Deterministic, hash-verified submission builder (supports both v11 and v12 manifests).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -m src.make_submission ^
      --manifest reports/ensemble_summary_v12.json --out submissions/sub_v12.csv

Supports:
  - `global_simplex` (v11 & v12) and `per_family_simplex` (v11)
  - `horizon_simplex` (v12)
  - Nested `use_school_route` (top-k mean on SCHOOL family)
  - CV-gated `use_home_appl_eb_cap` & `use_sparse_nonpromo_cal`
  - Optional `model_rel_paths` relative to `data/processed/` (defaults to `v11/<name>.npz`)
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
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    REPORTS_DIR,
    V11_DIR,
    evaluate_oof_v11,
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
    version = manifest.get("version", "v11")
    names: list[str] = manifest["models"]
    expected_hashes: dict[str, str] = manifest["model_sha256"]
    rel_paths: dict[str, str] = manifest.get("model_rel_paths", {})
    weights = np.asarray(manifest["weights"], dtype=np.float64)

    panel = load_panel_v11(verify_dates=True)
    assert [str(f) for f in panel.families] == manifest["families"], "Family ordering mismatch!"

    # Verify SHA256 of every model artifact
    test_list = []
    name_to_idx = {}
    for i, nm in enumerate(names):
        name_to_idx[nm] = i
        p = (DATA_PROCESSED_DIR / rel_paths[nm]) if nm in rel_paths else (V11_DIR / f"{nm}.npz")
        actual = sha256_file(p)
        if actual != expected_hashes[nm]:
            raise RuntimeError(f"SHA256 mismatch for {p}: expected {expected_hashes[nm]}, got {actual}")
        z = np.load(p, allow_pickle=True)
        test_list.append(np.asarray(z["test"], dtype=np.float32))
    print(f"[make_submission] Verified SHA256 for all {len(names)} model artifacts ({version}).")

    test_stack = np.stack(test_list, axis=0).astype(np.float64)  # (M, 16, 54, 33)
    mode = manifest.get("mode", "global_simplex")
    if mode == "horizon_simplex" and manifest.get("horizon_weights") is not None:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        hw = np.asarray(manifest["horizon_weights"], dtype=np.float64)
        for bi, (lo, hi) in enumerate(manifest["horizon_bands"]):
            pred_log[lo:hi] = np.tensordot(hw[bi], test_stack[:, lo:hi], axes=(0, 0))
    elif weights.ndim == 1:
        pred_log = np.tensordot(weights, test_stack, axes=(0, 0))
    else:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        for fi in range(N_FAMILIES):
            pred_log[:, :, fi] = np.tensordot(weights[fi], test_stack[:, :, :, fi], axes=(0, 0))

    # Optional nested SCHOOL targeted route
    if manifest.get("use_school_route") and manifest.get("school_models"):
        s_idx = [name_to_idx[nm] for nm in manifest["school_models"]]
        pred_log[:, :, panel.school_idx] = np.mean(test_stack[s_idx, :, :, panel.school_idx], axis=0)

    # Optional CV-gated HOME APPLIANCES EB shrinkage cap
    if manifest.get("use_home_appl_eb_cap") and manifest.get("home_appl_cfg"):
        ha_idx = panel.family_to_idx["HOME APPLIANCES"]
        factor = float(manifest["home_appl_cfg"].get("factor", 1.0))
        cut = 1688
        raw = panel.raw_sales[:cut, :, ha_idx]
        op = panel.opened[:cut]
        m7 = raw[cut - 7 : cut][op[cut - 7 : cut]].mean()
        m28 = raw[cut - 28 : cut][op[cut - 28 : cut]].mean()
        if m28 > 0.05 and m7 < 0.75 * m28:
            ratio = float(np.clip((m7 / m28) ** (0.5 * factor), 0.55, 1.0))
            pred_log[:, :, ha_idx] = np.log1p(np.expm1(pred_log[:, :, ha_idx]) * ratio)
            print(f"[make_submission] Applied HOME APPLIANCES EB cap ratio={ratio:.4f}")

    # Optional CV-gated ultra-sparse promo==0 scaling
    if manifest.get("use_sparse_nonpromo_cal") and manifest.get("sparse_cal_cfg"):
        from src.features_v12 import load_promos_v12
        cfg = manifest["sparse_cal_cfg"]
        zthresh = float(cfg["zero_thresh"])
        alpha = float(cfg["alpha"])
        cut = 1688
        lo = max(0, cut - 180)
        op = panel.opened[lo:cut, :, None]
        zrate = ((panel.raw_sales[lo:cut] == 0.0) & op).sum(axis=0) / np.maximum(op.sum(axis=0), 1.0)
        ultra = zrate > zthresh
        pr_t = load_promos_v12(panel, "TEST")[1688:1704]
        mask = (pr_t == 0.0) & ultra[None, :, :]
        pred_log[mask] = pred_log[mask] * alpha
        print(f"[make_submission] Applied sparse promo==0 scaling alpha={alpha} on {int(mask.sum())} test cells")

    # Optional legacy v11 bias table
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
    oof_ens_path = (DATA_PROCESSED_DIR / version / f"oof_ensemble_{version}.npy")
    oof_metrics = None
    if oof_ens_path.is_file():
        oof_ens = np.load(oof_ens_path)
        oof_metrics = evaluate_oof_v11(oof_ens, panel, label=f"{version}_final_oof")

    sch_idx = panel.school_idx
    hist_sch = panel.raw_sales[1673:1688, :, sch_idx].mean(axis=0)
    top7 = np.argsort(hist_sch)[-7:]
    sch7_mean = float(pred_sales[:, top7, sch_idx].mean())

    daily_mean = {
        panel.dates[1688 + k].strftime("%Y-%m-%d"): round(float(pred_sales[k].mean()), 2)
        for k in (0, 14, 15)
    }
    receipt = {
        "version": version,
        "mode": mode,
        "use_school_route": bool(manifest.get("use_school_route", False)),
        "use_home_appl_eb_cap": bool(manifest.get("use_home_appl_eb_cap", False)),
        "use_sparse_nonpromo_cal": bool(manifest.get("use_sparse_nonpromo_cal", False)),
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
        "oof_f4_32f": round(float(oof_metrics["f4_32f"]), 5) if oof_metrics else None,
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
