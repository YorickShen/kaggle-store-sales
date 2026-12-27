#!/usr/bin/env python3
"""Read-only judge & promotion gate wrapping src/cv_v11.py for Store Sales autoresearch.

Works in both `store-sales` and `bupt_dl` Conda environments (pure NumPy/Pandas).

Examples:
  # Evaluate a new single-model .npz artifact and check residual diversity vs v16:
  python autoresearch/judge_gate.py --npz data/processed/v17/my_model_v17.npz --scan-script src/train_my_model_v17.py

  # Evaluate a new ensemble OOF .npy against the v16 champion bar:
  python autoresearch/judge_gate.py --oof-npy data/processed/v17/oof_ensemble_v17.npy --mode ensemble

  # Also append result to autoresearch/results.tsv:
  python autoresearch/judge_gate.py --npz data/processed/v17/my_model_v17.npz \
      --log --exp-id v17_01 --parent v16_champ --family residual_gbdt --hypothesis "LGB on Chronos3 residual" --runtime 180
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_v11 import (  # noqa: E402
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    sha256_file,
)

# Locked v16 champion metrics (from reports/ensemble_summary_v16.json)
V16_CHAMPION = {
    "f4_all33": 0.371206,
    "f4_32f": 0.366411,
    "f4_school": 0.500984,
    "seasonal_open": 0.382241,
    "all6_open": 0.374790,
    "zero_mse_share": 0.188653,
    "h9_16": 0.378325,
    "worst3": {
        "LINGERIE": 0.612141,
        "GROCERY II": 0.568457,
        "CELEBRATION": 0.528901,
    },
}

V16_OOF_PATH = PROJECT_ROOT / "data" / "processed" / "v16" / "oof_ensemble_v16.npy"
SKILL_SCRIPTS_DIR = Path("D:/skill/kaggle-autoresearch/scripts")
DEFAULT_LEDGER = PROJECT_ROOT / "autoresearch" / "results.tsv"

EXPECTED_OOF_SHAPE = (len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES)
EXPECTED_TEST_SHAPE = (HORIZON, N_STORES, N_FAMILIES)


def _check_integrity(oof: np.ndarray, test: np.ndarray | None) -> list[str]:
    issues: list[str] = []
    if oof.shape != EXPECTED_OOF_SHAPE:
        issues.append(f"Bad OOF shape {oof.shape}, expected {EXPECTED_OOF_SHAPE}")
    if not np.isfinite(oof).all():
        issues.append("OOF contains NaN or Inf")
    if float(np.min(oof)) < -1e-4 or float(np.max(oof)) > 18.0:
        issues.append(f"OOF out of valid log1p range [0, 18]: [{np.min(oof):.4f}, {np.max(oof):.4f}]")
    if float(np.std(oof)) < 0.5:
        issues.append(f"Degenerate low-variance OOF (std={np.std(oof):.4f})")
    if test is not None:
        if test.shape != EXPECTED_TEST_SHAPE:
            issues.append(f"Bad TEST shape {test.shape}, expected {EXPECTED_TEST_SHAPE}")
        if not np.isfinite(test).all():
            issues.append("TEST contains NaN or Inf")
        if float(np.min(test)) < -1e-4 or float(np.max(test)) > 18.0:
            issues.append(f"TEST out of valid log1p range [0, 18]: [{np.min(test):.4f}, {np.max(test):.4f}]")
        if float(np.std(test)) < 0.5:
            issues.append(f"Degenerate low-variance TEST (std={np.std(test):.4f})")
    return issues


def _residual_corr_vs_v16(oof: np.ndarray, y_log: np.ndarray, school_idx: int) -> dict[str, float]:
    if not V16_OOF_PATH.exists():
        return {"corr_f4_all33": float("nan"), "corr_f4_32f": float("nan")}
    v16 = np.load(V16_OOF_PATH).astype(np.float64)
    if v16.shape != oof.shape:
        return {"corr_f4_all33": float("nan"), "corr_f4_32f": float("nan")}
    r_cand = (np.clip(oof[:4], 0.0, None) - y_log[:4]).astype(np.float64)
    r_v16 = (np.clip(v16[:4], 0.0, None) - y_log[:4]).astype(np.float64)

    corr_all = float(np.corrcoef(r_cand.ravel(), r_v16.ravel())[0, 1])
    mask32 = np.ones(N_FAMILIES, dtype=bool)
    mask32[school_idx] = False
    corr_32 = float(np.corrcoef(r_cand[:, :, :, mask32].ravel(), r_v16[:, :, :, mask32].ravel())[0, 1])
    return {"corr_f4_all33": corr_all, "corr_f4_32f": corr_32}


def _classify(metrics: dict[str, Any], corr: dict[str, float], mode: str) -> tuple[str, str]:
    f4 = metrics["f4_all33"]
    f4_32 = metrics["f4_32f"]
    seas = metrics["seasonal_open"]
    all6 = metrics["all6_open"]
    z_share = metrics["zero_mse_share"]
    fam = metrics["family_rmsle"]
    corr_32 = corr.get("corr_f4_32f", float("nan"))

    # Anomaly circuit breaker against target/future leakage
    if f4 < 0.340 or f4_32 < 0.335:
        return "ALARM_CHECK_LEAKAGE", f"Implausible RMSLE jump (F4_all33={f4:.5f}); audit for leakage!"

    if mode == "ensemble":
        beats_f4 = f4 < V16_CHAMPION["f4_all33"] - 1e-6
        beats_all6 = all6 < V16_CHAMPION["all6_open"] - 1e-6
        seas_ok = seas <= V16_CHAMPION["seasonal_open"] + 0.00010
        if beats_f4 and beats_all6 and seas_ok:
            return (
                "PROMOTE_CHAMPION",
                f"Beats v16 (dF4={f4 - V16_CHAMPION['f4_all33']:+.5f}, dAll6={all6 - V16_CHAMPION['all6_open']:+.5f}, dSeas={seas - V16_CHAMPION['seasonal_open']:+.5f})",
            )
        return (
            "REJECT",
            f"Did not clear all ensemble gates (dF4={f4 - V16_CHAMPION['f4_all33']:+.5f}, dAll6={all6 - V16_CHAMPION['all6_open']:+.5f}, dSeas={seas - V16_CHAMPION['seasonal_open']:+.5f})",
        )

    # Single-model diversity & strength gates
    reasons: list[str] = []
    if f4_32 <= 0.3780:
        reasons.append(f"strong standalone F4_32f={f4_32:.5f}<=0.3780")
    if np.isfinite(corr_32) and corr_32 < 0.955 and f4_32 <= 0.3880:
        reasons.append(f"orthogonal diversity corr_32f={corr_32:.4f}<0.955 & F4_32f={f4_32:.5f}<=0.3880")
    if z_share < 0.180 and f4_32 <= 0.3920:
        reasons.append(f"low zero_mse_share={z_share:.4f}<0.180")
    for w_fam, bar in V16_CHAMPION["worst3"].items():
        if fam.get(w_fam, 9.9) < bar - 0.003:
            reasons.append(f"beats v16 on {w_fam} ({fam[w_fam]:.4f} < {bar:.4f})")

    if reasons:
        return "PROMOTE_DIVERSE_MEMBER", "; ".join(reasons)
    return "REJECT", f"F4_32f={f4_32:.5f}, corr_32f={corr_32:.4f}, zero_mse_share={z_share:.4f} did not clear member gates"


def _run_static_scan(script_path: Path) -> int:
    scanner = SKILL_SCRIPTS_DIR / "leakage_scan.py"
    if not scanner.exists():
        print(f"[WARN] Scanner not found at {scanner}; skipping static scan.")
        return 0
    proc = subprocess.run(
        [sys.executable, str(scanner), str(script_path), "--timeseries"],
        capture_output=True,
        text=True,
    )
    print("=== Static Leakage Scan ===")
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Store Sales immutable judge & promotion gate")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--npz", help="Path to model .npz (saved via save_model_preds)")
    src_group.add_argument("--oof-npy", help="Path to ensemble OOF .npy (6, 16, 54, 33)")
    parser.add_argument("--mode", choices=["model", "ensemble"], default="model")
    parser.add_argument("--label", default="")
    parser.add_argument("--scan-script", help="Optional producing Python script to static-scan for leakage")
    parser.add_argument("--json-out", help="Optional path to dump evaluation JSON")
    parser.add_argument("--log", action="store_true", help="Append verdict to autoresearch/results.tsv")
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--parent", default="v16_champ")
    parser.add_argument("--family", default="unknown")
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--runtime", type=float, default=0.0)
    args = parser.parse_args()

    if args.scan_script:
        rc = _run_static_scan(Path(args.scan_script))
        if rc != 0:
            print("[GATE FAILED] Static leakage scanner found HIGH severity issues.", file=sys.stderr)
            return 2

    test_arr: np.ndarray | None = None
    if args.npz:
        artifact_path = Path(args.npz)
        z = np.load(artifact_path, allow_pickle=True)
        oof = np.asarray(z["oof"], dtype=np.float32)
        test_arr = np.asarray(z["test"], dtype=np.float32) if "test" in z else None
    else:
        artifact_path = Path(args.oof_npy)
        oof = np.load(artifact_path).astype(np.float32)

    issues = _check_integrity(oof, test_arr)
    if issues:
        print("[GATE FAILED] Integrity check errors:", file=sys.stderr)
        for msg in issues:
            print(f"  - {msg}", file=sys.stderr)
        return 3

    panel = load_panel_v11(verify_dates=True)
    label = args.label or artifact_path.stem
    metrics = evaluate_oof_v11(oof, panel, label=label, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    corr = _residual_corr_vs_v16(oof, y_log, panel.school_idx)
    verdict, rationale = _classify(metrics, corr, mode=args.mode)
    digest = sha256_file(artifact_path)

    print("=== Gate Comparison vs v16 Champion ===")
    print(f"Artifact  : {artifact_path} (sha256={digest[:16]}...)")
    print(
        f"Delta v16 : dF4={metrics['f4_all33'] - V16_CHAMPION['f4_all33']:+.5f} | "
        f"d32f={metrics['f4_32f'] - V16_CHAMPION['f4_32f']:+.5f} | "
        f"dSeas={metrics['seasonal_open'] - V16_CHAMPION['seasonal_open']:+.5f} | "
        f"dAll6={metrics['all6_open'] - V16_CHAMPION['all6_open']:+.5f} | "
        f"dH9_16={metrics['h9_16'] - V16_CHAMPION['h9_16']:+.5f}"
    )
    print(
        f"Diversity : corr_f4_all33={corr['corr_f4_all33']:.4f} | "
        f"corr_f4_32f={corr['corr_f4_32f']:.4f} | "
        f"zero_mse_share={metrics['zero_mse_share']:.4f} (v16={V16_CHAMPION['zero_mse_share']:.4f})"
    )
    print(f"VERDICT   : {verdict} — {rationale}")

    payload = {
        "artifact": str(artifact_path),
        "sha256": digest,
        "mode": args.mode,
        "verdict": verdict,
        "rationale": rationale,
        "corr_vs_v16": corr,
        "metrics": metrics,
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.log:
        ledger_cli = SKILL_SCRIPTS_DIR / "ledger.py"
        status = "keep" if verdict in {"PROMOTE_CHAMPION", "PROMOTE_DIVERSE_MEMBER"} else ("bug" if verdict == "ALARM_CHECK_LEAKAGE" else "revert")
        notes = (
            f"verdict={verdict} F4_32f={metrics['f4_32f']:.5f} "
            f"SeasO={metrics['seasonal_open']:.5f} corr32={corr['corr_f4_32f']:.4f} "
            f"z_mse={metrics['zero_mse_share']:.4f}"
        )
        subprocess.run(
            [
                sys.executable,
                str(ledger_cli),
                "add",
                str(DEFAULT_LEDGER),
                "--exp-id",
                args.exp_id or label,
                "--parent",
                args.parent,
                "--family",
                args.family,
                "--hypothesis",
                args.hypothesis or label,
                "--cv",
                f"{metrics['f4_all33']:.6f}",
                "--cv-secondary",
                f"{metrics['all6_open']:.6f}",
                "--runtime",
                f"{args.runtime:.1f}",
                "--status",
                status,
                "--notes",
                notes,
            ],
            check=True,
        )

    return 0 if verdict in {"PROMOTE_CHAMPION", "PROMOTE_DIVERSE_MEMBER"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
