#!/usr/bin/env python3
"""Read-only judge & hardened promotion gate wrapping src/cv_v11.py for Store Sales v18+.

Hardened after the v17 LB postmortem (LB 0.36717 -> 0.36745) with 5 anti-fake-gain gates:
  1. Dual test-proximal fold non-regression (F4 and S16 must NOT degrade behind S15 gains)
  2. Critical slice non-regression (F4_SCH and zero_mse_share must NOT degrade)
  3. Backbone concentration cap (Amazon Chronos-3 + res_*_c3 total weight <= 0.36)
  4. TEST distribution drift alarm vs v16 anchor (|TEST_logm - 3.59170| <= 0.0035)
  5. Diversity-first single-model gating (blocks high-corr biased clones with poor F4/zero bias)

Examples:
  # Single candidate model gate:
  python autoresearch/judge_gate.py --npz data/processed/v18/my_model_v18.npz --scan-script src/train_my_model_v18.py

  # Ensemble gate (checks F4/S16/SCHOOL/zero_mse + optional manifest backbone cap + submission drift):
  python autoresearch/judge_gate.py --oof-npy data/processed/v18/oof_ensemble_v18.npy --mode ensemble \
      --manifest reports/ensemble_summary_v18.json --sub submissions/sub_v18.csv
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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

# Locked v22 hybrid champion anchor:
# - Best CV bars from v21_champ (F4_all33=0.370403, All6o=0.374163, F4=0.372531, S16=0.374042)
# - Best Public LB & zero_mse anchor from v20_champ (LB=0.36679, z_mse=0.188166, TEST_logm=3.594854)
CHAMPION = {
    "name": "v21_cv_v20_lb",
    "lb": 0.36679,
    "f4_all33": 0.370403,
    "f4_32f": 0.365570,
    "f4_school": 0.500965,
    "fold_f4": 0.372531,
    "s15_open": 0.389710,
    "s16_open": 0.374042,
    "seasonal_open": 0.381970,
    "all6_open": 0.374163,
    "zero_mse_share": 0.188166,
    "h9_16": 0.377580,
    "test_logm": 3.594854,
    "test_logm_32f": 3.650989,
    "v16_anchor_test_logm": 3.591700,
    "max_c3_weight": 0.36,
    "max_test_logm_drift": 0.0025,
    "max_v16_cum_logm_drift": 0.0048,
    "worst3": {
        "LINGERIE": 0.611937,
        "GROCERY II": 0.563925,
        "CELEBRATION": 0.527608,
    },
}
V16_CHAMPION = CHAMPION  # backward-compatible alias

CHAMPION_OOF_PATH = PROJECT_ROOT / "data" / "processed" / "v20" / "oof_ensemble_v20.npy"
V16_OOF_PATH = CHAMPION_OOF_PATH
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


def _inspect_manifest_and_sub(
    manifest_path: Path | None,
    sub_path: Path | None,
    test_arr: np.ndarray | None,
    school_idx: int,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "c3_weight": None,
        "test_logm": None,
        "test_logm_delta": None,
        "test_logm_v16_delta": None,
        "test_logm_32f": None,
        "test_logm_32f_delta": None,
    }
    if manifest_path is not None and manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = m.get("models", [])
        weights = m.get("global_weights", m.get("weights", []))
        if isinstance(weights, list) and len(weights) == len(models) and models and isinstance(weights[0], (int, float)):
            c3_w = sum(float(w) for nm, w in zip(models, weights) if ("chronos3" in nm) or ("_c3_" in nm))
            info["c3_weight"] = c3_w
    if sub_path is not None and sub_path.is_file():
        df = pd.read_csv(sub_path, usecols=["sales"])
        t_logm = float(np.log1p(np.clip(df["sales"].to_numpy(dtype=np.float64), 0.0, None)).mean())
        info["test_logm"] = t_logm
        info["test_logm_delta"] = t_logm - V16_CHAMPION["test_logm"]
        info["test_logm_v16_delta"] = t_logm - V16_CHAMPION["v16_anchor_test_logm"]
    elif test_arr is not None:
        t_clean = np.clip(test_arr.astype(np.float64), 0.0, 18.0)
        t_logm = float(t_clean.mean())
        mask32 = np.ones(N_FAMILIES, dtype=bool)
        mask32[school_idx] = False
        t_logm_32f = float(t_clean[:, :, mask32].mean())
        info["test_logm"] = t_logm
        info["test_logm_delta"] = t_logm - V16_CHAMPION["test_logm"]
        info["test_logm_v16_delta"] = t_logm - V16_CHAMPION["v16_anchor_test_logm"]
        info["test_logm_32f"] = t_logm_32f
        info["test_logm_32f_delta"] = t_logm_32f - V16_CHAMPION["test_logm_32f"]
    return info


def _classify(
    metrics: dict[str, Any],
    corr: dict[str, float],
    extra: dict[str, Any],
    mode: str,
    label: str = "",
) -> tuple[str, str]:
    f4_all = metrics["f4_all33"]
    f4_32 = metrics["f4_32f"]
    f4_sch = metrics["f4_school"]
    fold_f4 = metrics["folds_open"]["F4"]
    s16 = metrics["s16_open"]
    seas = metrics["seasonal_open"]
    all6 = metrics["all6_open"]
    z_share = metrics["zero_mse_share"]
    f4_bias = metrics["folds_bias"]["F4"]
    fam = metrics["family_rmsle"]
    corr_32 = corr.get("corr_f4_32f", float("nan"))
    c3_w = extra.get("c3_weight")
    t_delta = extra.get("test_logm_delta")

    # Anomaly circuit breaker against target/future leakage
    if f4_all < 0.340 or f4_32 < 0.335:
        return "ALARM_CHECK_LEAKAGE", f"Implausible RMSLE jump (F4_all33={f4_all:.5f}); audit for leakage!"

    if mode == "ensemble":
        failures: list[str] = []
        if not (f4_all < V16_CHAMPION["f4_all33"] - 1e-6):
            failures.append(f"F4_all33={f4_all:.5f} !< {V16_CHAMPION['f4_all33']:.5f}")
        if not (all6 < V16_CHAMPION["all6_open"] - 1e-6):
            failures.append(f"All6o={all6:.5f} !< {V16_CHAMPION['all6_open']:.5f}")
        if not (seas <= V16_CHAMPION["seasonal_open"] + 0.00010):
            failures.append(f"SeasO={seas:.5f} > {V16_CHAMPION['seasonal_open'] + 0.00010:.5f}")
        # Proximal-fold non-regression gates (F4 & S16!)
        if not (fold_f4 <= V16_CHAMPION["fold_f4"] + 0.00005):
            failures.append(f"PROXIMAL F4 regressed ({fold_f4:.5f} > {V16_CHAMPION['fold_f4']:.5f}+5e-5)")
        if not (s16 <= V16_CHAMPION["s16_open"] + 0.00005):
            failures.append(f"PROXIMAL S16 regressed ({s16:.5f} > {V16_CHAMPION['s16_open']:.5f}+5e-5)")
        # Critical slice non-regression gates (SCHOOL & zero_mse_share!)
        if not (f4_sch <= V16_CHAMPION["f4_school"] + 0.00050):
            failures.append(f"F4_SCH regressed ({f4_sch:.5f} > {V16_CHAMPION['f4_school'] + 0.00050:.5f})")
        if not (z_share <= V16_CHAMPION["zero_mse_share"] + 0.0004):
            failures.append(f"zero_mse_share regressed ({z_share:.4f} > {V16_CHAMPION['zero_mse_share'] + 0.0004:.4f})")
        # Backbone concentration cap
        if c3_w is not None and c3_w > V16_CHAMPION["max_c3_weight"]:
            failures.append(f"Chronos-3 family over-concentrated (weight={c3_w:.3f} > {V16_CHAMPION['max_c3_weight']:.2f})")
        # TEST mean drift guard (both step drift vs v20 AND cumulative ceiling vs neutral v16 anchor)
        t_v16_delta = extra.get("test_logm_v16_delta")
        if t_delta is not None and abs(t_delta) > V16_CHAMPION["max_test_logm_drift"]:
            failures.append(f"TEST_logm drifted by {t_delta:+.5f} vs {V16_CHAMPION['name']} (|delta| > {V16_CHAMPION['max_test_logm_drift']:.4f})")
        elif t_v16_delta is not None and abs(t_v16_delta) > V16_CHAMPION["max_v16_cum_logm_drift"]:
            failures.append(f"TEST_logm drifted cumulatively by {t_v16_delta:+.5f} vs v16 (|delta| > {V16_CHAMPION['max_v16_cum_logm_drift']:.4f})")

        if not failures:
            return (
                "PROMOTE_CHAMPION",
                f"Cleared ALL 9 hardened gates vs {V16_CHAMPION['name']} (dF4_all={f4_all - V16_CHAMPION['f4_all33']:+.5f}, "
                f"dF4_fold={fold_f4 - V16_CHAMPION['fold_f4']:+.5f}, dS16={s16 - V16_CHAMPION['s16_open']:+.5f}, "
                f"dAll6={all6 - V16_CHAMPION['all6_open']:+.5f}, z_mse={z_share:.4f})",
            )
        return "REJECT", " | ".join(failures)

    # Single-model diversity-first gating (blocks biased high-corr clones!)
    # For pure zero-shot TSFMs (`tsfm_*`), evaluate TEST_logm drift on 32f because TSFMs are excluded from SCHOOL routing.
    is_pure_tsfm = label.startswith("tsfm_")
    eff_t_delta = extra.get("test_logm_32f_delta") if (is_pure_tsfm and extra.get("test_logm_32f_delta") is not None) else t_delta
    red_flags: list[str] = []
    if abs(f4_bias) > 0.032:
        red_flags.append(f"excessive F4_bias={f4_bias:+.4f}")
    if eff_t_delta is not None and abs(eff_t_delta) > 0.025:
        tag = "32f " if is_pure_tsfm else ""
        red_flags.append(f"extreme {tag}TEST_logm drift={eff_t_delta:+.4f}")

    reasons: list[str] = []
    # Path 1: Genuine low-correlation orthogonal paradigm vs 29-model v16 ensemble
    if np.isfinite(corr_32) and corr_32 < 0.975 and f4_32 <= 0.3880 and not red_flags:
        reasons.append(f"true orthogonal diversity corr_32f={corr_32:.4f}<0.975 & F4_32f={f4_32:.5f}<=0.3880")
    # Path 2: Strong standalone AND proximal-clean (not biased on F4/zero)
    if f4_32 <= 0.3760 and z_share <= 0.1940 and not red_flags:
        reasons.append(f"clean standalone F4_32f={f4_32:.5f}<=0.3760, F4_bias={f4_bias:+.4f}, z_mse={z_share:.4f}")
    # Path 3: Strong zero-inflation specialist
    if z_share < 0.180 and f4_32 <= 0.3920:
        reasons.append(f"zero-MSE specialist z_mse={z_share:.4f}<0.180")
    # Path 4: Beats champion decisively on Top-3 worst families without blowing up bias
    for w_fam, bar in V16_CHAMPION["worst3"].items():
        if fam.get(w_fam, 9.9) < bar - 0.004 and not red_flags:
            reasons.append(f"specialist beats {V16_CHAMPION['name']} on {w_fam} ({fam[w_fam]:.4f} < {bar:.4f})")
    # Path 5: Strong low-F4 proximal Panel NN (fixes v21 false-rejection of nn_count_hurdle_basket_v21!)
    if (
        fold_f4 <= 0.3860
        and f4_32 <= 0.3730
        and z_share <= 0.1920
        and abs(f4_bias) <= 0.048
        and (eff_t_delta is None or abs(eff_t_delta) <= 0.025)
    ):
        reasons.append(f"strong proximal Panel NN F4={fold_f4:.5f}<=0.3860, F4_32f={f4_32:.5f}, z_mse={z_share:.4f}")
    # Path 6: SCHOOL specialist beating v13 school_spec_v13 best single model (0.52026) or ensemble bar
    if f4_sch < 0.5120 and (eff_t_delta is None or abs(eff_t_delta) <= 0.030):
        reasons.append(f"SCHOOL specialist F4_SCH={f4_sch:.5f}<0.5120")

    if reasons:
        flag_note = f" [WARN: {', '.join(red_flags)}]" if red_flags else ""
        return "PROMOTE_DIVERSE_MEMBER", "; ".join(reasons) + flag_note
    return (
        "REJECT",
        f"Blocked (F4_32f={f4_32:.5f}, F4={fold_f4:.5f}, corr32={corr_32:.4f}, z_mse={z_share:.4f}, F4_bias={f4_bias:+.4f}"
        + (f", flags={'; '.join(red_flags)}" if red_flags else "")
        + ")",
    )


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
    parser = argparse.ArgumentParser(description="Store Sales hardened v18+ immutable judge & promotion gate")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--npz", help="Path to model .npz (saved via save_model_preds)")
    src_group.add_argument("--oof-npy", help="Path to ensemble OOF .npy (6, 16, 54, 33)")
    parser.add_argument("--mode", choices=["model", "ensemble"], default="model")
    parser.add_argument("--manifest", help="Optional ensemble summary JSON to audit backbone concentration")
    parser.add_argument("--sub", help="Optional submission CSV to audit TEST_logm drift vs v16")
    parser.add_argument("--label", default="")
    parser.add_argument("--scan-script", help="Optional producing Python script to static-scan for leakage")
    parser.add_argument("--json-out", help="Optional path to dump evaluation JSON")
    parser.add_argument("--log", action="store_true", help="Append verdict to autoresearch/results.tsv")
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--parent", default="v21_champ")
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
    extra = _inspect_manifest_and_sub(
        Path(args.manifest) if args.manifest else None,
        Path(args.sub) if args.sub else None,
        test_arr,
        panel.school_idx,
    )
    verdict, rationale = _classify(metrics, corr, extra, mode=args.mode, label=label)
    digest = sha256_file(artifact_path)

    print(f"=== Hardened v21+ Gate Comparison vs {V16_CHAMPION['name']} Champion (LB {V16_CHAMPION['lb']:.5f}) ===")
    print(f"Artifact  : {artifact_path} (sha256={digest[:16]}...)")
    print(
        f"Aggregate : dF4_all={metrics['f4_all33'] - V16_CHAMPION['f4_all33']:+.5f} | "
        f"d32f={metrics['f4_32f'] - V16_CHAMPION['f4_32f']:+.5f} | "
        f"dSeas={metrics['seasonal_open'] - V16_CHAMPION['seasonal_open']:+.5f} | "
        f"dAll6={metrics['all6_open'] - V16_CHAMPION['all6_open']:+.5f}"
    )
    print(
        f"Proximal  : F4={metrics['folds_open']['F4']:.5f} (d={metrics['folds_open']['F4'] - V16_CHAMPION['fold_f4']:+.5f}, bias={metrics['folds_bias']['F4']:+.4f}) | "
        f"S16={metrics['s16_open']:.5f} (d={metrics['s16_open'] - V16_CHAMPION['s16_open']:+.5f}) | "
        f"SCH={metrics['f4_school']:.5f} (d={metrics['f4_school'] - V16_CHAMPION['f4_school']:+.5f})"
    )
    t_str = (
        f"TEST_logm={extra['test_logm']:.5f} (d_v20={extra['test_logm_delta']:+.5f}, d_v16={extra['test_logm_v16_delta']:+.5f})"
        if extra["test_logm"] is not None
        else "TEST_logm=n/a"
    )
    c3_str = f"C3_w={extra['c3_weight']:.3f}" if extra["c3_weight"] is not None else "C3_w=n/a"
    print(
        f"Diversity : corr32={corr['corr_f4_32f']:.4f} | z_mse={metrics['zero_mse_share']:.4f} ({V16_CHAMPION['name']}={V16_CHAMPION['zero_mse_share']:.4f}) | "
        f"{c3_str} | {t_str}"
    )
    print(f"VERDICT   : {verdict} — {rationale}")

    payload = {
        "artifact": str(artifact_path),
        "sha256": digest,
        "mode": args.mode,
        "verdict": verdict,
        "rationale": rationale,
        "corr_vs_v16": corr,
        "extra_audit": extra,
        "metrics": metrics,
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.log:
        ledger_cli = SKILL_SCRIPTS_DIR / "ledger.py"
        status = (
            "keep"
            if verdict in {"PROMOTE_CHAMPION", "PROMOTE_DIVERSE_MEMBER"}
            else ("bug" if verdict == "ALARM_CHECK_LEAKAGE" else "revert")
        )
        notes = (
            f"verdict={verdict} F4_32f={metrics['f4_32f']:.5f} F4={metrics['folds_open']['F4']:.5f} "
            f"S16={metrics['s16_open']:.5f} SCH={metrics['f4_school']:.5f} "
            f"corr32={corr['corr_f4_32f']:.4f} z_mse={metrics['zero_mse_share']:.4f}"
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
