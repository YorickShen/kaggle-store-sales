"""Verification suite for Store Sales autoresearch guardrails, immutable judge, and skill scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKILL_SCRIPTS = Path("D:/skill/kaggle-autoresearch/scripts")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_v11 import FOLDS_V11, N_DAYS, TEST_FOLD_V11, evaluate_oof_v11, load_panel_v11  # noqa: E402


def test_immutable_cv_invariants() -> None:
    panel = load_panel_v11(verify_dates=True)
    assert len(panel.dates) == N_DAYS == 1704
    assert len(FOLDS_V11) == 6
    assert TEST_FOLD_V11.expected_val_start == "2017-08-16"
    assert TEST_FOLD_V11.expected_val_end == "2017-08-31"
    for f in FOLDS_V11:
        assert f.cutoff == f.train_end + 1 == f.val_start
        assert f.val_end - f.val_start + 1 == 16


def test_v16_champion_oof_reproduces_metrics() -> None:
    v16_oof_path = PROJECT_ROOT / "data" / "processed" / "v16" / "oof_ensemble_v16.npy"
    assert v16_oof_path.exists(), "Expected v16 champion OOF file"
    panel = load_panel_v11(verify_dates=True)
    oof = np.load(v16_oof_path)
    metrics = evaluate_oof_v11(oof, panel, label="v16_test", verbose=False)
    assert abs(metrics["f4_all33"] - 0.371206) < 1e-4
    assert abs(metrics["all6_open"] - 0.374790) < 1e-4
    assert abs(metrics["seasonal_open"] - 0.382241) < 1e-4


def test_leakage_scanner_detects_lookahead_and_respects_allow_tag(tmp_path: Path) -> None:
    bad_py = tmp_path / "bad_ts.py"
    bad_py.write_text(
        "import pandas as pd\n"
        "def make(df):\n"
        "    x = df['sales'].shift(-1)\n"
        "    y = df['oil'].bfill()\n"
        "    z = df['sales'].rolling(7, center=True).mean()\n"
        "    return x, y, z\n",
        encoding="utf-8",
    )
    proc_bad = subprocess.run(
        [sys.executable, str(SKILL_SCRIPTS / "leakage_scan.py"), str(bad_py), "--timeseries"],
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 1
    assert "ts_negative_shift" in proc_bad.stdout
    assert "ts_bfill" in proc_bad.stdout
    assert "ts_centered_rolling" in proc_bad.stdout

    good_py = tmp_path / "good_ts.py"
    good_py.write_text(
        "import pandas as pd\n"
        "def make(train_fold):\n"
        "    x = train_fold['sales'].shift(16)\n"
        "    h = train_fold['is_holiday'].shift(-1)  # causal-known-future\n"
        "    o = train_fold['oil'].ffill()\n"
        "    return x, h, o\n",
        encoding="utf-8",
    )
    proc_good = subprocess.run(
        [sys.executable, str(SKILL_SCRIPTS / "leakage_scan.py"), str(good_py), "--timeseries", "--strict"],
        capture_output=True,
        text=True,
    )
    assert proc_good.returncode == 0


def test_ledger_cli_and_stagnation_alert(tmp_path: Path) -> None:
    ledger = tmp_path / "results.tsv"
    cli = str(SKILL_SCRIPTS / "ledger.py")
    subprocess.run([sys.executable, cli, "init", str(ledger)], check=True)
    subprocess.run(
        [
            sys.executable, cli, "add", str(ledger),
            "--exp-id", "base", "--family", "ensemble", "--hypothesis", "anchor",
            "--cv", "0.37121", "--cv-secondary", "0.37479", "--status", "baseline",
        ],
        check=True,
    )
    for i in range(5):
        subprocess.run(
            [
                sys.executable, cli, "add", str(ledger),
                "--exp-id", f"try_{i}", "--family", "gbdt", "--hypothesis", f"idea {i}",
                "--cv", "0.37500", "--status", "revert",
            ],
            check=True,
        )
    proc = subprocess.run(
        [sys.executable, cli, "summary", str(ledger), "--direction", "min", "--stagnation", "5"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Champion : base" in proc.stdout
    assert "Stagnation detected" in proc.stdout


def test_hardened_judge_gate_rejects_v17_regression() -> None:
    """Ensure the v18 hardened gate catches all v17 CV-to-LB failure modes."""
    v17_oof = PROJECT_ROOT / "data" / "processed" / "v17" / "oof_ensemble_v17.npy"
    v17_manifest = PROJECT_ROOT / "reports" / "ensemble_summary_v17.json"
    v17_sub = PROJECT_ROOT / "submissions" / "sub_v17.csv"
    if not (v17_oof.exists() and v17_manifest.exists() and v17_sub.exists()):
        return
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "autoresearch" / "judge_gate.py"),
            "--oof-npy",
            str(v17_oof),
            "--mode",
            "ensemble",
            "--manifest",
            str(v17_manifest),
            "--sub",
            str(v17_sub),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "VERDICT   : REJECT" in proc.stdout
    assert "PROXIMAL F4 regressed" in proc.stdout
    assert "PROXIMAL S16 regressed" in proc.stdout
    assert "F4_SCH regressed" in proc.stdout
    assert "zero_mse_share regressed" in proc.stdout
    assert "Chronos-3 family over-concentrated" in proc.stdout
    assert "TEST_logm drifted" in proc.stdout

