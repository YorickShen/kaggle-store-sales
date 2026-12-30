"""Thin wrapper for Store Sales v21 ensemble (delegates to `src/ensemble_v20.py`).

Loads `data/processed/v21/` alongside the locked 36-model `v20_champ` pool, supports
backward ablation via `--exclude`, Meta-Ridge alpha sweep, and prints a concise
`v21 vs v20` delta summary table.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v21
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v21 --meta-alpha 3500 --exclude nn_count_hurdle_v15
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import DATA_PROCESSED_DIR, REPORTS_DIR
from src.ensemble_v20 import main as ensemble_v20_main

V20_CHAMP_EXCLUDE = (
    "pf_lgb_ar_v19",
    "pf_lgb_direct_v20",
    "pf_xgb_ar_v19",
    "pf_xgb_ar_v20",
    "res_cat_tfm3_zgate_v18",
    "res_lgb_tfm3_zgate_v19",
    "res_lgb_tfm3_zgate_v20",
    "res_tabm_tfm3_zgate_v19",
)

V20_ANCHOR = {
    "f4_all33": 0.370461,
    "f4_32f": 0.365633,
    "f4_school": 0.500965,
    "fold_f4": 0.372568,
    "s15_open": 0.389677,
    "s16_open": 0.374211,
    "seasonal_open": 0.381994,
    "all6_open": 0.374208,
    "zero_mse_share": 0.188166,
    "h9_16": 0.377687,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c3-cap", type=float, default=0.35)
    parser.add_argument("--exclude", type=str, default="")
    parser.add_argument("--meta-version", choices=["auto", "v13", "v16", "v20"], default="v16")
    parser.add_argument("--meta-alpha", type=float, default=2000.0)
    parser.add_argument("--extra-dirs", type=str, default="v21")
    parser.add_argument("--school-max-rmsle", type=float, default=0.50145)
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v21.json"))
    parser.add_argument("--oof-out", type=str, default=str(DATA_PROCESSED_DIR / "v21" / "oof_ensemble_v21.npy"))
    parser.add_argument("--quiet-models", action="store_true")
    args = parser.parse_args()

    user_excl = [x.strip() for x in args.exclude.split(",") if x.strip()]
    merged_excl = ",".join(sorted(set(V20_CHAMP_EXCLUDE) | set(user_excl)))

    argv = [
        "ensemble_v20",
        "--version", "v21",
        "--extra-dirs", args.extra_dirs,
        "--c3-cap", str(args.c3_cap),
        "--exclude", merged_excl,
        "--meta-version", args.meta_version,
        "--meta-alpha", str(args.meta_alpha),
        "--school-max-rmsle", str(args.school_max_rmsle),
        "--out", args.out,
        "--oof-out", args.oof_out,
    ]
    if args.quiet_models:
        argv.append("--quiet-models")

    sys.argv = argv
    ensemble_v20_main()

    out_p = Path(args.out)
    if out_p.is_file():
        m = json.loads(out_p.read_text(encoding="utf-8"))
        bm = m["metrics"]
        print("\n=== v21 vs v20_champ Delta Summary ===")
        rows = [
            ("F4_all33", bm["f4_all33"], V20_ANCHOR["f4_all33"]),
            ("F4_32f", bm["f4_32f"], V20_ANCHOR["f4_32f"]),
            ("All6o", bm["all6_open"], V20_ANCHOR["all6_open"]),
            ("SeasO", bm["seasonal_open"], V20_ANCHOR["seasonal_open"]),
            ("F4", bm["folds_open"]["F4"], V20_ANCHOR["fold_f4"]),
            ("S16o", bm["s16_open"], V20_ANCHOR["s16_open"]),
            ("F4_SCH", bm["f4_school"], V20_ANCHOR["f4_school"]),
            ("z_mse", bm["zero_mse_share"], V20_ANCHOR["zero_mse_share"]),
            ("H9-16", bm["h9_16"], V20_ANCHOR["h9_16"]),
        ]
        for label, cur, ref in rows:
            print(f"  {label:10s}: {cur:.5f} (v20={ref:.5f}, d={cur - ref:+.5f})")
        print(f"  C3_w      : {m['c3_weight']:.4f} (cap={m['c3_cap']:.2f}) | n_models={len(m['models'])}")


if __name__ == "__main__":
    main()
