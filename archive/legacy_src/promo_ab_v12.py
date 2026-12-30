"""Step 1 (v12): Isolated-blanks promotion repair A/B test on F3, F4, S16.

Always keeps `whole=True` chain-wide anomaly repair (forensically proven for 2017-08-16:
PRODUCE median 66 -> 248, cross-store log std 0.34 -> 0.117).
Tests whether repairing `isolated_blanks` (single-store 0-promo days flanked by active days)
actually improves out-of-sample sales RMSLE on F3 (07-27/28), F4 (08-01/07), and S16 (08-24)
using an exact apples-to-apples 1-seed `nn_hurdle_matched` comparison.

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.promo_ab_v12`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    HORIZON,
    REPORTS_DIR,
    V11_DIR,
    DATA_PROCESSED_DIR,
    get_repaired_promos_for_fold,
    load_panel_v11,
)
from src.panel_data_v11 import StoreHistoryV11
from src.promo_imputer_v11 import HistoricalSchedules, unusual_schedule
from src.train_panel_nn_v11 import _train_hurdle_one

V12_DIR = DATA_PROCESSED_DIR / "v12"


def build_whole_only_promos(panel, device: torch.device) -> tuple[dict[str, np.ndarray], dict[str, list[dict]]]:
    """Build promo arrays repairing ONLY `whole=True` chain-wide broadcast anomalies."""
    out: dict[str, np.ndarray] = {}
    recs: dict[str, list[dict]] = {}
    for fs in ALL_FOLDS_AND_TEST:
        raw = panel.promos[: fs.cutoff + HORIZON].copy()
        hist_jobs, hor_jobs = [], []
        for day in range(56, fs.cutoff + HORIZON):
            if unusual_schedule(raw, day):
                stores = np.arange(raw.shape[1], dtype=np.int64)
                if day < fs.cutoff:
                    hist_jobs.append((day, stores))
                else:
                    hor_jobs.append((day, stores))
        rep = raw.copy()
        f_recs = []
        if hist_jobs or hor_jobs:
            hs = HistoricalSchedules(raw, panel.dates, panel.store_meta, cutoff=fs.cutoff, horizon=HORIZON)
            model = hs.train(seed=923, steps=1200, device=device)
            for day, stores in hist_jobs:
                b = float(rep[day, stores].mean())
                rep[day, stores] = hs.reconstruct(model, day, stores, True, end=fs.cutoff, device=device)
                f_recs.append({"split": "hist", "date": panel.dates[day].strftime("%Y-%m-%d"), "before": round(b, 3), "after": round(float(rep[day, stores].mean()), 3)})
            for day, stores in hor_jobs:
                b = float(rep[day, stores].mean())
                rep[day, stores] = hs.reconstruct(model, day, stores, True, end=fs.cutoff + HORIZON, device=device)
                f_recs.append({"split": "horizon", "date": panel.dates[day].strftime("%Y-%m-%d"), "before": round(b, 3), "after": round(float(rep[day, stores].mean()), 3)})
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        out[fs.name] = rep[fs.cutoff : fs.cutoff + HORIZON].astype(np.float32)
        out[f"{fs.name}_hist"] = rep[: fs.cutoff].astype(np.float32)
        recs[fs.name] = f_recs
    return out, recs


def _eval_fold_hurdle(panel, fs, promos_full: np.ndarray, device: torch.device, seed: int = 892) -> np.ndarray:
    hist = StoreHistoryV11(panel, cutoff=fs.cutoff, promos_repaired=promos_full, matched=True, include_hurdle_feats=True)
    test_t = hist.horizon_features()
    rng = np.random.default_rng(seed + fs.cutoff)
    xb, cb, ib, yb, vb = hist.sampled_training(rng, n_samples=75_000, half_life_days=220.0, recency_floor=0.30, recent_prob=0.48, recent_window=290, max_lookback=1000)
    pred = _train_hurdle_one(hist, xb, cb, ib, yb, vb, test_t, seed=seed, steps=3600, batch_size=80, device=device)
    del hist, test_t, xb, cb, ib, yb, vb
    gc.collect()
    return pred


def main() -> None:
    t0 = time.time()
    V12_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[promo_ab_v12] device={device}", flush=True)

    whole_only, w_recs = build_whole_only_promos(panel, device)
    whole_path = V12_DIR / "promos_whole_only_v12.npz"
    np.savez_compressed(whole_path, **whole_only)
    print(f"Saved {whole_path} | TEST horizon jobs: {w_recs['TEST']}", flush=True)

    # Compare ONLY on the 3 folds where `isolated_blanks` fired in the horizon: F3, F4, S16
    target_folds = [fs for fs in ALL_FOLDS_AND_TEST if fs.name in ("F3", "F4", "S16")]
    v11_cache = np.load(V11_DIR / "promos_repaired_v11.npz", allow_pickle=True)
    v11_recs = json.loads((V11_DIR / "promos_repaired_v11_records.json").read_text(encoding="utf-8"))

    results = {}
    tot_sq_w, tot_sq_b, tot_n = 0.0, 0.0, 0
    flag_sq_w, flag_sq_b, flag_n = 0.0, 0.0, 0

    for fs in target_folds:
        # Build full (1704,54,33) arrays for both variants
        p_whole = panel.promos.copy()
        p_whole[: fs.cutoff] = whole_only[f"{fs.name}_hist"]
        p_whole[fs.val_start : fs.val_end + 1] = whole_only[fs.name]

        p_both = get_repaired_promos_for_fold(panel, fs.name)

        pred_w = _eval_fold_hurdle(panel, fs, p_whole, device)
        pred_b = _eval_fold_hurdle(panel, fs, p_both, device)

        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        warm = panel.opened[: fs.cutoff].any(axis=0)
        om = panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :]
        om3 = np.broadcast_to(om[:, :, None], yt.shape)

        ew = (pred_w - yt) ** 2
        eb = (pred_b - yt) ** 2
        rw = float(np.sqrt(ew[om3].mean()))
        rb = float(np.sqrt(eb[om3].mean()))
        tot_sq_w += float(ew[om3].sum())
        tot_sq_b += float(eb[om3].sum())
        tot_n += int(om3.sum())

        # Exact store-days where isolated_blanks modified the promo array
        diff_mask = (np.abs(p_both[fs.val_start : fs.val_end + 1] - p_whole[fs.val_start : fs.val_end + 1]).sum(axis=2) > 1e-4) & om
        dm3 = np.broadcast_to(diff_mask[:, :, None], yt.shape)
        rfw = float(np.sqrt(ew[dm3].mean())) if dm3.any() else float("nan")
        rfb = float(np.sqrt(eb[dm3].mean())) if dm3.any() else float("nan")
        flag_sq_w += float(ew[dm3].sum())
        flag_sq_b += float(eb[dm3].sum())
        flag_n += int(dm3.sum())

        results[fs.name] = {
            "whole_only_rmsle": round(rw, 5),
            "with_blanks_rmsle": round(rb, 5),
            "delta_blanks_minus_whole": round(rb - rw, 5),
            "flagged_store_days": int(diff_mask.sum()),
            "flagged_whole_rmsle": round(rfw, 5),
            "flagged_blanks_rmsle": round(rfb, 5),
        }
        print(
            f"  {fs.name}: whole_only={rw:.5f} vs with_blanks={rb:.5f} (delta={rb-rw:+.5f}) | "
            f"flagged_sd={int(diff_mask.sum())}: whole={rfw:.5f} vs blanks={rfb:.5f}",
            flush=True,
        )

    ov_w = float(np.sqrt(tot_sq_w / tot_n))
    ov_b = float(np.sqrt(tot_sq_b / tot_n))
    fl_w = float(np.sqrt(flag_sq_w / max(flag_n, 1)))
    fl_b = float(np.sqrt(flag_sq_b / max(flag_n, 1)))
    # Keep isolated_blanks ONLY if it strictly beats whole_only both overall and on flagged store-days
    winner = "with_blanks" if (ov_b < ov_w and fl_b <= fl_w) else "whole_only"
    print(f"\n[A/B SUMMARY] overall: whole_only={ov_w:.5f} vs with_blanks={ov_b:.5f} | flagged: whole={fl_w:.5f} vs blanks={fl_b:.5f} -> WINNER={winner}")

    dst = V12_DIR / "promos_v12.npz"
    if winner == "whole_only":
        np.savez_compressed(dst, **whole_only)
    else:
        np.savez_compressed(dst, **{k: v11_cache[k] for k in v11_cache.files})

    summary = {
        "winner": winner,
        "overall_whole_only": round(ov_w, 5),
        "overall_with_blanks": round(ov_b, 5),
        "flagged_whole_only": round(fl_w, 5),
        "flagged_with_blanks": round(fl_b, 5),
        "flagged_rows": int(flag_n),
        "per_fold": results,
        "test_whole_only_jobs": w_recs["TEST"],
        "test_v11_jobs": [r for r in v11_recs["TEST"] if r["split"] == "horizon"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "promo_ab_v12.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved winning promo cache to {dst} and report to reports/promo_ab_v12.json ({time.time()-t0:.1f}s).")


if __name__ == "__main__":
    main()
