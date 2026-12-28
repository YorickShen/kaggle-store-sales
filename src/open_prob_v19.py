"""H3 utility: Strictly causal store opening probability `predict_open_probability`.

Pure NumPy utility testable in both `store-sales` and `bupt_dl`. Estimates the probability
that store `s` is open on horizon day `cutoff + h` (`h=0..15`) strictly from `panel.opened[:cutoff]`,
using trailing open/closed run lengths and empirical closure/reopening hazards.

Returns `1.0` for stores with long unbroken open streaks (no spurious shrinkage on healthy stores)
and smooth hazard `< 1.0` only for recently closed, ramping, or historically intermittent stores.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.open_prob_v19 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.open_prob_v19 --eval-v18
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_STORES,
    PanelV11,
    evaluate_oof_v11,
    load_panel_v11,
)


def predict_open_probability(
    panel: PanelV11,
    cutoff: int,
    run_lengths: bool = True,
    horizon: int = HORIZON,
    prior_alpha: float = 2.0,
) -> np.ndarray:
    """Return `(horizon, 54)` float32 open probability strictly using `panel.opened[:cutoff]`."""
    op = panel.opened[:cutoff]  # (cutoff, 54)
    # Exclude Jan 1 universal closures when estimating ordinary-day hazard
    d_jan1 = (panel.dates[:cutoff].month == 1) & (panel.dates[:cutoff].day == 1)
    ord_mask = ~d_jan1
    probs = np.ones((horizon, N_STORES), dtype=np.float32)

    for s in range(N_STORES):
        hist = op[:, s]
        # Store not yet opened before cutoff (cold-start)
        first_idx = np.where(hist)[0]
        if len(first_idx) == 0:
            probs[:, s] = 0.0
            continue
        f0 = int(first_idx[0])
        h_s = hist[f0:]
        m_s = ord_mask[f0:]
        h_ord = h_s[m_s]
        if len(h_ord) < 14:
            probs[:, s] = 1.0
            continue

        # Check recent unbroken streak; healthy long-open stores stay strictly 1.0
        if run_lengths:
            closed_pos = np.where(~h_ord)[0]
            open_streak = len(h_ord) if len(closed_pos) == 0 else (len(h_ord) - 1 - int(closed_pos[-1]))
            if open_streak >= 180:
                probs[:, s] = 1.0
                continue
            # Also handle currently closed store (run length of closure)
            open_pos = np.where(h_ord)[0]
            closed_streak = len(h_ord) if len(open_pos) == 0 else (len(h_ord) - 1 - int(open_pos[-1]))
        else:
            open_streak = 0
            closed_streak = 0

        # Empirical 1-step Markov transition probabilities (with conservative prior toward open)
        prev = h_ord[:-1]
        nxt = h_ord[1:]
        oo = float((prev & nxt).sum())
        oc = float((prev & (~nxt)).sum())
        co = float(((~prev) & nxt).sum())
        cc = float(((~prev) & (~nxt)).sum())

        # Conservative Empirical-Bayes smoothing favoring open=1.0 for normal retail stores
        p_stay_open = (oo + 30.0) / (oo + oc + 30.0 + 0.05)
        p_reopen = (co + prior_alpha * 0.15) / (co + cc + prior_alpha)

        if run_lengths and closed_streak > 0:
            # Store ended closed: propagate 2-state Markov chain
            p_state = 0.0
        elif run_lengths and open_streak >= 60:
            probs[:, s] = 1.0
            continue
        else:
            p_state = 1.0

        for h in range(horizon):
            p_state = p_state * p_stay_open + (1.0 - p_state) * p_reopen
            probs[h, s] = float(np.clip(p_state, 0.0, 1.0))

    # Jan-1 deterministic closure if horizon ever crosses Jan 1
    fut_dates = panel.dates[cutoff : cutoff + horizon]
    jan1_fut = (fut_dates.month == 1) & (fut_dates.day == 1)
    if jan1_fut.any():
        probs[jan1_fut] = 0.0
    return probs


def _dual_self_test(panel: PanelV11) -> None:
    rng = np.random.default_rng(1908)
    for label, o in (("F4_eval", FOLDS_V11[3].cutoff), ("inner_1576", 1576)):
        pan_p = copy.copy(panel)
        rs = panel.raw_sales.copy()
        rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        op = panel.opened.copy()
        op[o:] = ~op[o:]
        pan_p.raw_sales = rs
        pan_p.log_sales = np.log1p(rs).astype(np.float32)
        pan_p.opened = op

        p1 = predict_open_probability(panel, o, run_lengths=True)
        p2 = predict_open_probability(pan_p, o, run_lengths=True)
        d = float(np.max(np.abs(p1 - p2)))
        assert d == 0.0, f"{label} leaked: max_abs_diff={d}"
        assert p1.shape == (HORIZON, N_STORES) and np.isfinite(p1).all()
        lt1 = int((p1 < 0.999).any(axis=0).sum())
        print(f"[self-test] open_prob_v19 {label} (o={o}): max_abs_diff={d:.1f} (stores<0.999={lt1}, min={p1.min():.4f})", flush=True)
    print("[open_prob_v19] Dual counterfactual self-test PASSED.", flush=True)


def _eval_on_v18(panel: PanelV11) -> None:
    v18 = np.load(DATA_PROCESSED_DIR / "v18" / "oof_ensemble_v18.npy").astype(np.float32)
    m_base = evaluate_oof_v11(v18, panel, label="v18_raw", verbose=True)
    v18_p = v18.copy()
    for f in FOLDS_V11:
        p = predict_open_probability(panel, f.cutoff, run_lengths=True)
        v18_p[f.index] = v18[f.index] * p[:, :, None]
        lt1 = np.where((p < 0.999).any(axis=0))[0]
        if len(lt1):
            print(f"  {f.name}: adjusted stores={[int(panel.stores[i]) for i in lt1]} min_p={p[:, lt1].min():.4f}", flush=True)
    m_adj = evaluate_oof_v11(v18_p, panel, label="v18_x_open_prob", verbose=True)
    print(
        f"  Delta: dF4_all={m_adj['f4_all33'] - m_base['f4_all33']:+.6f} "
        f"dAll6o={m_adj['all6_open'] - m_base['all6_open']:+.6f} "
        f"dS15={m_adj['s15_open'] - m_base['s15_open']:+.6f} "
        f"dS16={m_adj['s16_open'] - m_base['s16_open']:+.6f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--eval-v18", action="store_true")
    args = parser.parse_args()
    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _dual_self_test(panel)
    if args.eval_v18:
        _eval_on_v18(panel)


if __name__ == "__main__":
    main()
