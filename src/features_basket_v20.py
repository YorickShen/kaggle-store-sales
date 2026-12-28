"""Strictly causal cross-family basket promotion spillover features for v20.

Exploits 100% known future `onpromotion` across all 33 families inside each store
(zero external data, zero target leakage):
  1. 6-dim causal SVD/PCA of contemporaneous 33-family log1p(onpromotion) matrix,
     fitted strictly on opened store-days `< cutoff` with canonical sign orientation.
  2. 10 traffic-driver promo channels: log1p(onpromotion) and causal 14-day delta
     (`lp[t] - mean(lp[max(0,t-14):t])`) for PRODUCE, BEVERAGES, GROCERY I,
     CLEANING, and DAIRY.
  3. 4 store aggregate promo channels: store mean log-promo, active promo fraction,
     causal 14-day delta, and 1-day delta.

Output shape: `(cutoff + HORIZON, N_STORES, 20)` float32.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.features_basket_v20 --self-test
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
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    load_panel_v11,
)
from src.features_v12 import load_promos_v12

TRAFFIC_DRIVERS: tuple[str, ...] = (
    "PRODUCE",
    "BEVERAGES",
    "GROCERY I",
    "CLEANING",
    "DAIRY",
)


def _causal_roll_mean(arr: np.ndarray, win: int = 14) -> np.ndarray:
    """Trailing causal mean strictly `< t` along axis 0 (`t=0` returns `0.0`)."""
    T = arr.shape[0]
    cs = np.zeros((T + 1,) + arr.shape[1:], dtype=np.float64)
    cs[1:] = np.cumsum(arr.astype(np.float64), axis=0)
    idx = np.arange(T)
    lo = np.maximum(0, idx - win)
    denom = np.maximum(idx - lo, 1).astype(np.float64)
    shape = (T,) + (1,) * (arr.ndim - 1)
    out = (cs[idx] - cs[lo]) / denom.reshape(shape)
    out[0] = 0.0
    return out.astype(np.float32)


def compute_causal_basket_promos(
    panel: PanelV11,
    promos_fold: np.ndarray,
    cutoff: int,
    n_components: int = 6,
) -> np.ndarray:
    """Compute `(cutoff + HORIZON, N_STORES, 20)` strictly causal basket promo features.

    PCA/SVD loadings are fitted exclusively on `opened[:cutoff]` days `< cutoff`.
    Promo values are truncated to `[:cutoff + HORIZON]` (known horizon covariates).
    """
    T_end = cutoff + HORIZON
    if T_end > promos_fold.shape[0]:
        raise ValueError(f"promos_fold length {promos_fold.shape[0]} < T_end {T_end}")
    if cutoff <= 1:
        raise ValueError(f"cutoff must be > 1, got {cutoff}")

    lp = np.log1p(np.clip(promos_fold[:T_end], 0.0, None)).astype(np.float32)
    op_fit = panel.opened[:cutoff]

    # 1. 6-dim Causal PCA/SVD fitted strictly on opened store-days < cutoff
    X_fit = lp[:cutoff][op_fit].astype(np.float64)  # (N_open, 33)
    if X_fit.shape[0] < 2:
        raise ValueError(f"Not enough open store-days before cutoff={cutoff}: {X_fit.shape[0]}")
    mu = X_fit.mean(axis=0)
    sd = np.maximum(X_fit.std(axis=0), 1e-3)
    Z_fit = (X_fit - mu) / sd
    cov = (Z_fit.T @ Z_fit) / float(max(X_fit.shape[0] - 1, 1))
    cov = 0.5 * (cov + cov.T)
    _, eigvecs = np.linalg.eigh(cov)
    V = eigvecs[:, -n_components:][:, ::-1].copy()  # (33, n_components)
    # Canonical sign orientation for deterministic runs across BLAS versions
    for j in range(n_components):
        pivot = int(np.argmax(np.abs(V[:, j])))
        if V[pivot, j] < 0.0:
            V[:, j] = -V[:, j]

    Z_all = (lp - mu.astype(np.float32)) / sd.astype(np.float32)
    svd6 = np.tensordot(Z_all, V.astype(np.float32), axes=([-1], [0])).astype(np.float32)  # (T_end, 54, 6)

    # 2. 10 Traffic-driver channels: (lp_d, lp_d - causal_roll_mean14(lp_d))
    drv_feats = []
    for fam_name in TRAFFIC_DRIVERS:
        fi = panel.family_to_idx[fam_name]
        lp_d = lp[:, :, fi]
        d14 = lp_d - _causal_roll_mean(lp_d, win=14)
        drv_feats.append(lp_d)
        drv_feats.append(d14)
    drv10 = np.stack(drv_feats, axis=-1).astype(np.float32)  # (T_end, 54, 10)

    # 3. 4 Store aggregate promo channels
    store_lp_mean = lp.mean(axis=2).astype(np.float32)
    store_lp_frac = (lp > 0.0).mean(axis=2).astype(np.float32)
    store_lp_delta14 = (store_lp_mean - _causal_roll_mean(store_lp_mean, win=14)).astype(np.float32)
    store_lp_delta1 = np.zeros_like(store_lp_mean, dtype=np.float32)
    store_lp_delta1[1:] = store_lp_mean[1:] - store_lp_mean[:-1]
    agg4 = np.stack([store_lp_mean, store_lp_frac, store_lp_delta14, store_lp_delta1], axis=-1).astype(np.float32)

    out = np.concatenate([svd6, drv10, agg4], axis=-1).astype(np.float32)
    expected_dim = n_components + 2 * len(TRAFFIC_DRIVERS) + 4
    assert out.shape == (T_end, N_STORES, expected_dim), f"Bad basket shape {out.shape}"
    assert np.isfinite(out).all(), "Non-finite values in compute_causal_basket_promos!"
    return out


def _self_test() -> None:
    panel = load_panel_v11(verify_dates=True)
    rng = np.random.default_rng(2020)
    specs = (
        ("F4_eval", FOLDS_V11[3].cutoff, "F4"),
        ("S16_eval", FOLDS_V11[5].cutoff, "S16"),
        ("inner_1576", 1576, "F4"),
    )
    for label, o, fname in specs:
        pr_orig = load_promos_v12(panel, fname) if label != "inner_1576" else panel.promos.copy()
        pr_mut = pr_orig.copy()
        pr_mut[o + HORIZON :] = rng.uniform(0.0, 80.0, size=pr_mut[o + HORIZON :].shape).astype(np.float32)

        pan_mut = copy.copy(panel)
        rs = panel.raw_sales.copy()
        rs[o:] = rng.uniform(0.0, 1000.0, size=rs[o:].shape).astype(np.float32)
        op = panel.opened.copy()
        op[o:] = ~op[o:]
        pan_mut.raw_sales = rs
        pan_mut.log_sales = np.log1p(rs).astype(np.float32)
        pan_mut.opened = op

        b1 = compute_causal_basket_promos(panel, pr_orig, cutoff=o)
        b2 = compute_causal_basket_promos(pan_mut, pr_mut, cutoff=o)
        diff = float(np.max(np.abs(b1 - b2)))
        assert diff == 0.0, f"LEAKAGE in features_basket_v20 at {label} (o={o}): max_abs_diff={diff}"
        assert b1.shape == (o + HORIZON, N_STORES, 20)
        assert np.isfinite(b1).all()
        print(
            f"[self-test] features_basket_v20 {label:10s} (o={o}): "
            f"shape={b1.shape} max_abs_diff={diff:.1f} std_mean={float(b1.std(axis=(0,1)).mean()):.4f}",
            flush=True,
        )
    print("[features_basket_v20] Triple counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    else:
        _self_test()


if __name__ == "__main__":
    main()
