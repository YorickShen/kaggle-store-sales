"""H2 Step 1 (v18): Strictly Causal Historical TimesFM-3.0 Anchor Cache.

Fixes the fatal v17 anchor flaw:
  1. Anchors on Google `TimesFM-3.0` (`tsfm_timesfm3_cov_v16` parity) instead of Amazon `Chronos-3`,
     so residual models add ZERO weight to Amazon Chronos-3!
  2. Separates post-quake 2016-2017 origins (`>= 1243`) from pre-S15 origins (`893..941`):
       - Post-quake (11 origins): [1243, 1259, 1275, 1291, 1307, 1480, 1512, 1544, 1576, 1592, 1608]
       - Pre-S15 (4 origins, S15 ONLY!): [893, 909, 925, 941]
  3. STRICT `< o` CAUSALITY: computes `payday_clock_tx_te`, `ltx`, and `oil_c` strictly from `[:o]`
     (never borrows `feats_<par_name>.npz` from `par_cut > o`!).

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.build_tfm3_anchor_cache_v18 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.build_tfm3_anchor_cache_v18
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    DATA_PROCESSED_DIR,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    load_panel_v11,
)
from src.features_v14 import compute_payday_clock_tx_te
from src.train_tsfm_v16 import _predict_timesfm3

V12_DIR = DATA_PROCESSED_DIR / "v12"
V18_DIR = DATA_PROCESSED_DIR / "v18"

PRE_S15_ORIGINS: list[int] = [893, 909, 925, 941]
POST_QUAKE_ORIGINS: list[int] = [1243, 1259, 1275, 1291, 1307, 1480, 1512, 1544, 1576, 1592, 1608]
ALL_HIST_ORIGINS: list[int] = PRE_S15_ORIGINS + POST_QUAKE_ORIGINS


def _build_strict_origin_arrays(
    panel: PanelV11,
    cutoff: int,
    ctx_len: int,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Build TimesFM-3.0 inputs strictly from `[:cutoff]` (future covs `[:cutoff+HORIZON]`).

    Uses raw `panel.promos[:cutoff+HORIZON]` (historical days have zero 2017-08-16 anomaly)
    and computes `payday_clock_tx_te` strictly `< cutoff`.
    """
    T_end = cutoff + HORIZON
    start = max(0, cutoff - ctx_len)

    promos = panel.promos[:T_end].astype(np.float32)
    lpromo = np.log1p(np.clip(promos, 0.0, None))
    p_lag1 = np.zeros_like(lpromo)
    p_lag1[1:] = lpromo[:-1]

    # Causal log_tx strictly < cutoff
    tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
    ltx = np.zeros((cutoff, N_STORES), dtype=np.float32)
    ltx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])
    for s in range(N_STORES):
        if tx_ok[:, s].sum() > 0:
            fill = float(ltx[tx_ok[:, s], s].mean())
            ltx[~tx_ok[:, s], s] = fill
            ltx[:, s] -= fill

    # STRICT < cutoff payday-clock tx TE (zero borrowing from parent fold!)
    pte = compute_payday_clock_tx_te(panel, cutoff=cutoff)[:T_end].astype(np.float32)

    wknd = (panel.dates[:T_end].dayofweek.to_numpy() >= 5).astype(np.float32)
    is_eff_pd = cal_v12[:T_end, 18].astype(np.float32)
    hol_nat = hol_v12[:T_end, :, 0].astype(np.float32)
    hol_loc = hol_v12[:T_end, :, 1].astype(np.float32)
    hol_evt = (hol_v12[:T_end, :, 9] + hol_v12[:T_end, :, 10]).astype(np.float32)
    bts = hol_v12[:T_end, :, 12].astype(np.float32)
    oil_c = oil_f[start:cutoff, 0].astype(np.float32)
    oil_c = oil_c - oil_c.mean()

    y_ctx = panel.log_sales[start:cutoff].astype(np.float32)

    contexts, po_covs, pf_covs = [], [], []
    for s in range(N_STORES):
        po_s = np.stack([ltx[start:cutoff, s], oil_c], axis=0).astype(np.float32)
        pf_base_s = np.stack(
            [
                wknd[start:T_end],
                is_eff_pd[start:T_end],
                hol_nat[start:T_end, s],
                hol_loc[start:T_end, s],
                hol_evt[start:T_end, s],
                bts[start:T_end, s],
                pte[start:T_end, s],
            ],
            axis=0,
        ).astype(np.float32)
        for f in range(N_FAMILIES):
            contexts.append(y_ctx[:, s, f].copy())
            po_covs.append(po_s)
            pf_sf = np.concatenate(
                [
                    lpromo[start:T_end, s, f][None, :],
                    p_lag1[start:T_end, s, f][None, :],
                    pf_base_s,
                ],
                axis=0,
            ).astype(np.float32)
            pf_covs.append(pf_sf)
    return contexts, po_covs, pf_covs


def _zero_leakage_self_test(panel: PanelV11, ctx_len: int) -> None:
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = zcal["cal_v12"].astype(np.float32), zcal["hol_v12"].astype(np.float32), zcal["oil_f"].astype(np.float32)
    rng = np.random.default_rng(55)
    for o in (925, 1576):
        T_end = o + HORIZON
        pan_p = PanelV11(**{k: getattr(panel, k) for k in panel.__dataclass_fields__})
        rs = panel.raw_sales.copy(); rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy(); tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        pr = panel.promos.copy(); pr[T_end:] = rng.uniform(0.0, 50.0, size=pr[T_end:].shape).astype(np.float32)
        pan_p.raw_sales, pan_p.log_sales, pan_p.raw_tx, pan_p.promos = rs, np.log1p(rs).astype(np.float32), tx, pr
        oil_p = oil_f.copy(); oil_p[o:] = rng.uniform(20.0, 120.0, size=oil_p[o:].shape).astype(np.float32)

        c1, po1, pf1 = _build_strict_origin_arrays(panel, o, ctx_len, cal_v12, hol_v12, oil_f)
        c2, po2, pf2 = _build_strict_origin_arrays(pan_p, o, ctx_len, cal_v12, hol_v12, oil_p)
        dc = max(float(np.max(np.abs(a - b))) for a, b in zip(c1, c2))
        dpo = max(float(np.max(np.abs(a - b))) for a, b in zip(po1, po2))
        dpf = max(float(np.max(np.abs(a - b))) for a, b in zip(pf1, pf2))
        assert dc == 0.0 and dpo == 0.0 and dpf == 0.0, f"Leak at o={o}: ({dc}, {dpo}, {dpf})"
        print(f"[self-test] tfm3_anchor origin={o}: max_abs_diff=(ctx={dc}, po={dpo}, pf={dpf})", flush=True)
    print("[build_tfm3_anchor_cache_v18] Self-test PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _zero_leakage_self_test(panel, args.ctx_len)
        return

    from timesfm import TimesFM3Forecaster

    t0 = time.time()
    V18_DIR.mkdir(parents=True, exist_ok=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = zcal["cal_v12"].astype(np.float32), zcal["hol_v12"].astype(np.float32), zcal["oil_f"].astype(np.float32)

    print(f"[tfm3_anchor_v18] Loading google/timesfm-3.0-pytorch (ctx={args.ctx_len}, bs={args.batch_size}) for {len(ALL_HIST_ORIGINS)} origins...", flush=True)
    forecaster = TimesFM3Forecaster.from_pretrained(
        "google/timesfm-3.0-pytorch",
        device="cuda",
        per_core_batch_size=args.batch_size,
        local_files_only=True,
    )

    preds_list = []
    regimes = []
    for o in ALL_HIST_ORIGINS:
        tf = time.time()
        regime = "pre_s15" if o < 957 else "post_quake"
        regimes.append(regime)
        ckpt = V18_DIR / f"_ckpt_tfm3_orig_{o}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [o={o:4d} {regime:10s}] loaded ckpt", flush=True)
        else:
            c, po, pf = _build_strict_origin_arrays(panel, o, args.ctx_len, cal_v12, hol_v12, oil_f)
            pred = _predict_timesfm3(forecaster, c, po, pf, use_covs=True)
            np.save(ckpt, pred)
            gc.collect()
            torch.cuda.empty_cache()
        yt = panel.log_sales[o : o + HORIZON]
        warm = panel.opened[:o].any(axis=0)
        wm = np.broadcast_to((panel.opened[o : o + HORIZON] & warm[None, :])[:, :, None], yt.shape)
        err = (pred - yt)[wm]
        print(
            f"  [o={o:4d} {regime:10s}] open_RMSLE={float(np.sqrt(np.mean(err ** 2))):.5f} "
            f"bias={float(err.mean()):+.4f} ({time.time()-tf:.1f}s)",
            flush=True,
        )
        preds_list.append(pred)

    out_path = V18_DIR / "tfm3_hist_anchor_v18.npz"
    np.savez_compressed(
        out_path,
        origins=np.array(ALL_HIST_ORIGINS, dtype=np.int64),
        regimes=np.array(regimes),
        preds=np.stack(preds_list, axis=0).astype(np.float32),
    )
    for o in ALL_HIST_ORIGINS:
        p = V18_DIR / f"_ckpt_tfm3_orig_{o}.npy"
        if p.is_file():
            p.unlink()
    print(f"[tfm3_anchor_v18] Saved {out_path} in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
