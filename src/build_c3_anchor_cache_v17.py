"""One-time strictly causal historical Chronos-3-base ctx=1k anchor cache for v17 residual models.

Produces `data/processed/v17/c3_hist_anchor_v17.npz` with 10 extra pre-cutoff origins:
  - Pre-S15 (o + 16 <= 957):   o = 909, 925, 941 (parent=S15)
  - Pre-S16 (o + 16 <= 1323):  o = 1275, 1291, 1307 (parent=S16)
  - Pre-F1  (o + 16 <= 1624):  o = 1560, 1576, 1592, 1608 (parent=F1)

Each origin `o` uses:
  - EXACT same `amazon/chronos-3-base`, `ctx_len=1024`, `--no-lead1` (`p_lag1`), `batch_size=54`,
    `cross_learning=True`, 19-quantile expectation integration as `tsfm_chronos3_base_ctx1k_v16.npz`.
  - Strictly causal targets/tx `< o` and `compute_payday_clock_tx_te(panel, o)` strictly `< o`.
  - Per-origin checkpoint `data/processed/v17/_ckpt_c3_orig_<o>.npy` for resumability.

Run in `bupt_dl`:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.build_c3_anchor_cache_v17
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
import pandas as pd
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
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.train_chronos2_v14 import Q_COLS, Q_LEVELS


def _predict_grouped_safe(
    pipe,
    ctx_df: pd.DataFrame,
    fut_df: pd.DataFrame,
    ctx_len: int,
    batch_size: int,
    cross_learning: bool,
) -> np.ndarray:
    """Predict per-family group with `inference_mode`, per-family cache cleanup, and OOM retry at half batch."""
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    f_arr_c = ctx_df["item_id"].to_numpy() % N_FAMILIES
    f_arr_f = fut_df["item_id"].to_numpy() % N_FAMILIES
    with torch.inference_mode():
        for fi in range(N_FAMILIES):
            c_sub = ctx_df.loc[f_arr_c == fi]
            f_sub = fut_df.loc[f_arr_f == fi]
            bs_use = batch_size
            try:
                pred_df = pipe.predict_df(
                    c_sub, future_df=f_sub, prediction_length=HORIZON, quantile_levels=Q_LEVELS,
                    id_column="item_id", timestamp_column="timestamp", target="target",
                    batch_size=bs_use, context_length=ctx_len, cross_learning=cross_learning,
                    validate_inputs=False, freq="D",
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or bs_use <= 16:
                    raise
                torch.cuda.empty_cache()
                bs_use = max(16, bs_use // 2)
                print(f"    [WARN] OOM at fam={fi}, retrying with batch_size={bs_use}", flush=True)
                pred_df = pipe.predict_df(
                    c_sub, future_df=f_sub, prediction_length=HORIZON, quantile_levels=Q_LEVELS,
                    id_column="item_id", timestamp_column="timestamp", target="target",
                    batch_size=bs_use, context_length=ctx_len, cross_learning=cross_learning,
                    validate_inputs=False, freq="D",
                )
            q_mat = np.clip(pred_df[Q_COLS].to_numpy(dtype=np.float32), 0.0, 18.0)
            e_val = q_mat.mean(axis=1)
            items = pred_df["item_id"].to_numpy(dtype=np.int64)
            stores = items // N_FAMILIES
            for s in range(N_STORES):
                sm = stores == s
                if sm.sum() == HORIZON:
                    out[:, s, fi] = e_val[sm]
            del pred_df, q_mat, e_val
            torch.cuda.empty_cache()
    torch.cuda.empty_cache()
    return out

V12_DIR = DATA_PROCESSED_DIR / "v12"
V17_DIR = DATA_PROCESSED_DIR / "v17"

HIST_ORIGIN_SPECS: tuple[tuple[int, str], ...] = (
    (909, "S15"),
    (925, "S15"),
    (941, "S15"),
    (1275, "S16"),
    (1307, "S16"),
    (1576, "F1"),
    (1608, "F1"),
)


def _build_origin_dfs_no_lead1(
    panel: PanelV11,
    parent_fold: str,
    cutoff: int,
    ctx_len: int,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal context_df & future_df matching train_chronos2_v14 --no-lead1."""
    T_end = cutoff + HORIZON
    start = max(0, cutoff - ctx_len)
    L = cutoff - start
    dates_ctx = panel.dates[start:cutoff]
    dates_fut = panel.dates[cutoff:T_end]

    promos = load_promos_v12(panel, parent_fold)[:T_end].astype(np.float32)
    lpromo = np.log1p(np.clip(promos, 0.0, None))
    p_lag1 = np.zeros_like(lpromo)
    p_lag1[1:] = lpromo[:-1]

    tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
    ltx = np.zeros((cutoff, N_STORES), dtype=np.float32)
    ltx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])
    for s in range(N_STORES):
        if tx_ok[:, s].sum() > 0:
            fill = float(ltx[tx_ok[:, s], s].mean())
            ltx[~tx_ok[:, s], s] = fill

    # Compute strictly causal payday_clock_tx_te using ONLY days < cutoff
    pte = compute_payday_clock_tx_te(panel, cutoff, alpha=8.0)[:T_end].astype(np.float32)

    wknd = (panel.dates[:T_end].dayofweek.to_numpy() >= 5).astype(np.float32)
    is_eff_pd = cal_v12[:T_end, 18].astype(np.float32)
    hol_nat = hol_v12[:T_end, :, 0].astype(np.float32)
    hol_loc = hol_v12[:T_end, :, 1].astype(np.float32)
    hol_evt = (hol_v12[:T_end, :, 9] + hol_v12[:T_end, :, 10]).astype(np.float32)
    bts = hol_v12[:T_end, :, 12].astype(np.float32)
    oil_c = oil_f[:T_end, 0].astype(np.float32)

    y_ctx = panel.log_sales[start:cutoff].astype(np.float32)
    ts_ctx_rep = np.tile(dates_ctx.to_numpy(), N_STORES)
    ts_fut_rep = np.tile(dates_fut.to_numpy(), N_STORES)

    ctx_rows, fut_rows = [], []
    for fi in range(N_FAMILIES):
        item_ctx = np.repeat(np.arange(N_STORES, dtype=np.int32) * N_FAMILIES + fi, L)
        item_fut = np.repeat(np.arange(N_STORES, dtype=np.int32) * N_FAMILIES + fi, HORIZON)
        ctx_rows.append(
            pd.DataFrame({
                "item_id": item_ctx,
                "timestamp": ts_ctx_rep,
                "target": y_ctx[:, :, fi].T.ravel(),
                "lpromo": lpromo[start:cutoff, :, fi].T.ravel(),
                "p_lag1": p_lag1[start:cutoff, :, fi].T.ravel(),
                "wknd": np.tile(wknd[start:cutoff], N_STORES),
                "eff_pd": np.tile(is_eff_pd[start:cutoff], N_STORES),
                "hol_nat": hol_nat[start:cutoff].T.ravel(),
                "hol_loc": hol_loc[start:cutoff].T.ravel(),
                "hol_evt": hol_evt[start:cutoff].T.ravel(),
                "bts": bts[start:cutoff].T.ravel(),
                "pte_tx": pte[start:cutoff].T.ravel(),
                "ltx_past": ltx[start:cutoff].T.ravel(),
                "oil_past": np.tile(oil_c[start:cutoff], N_STORES),
            })
        )
        fut_rows.append(
            pd.DataFrame({
                "item_id": item_fut,
                "timestamp": ts_fut_rep,
                "lpromo": lpromo[cutoff:T_end, :, fi].T.ravel(),
                "p_lag1": p_lag1[cutoff:T_end, :, fi].T.ravel(),
                "wknd": np.tile(wknd[cutoff:T_end], N_STORES),
                "eff_pd": np.tile(is_eff_pd[cutoff:T_end], N_STORES),
                "hol_nat": hol_nat[cutoff:T_end].T.ravel(),
                "hol_loc": hol_loc[cutoff:T_end].T.ravel(),
                "hol_evt": hol_evt[cutoff:T_end].T.ravel(),
                "bts": bts[cutoff:T_end].T.ravel(),
                "pte_tx": pte[cutoff:T_end].T.ravel(),
            })
        )
    return pd.concat(ctx_rows, ignore_index=True), pd.concat(fut_rows, ignore_index=True)


def _zero_leakage_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray) -> None:
    import copy

    o, par = 1608, "F1"
    c_clean, f_clean = _build_origin_dfs_no_lead1(panel, par, o, 1024, cal_v12, hol_v12, oil_f)
    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.raw_sales[o:] = 1e6
    mut.log_sales[o:] = np.log1p(1e6)
    mut.raw_tx[o:] = 1e6
    c_mut, f_mut = _build_origin_dfs_no_lead1(mut, par, o, 1024, cal_v12, hol_v12, oil_f)

    for col in ("target", "ltx_past", "pte_tx"):
        d = float(np.max(np.abs(c_clean[col].to_numpy(dtype=np.float64) - c_mut[col].to_numpy(dtype=np.float64))))
        assert d == 0.0, f"LEAKAGE in ctx.{col}: {d}"
    d_f = float(np.max(np.abs(f_clean["pte_tx"].to_numpy(dtype=np.float64) - f_mut["pte_tx"].to_numpy(dtype=np.float64))))
    assert d_f == 0.0, f"LEAKAGE in fut.pte_tx: {d_f}"
    print("[c3_anchor_cache] Zero-leakage counterfactual self-test PASSED (max_abs_diff=0.0)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=54)
    parser.add_argument("--only-origin", type=int, default=0, help="Compute and checkpoint a single origin in a clean CUDA context, then exit")
    parser.add_argument("--pack-only", action="store_true", help="Pack all completed origin checkpoints into c3_hist_anchor_v17.npz")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on origins to compute (for debugging)")
    args = parser.parse_args()

    V17_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.self_test:
        _zero_leakage_self_test(panel, cal_v12, hol_v12, oil_f)
        return

    if args.pack_only:
        origins_list, parents_list, preds_list = [], [], []
        for o, par in HIST_ORIGIN_SPECS:
            ckpt = V17_DIR / f"_ckpt_c3_orig_{o}.npy"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint {ckpt} required for --pack-only!")
            pred = np.load(ckpt).astype(np.float32)
            yt = panel.log_sales[o : o + HORIZON]
            warm = panel.opened[:o].any(axis=0)
            wm = np.broadcast_to((panel.opened[o : o + HORIZON] & warm[None, :])[:, :, None], yt.shape)
            r = float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2)))
            print(f"  pack o={o} ({panel.dates[o].strftime('%Y-%m-%d')}, par={par}) open_RMSLE={r:.5f}", flush=True)
            origins_list.append(o)
            parents_list.append(par)
            preds_list.append(pred)
        out_path = V17_DIR / "c3_hist_anchor_v17.npz"
        np.savez_compressed(
            out_path,
            origins=np.array(origins_list, dtype=np.int64),
            parents=np.array(parents_list),
            preds=np.stack(preds_list, axis=0).astype(np.float32),
        )
        print(f"[c3_anchor_cache] Packed {len(origins_list)} origins -> {out_path}", flush=True)
        return

    t0 = time.time()
    if args.only_origin > 0:
        match = [(o, par) for o, par in HIST_ORIGIN_SPECS if o == args.only_origin]
        if not match:
            raise ValueError(f"Origin {args.only_origin} not in HIST_ORIGIN_SPECS: {HIST_ORIGIN_SPECS}")
        specs = tuple(match)
    else:
        _zero_leakage_self_test(panel, cal_v12, hol_v12, oil_f)
        specs = HIST_ORIGIN_SPECS[: args.limit] if args.limit > 0 else HIST_ORIGIN_SPECS
    missing = [o for o, _ in specs if not (V17_DIR / f"_ckpt_c3_orig_{o}.npy").is_file()]
    pipe = None
    if missing:
        from chronos import Chronos3Pipeline

        print(f"[c3_anchor_cache] Loading amazon/chronos-3-base (bf16, cuda) for {len(missing)} origins...", flush=True)
        pipe = Chronos3Pipeline.from_pretrained("amazon/chronos-3-base", device_map="cuda", dtype=torch.bfloat16)

    preds_list = []
    origins_list = []
    parents_list = []
    for idx, (o, par) in enumerate(specs):
        ckpt = V17_DIR / f"_ckpt_c3_orig_{o}.npy"
        tf = time.time()
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{idx+1}/{len(specs)}] o={o} ({par}) loaded ckpt", flush=True)
        else:
            ctx_df, fut_df = _build_origin_dfs_no_lead1(panel, par, o, args.ctx_len, cal_v12, hol_v12, oil_f)
            pred = _predict_grouped_safe(pipe, ctx_df, fut_df, args.ctx_len, args.batch_size, cross_learning=True)
            np.save(ckpt, pred)
            del ctx_df, fut_df
            gc.collect()
            torch.cuda.empty_cache()
        yt = panel.log_sales[o : o + HORIZON]
        warm = panel.opened[:o].any(axis=0)
        wm = np.broadcast_to((panel.opened[o : o + HORIZON] & warm[None, :])[:, :, None], yt.shape)
        r = float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2)))
        print(f"  [{idx+1}/{len(specs)}] o={o} ({panel.dates[o].strftime('%Y-%m-%d')}, par={par}) open_RMSLE={r:.5f} ({time.time()-tf:.1f}s)", flush=True)
        origins_list.append(o)
        parents_list.append(par)
        preds_list.append(pred.astype(np.float32))

    if pipe is not None:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    if args.only_origin == 0 and args.limit == 0:
        out_path = V17_DIR / "c3_hist_anchor_v17.npz"
        np.savez_compressed(
            out_path,
            origins=np.array(origins_list, dtype=np.int64),
            parents=np.array(parents_list),
            preds=np.stack(preds_list, axis=0).astype(np.float32),
        )
        print(f"[c3_anchor_cache] Saved {out_path} ({len(origins_list)} origins) in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
