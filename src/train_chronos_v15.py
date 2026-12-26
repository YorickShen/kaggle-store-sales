"""Step 1 (v15): Dual-Axis Rich-Covariate Pretrained TSFMs (Chronos-2 & Chronos-3).

Upgrades `train_chronos2_v14.py`:
  1. Fixes the artificial `h=16` cliff (`p_lead1[-1] = 0.0` -> forward-filled `lpromo[-1]`,
     `p_next3` forward-filled on last 2 days).
  2. Adds strictly-causal rich covariates from `v12`/`v13`/`v14` caches:
       - `pred_tx_shock` (horizon-10 channel of `pred_log_tx_3b` minus causal `< cutoff` store mean)
       - `promo_run_len`, `post_promo_dip` (`promo_life[:, :, :, [0, 2]]`)
       - `p_next3` (`promo_lead_v14[:, :, :, 3]`, forward-filled)
       - `is_last_wed` (`cal_v12[:, 16]`), `loc_lead1` (`hol_v12[:, :, 5]`), `loc_lag1` (`hol_v12[:, :, 6]`)
  3. Supports `--group-by {family, store}`:
       - `store`: groups all 33 families of each store together (`batch_size=33`, attacks `day×store`!)
       - `family`: groups all 54 stores of each family together (`batch_size=54`, attacks `day×family`!)
  4. Per-fold checkpoint caching (`_ckpt_<name>_<fold>.npy`) + 19-quantile RMSLE-optimal expectation.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos_v15 --model chronos3 --repo amazon/chronos-3-base --group-by store --ctx-len 512 --batch-size 33 --smoke-test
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
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.features_v12 import load_promos_v12

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V15_DIR = DATA_PROCESSED_DIR / "v15"

Q_LEVELS = [round(0.05 * k, 2) for k in range(1, 20)]
Q_COLS = [str(q) for q in Q_LEVELS]


def _build_fold_dfs_v15(
    panel: PanelV11,
    fold_name: str,
    cutoff: int,
    ctx_len: int,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal rich-covariate context_df & future_df (fixes h=16 cliff!)."""
    T_end = cutoff + HORIZON
    start = max(0, cutoff - ctx_len)
    L = cutoff - start
    dates_ctx = panel.dates[start:cutoff]
    dates_fut = panel.dates[cutoff:T_end]

    promos = load_promos_v12(panel, fold_name)[:T_end].astype(np.float32)
    lpromo = np.log1p(np.clip(promos, 0.0, None))
    # Fix h=16 cliff: forward-fill last step instead of hard 0.0!
    p_lead1 = np.empty_like(lpromo)
    p_lead1[:-1] = lpromo[1:]
    p_lead1[-1] = lpromo[-1]

    # Causal log_tx strictly < cutoff
    tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
    ltx = np.zeros((cutoff, N_STORES), dtype=np.float32)
    ltx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])
    tx_mu = np.zeros(N_STORES, dtype=np.float32)
    for s in range(N_STORES):
        if tx_ok[:, s].sum() > 0:
            tx_mu[s] = float(ltx[tx_ok[:, s], s].mean())
            ltx[~tx_ok[:, s], s] = tx_mu[s]

    # v13 + v14 strictly causal caches
    z13 = np.load(V13_DIR / f"feats_{fold_name}.npz")
    z14 = np.load(V14_DIR / f"feats_{fold_name}.npz")
    pred_tx_shock = (z13["pred_log_tx_3b"][:T_end, :, 1] - tx_mu[None, :]).astype(np.float32)
    pred_tx_shock = np.clip(pred_tx_shock, -1.0, 1.0)
    plife = z13["promo_life"][:T_end].astype(np.float32)  # (T_end, 54, 33, 5)
    p_run = plife[:, :, :, 0]
    p_dip = plife[:, :, :, 2]
    p_next3 = z14["promo_lead_v14"][:T_end, :, :, 3].astype(np.float32).copy()
    # Fix end-of-window zero cliff on p_next3 (last 3 days)
    if T_end >= 4:
        p_next3[-3:] = p_next3[-4]
    pte = z14["payday_clock_tx_te"][:T_end].astype(np.float32)

    wknd = (panel.dates[:T_end].dayofweek.to_numpy() >= 5).astype(np.float32)
    is_last_wed = cal_v12[:T_end, 16].astype(np.float32)
    is_eff_pd = cal_v12[:T_end, 18].astype(np.float32)
    hol_nat = hol_v12[:T_end, :, 0].astype(np.float32)
    hol_loc = hol_v12[:T_end, :, 1].astype(np.float32)
    loc_lead1 = hol_v12[:T_end, :, 5].astype(np.float32)
    loc_lag1 = hol_v12[:T_end, :, 6].astype(np.float32)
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
        ctx_rows.append(pd.DataFrame({
            "item_id": item_ctx,
            "timestamp": ts_ctx_rep,
            "target": y_ctx[:, :, fi].T.ravel(),
            "lpromo": lpromo[start:cutoff, :, fi].T.ravel(),
            "p_lead1": p_lead1[start:cutoff, :, fi].T.ravel(),
            "p_next3": p_next3[start:cutoff, :, fi].T.ravel(),
            "p_run": p_run[start:cutoff, :, fi].T.ravel(),
            "p_dip": p_dip[start:cutoff, :, fi].T.ravel(),
            "wknd": np.tile(wknd[start:cutoff], N_STORES),
            "eff_pd": np.tile(is_eff_pd[start:cutoff], N_STORES),
            "last_wed": np.tile(is_last_wed[start:cutoff], N_STORES),
            "hol_nat": hol_nat[start:cutoff].T.ravel(),
            "hol_loc": hol_loc[start:cutoff].T.ravel(),
            "loc_lead1": loc_lead1[start:cutoff].T.ravel(),
            "loc_lag1": loc_lag1[start:cutoff].T.ravel(),
            "hol_evt": hol_evt[start:cutoff].T.ravel(),
            "bts": bts[start:cutoff].T.ravel(),
            "pte_tx": pte[start:cutoff].T.ravel(),
            "pred_tx_sh": pred_tx_shock[start:cutoff].T.ravel(),
            "ltx_past": ltx[start:cutoff].T.ravel(),
            "oil_past": np.tile(oil_c[start:cutoff], N_STORES),
        }))
        fut_rows.append(pd.DataFrame({
            "item_id": item_fut,
            "timestamp": ts_fut_rep,
            "lpromo": lpromo[cutoff:T_end, :, fi].T.ravel(),
            "p_lead1": p_lead1[cutoff:T_end, :, fi].T.ravel(),
            "p_next3": p_next3[cutoff:T_end, :, fi].T.ravel(),
            "p_run": p_run[cutoff:T_end, :, fi].T.ravel(),
            "p_dip": p_dip[cutoff:T_end, :, fi].T.ravel(),
            "wknd": np.tile(wknd[cutoff:T_end], N_STORES),
            "eff_pd": np.tile(is_eff_pd[cutoff:T_end], N_STORES),
            "last_wed": np.tile(is_last_wed[cutoff:T_end], N_STORES),
            "hol_nat": hol_nat[cutoff:T_end].T.ravel(),
            "hol_loc": hol_loc[cutoff:T_end].T.ravel(),
            "loc_lead1": loc_lead1[cutoff:T_end].T.ravel(),
            "loc_lag1": loc_lag1[cutoff:T_end].T.ravel(),
            "hol_evt": hol_evt[cutoff:T_end].T.ravel(),
            "bts": bts[cutoff:T_end].T.ravel(),
            "pte_tx": pte[cutoff:T_end].T.ravel(),
            "pred_tx_sh": pred_tx_shock[cutoff:T_end].T.ravel(),
        }))
    return pd.concat(ctx_rows, ignore_index=True), pd.concat(fut_rows, ignore_index=True)


def _predict_grouped(
    pipe,
    ctx_df: pd.DataFrame,
    fut_df: pd.DataFrame,
    ctx_len: int,
    batch_size: int,
    group_by: str,
) -> np.ndarray:
    """Predict grouped either by `family` (54 stores/grp) or `store` (33 families/grp)."""
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    id_c = ctx_df["item_id"].to_numpy()
    id_f = fut_df["item_id"].to_numpy()
    if group_by == "family":
        g_c, g_f, n_g = id_c % N_FAMILIES, id_f % N_FAMILIES, N_FAMILIES
    else:
        g_c, g_f, n_g = id_c // N_FAMILIES, id_f // N_FAMILIES, N_STORES

    for gi in range(n_g):
        c_sub = ctx_df.loc[g_c == gi]
        f_sub = fut_df.loc[g_f == gi]
        pred_df = pipe.predict_df(
            c_sub,
            future_df=f_sub,
            prediction_length=HORIZON,
            quantile_levels=Q_LEVELS,
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
            batch_size=batch_size,
            context_length=ctx_len,
            cross_learning=True,
            validate_inputs=False,
            freq="D",
        )
        q_mat = np.clip(pred_df[Q_COLS].to_numpy(dtype=np.float32), 0.0, 18.0)
        e_val = q_mat.mean(axis=1)
        items = pred_df["item_id"].to_numpy(dtype=np.int64)
        for u_id in np.unique(items):
            m = items == u_id
            if m.sum() == HORIZON:
                out[:, u_id // N_FAMILIES, u_id % N_FAMILIES] = e_val[m]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["chronos2", "chronos3"], required=True)
    parser.add_argument("--repo", type=str, required=True)
    parser.add_argument("--group-by", choices=["family", "store"], required=True)
    parser.add_argument("--ctx-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=33)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--name", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    V15_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    from chronos import Chronos2Pipeline, Chronos3Pipeline

    print(f"[chronos_v15] Loading {args.repo} group_by={args.group_by} ctx={args.ctx_len} bs={args.batch_size}...", flush=True)
    cls = Chronos2Pipeline if args.model == "chronos2" else Chronos3Pipeline
    pipe = cls.from_pretrained(args.repo, device_map="cuda", dtype=torch.bfloat16)

    if args.smoke_test:
        fs = FOLDS_V11[3]  # F4
        tf = time.time()
        ctx_df, fut_df = _build_fold_dfs_v15(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f)
        pred = _predict_grouped(pipe, ctx_df, fut_df, args.ctx_len, args.batch_size, args.group_by)
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        r = float(np.sqrt(np.mean((pred - yt) ** 2)))
        h14 = float(np.sqrt(np.mean((pred[13] - yt[13]) ** 2)))
        h16 = float(np.sqrt(np.mean((pred[15] - yt[15]) ** 2)))
        e_new = (pred - yt).ravel()
        e_c3 = (np.load(V14_DIR / "tsfm_chronos3_base_v14.npz")["oof"][3] - yt).ravel()
        e_nn = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][3] - yt).ravel()
        print(
            f"[smoke-test] {args.name} F4={r:.5f} bias={(pred-yt).mean():+.5f} h14={h14:.5f} h16={h16:.5f} "
            f"corr_c3v14={np.corrcoef(e_new, e_c3)[0,1]:.4f} corr_nn13={np.corrcoef(e_new, e_nn)[0,1]:.4f} time={time.time()-tf:.1f}s"
        )
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V15_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            ctx_df, fut_df = _build_fold_dfs_v15(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f)
            pred = _predict_grouped(pipe, ctx_df, fut_df, args.ctx_len, args.batch_size, args.group_by)
            np.save(ckpt, pred)
            del ctx_df, fut_df
            gc.collect()
            torch.cuda.empty_cache()
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            r = float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2)))
            print(f"  [{args.name}] {fs.name:4s} open_RMSLE={r:.5f} ({time.time()-tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{args.name}] TEST mean={test.mean():.4f} ({time.time()-tf:.1f}s)", flush=True)

    metrics = evaluate_oof_v11(oof, panel, label=args.name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_c3 = (np.load(V14_DIR / "tsfm_chronos3_base_v14.npz")["oof"][:4] - y_log[:4]).ravel()
    e_nn = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, c3_fam_v14)={np.corrcoef(e_new, e_c3)[0,1]:.4f} | corr({args.name}, nn13)={np.corrcoef(e_new, e_nn)[0,1]:.4f}")
    save_model_preds(
        args.name, oof, test,
        {"repo": args.repo, "group_by": args.group_by, "ctx_len": args.ctx_len, "metrics": metrics},
        out_dir=V15_DIR,
    )
    for p in V15_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[chronos_v15] Saved {args.name} in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
