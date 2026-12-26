"""Step 3a (v14): Pretrained Time-Series Foundation Model (`Chronos-2` / `Chronos-3`) with Covariates.

Uses native group attention (`cross_learning=True` grouped per family across 54 stores)
with past-only covariates (`log_tx`, `oil`) and known-future covariates (`log1p(onpromotion)`,
`promo_lead1`, `is_weekend`, `is_payday_eff`, `hol_nat`, `hol_loc`, `days_to_sierra_school`).

RMSLE-optimal point prediction:
  - Predicts 19 dense quantiles [0.05, 0.10, ..., 0.95] in `log1p(sales)` space.
  - Takes expected value `mean(clip(Q_q, 0, 18))` over the quantile grid (NEVER median q=0.5,
    which collapses to 0 on intermittent series!).

Supports:
  - `--model chronos2` (`amazon/chronos-2`, 120M, supports `--lora` fine-tuning strictly `< cutoff`)
  - `--model chronos3` (`amazon/chronos-3-small` or `amazon/chronos-3-base`, zero-shot)
  - `--smoke-test` (single fold F4 zero-shot check before running all 6 folds + TEST)

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos2_v14 --model chronos2 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos2_v14 --model chronos2
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos2_v14 --model chronos2 --lora --lora-steps 400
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
V14_DIR = DATA_PROCESSED_DIR / "v14"

Q_LEVELS = [round(0.05 * k, 2) for k in range(1, 20)]  # 19 quantiles: 0.05..0.95
Q_COLS = [str(q) for q in Q_LEVELS]


def _build_fold_dfs(
    panel: PanelV11,
    fold_name: str,
    cutoff: int,
    ctx_len: int,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    no_lead1: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Build strictly causal (context_df, future_df, lora_inputs) for one fold.

    Every target/tx array is sliced strictly `< cutoff`. Known future covariates are
    strictly truncated at `cutoff + HORIZON`.
    """
    T_end = cutoff + HORIZON
    start = max(0, cutoff - ctx_len)
    L = cutoff - start
    dates_ctx = panel.dates[start:cutoff]
    dates_fut = panel.dates[cutoff:T_end]

    promos = load_promos_v12(panel, fold_name)[:T_end].astype(np.float32)
    lpromo = np.log1p(np.clip(promos, 0.0, None))
    if no_lead1:
        p_shift = np.zeros_like(lpromo)
        p_shift[1:] = lpromo[:-1]
        p_shift_col = "p_lag1"
    else:
        p_shift = np.zeros_like(lpromo)
        p_shift[:-1] = lpromo[1:]
        p_shift_col = "p_lead1"

    # Causal log_tx strictly < cutoff
    tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
    ltx = np.zeros((cutoff, N_STORES), dtype=np.float32)
    ltx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])
    for s in range(N_STORES):
        if tx_ok[:, s].sum() > 0:
            fill = float(ltx[tx_ok[:, s], s].mean())
            ltx[~tx_ok[:, s], s] = fill

    # z14 payday_clock_tx_te (strictly causal)
    pte = np.load(V14_DIR / f"feats_{fold_name}.npz")["payday_clock_tx_te"][:T_end].astype(np.float32)

    # Known calendar/holiday/oil features
    # cal_v12 cols: let's include deterministic cols directly
    wknd = (panel.dates[:T_end].dayofweek.to_numpy() >= 5).astype(np.float32)
    is_eff_pd = cal_v12[:T_end, 18].astype(np.float32)
    hol_nat = hol_v12[:T_end, :, 0].astype(np.float32)   # (T_end, 54)
    hol_loc = hol_v12[:T_end, :, 1].astype(np.float32)   # (T_end, 54)
    hol_evt = (hol_v12[:T_end, :, 9] + hol_v12[:T_end, :, 10]).astype(np.float32)
    bts = hol_v12[:T_end, :, 12].astype(np.float32)
    oil_c = oil_f[:T_end, 0].astype(np.float32)

        # Build item_ids ordered s * 33 + f
    ctx_rows = []
    fut_rows = []
    y_ctx = panel.log_sales[start:cutoff].astype(np.float32)  # (L, 54, 33)

    # Vectorized dataframe construction per family (54 stores per family -> grouped neatly!)
    ts_ctx_rep = np.tile(dates_ctx.to_numpy(), N_STORES)
    ts_fut_rep = np.tile(dates_fut.to_numpy(), N_STORES)

    for fi in range(N_FAMILIES):
        item_ctx = np.repeat(np.arange(N_STORES, dtype=np.int32) * N_FAMILIES + fi, L)
        item_fut = np.repeat(np.arange(N_STORES, dtype=np.int32) * N_FAMILIES + fi, HORIZON)

        # Reshape (L, 54) -> (54, L) -> ravel()
        ctx_rows.append(pd.DataFrame({
            "item_id": item_ctx,
            "timestamp": ts_ctx_rep,
            "target": y_ctx[:, :, fi].T.ravel(),
            "lpromo": lpromo[start:cutoff, :, fi].T.ravel(),
            p_shift_col: p_shift[start:cutoff, :, fi].T.ravel(),
            "wknd": np.tile(wknd[start:cutoff], N_STORES),
            "eff_pd": np.tile(is_eff_pd[start:cutoff], N_STORES),
            "hol_nat": hol_nat[start:cutoff].T.ravel(),
            "hol_loc": hol_loc[start:cutoff].T.ravel(),
            "hol_evt": hol_evt[start:cutoff].T.ravel(),
            "bts": bts[start:cutoff].T.ravel(),
            "pte_tx": pte[start:cutoff].T.ravel(),
            "ltx_past": ltx[start:cutoff].T.ravel(),
            "oil_past": np.tile(oil_c[start:cutoff], N_STORES),
        }))
        fut_rows.append(pd.DataFrame({
            "item_id": item_fut,
            "timestamp": ts_fut_rep,
            "lpromo": lpromo[cutoff:T_end, :, fi].T.ravel(),
            p_shift_col: p_shift[cutoff:T_end, :, fi].T.ravel(),
            "wknd": np.tile(wknd[cutoff:T_end], N_STORES),
            "eff_pd": np.tile(is_eff_pd[cutoff:T_end], N_STORES),
            "hol_nat": hol_nat[cutoff:T_end].T.ravel(),
            "hol_loc": hol_loc[cutoff:T_end].T.ravel(),
            "hol_evt": hol_evt[cutoff:T_end].T.ravel(),
            "bts": bts[cutoff:T_end].T.ravel(),
            "pte_tx": pte[cutoff:T_end].T.ravel(),
        }))

    ctx_df = pd.concat(ctx_rows, ignore_index=True)
    fut_df = pd.concat(fut_rows, ignore_index=True)
    return ctx_df, fut_df, []


KNOWN_COVS = ["lpromo", "p_lead1", "wknd", "eff_pd", "hol_nat", "hol_loc", "hol_evt", "bts", "pte_tx"]


def _build_lora_inputs(ctx_df: pd.DataFrame, panel: PanelV11, start: int, cutoff: int):
    """Build Chronos-2 LoRA training inputs strictly from < cutoff warm stores using official helper."""
    from chronos.chronos2.preprocess import from_data_frame

    warm_s = set(np.where(panel.opened[start:cutoff].any(axis=0))[0].tolist())
    s_col = ctx_df["item_id"].to_numpy() // N_FAMILIES
    sub_df = ctx_df.loc[np.isin(s_col, list(warm_s))].copy()
    return from_data_frame(
        sub_df,
        target_columns=["target"],
        prediction_length=HORIZON,
        future_df=None,
        known_covariates_names=KNOWN_COVS,
        id_column="item_id",
        timestamp_column="timestamp",
        use_target_encoding=False,
        validate_inputs=False,
    )


def _predict_grouped_by_family(
    pipe,
    ctx_df: pd.DataFrame,
    fut_df: pd.DataFrame,
    ctx_len: int,
    batch_size: int,
    cross_learning: bool,
) -> np.ndarray:
    """Predict per-family group (54 stores together!) -> (16, 54, 33) float32 expectation over quantiles."""
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    f_arr_c = ctx_df["item_id"].to_numpy() % N_FAMILIES
    f_arr_f = fut_df["item_id"].to_numpy() % N_FAMILIES
    for fi in range(N_FAMILIES):
        c_sub = ctx_df.loc[f_arr_c == fi]
        f_sub = fut_df.loc[f_arr_f == fi]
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
            cross_learning=cross_learning,
            validate_inputs=False,
            freq="D",
        )
        # Compute RMSLE-optimal expected value across 19 quantiles (NEVER median q=0.5!)
        q_mat = np.clip(pred_df[Q_COLS].to_numpy(dtype=np.float32), 0.0, 18.0)
        e_val = q_mat.mean(axis=1)
        items = pred_df["item_id"].to_numpy(dtype=np.int64)
        stores = items // N_FAMILIES
        # Order within each item is ascending timestamp (0..15)
        for s in range(N_STORES):
            sm = stores == s
            if sm.sum() == HORIZON:
                out[:, s, fi] = e_val[sm]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["chronos2", "chronos3"], default="chronos2")
    parser.add_argument("--repo", type=str, default=None)
    parser.add_argument("--ctx-len", type=int, default=365)
    parser.add_argument("--batch-size", type=int, default=54)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-steps", type=int, default=300)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--no-cross-learning", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-lead1", action="store_true")
    parser.add_argument("--out-dir", type=str, default=str(V14_DIR))
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    V14_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    from chronos import Chronos2Pipeline, Chronos3Pipeline

    if args.model == "chronos2":
        repo = args.repo or "amazon/chronos-2"
        print(f"[chronos] Loading {repo} (bf16, cuda)...", flush=True)
        base_pipe = Chronos2Pipeline.from_pretrained(repo, device_map="cuda", dtype=torch.bfloat16)
    else:
        repo = args.repo or "amazon/chronos-3-small"
        print(f"[chronos] Loading {repo} (bf16, cuda)...", flush=True)
        base_pipe = Chronos3Pipeline.from_pretrained(repo, device_map="cuda", dtype=torch.bfloat16)

    cross_learn = not args.no_cross_learning
    suffix = "lora" if args.lora else "zs"
    name = args.name or f"tsfm_{args.model}_{suffix}_v14"

    if args.smoke_test:
        fs = FOLDS_V11[3]  # F4
        tf = time.time()
        ctx_df, fut_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=args.no_lead1)
        pipe = base_pipe
        if args.lora and args.model == "chronos2":
            lora_in = _build_lora_inputs(ctx_df, panel, max(0, fs.cutoff - args.ctx_len), fs.cutoff)
            pipe = base_pipe.fit(
                inputs=lora_in,
                prediction_length=HORIZON,
                finetune_mode="lora",
                lora_config=None,
                context_length=args.ctx_len,
                learning_rate=args.lora_lr,
                num_steps=args.lora_steps,
                batch_size=32,
                output_dir=str(V14_DIR / f"tmp_lora_{fs.name}"),
                remove_printer_callback=True,
                disable_data_parallel=True,
            )
            del lora_in
        pred = _predict_grouped_by_family(pipe, ctx_df, fut_df, args.ctx_len, args.batch_size, cross_learn)
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        r = float(np.sqrt(np.mean((pred - yt) ** 2)))
        print(f"[smoke-test] {name} F4 RMSLE={r:.5f} bias={(pred-yt).mean():+.5f} time={time.time()-tf:.1f}s")
        h_r = [float(np.sqrt(np.mean((pred[h] - yt[h]) ** 2))) for h in (13, 14, 15)]
        print(f"[smoke-test] {name} F4 h14={h_r[0]:.5f} h15={h_r[1]:.5f} h16={h_r[2]:.5f} (h16-h14={h_r[2]-h_r[0]:+.5f})")
        # Print residual corr vs v13!
        y_log, _, _ = get_fold_ground_truth(panel)
        e_new = (pred - yt).ravel()
        e_ref = (np.load(DATA_PROCESSED_DIR / "v13" / "nn_hurdle_matched_v13.npz")["oof"][3] - yt).ravel()
        print(f"[smoke-test] corr({name}, nn_hurdle_matched_v13) on F4 = {np.corrcoef(e_new, e_ref)[0, 1]:.4f}")
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = out_dir / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded cached checkpoint", flush=True)
        else:
            ctx_df, fut_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=args.no_lead1)
            pipe = base_pipe
            if args.lora and args.model == "chronos2":
                lora_in = _build_lora_inputs(ctx_df, panel, max(0, fs.cutoff - args.ctx_len), fs.cutoff)
                pipe = base_pipe.fit(
                    inputs=lora_in,
                    prediction_length=HORIZON,
                    finetune_mode="lora",
                    lora_config=None,
                    context_length=args.ctx_len,
                    learning_rate=args.lora_lr,
                    num_steps=args.lora_steps,
                    batch_size=32,
                    output_dir=str(V14_DIR / f"tmp_lora_{fs.name}"),
                    remove_printer_callback=True,
                    disable_data_parallel=True,
                )
                del lora_in
            pred = _predict_grouped_by_family(pipe, ctx_df, fut_df, args.ctx_len, args.batch_size, cross_learn)
            np.save(ckpt, pred)
            if args.lora and pipe is not base_pipe:
                del pipe
            del ctx_df, fut_df
            gc.collect()
            torch.cuda.empty_cache()
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            r = float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2)))
            print(f"  [{name}] {fs.name:4s} open_RMSLE={r:.5f} ({time.time()-tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{name}] TEST mean={test.mean():.4f} ({time.time()-tf:.1f}s)", flush=True)

    metrics = evaluate_oof_v11(oof, panel, label=name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_nn = (np.load(DATA_PROCESSED_DIR / "v13" / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    e_gb = (np.load(DATA_PROCESSED_DIR / "v13" / "gbdt_xgb_hurdle_8b_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    print(f"  corr({name}, nn_hurdle_matched_v13)={np.corrcoef(e_new, e_nn)[0,1]:.4f} | corr({name}, xgb_8b_v13)={np.corrcoef(e_new, e_gb)[0,1]:.4f}")
    save_model_preds(name, oof, test, {"model": repo, "lora": args.lora, "ctx_len": args.ctx_len, "no_lead1": args.no_lead1, "cross_learning": cross_learn, "metrics": metrics}, out_dir=out_dir)
    print(f"[chronos] Saved {name} in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
