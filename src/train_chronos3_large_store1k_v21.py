"""Track 2B (v21_04): Store-Grouped Chronos-3-Large (`amazon/chronos-3-large`, `ctx=1024`).

Runs 54 groups x 33 families (`batch_size=33`, `cross_learning=True`, `bf16`, `--no-lead1`
9-covariate design) so self-attention performs neural cross-family basket spillover INSIDE
each store (orthogonal to family-grouped `tsfm_chronos3_large_ctx1k_v20`).

Writes strictly to `data/processed/v21/tsfm_chronos3_large_store1k_v21.npz` with per-fold
checkpoints for RTX 4060 8 GB VRAM safety.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_store1k_v21 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_store1k_v21 --bench-ctx
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_store1k_v21 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_store1k_v21
"""

from __future__ import annotations

import argparse
import copy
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
from src.train_chronos2_v14 import Q_COLS, Q_LEVELS, _build_fold_dfs

V12_DIR = DATA_PROCESSED_DIR / "v12"
V17_DIR = DATA_PROCESSED_DIR / "v17"
V20_DIR = DATA_PROCESSED_DIR / "v20"
V21_DIR = DATA_PROCESSED_DIR / "v21"
REPO = "amazon/chronos-3-large"
MODEL_NAME = "tsfm_chronos3_large_store1k_v21"
CTX_LEN = 1024


def _predict_store_grouped_safe(
    pipe,
    ctx_df: pd.DataFrame,
    fut_df: pd.DataFrame,
    ctx_len: int,
    batch_size: int = 33,
    cross_learning: bool = True,
) -> np.ndarray:
    """Predict per-store group (54 groups x 33 families) with neural cross-family attention."""
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    s_arr_c = ctx_df["item_id"].to_numpy() // N_FAMILIES
    s_arr_f = fut_df["item_id"].to_numpy() // N_FAMILIES
    with torch.inference_mode():
        for s in range(N_STORES):
            c_sub = ctx_df.loc[s_arr_c == s]
            f_sub = fut_df.loc[s_arr_f == s]
            bs_use = batch_size
            try:
                pred_df = pipe.predict_df(
                    c_sub, future_df=f_sub, prediction_length=HORIZON, quantile_levels=Q_LEVELS,
                    id_column="item_id", timestamp_column="timestamp", target="target",
                    batch_size=bs_use, context_length=ctx_len, cross_learning=cross_learning,
                    validate_inputs=False, freq="D",
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or bs_use <= 11:
                    raise
                torch.cuda.empty_cache()
                bs_use = max(11, bs_use // 2)
                print(f"    [WARN] OOM at store={s}, retrying with batch_size={bs_use}", flush=True)
                pred_df = pipe.predict_df(
                    c_sub, future_df=f_sub, prediction_length=HORIZON, quantile_levels=Q_LEVELS,
                    id_column="item_id", timestamp_column="timestamp", target="target",
                    batch_size=bs_use, context_length=ctx_len, cross_learning=cross_learning,
                    validate_inputs=False, freq="D",
                )
            q_mat = np.clip(pred_df[Q_COLS].to_numpy(dtype=np.float32), 0.0, 18.0)
            e_val = q_mat.mean(axis=1)
            items = pred_df["item_id"].to_numpy(dtype=np.int64)
            fams = items % N_FAMILIES
            for fi in range(N_FAMILIES):
                fm = fams == fi
                if fm.sum() == HORIZON:
                    out[:, s, fi] = e_val[fm]
            del pred_df, q_mat, e_val
            if (s + 1) % 6 == 0:
                torch.cuda.empty_cache()
            if (s + 1) % 18 == 0 or (s + 1) == N_STORES:
                print(f"    [c3_store1k] store {s + 1:2d}/{N_STORES} done", flush=True)
    torch.cuda.empty_cache()
    return np.nan_to_num(out, nan=0.0, posinf=18.0, neginf=0.0)


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray) -> None:
    for label, fs in (("F4_eval", FOLDS_V11[3]), ("S16_eval", FOLDS_V11[5])):
        c_clean, f_clean, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, CTX_LEN, cal_v12, hol_v12, oil_f, no_lead1=True)
        mut = copy.copy(panel)
        mut.raw_sales = panel.raw_sales.copy(); mut.raw_sales[fs.cutoff :] = 1e6
        mut.log_sales = panel.log_sales.copy(); mut.log_sales[fs.cutoff :] = np.log1p(1e6)
        mut.raw_tx = panel.raw_tx.copy(); mut.raw_tx[fs.cutoff :] = 1e6
        mut.opened = panel.opened.copy(); mut.opened[fs.cutoff :] = ~mut.opened[fs.cutoff :]
        c_mut, f_mut, _ = _build_fold_dfs(mut, fs.name, fs.cutoff, CTX_LEN, cal_v12, hol_v12, oil_f, no_lead1=True)
        for col in ("target", "ltx_past", "pte_tx"):
            d = float(np.max(np.abs(c_clean[col].to_numpy(dtype=np.float64) - c_mut[col].to_numpy(dtype=np.float64))))
            assert d == 0.0, f"LEAKAGE in {label} ctx.{col}: {d}"
        d_f = float(np.max(np.abs(f_clean["pte_tx"].to_numpy(dtype=np.float64) - f_mut["pte_tx"].to_numpy(dtype=np.float64))))
        assert d_f == 0.0, f"LEAKAGE in {label} fut.pte_tx: {d_f}"
        print(f"[self-test] {MODEL_NAME} {label:8s} (o={fs.cutoff}, ctx={CTX_LEN}): max_abs_diff=0.0", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def _print_f4_smoke_diag(pred: np.ndarray, panel: PanelV11, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    warm = panel.opened[: fs.cutoff].any(axis=0)
    op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    op32 = op & m32[None, None, :]

    v20_f4 = np.load(V20_DIR / "oof_ensemble_v20.npy")[3]
    c3f_f4 = np.load(V20_DIR / "tsfm_chronos3_large_ctx1k_v20.npz", allow_pickle=True)["oof"][3]
    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq[op])))
    r_32 = float(np.sqrt(np.mean(sq[op32])))
    r_fam = float(np.sqrt(np.mean((c3f_f4 - yt)[op32] ** 2)))
    z_m = (yraw == 0.0) & op
    z_mse = float(sq[z_m].sum() / (sq[op].sum() + 1e-12))
    corr_v20 = float(np.corrcoef(err[op32].ravel(), (v20_f4 - yt)[op32].ravel())[0, 1])
    corr_fam = float(np.corrcoef(err[op32].ravel(), (c3f_f4 - yt)[op32].ravel())[0, 1])
    print(
        f"[smoke-test] {MODEL_NAME} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} | F4_32f={r_32:.5f} (C3L-fam1k={r_fam:.5f}, d={r_32 - r_fam:+.5f})\n"
        f"  corr32_vs_v20={corr_v20:.4f} | corr32_vs_C3L_fam1k={corr_fam:.4f} | "
        f"z_mse={z_mse:.4f} | bias={err[op].mean():+.4f} | b32={err[op32].mean():+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx-len", type=int, default=CTX_LEN)
    parser.add_argument("--batch-size", type=int, default=33)
    parser.add_argument("--bench-ctx", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--only-fold", type=str, default="")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f)
        return

    from chronos import Chronos3Pipeline

    print(f"[{MODEL_NAME}] Loading {REPO} (bf16, cuda)...", flush=True)
    pipe = Chronos3Pipeline.from_pretrained(REPO, device_map="cuda", dtype=torch.bfloat16)

    if args.bench_ctx:
        fs = FOLDS_V11[3]
        c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
        c0 = c_df.loc[(c_df["item_id"].to_numpy() // N_FAMILIES) == 0]
        f0 = f_df.loc[(f_df["item_id"].to_numpy() // N_FAMILIES) == 0]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        with torch.inference_mode():
            _ = pipe.predict_df(
                c0, future_df=f0, prediction_length=HORIZON, quantile_levels=Q_LEVELS,
                id_column="item_id", timestamp_column="timestamp", target="target",
                batch_size=args.batch_size, context_length=args.ctx_len, cross_learning=True,
                validate_inputs=False, freq="D",
            )
        torch.cuda.synchronize()
        dt = time.time() - t1
        vram = torch.cuda.max_memory_allocated() / 1e6
        print(
            f"  ctx={args.ctx_len} bs={args.batch_size}: 1 store={dt:.2f}s | "
            f"est 1 fold={dt * N_STORES / 60:.2f} min | peak VRAM={vram:.0f} MB",
            flush=True,
        )
        return

    t0 = time.time()
    V21_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        fs = FOLDS_V11[3]
        tf = time.time()
        c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
        pred = _predict_store_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
        _print_f4_smoke_diag(pred, panel, time.time() - tf)
        return

    if args.only_fold:
        match = [f for f in ALL_FOLDS_AND_TEST if f.name == args.only_fold]
        if not match:
            raise ValueError(f"Unknown --only-fold {args.only_fold}")
        fs = match[0]
        tf = time.time()
        ckpt = V21_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            print(f"  [{MODEL_NAME}] {fs.name:4s} ckpt already exists", flush=True)
            return
        c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
        pred = _predict_store_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
        np.save(ckpt, pred)
        print(f"  [{MODEL_NAME}] {fs.name:4s} saved ckpt ({time.time() - tf:.1f}s)", flush=True)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V21_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
            pred = _predict_store_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
            np.save(ckpt, pred)
            del c_df, f_df
            gc.collect()
            torch.cuda.empty_cache()
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{MODEL_NAME}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f} ({time.time() - tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{MODEL_NAME}] TEST mean={test.mean():.4f} ({time.time() - tf:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({MODEL_NAME}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME, oof, test,
        {"model": REPO, "group_by": "store", "ctx_len": args.ctx_len, "batch_size": args.batch_size, "no_lead1": True, "cross_learning": True, "corr32_vs_v20": c32, "metrics": m},
        out_dir=V21_DIR,
    )
    for p in V21_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
