"""v24_02: Upgrade #1 Model `tsfm_chronos3_base_ctx1k_v16` (16.44% weight in v23_32f LB 0.36675).

Explores strictly causal upgrades to `amazon/chronos-3-base` (`family-grouped`, `--no-lead1`,
`cross_learning=True`, 19-quantile expectation):
  1. Longer context (`--ctx-len 1536` vs `1024`) to capture full 4-year August seasonality.
  2. Compact causal store-wide basket promo spillover future covariates (`--with-basket`:
     `b_pc1, b_pc2, b_mean, b_frac, b_d14` from `compute_causal_basket_promos` strictly `< cutoff`).

Writes strictly to `data/processed/v24/` with per-fold checkpoints.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_base_v24 --self-test --with-basket
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_base_v24 --smoke-test --ctx-len 1024 --with-basket
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_base_v24 --smoke-test --ctx-len 1536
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

from src.build_c3_anchor_cache_v17 import _predict_grouped_safe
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
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.train_chronos2_v14 import Q_LEVELS, _build_fold_dfs

V12_DIR = DATA_PROCESSED_DIR / "v12"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V20_DIR = DATA_PROCESSED_DIR / "v20"
V24_DIR = DATA_PROCESSED_DIR / "v24"
REPO = "amazon/chronos-3-base"

# Compact 5-dim subset of basket_v20: PC1 (0), PC2 (1), store_lp_mean (16), store_lp_frac (17), store_lp_delta14 (18)
BASKET_IDX = (0, 1, 16, 17, 18)
BASKET_COLS = ("b_pc1", "b_pc2", "b_mean", "b_frac", "b_d14")


def _build_fold_dfs_v24(
    panel: PanelV11,
    fold_name: str,
    cutoff: int,
    ctx_len: int,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    with_basket: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    c_df, f_df, _ = _build_fold_dfs(panel, fold_name, cutoff, ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
    if not with_basket:
        return c_df, f_df

    T_end = cutoff + HORIZON
    start = max(0, cutoff - ctx_len)
    promos = load_promos_v12(panel, fold_name)[:T_end].astype(np.float32)
    b20 = np.clip(compute_causal_basket_promos(panel, promos, cutoff=cutoff), -10.0, 10.0).astype(np.float32)
    # _build_fold_dfs stacks families fi=0..32 outer, then stores s=0..53, then time L (or HORIZON)
    for ci, col in zip(BASKET_IDX, BASKET_COLS):
        ctx_mat = b20[start:cutoff, :, ci].T.ravel()   # (54 * L,)
        fut_mat = b20[cutoff:T_end, :, ci].T.ravel()   # (54 * HORIZON,)
        c_df[col] = np.tile(ctx_mat, N_FAMILIES)
        f_df[col] = np.tile(fut_mat, N_FAMILIES)
    return c_df, f_df


def _dual_self_test(
    panel: PanelV11,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    ctx_len: int,
    with_basket: bool,
) -> None:
    for label, fs in (("F4_eval", FOLDS_V11[3]), ("S16_eval", FOLDS_V11[5])):
        c1, f1 = _build_fold_dfs_v24(panel, fs.name, fs.cutoff, ctx_len, cal_v12, hol_v12, oil_f, with_basket=with_basket)
        mut = copy.copy(panel)
        mut.raw_sales = panel.raw_sales.copy()
        mut.log_sales = panel.log_sales.copy()
        mut.raw_tx = panel.raw_tx.copy()
        mut.opened = panel.opened.copy()
        mut.raw_sales[fs.cutoff :] = 1e6
        mut.log_sales[fs.cutoff :] = np.log1p(1e6)
        mut.raw_tx[fs.cutoff :] = 1e6
        mut.opened[fs.cutoff :] = ~mut.opened[fs.cutoff :]
        c2, f2 = _build_fold_dfs_v24(mut, fs.name, fs.cutoff, ctx_len, cal_v12, hol_v12, oil_f, with_basket=with_basket)
        check_cols = ["target", "ltx_past", "pte_tx"] + (list(BASKET_COLS) if with_basket else [])
        for col in check_cols:
            d = float(np.max(np.abs(c1[col].to_numpy(dtype=np.float64) - c2[col].to_numpy(dtype=np.float64))))
            assert d == 0.0, f"LEAKAGE in {label} ctx.{col}: {d}"
        fut_cols = ["pte_tx"] + (list(BASKET_COLS) if with_basket else [])
        for col in fut_cols:
            d = float(np.max(np.abs(f1[col].to_numpy(dtype=np.float64) - f2[col].to_numpy(dtype=np.float64))))
            assert d == 0.0, f"LEAKAGE in {label} fut.{col}: {d}"
        print(f"[self-test] chronos3_base_v24 {label:8s} (o={fs.cutoff}, ctx={ctx_len}, basket={with_basket}): max_abs_diff=0.0", flush=True)
    print("[chronos3_base_v24] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--with-basket", action="store_true")
    parser.add_argument("--batch-size", type=int, default=54)
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    tag = f"ctx{args.ctx_len}{'_basket' if args.with_basket else ''}"
    model_name = args.name or f"tsfm_chronos3_base_{tag}_v24"

    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f, args.ctx_len, args.with_basket)
        return

    from chronos import Chronos3Pipeline

    print(f"[{model_name}] Loading {REPO} (bf16, cuda, ctx={args.ctx_len}, basket={args.with_basket})...", flush=True)
    pipe = Chronos3Pipeline.from_pretrained(REPO, device_map="cuda", dtype=torch.bfloat16)
    V24_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        fs = FOLDS_V11[3]
        tf = time.time()
        c_df, f_df = _build_fold_dfs_v24(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, with_basket=args.with_basket)
        pred = _predict_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        base_f4 = np.load(V16_DIR / "tsfm_chronos3_base_ctx1k_v16.npz", allow_pickle=True)["oof"][3]
        v20_f4 = np.load(V20_DIR / "oof_ensemble_v20.npy")[3]
        err = pred - yt
        sq = err ** 2
        r_all = float(np.sqrt(np.mean(sq)))
        r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
        r_base = float(np.sqrt(np.mean((base_f4[:, :, m32] - yt[:, :, m32]) ** 2)))
        z_mse = float(sq[yraw == 0.0].sum() / (sq.sum() + 1e-12))
        z_base = float(((base_f4 - yt) ** 2)[yraw == 0.0].sum() / (((base_f4 - yt) ** 2).sum() + 1e-12))
        c_v20 = float(np.corrcoef(err[:, :, m32].ravel(), (v20_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        c_base = float(np.corrcoef(err[:, :, m32].ravel(), (base_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        print(
            f"[smoke-test] {model_name} ({time.time() - tf:.1f}s)\n"
            f"  F4_all33={r_all:.5f} | F4_32f={r_32:.5f} (C3-base-1k={r_base:.5f}, d={r_32-r_base:+.5f})\n"
            f"  z_mse={z_mse:.4f} (base={z_base:.4f}) | corr32_v20={c_v20:.4f} | corr32_base={c_base:.4f} | 32f_bias={err[:,:,m32].mean():+.4f}",
            flush=True,
        )
        return

    t0 = time.time()
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V24_DIR / f"_ckpt_{model_name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{model_name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            tf = time.time()
            c_df, f_df = _build_fold_dfs_v24(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, with_basket=args.with_basket)
            pred = _predict_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
            np.save(ckpt, pred)
            print(f"  [{model_name}] {fs.name:4s} done in {time.time() - tf:.1f}s", flush=True)
            del c_df, f_df
            gc.collect()
            torch.cuda.empty_cache()
        if fs.index >= 0:
            oof[fs.index] = pred
        else:
            test = pred

    m = evaluate_oof_v11(oof, panel, label=model_name)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({model_name}, v20) = {c32:.4f} | TEST_logm={test.mean():.5f} (32f={test[..., m32].mean():.5f})", flush=True)
    save_model_preds(
        model_name, oof, test,
        {"family": "chronos3_base_v24", "ctx_len": args.ctx_len, "with_basket": args.with_basket, "corr32_vs_v20": c32, "metrics": m},
        out_dir=V24_DIR,
    )
    for p in V24_DIR.glob(f"_ckpt_{model_name}_*.npy"):
        p.unlink()
    print(f"[{model_name}] Done in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
