"""Direction C / Round 8 (v17): Chronos-3-Large (`amazon/chronos-3-large`) with `--no-lead1` covariates.

Uses the exact same leak-free 9-covariate `--no-lead1` (`p_lag1`), family-grouped (`batch_size=54`,
`cross_learning=True`), 19-quantile expectation design as `tsfm_chronos3_base_ctx1k_v16.npz`.
Verified peak VRAM on RTX 4060 8GB: ~3.65 GB (`bf16`).

Supports `--bench-ctx` to adaptively pick context length (`1024`, `768`, or `512`) so F4 smoke gate
fits within 10 minutes.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_v17 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_v17 --bench-ctx
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_v17 --ctx-len 512 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_chronos3_large_v17 --ctx-len 512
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
from src.build_c3_anchor_cache_v17 import _predict_grouped_safe
from src.train_chronos2_v14 import _build_fold_dfs

V12_DIR = DATA_PROCESSED_DIR / "v12"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V17_DIR = DATA_PROCESSED_DIR / "v17"
REPO = "amazon/chronos-3-large"


def _self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray) -> None:
    fs = FOLDS_V11[3]
    c_clean, f_clean, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, 512, cal_v12, hol_v12, oil_f, no_lead1=True)
    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.raw_sales[fs.cutoff :] = 1e6
    mut.log_sales[fs.cutoff :] = np.log1p(1e6)
    mut.raw_tx[fs.cutoff :] = 1e6
    c_mut, f_mut, _ = _build_fold_dfs(mut, fs.name, fs.cutoff, 512, cal_v12, hol_v12, oil_f, no_lead1=True)
    for col in ("target", "ltx_past", "pte_tx"):
        d = float(np.max(np.abs(c_clean[col].to_numpy(dtype=np.float64) - c_mut[col].to_numpy(dtype=np.float64))))
        assert d == 0.0, f"LEAKAGE in ctx.{col}: {d}"
    d_f = float(np.max(np.abs(f_clean["pte_tx"].to_numpy(dtype=np.float64) - f_mut["pte_tx"].to_numpy(dtype=np.float64))))
    assert d_f == 0.0, f"LEAKAGE in fut.pte_tx: {d_f}"
    print("[tsfm_chronos3_large_v17] Zero-leakage counterfactual self-test PASSED (max_abs_diff=0.0)")


def _print_f4_smoke_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16_f4 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    c3b_f4 = np.load(V16_DIR / "tsfm_chronos3_base_ctx1k_v16.npz", allow_pickle=True)["oof"][3]
    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
    r_c3b = float(np.sqrt(np.mean((c3b_f4[:, :, m32] - yt[:, :, m32]) ** 2)))
    z_m = yraw == 0.0
    z_mse = float(sq[z_m].sum() / (sq.sum() + 1e-12))
    z_bias = float(err[z_m].mean())
    corr32 = float(np.corrcoef(err[:, :, m32].ravel(), (v16_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
    w3 = ["LINGERIE", "GROCERY II", "CELEBRATION"]
    w3_str = " ".join(
        f"{k[:4]}={np.sqrt(np.mean(sq[:,:,panel.family_to_idx[k]])):.4f}(v16={np.sqrt(np.mean(((v16_f4-yt)**2)[:,:,panel.family_to_idx[k]])):.4f})"
        for k in w3
    )
    print(
        f"[smoke-test] {name} ({elapsed:.1f}s)\n"
        f"  F4_all33={r_all:.5f} (v16=0.37391) | F4_32f={r_32:.5f} (c3b={r_c3b:.5f}, v16=0.36624)\n"
        f"  corr_f4_32f_vs_v16={corr32:.4f} | z_mse={z_mse:.4f} | z_bias={z_bias:+.4f} | bias={err.mean():+.4f}\n"
        f"  Worst3: {w3_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=54)
    parser.add_argument("--bench-ctx", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--only-fold", type=str, default="", help="Optional single fold name (F1..F4, S15, S16, TEST) to checkpoint in a clean CUDA context")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.self_test:
        _self_test(panel, cal_v12, hol_v12, oil_f)
        return

    from chronos import Chronos3Pipeline

    print(f"[chronos3_large] Loading {REPO} (bf16, cuda)...", flush=True)
    pipe = Chronos3Pipeline.from_pretrained(REPO, device_map="cuda", dtype=torch.bfloat16)

    if args.bench_ctx:
        fs = FOLDS_V11[3]
        for ctx in (1024, 768, 512):
            c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, ctx, cal_v12, hol_v12, oil_f, no_lead1=True)
            c0 = c_df.loc[(c_df["item_id"].to_numpy() % N_FAMILIES) == 0]
            f0 = f_df.loc[(f_df["item_id"].to_numpy() % N_FAMILIES) == 0]
            torch.cuda.reset_peak_memory_stats()
            t1 = time.time()
            _ = pipe.predict_df(
                c0, future_df=f0, prediction_length=HORIZON,
                quantile_levels=[round(0.05 * k, 2) for k in range(1, 20)],
                id_column="item_id", timestamp_column="timestamp", target="target",
                batch_size=args.batch_size, context_length=ctx, cross_learning=True,
                validate_inputs=False, freq="D",
            )
            torch.cuda.synchronize()
            dt = time.time() - t1
            vram = torch.cuda.max_memory_allocated() / 1e6
            print(f"  ctx={ctx:4d}: 1 fam={dt:.2f}s | est 1 fold (33 fams)={dt*33/60:.2f} min | peak VRAM={vram:.0f} MB", flush=True)
        return

    t0 = time.time()
    V17_DIR.mkdir(parents=True, exist_ok=True)
    name = args.name or f"tsfm_chronos3_large_ctx{args.ctx_len}_v17"

    if args.smoke_test:
        fs = FOLDS_V11[3]
        tf = time.time()
        c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
        pred = _predict_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
        _print_f4_smoke_diag(pred, panel, name, time.time() - tf)
        return

    if args.only_fold:
        match = [f for f in ALL_FOLDS_AND_TEST if f.name == args.only_fold]
        if not match:
            raise ValueError(f"Unknown --only-fold {args.only_fold}")
        fs = match[0]
        tf = time.time()
        ckpt = V17_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            print(f"  [{name}] {fs.name:4s} ckpt already exists", flush=True)
            return
        c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
        pred = _predict_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
        np.save(ckpt, pred)
        print(f"  [{name}] {fs.name:4s} saved ckpt ({time.time()-tf:.1f}s)", flush=True)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V17_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            c_df, f_df, _ = _build_fold_dfs(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f, no_lead1=True)
            pred = _predict_grouped_safe(pipe, c_df, f_df, args.ctx_len, args.batch_size, cross_learning=True)
            np.save(ckpt, pred)
            del c_df, f_df
            gc.collect()
            torch.cuda.empty_cache()
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{name}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f} ({time.time()-tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{name}] TEST mean={test.mean():.4f} ({time.time()-tf:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=name)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_v16 = (np.load(V16_DIR / "oof_ensemble_v16.npy")[:4] - y_log[:4]).ravel()
    print(f"  corr({name}, v16)={np.corrcoef(e_new, e_v16)[0,1]:.4f}")
    save_model_preds(
        name, oof, test,
        {"model": REPO, "ctx_len": args.ctx_len, "no_lead1": True, "cross_learning": True, "metrics": m},
        out_dir=V17_DIR,
    )
    for p in V17_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[{name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
