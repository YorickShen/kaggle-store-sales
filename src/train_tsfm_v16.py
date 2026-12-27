"""Step 1b (v16): Non-Amazon Time-Series Foundation Models (Google TimesFM 3.0 & NX-AI TiRex).

Strictly causal, zero-leakage, quantile-expectation forecasting (NEVER median alone!):
  - `--engine timesfm`: `google/timesfm-3.0-pytorch` (`TimesFM3Forecaster`) with NATIVE
      * `past_only_covariates` (`[ltx_past, oil_past]`, strictly `< cutoff`)
      * `past_future_covariates` (`[lpromo, p_lag1, wknd, eff_pd, hol_nat, hol_loc, hol_evt, bts, pte_tx]`,
        strictly truncated at `cutoff + HORIZON`, NO `p_lead1` cliff!)
  - `--engine tirex`: `NX-AI/TiRex` (xLSTM-based zero-shot foundation model, univariate on `log1p(sales)`).

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tsfm_v16 --engine timesfm --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tsfm_v16 --engine tirex --smoke-test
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
V16_DIR = DATA_PROCESSED_DIR / "v16"


def _build_fold_arrays(
    panel: PanelV11,
    fold_name: str,
    cutoff: int,
    ctx_len: int,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Return lists of length 54*33 (ordered `s*33 + f`): (contexts, po_covs, pf_covs).

    Strictly causal: targets/tx/oil sliced `< cutoff`; future covariates truncated at `cutoff + HORIZON`.
    Uses backward-looking `p_lag1` (zero `h=16` boundary cliff!).
    """
    T_end = cutoff + HORIZON
    start = max(0, cutoff - ctx_len)

    promos = load_promos_v12(panel, fold_name)[:T_end].astype(np.float32)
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

    # Causal payday_clock_tx_te
    pte = np.load(V14_DIR / f"feats_{fold_name}.npz")["payday_clock_tx_te"][:T_end].astype(np.float32)

    wknd = (panel.dates[:T_end].dayofweek.to_numpy() >= 5).astype(np.float32)
    is_eff_pd = cal_v12[:T_end, 18].astype(np.float32)
    hol_nat = hol_v12[:T_end, :, 0].astype(np.float32)
    hol_loc = hol_v12[:T_end, :, 1].astype(np.float32)
    hol_evt = (hol_v12[:T_end, :, 9] + hol_v12[:T_end, :, 10]).astype(np.float32)
    bts = hol_v12[:T_end, :, 12].astype(np.float32)
    oil_c = oil_f[start:cutoff, 0].astype(np.float32)
    oil_c = oil_c - oil_c.mean()

    y_ctx = panel.log_sales[start:cutoff].astype(np.float32)  # (L, 54, 33)

    contexts: list[np.ndarray] = []
    po_covs: list[np.ndarray] = []
    pf_covs: list[np.ndarray] = []
    for s in range(N_STORES):
        # Store-level covariates (L,) and (L+H,)
        po_s = np.stack([ltx[start:cutoff, s], oil_c], axis=0).astype(np.float32)  # (2, L)
        pf_base_s = np.stack([
            wknd[start:T_end],
            is_eff_pd[start:T_end],
            hol_nat[start:T_end, s],
            hol_loc[start:T_end, s],
            hol_evt[start:T_end, s],
            bts[start:T_end, s],
            pte[start:T_end, s],
        ], axis=0).astype(np.float32)  # (7, L+H)
        for f in range(N_FAMILIES):
            contexts.append(y_ctx[:, s, f].copy())
            po_covs.append(po_s)
            pf_sf = np.concatenate([
                lpromo[start:T_end, s, f][None, :],
                p_lag1[start:T_end, s, f][None, :],
                pf_base_s,
            ], axis=0).astype(np.float32)  # (9, L+H)
            pf_covs.append(pf_sf)
    return contexts, po_covs, pf_covs


def _predict_timesfm3(
    forecaster,
    contexts: list[np.ndarray],
    po_covs: list[np.ndarray] | None,
    pf_covs: list[np.ndarray] | None,
    use_covs: bool,
) -> np.ndarray:
    """Predict (16, 54, 33) expectation over quantiles via TimesFM3Forecaster.predict_batch."""
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    outs = forecaster.predict_batch(
        contexts=contexts,
        horizon=HORIZON,
        past_only_covariates=po_covs if use_covs else None,
        past_future_covariates=pf_covs if use_covs else None,
        return_quantiles=True,
        make_positive=True,
        sort_quantiles=True,
        use_symmetric_averaging=False,
    )
    for idx, fo in enumerate(outs):
        s = idx // N_FAMILIES
        f = idx % N_FAMILIES
        if fo.quantiles is not None:
            q = np.asarray(fo.quantiles, dtype=np.float32)
            # Could be (H, Q) or (1, H, Q) or (Q, H)
            while q.ndim > 2:
                q = q[0]
            if q.shape[0] != HORIZON and q.shape[1] == HORIZON:
                q = q.T
            q = np.clip(q[:HORIZON], 0.0, 18.0)
            pred = q.mean(axis=-1)
        else:
            pred = np.clip(np.asarray(fo.forecast, dtype=np.float32).ravel()[:HORIZON], 0.0, 18.0)
        out[:, s, f] = pred
    return np.nan_to_num(out, nan=0.0, posinf=18.0, neginf=0.0)


def _predict_tirex(
    model,
    contexts: list[np.ndarray],
    batch_size: int,
) -> np.ndarray:
    """Predict (16, 54, 33) expectation over quantiles via NX-AI TiRex."""
    q_all, m_all = model.forecast(
        context=contexts,
        prediction_length=HORIZON,
        output_type="numpy",
        batch_size=batch_size,
    )
    q = np.asarray(q_all, dtype=np.float32)  # (N, H, Q)
    if q.ndim == 3 and q.shape[1] >= HORIZON:
        pred = np.clip(q[:, :HORIZON, :], 0.0, 18.0).mean(axis=-1)
    else:
        pred = np.clip(np.asarray(m_all, dtype=np.float32)[:, :HORIZON], 0.0, 18.0)
    out = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for idx in range(N_STORES * N_FAMILIES):
        out[:, idx // N_FAMILIES, idx % N_FAMILIES] = pred[idx]
    return np.nan_to_num(out, nan=0.0, posinf=18.0, neginf=0.0)


def _diag_corrs(pred_f4: np.ndarray, yt_f4: np.ndarray, name: str, tag: str) -> None:
    e_new = (pred_f4 - yt_f4).ravel()
    c3_p = V15_DIR / "tsfm_chronos3_base_clean_v15.npz"
    nn_p = V13_DIR / "nn_hurdle_matched_v13.npz"
    msg = []
    if c3_p.is_file():
        ec = (np.load(c3_p)["oof"][3] - yt_f4).ravel() if tag == "F4" else (np.load(c3_p)["oof"][:4] - yt_f4).ravel()
        msg.append(f"corr_c3b={np.corrcoef(e_new, ec)[0, 1]:.4f}")
    if nn_p.is_file():
        en = (np.load(nn_p)["oof"][3] - yt_f4).ravel() if tag == "F4" else (np.load(nn_p)["oof"][:4] - yt_f4).ravel()
        msg.append(f"corr_nn13={np.corrcoef(e_new, en)[0, 1]:.4f}")
    print(f"  [{name}] {tag} " + " | ".join(msg), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["timesfm", "tirex"], required=True)
    parser.add_argument("--repo", type=str, default=None)
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-covs", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    V16_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.engine == "timesfm":
        from timesfm import TimesFM3Forecaster

        repo = args.repo or "google/timesfm-3.0-pytorch"
        name = args.name or ("tsfm_timesfm3_cov_v16" if not args.no_covs else "tsfm_timesfm3_uni_v16")
        print(f"[tsfm_v16] Loading {repo} (bs={args.batch_size}, covs={not args.no_covs})...", flush=True)
        model = TimesFM3Forecaster.from_pretrained(repo, device="cuda", per_core_batch_size=args.batch_size)
    else:
        from tirex import load_model

        repo = args.repo or "NX-AI/TiRex"
        name = args.name or "tsfm_tirex_v16"
        print(f"[tsfm_v16] Loading {repo} (bs={args.batch_size})...", flush=True)
        model = load_model(repo, device="cuda", backend="torch")

    def _run_fold(fs) -> np.ndarray:
        contexts, po_covs, pf_covs = _build_fold_arrays(panel, fs.name, fs.cutoff, args.ctx_len, cal_v12, hol_v12, oil_f)
        if args.engine == "timesfm":
            return _predict_timesfm3(model, contexts, po_covs, pf_covs, use_covs=not args.no_covs)
        return _predict_tirex(model, contexts, batch_size=args.batch_size)

    if args.smoke_test:
        fs = FOLDS_V11[3]  # F4
        tf = time.time()
        pred = _run_fold(fs)
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool)
        m32[panel.school_idx] = False
        r_all = float(np.sqrt(np.mean((pred - yt) ** 2)))
        r_32 = float(np.sqrt(np.mean((pred[:, :, m32] - yt[:, :, m32]) ** 2)))
        h_r = [float(np.sqrt(np.mean((pred[h] - yt[h]) ** 2))) for h in (13, 14, 15)]
        print(
            f"[smoke-test] {name} F4_all33={r_all:.5f} F4_32f={r_32:.5f} "
            f"bias={(pred - yt).mean():+.5f} time={time.time()-tf:.1f}s\n"
            f"  h14={h_r[0]:.5f} h15={h_r[1]:.5f} h16={h_r[2]:.5f} (h16-h14={h_r[2]-h_r[0]:+.5f})",
            flush=True,
        )
        _diag_corrs(pred, yt, name, "F4")
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V16_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
            gc.collect()
            if torch.cuda.is_available():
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

    metrics = evaluate_oof_v11(oof, panel, label=name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    _diag_corrs(oof[:4], y_log[:4], name, "F1-F4")
    save_model_preds(name, oof, test, {"engine": args.engine, "repo": repo, "ctx_len": args.ctx_len, "covs": not args.no_covs, "metrics": metrics}, out_dir=V16_DIR)
    for p in V16_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"[tsfm_v16] Saved {name}.npz in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
