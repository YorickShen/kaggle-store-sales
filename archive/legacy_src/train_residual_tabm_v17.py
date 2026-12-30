"""Direction A / Round 4 (v17): Residual TabM over Chronos-3-base ctx=1k anchor.

Architecture:
  - `TabM.make(k=32, n_blocks=3, d_block=384, dropout=0.22)` with `PiecewiseLinearEmbeddings(n_bins=24, d_embedding=8)`
  - Input: `StoreHistoryV15` flattened causal features + 12 Chronos-3 anchor interaction features
  - Output: direct residual `r_hat = out_k` (NO `softplus` floor!):
        `pred_k = clamp(c3_hat + out_k, 0, 18)`
  - Loss: `MSE(c3_hat + out_k, y_log) + 0.02 * (out_k ** 2)`
  - Fixed cosine schedule (`epochs=18, lr=1.5e-3, wd=1e-3`) + final-25% SWA, 3 seeds.
  - Strict fold-internal scaler + PLE bins; zero outer-fold ES leakage.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_v17 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_v17 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_v17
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
import torch.nn.functional as F
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
from tabm import TabM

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
from src.panel_data_v15 import StoreHistoryV15
from src.train_tabm_v15 import _compute_fam_chain_mu, _flatten_v15, _seed_all

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V17_DIR = DATA_PROCESSED_DIR / "v17"
C3_V16_PATH = V16_DIR / "tsfm_chronos3_base_ctx1k_v16.npz"
C3_HIST_CACHE_PATH = V17_DIR / "c3_hist_anchor_v17.npz"


def _load_anchor_pool(include_hist: bool = True) -> dict[int, tuple[np.ndarray, str]]:
    pool: dict[int, tuple[np.ndarray, str]] = {}
    z16 = np.load(C3_V16_PATH, allow_pickle=True)
    oof16 = np.asarray(z16["oof"], dtype=np.float32)
    for f in FOLDS_V11:
        pool[f.cutoff] = (oof16[f.index], f.name)
    if include_hist and C3_HIST_CACHE_PATH.is_file():
        zh = np.load(C3_HIST_CACHE_PATH, allow_pickle=True)
        origins = np.asarray(zh["origins"], dtype=np.int64)
        preds = np.asarray(zh["preds"], dtype=np.float32)
        parents = [str(x) for x in zh["parents"]] if "parents" in zh else ["F1"] * len(origins)
        for o, p, par in zip(origins, preds, parents):
            if int(o) not in pool:
                pool[int(o)] = (p, par)
    return pool


def _get_eval_anchor(fold_name: str) -> np.ndarray:
    z16 = np.load(C3_V16_PATH, allow_pickle=True)
    if fold_name == "TEST":
        return np.asarray(z16["test"], dtype=np.float32)
    for f in FOLDS_V11:
        if f.name == fold_name:
            return np.asarray(z16["oof"][f.index], dtype=np.float32)
    raise ValueError(f"Unknown fold: {fold_name}")


def _compute_causal_mu28(panel: PanelV11, cutoff: int) -> np.ndarray:
    lo = max(0, cutoff - 28)
    op = panel.opened[lo:cutoff].astype(np.float64)
    y = panel.log_sales[lo:cutoff].astype(np.float64)
    return ((y * op[:, :, None]).sum(axis=0) / np.maximum(op.sum(axis=0)[:, None], 1.0)).astype(np.float32)


def _flatten_origin_with_c3(
    panel: PanelV11,
    hist: StoreHistoryV15,
    promos_bin: np.ndarray,
    fam_chain_mu: np.ndarray,
    f13: dict[str, np.ndarray],
    f14: dict[str, np.ndarray],
    origin: int,
    c3_hat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten all `16 * 54 * 33 = 28,512` rows for origin `origin` with 12 C3 anchor features."""
    ts = np.repeat(np.arange(origin, origin + HORIZON, dtype=np.int64), N_STORES)
    os_ = np.full_like(ts, origin)
    ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    xb, cb, ib = hist.features(os_, ts, ss)
    xn, xc, _ = _flatten_v15(xb, cb, ib, os_, ts, fam_chain_mu, promos_bin, ss)

    # Construct 12 C3 anchor interaction features matching `(16, 54, 33)` layout
    c3 = np.clip(c3_hat.astype(np.float32), 0.0, 18.0)  # (16, 54, 33)
    mu28 = _compute_causal_mu28(panel, origin)
    q50 = f13["q50_28"][origin].astype(np.float32)
    ets = f13["ets_level"][origin].astype(np.float32)
    dow_ew = np.empty((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    t_dw = f14["dow_ewma"].shape[0] - 1
    for h in range(HORIZON):
        ti = origin + h
        t_obs = int(np.clip(ti - 7 * (1 + (ti - origin) // 7), 0, t_dw))
        dow_ew[h] = f14["dow_ewma"][t_obs, :, :, 0].astype(np.float32)

    c3_store_m = np.broadcast_to(c3.mean(axis=2, keepdims=True), c3.shape)
    c3_fam_m = np.broadcast_to(c3.mean(axis=1, keepdims=True), c3.shape)
    c3_h_diff = c3 - c3[0:1]
    c3_mean_16 = np.broadcast_to(c3.mean(axis=0, keepdims=True), c3.shape)
    c3_std_16 = np.broadcast_to(c3.std(axis=0, keepdims=True), c3.shape)
    c3_low = (c3 < 0.35).astype(np.float32)
    h_arr = np.broadcast_to(((np.arange(HORIZON, dtype=np.float32) + 1.0) / float(HORIZON))[:, None, None], c3.shape)

    anch = np.stack(
        [
            c3,
            c3 - mu28[None],
            c3 - q50[None],
            c3 - dow_ew,
            c3 - ets[None],
            c3_store_m,
            c3_fam_m,
            c3_h_diff,
            c3_mean_16,
            c3_std_16,
            c3_low,
            h_arr,
        ],
        axis=-1,
    ).reshape(-1, 12).astype(np.float32)

    xn_full = np.nan_to_num(np.concatenate([xn, anch], axis=1), nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)
    c3_flat = c3.reshape(-1).astype(np.float32)
    y_flat = panel.log_sales[origin : origin + HORIZON].reshape(-1).astype(np.float32) if origin + HORIZON <= panel.log_sales.shape[0] else np.zeros_like(c3_flat)
    warm = panel.opened[:origin].any(axis=0)
    op_mask = (panel.opened[origin : origin + HORIZON] & warm[None, :])[:, :, None]
    m_flat = np.broadcast_to(op_mask, (HORIZON, N_STORES, N_FAMILIES)).reshape(-1)
    return xn_full, xc.astype(np.int16), c3_flat, y_flat, m_flat


def _zero_leakage_self_test(panel: PanelV11) -> None:
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    fs = FOLDS_V11[3]
    cut = fs.cutoff
    promos = load_promos_v12(panel, fs.name)
    promos_bin = (promos[: cut + HORIZON] > 0.0).mean(axis=2).astype(np.float32)
    f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
    c3_ev = _get_eval_anchor(fs.name)

    def _run(pan: PanelV11) -> np.ndarray:
        hist = StoreHistoryV15(pan, cut, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        fcm = _compute_fam_chain_mu(hist)
        xn, _, _, _, _ = _flatten_origin_with_c3(pan, hist, promos_bin, fcm, f13, f14, cut, c3_ev)
        return xn

    xc = _run(panel)
    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.opened = panel.opened.copy()
    mut.raw_sales[cut:] = 1e6
    mut.log_sales[cut:] = np.log1p(1e6)
    mut.raw_tx[cut:] = 1e6
    mut.opened[cut:] = True
    xm = _run(mut)

    d = float(np.max(np.abs(xc.astype(np.float64) - xm.astype(np.float64))))
    assert np.isfinite(xc).all(), "Non-finite features in res_tabm_c3_v17!"
    assert d == 0.0, f"LEAKAGE DETECTED in res_tabm_c3_v17: max_abs_diff={d}"
    print(f"[res_tabm_c3_v17] Zero-leakage counterfactual self-test PASSED (shape={xc.shape}, max_abs_diff={d:.1f})")


def _train_fold(
    panel: PanelV11,
    fs,
    anchor_pool: dict[int, tuple[np.ndarray, str]],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    args,
    device: torch.device,
) -> np.ndarray:
    allowed = sorted(o for o in anchor_pool if o + HORIZON <= fs.cutoff)
    if len(allowed) < 2:
        raise RuntimeError(f"Fold {fs.name} only has {len(allowed)} allowed origins!")

    # Eval tensors
    pr_ev = load_promos_v12(panel, fs.name)
    pb_ev = (pr_ev[: fs.cutoff + HORIZON] > 0.0).mean(axis=2).astype(np.float32)
    f13_ev = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14_ev = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
    h_ev = StoreHistoryV15(panel, fs.cutoff, pr_ev, cal_v12, hol_v12, oil_f, f13_ev, f14_ev, matched=True)
    cat_cards = [N_STORES, N_FAMILIES, 7, 12, int(h_ev.store_kind.max()) + 1, h_ev.n_cluster, h_ev.n_city, h_ev.n_state]
    fcm_ev = _compute_fam_chain_mu(h_ev)
    c3_ev = _get_eval_anchor(fs.name)
    X_ev_raw, C_ev, c3f_ev, _, _ = _flatten_origin_with_c3(panel, h_ev, pb_ev, fcm_ev, f13_ev, f14_ev, fs.cutoff, c3_ev)
    del h_ev, f13_ev, f14_ev

    # Train tensors across all strictly causal origins `o + 16 <= fs.cutoff`
    X_tr_l, C_tr_l, c3_tr_l, y_tr_l, w_tr_l = [], [], [], [], []
    for o in allowed:
        c3_o, par = anchor_pool[o]
        pr_p = load_promos_v12(panel, par)
        pb_p = (pr_p[: o + HORIZON] > 0.0).mean(axis=2).astype(np.float32)
        f13_p = dict(np.load(V13_DIR / f"feats_{par}.npz"))
        f14_p = dict(np.load(V14_DIR / f"feats_{par}.npz"))
        # For historical origins strictly < parent cutoff, remap dw=0 to strictly `< o` weekly coefs
        par_cut = next((f.cutoff for f in ALL_FOLDS_AND_TEST if f.name == par), o)
        if o < par_cut:
            dw_h = np.clip((np.arange(o, o + HORIZON, dtype=np.int64) // 7) - (o // 7), 0, 3)
            l13_new = f13_p["local_13w_dw"].copy()
            l39_new = f13_p["local_39w_dw"].copy()
            for hh in range(HORIZON):
                l13_new[o + hh, :, :, 0] = l13_new[o + hh, :, :, dw_h[hh]]
                l39_new[o + hh, :, :, 0] = l39_new[o + hh, :, :, dw_h[hh]]
            f13_p["local_13w_dw"] = l13_new
            f13_p["local_39w_dw"] = l39_new
        h_o = StoreHistoryV15(panel, o, pr_p, cal_v12, hol_v12, oil_f, f13_p, f14_p, matched=True)
        fcm_o = _compute_fam_chain_mu(h_o)
        xo, co, c3o, yo, mo = _flatten_origin_with_c3(panel, h_o, pb_p, fcm_o, f13_p, f14_p, o, c3_o)
        # Temporal weight: recent + same-season August emphasis
        age = max(0.0, float(fs.cutoff - o))
        w_val = float(0.35 + 0.65 * np.exp2(-age / 240.0) + 0.45 * np.exp(-0.5 * ((age - 365.0) / 25.0) ** 2))
        X_tr_l.append(xo[mo].astype(np.float16))
        C_tr_l.append(co[mo])
        c3_tr_l.append(c3o[mo])
        y_tr_l.append(yo[mo])
        w_tr_l.append(np.full(int(mo.sum()), w_val, dtype=np.float32))
        del h_o, f13_p, f14_p

    X_tr_f = np.concatenate(X_tr_l, axis=0).astype(np.float32)
    C_tr = np.concatenate(C_tr_l, axis=0)
    c3_tr = np.concatenate(c3_tr_l, axis=0)
    y_tr = np.concatenate(y_tr_l, axis=0)
    w_tr = np.concatenate(w_tr_l, axis=0)
    w_tr = w_tr / max(float(w_tr.mean()), 1e-6)
    del X_tr_l, C_tr_l, c3_tr_l, y_tr_l, w_tr_l
    gc.collect()

    # Strictly fold-internal scaling
    mu_f = X_tr_f.mean(axis=0, keepdims=True)
    sd_f = np.maximum(X_tr_f.std(axis=0, keepdims=True), 1e-3)
    X_tr_s = np.clip((X_tr_f - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    X_ev_s = np.clip((X_ev_raw - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    del X_tr_f, X_ev_raw

    preds_seeds = []
    for si in range(args.seeds):
        seed = 307 + si * 173 + fs.cutoff % 97
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(len(X_tr_s), size=min(40_000, len(X_tr_s)), replace=False)
        X_sub = X_tr_s[sub_idx]
        keep_cols = np.where((X_sub.max(axis=0) - X_sub.min(axis=0)) > 1e-5)[0]
        X_tr_u = X_tr_s[:, keep_cols]
        X_ev_u = X_ev_s[:, keep_cols]
        bins = compute_bins(torch.from_numpy(X_sub[:, keep_cols]), n_bins=24)
        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")

        model = TabM.make(
            n_num_features=X_tr_u.shape[1],
            cat_cardinalities=cat_cards,
            d_out=1,
            k=32,
            n_blocks=args.n_blocks,
            d_block=args.d_block,
            dropout=args.dropout,
            num_embeddings=num_emb,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        n_tr = len(X_tr_u)
        steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.04)

        Xt = torch.from_numpy(X_tr_u).to(device)
        Ct = torch.from_numpy(C_tr.astype(np.int64)).to(device)
        A_t = torch.from_numpy(c3_tr).to(device)
        Yt = torch.from_numpy(y_tr).to(device)
        Wt = torch.from_numpy(w_tr).to(device)
        Xe = torch.from_numpy(X_ev_u).to(device)
        Ce = torch.from_numpy(C_ev.astype(np.int64)).to(device)
        A_e = torch.from_numpy(c3f_ev).to(device)

        swa_state, swa_n = None, 0
        swa_ep = max(1, int(args.epochs * 0.75))
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, args.batch_size):
                idx = perm[i : i + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    r_k = model(Xt[idx], Ct[idx]).squeeze(-1)  # (B, k)
                    pred_k = torch.clamp(A_t[idx].unsqueeze(1) + r_k, 0.0, 18.0)
                    mse_k = ((pred_k - Yt[idx].unsqueeze(1)) ** 2) * Wt[idx].unsqueeze(1)
                    reg_k = args.resid_reg * (r_k ** 2)
                    loss = (mse_k + reg_k).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
            if ep >= swa_ep:
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    swa_n = 1
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k].add_(v.detach().float())
                    swa_n += 1

        if swa_state is not None and swa_n > 0:
            model.load_state_dict({k: (v / swa_n).to(model.state_dict()[k].dtype) for k, v in swa_state.items()})

        model.eval()
        p_out = np.zeros(len(Xe), dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for i in range(0, len(Xe), 1024):
                rk = model(Xe[i : i + 1024], Ce[i : i + 1024]).squeeze(-1)
                pk = torch.clamp(A_e[i : i + 1024].unsqueeze(1) + rk, 0.0, 18.0).mean(dim=1)
                p_out[i : i + 1024] = pk.float().cpu().numpy()
        preds_seeds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        del model, opt, sched, swa_state, Xt, Ct, A_t, Yt, Wt, Xe, Ce, A_e
        torch.cuda.empty_cache()

    del X_tr_s, X_ev_s, C_tr, c3_tr, y_tr, w_tr, C_ev, c3f_ev
    gc.collect()
    return np.mean(preds_seeds, axis=0).astype(np.float32)


def _print_f4_smoke_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16_f4 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    c3_f4 = np.load(C3_V16_PATH, allow_pickle=True)["oof"][3]
    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
    r_c3 = float(np.sqrt(np.mean((c3_f4[:, :, m32] - yt[:, :, m32]) ** 2)))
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
        f"  F4_all33={r_all:.5f} (v16=0.37391, c3=0.39551) | F4_32f={r_32:.5f} (c3={r_c3:.5f}, v16=0.36624)\n"
        f"  corr_f4_32f_vs_v16={corr32:.4f} | z_mse={z_mse:.4f} | z_bias={z_bias:+.4f} | bias={err.mean():+.4f}\n"
        f"  Worst3: {w3_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--d-block", type=int, default=384)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.22)
    parser.add_argument("--resid-reg", type=float, default=0.02)
    parser.add_argument("--no-hist-cache", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--name", type=str, default="res_tabm_c3_v17")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _zero_leakage_self_test(panel)
        return

    t0 = time.time()
    V17_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    anchor_pool = _load_anchor_pool(include_hist=not args.no_hist_cache)
    print(f"[{args.name}] Loaded {len(anchor_pool)} anchor origins (seeds={args.seeds}, epochs={args.epochs})", flush=True)

    if args.smoke_test:
        args.seeds = 1
        tf = time.time()
        pred_f4 = _train_fold(panel, FOLDS_V11[3], anchor_pool, cal_v12, hol_v12, oil_f, args, device)
        _print_f4_smoke_diag(pred_f4, panel, args.name, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V17_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _train_fold(panel, fs, anchor_pool, cal_v12, hol_v12, oil_f, args, device)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{args.name}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f} ({time.time()-tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{args.name}] TEST mean={test.mean():.4f} ({time.time()-tf:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=args.name, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_v16 = (np.load(V16_DIR / "oof_ensemble_v16.npy")[:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, v16)={np.corrcoef(e_new, e_v16)[0,1]:.4f}")
    save_model_preds(
        args.name, oof, test,
        {"family": "residual_tabm_c3", "anchor": "tsfm_chronos3_base_ctx1k_v16", "n_origins": len(anchor_pool), "seeds": args.seeds, "metrics": m},
        out_dir=V17_DIR,
    )
    for p in V17_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[{args.name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
