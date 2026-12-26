"""Step 3b (v14): ICLR 2025 TabM (`k=32` BatchEnsemble MLP + PiecewiseLinearEmbeddings).

Reuses `StoreHistoryV13` (100% origin-exact, zero leakage) and appends 15 new v14 features:
  - `payday_clock_tx_te` (1)
  - `promo_lead_v14` (8, scaled)
  - `cond_promo_v14` (4, centered means - mu + promo_frac + lift_eb)
  - `dow_ewma` (2, centered - mu, origin-exact strictly < origin)

Uses the exact ICLR 2025 TabM training objective:
  - Computes mean MSE across all `k=32` heads independently (NOT MSE of the mean head!).
  - At inference, averages the `k=32` head predictions (true implicit 32-MLP ensemble).
  - Predicts residual around causal `mu` (28-day mean anchor) with `softplus` non-negativity.
  - Strictly fixed cosine schedule + 2 seeds + final-20% SWA -> ZERO val-fold ES leakage!

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tabm_v14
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
import torch.nn as nn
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
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.features_v12 import load_promos_v12
from src.panel_data_v13 import StoreHistoryV13

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _append_v14_features(
    x_sf: np.ndarray,      # (B, 33, Fx)
    ctx: np.ndarray,       # (B, Fc)
    ids: np.ndarray,       # (B, Fi) -> [store, type, is_sierra, cluster, city, state]
    origin: np.ndarray,    # (B,) exclusive
    target: np.ndarray,    # (B,)
    store: np.ndarray,     # (B,)
    f14: dict[str, np.ndarray],
    cutoff: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (B, 33, Fx) + ctx + v14 features -> (B*33, F_num), (B*33, F_cat), mu (B*33,)."""
    B, nf, _ = x_sf.shape
    mu = x_sf[:, :, 0].astype(np.float32)  # (B, 33)

    T_p = f14["promo_lead_v14"].shape[0]
    t_p = np.clip(target, 0, T_p - 1)
    o_e = np.clip(origin, 0, f14["cond_promo_v14"].shape[0] - 1)
    t_obs = np.clip(target - 7 * (1 + np.maximum(target - origin, 0) // 7), 0, f14["dow_ewma"].shape[0] - 1)

    pte = f14["payday_clock_tx_te"][t_p, store].astype(np.float32)  # (B,)
    plead = f14["promo_lead_v14"][t_p, store].astype(np.float32).copy()  # (B, 33, 8)
    plead[:, :, 6] /= 16.0
    plead[:, :, 7] /= 60.0

    cp = f14["cond_promo_v14"][o_e, store].astype(np.float32).copy()  # (B, 33, 4)
    cp[:, :, 0] -= mu
    cp[:, :, 1] -= mu

    dew = f14["dow_ewma"][t_obs, store].astype(np.float32).copy()  # (B, 33, 2)
    dew[:, :, 0] -= mu
    dew[:, :, 1] -= mu

    ctx_b = np.broadcast_to(ctx[:, None, :], (B, nf, ctx.shape[1]))
    pte_b = np.broadcast_to(pte[:, None, None], (B, nf, 1))
    h_b = np.broadcast_to(((target - origin + 1).astype(np.float32) / float(HORIZON))[:, None, None], (B, nf, 1))

    # Concatenate per-series features (exclude raw store/fam id from num)
    x_num = np.concatenate([x_sf, plead, cp, dew, pte_b, ctx_b, h_b], axis=-1).astype(np.float32)
    x_num = np.nan_to_num(x_num, nan=0.0, posinf=10.0, neginf=-10.0)

    # Categoricals from StoreHistoryV13 ids = [store, dow, month, store_kind, cluster, city, state]
    f_arr = np.broadcast_to(np.arange(nf, dtype=np.int64)[None, :], (B, nf))
    s_arr = np.broadcast_to(ids[:, 0:1], (B, nf))
    d_arr = np.broadcast_to(ids[:, 1:2], (B, nf))
    m_arr = np.broadcast_to(ids[:, 2:3], (B, nf))
    t_arr = np.broadcast_to(ids[:, 3:4], (B, nf))
    clu_arr = np.broadcast_to(ids[:, 4:5], (B, nf))
    cit_arr = np.broadcast_to(ids[:, 5:6], (B, nf))
    sta_arr = np.broadcast_to(ids[:, 6:7], (B, nf))
    x_cat = np.stack([s_arr, f_arr, d_arr, m_arr, t_arr, clu_arr, cit_arr, sta_arr], axis=-1)

    return x_num.reshape(B * nf, -1), x_cat.reshape(B * nf, -1), mu.reshape(B * nf)


def _sample_flat_v14(
    hist: StoreHistoryV13,
    f14: dict[str, np.ndarray],
    rng: np.random.Generator,
    n_store_days: int = 12_000,
    fams_per_sd: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample RAM-friendly flat (N, F_num), (N, 6), mu (N,), y (N,) strictly < cutoff."""
    lo_all = max(120, hist.cutoff - 820)
    lo_rec = max(lo_all, hist.cutoff - 290)
    days_grid = np.arange(lo_all, hist.cutoff, dtype=np.int64)
    age = (hist.cutoff - 1 - days_grid).astype(np.float64)
    w = 0.25 + 0.75 * np.exp2(-age / 220.0)
    for k in (1, 2):
        w += 0.55 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)
    p_base = w / w.sum()
    p_rec = np.where(days_grid >= lo_rec, 1.0, 0.0)
    p_rec /= max(p_rec.sum(), 1.0)
    p_mix = 0.55 * p_base + 0.45 * p_rec
    p_mix /= p_mix.sum()

    target = rng.choice(days_grid, size=n_store_days, replace=True, p=p_mix)
    origin = np.maximum(target - rng.integers(0, HORIZON, size=n_store_days), 56)
    store = rng.integers(0, N_STORES, size=n_store_days)
    keep = hist.opened[target, store]
    target, origin, store = target[keep], origin[keep], store[keep]

    X_parts, C_parts, M_parts, Y_parts = [], [], [], []
    chunk = 512
    for left in range(0, len(store), chunk):
        sl = slice(left, left + chunk)
        xb, cb, ib = hist.features(origin[sl], target[sl], store[sl])
        xn, xc, mu = _append_v14_features(xb, cb, ib, origin[sl], target[sl], store[sl], f14, hist.cutoff)
        yb = hist.log[target[sl], store[sl]].reshape(-1)
        vb = hist.valid[target[sl], store[sl]].reshape(-1)
        bs = len(origin[sl])
        # Randomly subsample fams_per_sd families per store-day to keep RAM < 0.8 GB & maximize day diversity!
        idx_all = np.arange(bs * N_FAMILIES).reshape(bs, N_FAMILIES)
        sel = np.array([rng.choice(N_FAMILIES, size=fams_per_sd, replace=False) for _ in range(bs)])
        flat_idx = idx_all[np.arange(bs)[:, None], sel].ravel()
        v_mask = vb[flat_idx] > 0.5
        fi = flat_idx[v_mask]
        X_parts.append(xn[fi].astype(np.float16))
        C_parts.append(xc[fi].astype(np.int16))
        M_parts.append(mu[fi].astype(np.float32))
        Y_parts.append(yb[fi].astype(np.float32))

    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(C_parts, axis=0),
        np.concatenate(M_parts, axis=0),
        np.concatenate(Y_parts, axis=0),
    )


def _train_tabm_fold(
    hist: StoreHistoryV13,
    f14: dict[str, np.ndarray],
    cat_cards: list[int],
    seeds: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    hurdle: bool = False,
    n_store_days: int = 14_000,
    fams_per_sd: int = 14,
) -> np.ndarray:
    # Build eval grid first (16 * 54 * 33 = 28,512 rows — tiny!)
    ts = np.repeat(np.arange(hist.cutoff, hist.cutoff + HORIZON, dtype=np.int64), N_STORES)
    os_ = np.full_like(ts, hist.cutoff)
    ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    xb_e, cb_e, ib_e = hist.features(os_, ts, ss)
    X_ev_raw, C_ev, mu_ev = _append_v14_features(xb_e, cb_e, ib_e, os_, ts, ss, f14, hist.cutoff)

    preds_seeds = []
    for si in range(seeds):
        seed = 42 + si * 137 + hist.cutoff % 97
        _seed_all(seed)
        rng = np.random.default_rng(seed)

        # Sample training rows (~180k-280k flat rows, float16 -> compact RAM)
        X_tr_raw, C_tr, mu_tr, y_tr = _sample_flat_v14(
            hist, f14, rng, n_store_days=n_store_days, fams_per_sd=fams_per_sd
        )
        X_tr_f = X_tr_raw.astype(np.float32)
        del X_tr_raw

        # Strictly in-fold standardization (clip extreme outliers)
        mu_f = X_tr_f.mean(axis=0, keepdims=True)
        sd_f = np.maximum(X_tr_f.std(axis=0, keepdims=True), 1e-3)
        X_tr_s = np.clip((X_tr_f - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
        X_ev_s = np.clip((X_ev_raw - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
        del X_tr_f

        # Compute PLE quantile bins strictly on non-constant columns in-fold (S15 has constant post-2015 cols like quake!)
        sub_idx = rng.choice(len(X_tr_s), size=min(40_000, len(X_tr_s)), replace=False)
        X_sub = X_tr_s[sub_idx]
        keep_cols = np.where((X_sub.max(axis=0) - X_sub.min(axis=0)) > 1e-6)[0]
        if len(keep_cols) < X_tr_s.shape[1]:
            X_tr_s = X_tr_s[:, keep_cols]
            X_ev_s = X_ev_s[:, keep_cols]
            X_sub = X_sub[:, keep_cols]
        bins = compute_bins(torch.from_numpy(X_sub), n_bins=24)
        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")

        model = TabM.make(
            n_num_features=X_tr_s.shape[1],
            cat_cardinalities=cat_cards,
            d_out=2 if hurdle else 1,
            k=32,
            n_blocks=2,
            d_block=384,
            dropout=0.15,
            num_embeddings=num_emb,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
        n_tr = len(X_tr_s)
        steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
        total_steps = epochs * steps_per_ep
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

        Xt = torch.from_numpy(X_tr_s).to(device)
        Ct = torch.from_numpy(C_tr.astype(np.int64)).to(device)
        Mt = torch.from_numpy(mu_tr).to(device)
        Yt = torch.from_numpy(y_tr).to(device)
        Xe = torch.from_numpy(X_ev_s).to(device)
        Ce = torch.from_numpy(C_ev.astype(np.int64)).to(device)
        Me = torch.from_numpy(mu_ev).to(device)
        del X_tr_s, C_tr, mu_tr, y_tr

        swa_state = None
        swa_n = 0
        swa_ep = max(1, int(epochs * 0.75))

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    raw_k = model(Xt[idx], Ct[idx])  # (B, k=32, d_out)
                    yb = Yt[idx].unsqueeze(1)
                    if hurdle:
                        p_logit = raw_k[:, :, 0]
                        y_pos = F.softplus(Mt[idx].unsqueeze(1) + raw_k[:, :, 1])
                        pred_k = torch.sigmoid(p_logit) * y_pos
                        nz = (yb > 0.0).float().expand_as(p_logit)
                        loss = ((pred_k - yb) ** 2).mean() + 0.04 * F.binary_cross_entropy_with_logits(p_logit, nz)
                    else:
                        pred_k = F.softplus(Mt[idx].unsqueeze(1) + raw_k.squeeze(-1))
                        # Exact TabM loss: mean of per-head MSEs (NOT MSE of mean!)
                        loss = ((pred_k - yb) ** 2).mean()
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
                rk = model(Xe[i : i + 1024], Ce[i : i + 1024])
                if hurdle:
                    pk = (torch.sigmoid(rk[:, :, 0]) * F.softplus(Me[i : i + 1024].unsqueeze(1) + rk[:, :, 1])).mean(dim=1)
                else:
                    pk = F.softplus(Me[i : i + 1024].unsqueeze(1) + rk.squeeze(-1)).mean(dim=1)
                p_out[i : i + 1024] = pk.float().clamp(0.0, 18.0).cpu().numpy()
        preds_seeds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        del model, opt, sched, swa_state, Xt, Ct, Mt, Yt, Xe, Ce, Me
        torch.cuda.empty_cache()

    return np.mean(preds_seeds, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--hurdle", action="store_true")
    parser.add_argument("--n-store-days", type=int, default=14000)
    parser.add_argument("--fams-per-sd", type=int, default=14)
    parser.add_argument("--name", type=str, default="nn_tabm_v14")
    args = parser.parse_args()

    t0 = time.time()
    V14_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = cz["cal_v12"].astype(np.float32)
    hol_v12 = cz["hol_v12"].astype(np.float32)
    oil_f = cz["oil_f"].astype(np.float32)

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V14_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded cached checkpoint", flush=True)
        else:
            promos = load_promos_v12(panel, fs.name)
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
            hist = StoreHistoryV13(panel, fs.cutoff, promos, cal_v12, hol_v12, oil_f, f13, matched=True)
            n_typ = int(hist.store_kind.max()) + 1
            cat_cards = [N_STORES, N_FAMILIES, 7, 12, n_typ, hist.n_cluster, hist.n_city, hist.n_state]
            pred = _train_tabm_fold(
                hist, f14, cat_cards, args.seeds, args.epochs, args.batch_size, args.lr, device,
                hurdle=args.hurdle, n_store_days=args.n_store_days, fams_per_sd=args.fams_per_sd,
            )
            np.save(ckpt, pred)
            del hist, f13, f14
            gc.collect()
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
    e_nn = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    e_gb = (np.load(V13_DIR / "gbdt_xgb_hurdle_8b_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, nn_hurdle_matched_v13)={np.corrcoef(e_new, e_nn)[0,1]:.4f} | corr({args.name}, xgb_8b_v13)={np.corrcoef(e_new, e_gb)[0,1]:.4f}")
    save_model_preds(args.name, oof, test, {"family": "tabm_ple_v14", "seeds": args.seeds, "epochs": args.epochs, "metrics": metrics}, out_dir=V14_DIR)
    print(f"[train_tabm_v14] Done in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
