"""Step 3 (v15): Scaled Store-Context TabM (`d_block=512, n_blocks=3, k=32` + PLE).

Upgrades `nn_tabm_v14` (`F4=0.38016, 32f=0.37307, GROCERY II=0.5795` — beat every v13 GBDT!):
  1. Uses `StoreHistoryV15` (all 15 strictly-causal v14 features cleanly integrated).
  2. Adds 3 causal cross-sectional context features strictly `< origin`:
       - `store_mean_mu` (mean of 33 families' 28d anchors inside the store)
       - `store_promo_frac` (fraction of 33 families on promotion today in that store)
       - `fam_chain_mu` (mean of 54 open stores' 28d anchors for that family)
  3. Scales capacity: `d_block=512, n_blocks=3, k=32, dropout=0.18, seeds=3, epochs=16`.
  4. Per-fold `.npy` checkpoints -> saves `data/processed/v15/nn_tabm_big_v15.npz`.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tabm_v15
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
from src.panel_data_v15 import StoreHistoryV15

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V15_DIR = DATA_PROCESSED_DIR / "v15"


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_fam_chain_mu(hist: StoreHistoryV15) -> np.ndarray:
    """Strictly causal `(cutoff + 1, 33)` chain-wide mean of 28-day open anchor `mu` per family."""
    cut = hist.cutoff
    op = hist.opened[:cut].astype(np.float64)
    ly = hist.log[:cut].astype(np.float64)
    cs_y = np.zeros((cut + 1, N_FAMILIES), dtype=np.float64)
    cs_c = np.zeros(cut + 1, dtype=np.float64)
    cs_y[1:] = np.cumsum((ly * op[:, :, None]).sum(axis=1), axis=0)
    cs_c[1:] = np.cumsum(op.sum(axis=1), axis=0)
    o = np.arange(cut + 1)
    lo = np.maximum(0, o - 28)
    out = (cs_y[o] - cs_y[lo]) / np.maximum((cs_c[o] - cs_c[lo])[:, None], 1.0)
    return out.astype(np.float32)


def _flatten_v15(
    x_sf: np.ndarray,
    ctx: np.ndarray,
    ids: np.ndarray,
    origin: np.ndarray,
    target: np.ndarray,
    fam_chain_mu: np.ndarray,
    promos_bin: np.ndarray,
    store: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, nf, _ = x_sf.shape
    mu = x_sf[:, :, 0].astype(np.float32)  # (B, 33)

    # 3 causal cross-sectional context features
    st_mean_mu = mu.mean(axis=1, keepdims=True)  # (B, 1)
    st_pfrac = promos_bin[np.clip(target, 0, promos_bin.shape[0] - 1), store][:, None]  # (B, 1)
    fm_chain = fam_chain_mu[np.clip(origin, 0, fam_chain_mu.shape[0] - 1)]  # (B, 33)
    mu_vs_chain = mu - fm_chain
    mu_vs_store = mu - st_mean_mu

    ctx_b = np.broadcast_to(ctx[:, None, :], (B, nf, ctx.shape[1]))
    st_m_b = np.broadcast_to(st_mean_mu[:, :, None], (B, nf, 1))
    st_p_b = np.broadcast_to(st_pfrac[:, :, None], (B, nf, 1))
    h_b = np.broadcast_to(((target - origin + 1).astype(np.float32) / float(HORIZON))[:, None, None], (B, nf, 1))

    extra = np.stack([mu_vs_chain, mu_vs_store, fm_chain], axis=-1).astype(np.float32)
    x_num = np.concatenate([x_sf, extra, st_m_b, st_p_b, ctx_b, h_b], axis=-1).astype(np.float32)
    x_num = np.nan_to_num(x_num, nan=0.0, posinf=10.0, neginf=-10.0)

    f_arr = np.broadcast_to(np.arange(nf, dtype=np.int64)[None, :], (B, nf))
    x_cat = np.stack([
        np.broadcast_to(ids[:, 0:1], (B, nf)),
        f_arr,
        np.broadcast_to(ids[:, 1:2], (B, nf)),
        np.broadcast_to(ids[:, 2:3], (B, nf)),
        np.broadcast_to(ids[:, 3:4], (B, nf)),
        np.broadcast_to(ids[:, 4:5], (B, nf)),
        np.broadcast_to(ids[:, 5:6], (B, nf)),
        np.broadcast_to(ids[:, 6:7], (B, nf)),
    ], axis=-1)
    return x_num.reshape(B * nf, -1), x_cat.reshape(B * nf, -1), mu.reshape(B * nf)


def _sample_flat(
    hist: StoreHistoryV15,
    fam_chain_mu: np.ndarray,
    promos_bin: np.ndarray,
    rng: np.random.Generator,
    n_store_days: int,
    fams_per_sd: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

    Xp, Cp, Mp, Yp = [], [], [], []
    for left in range(0, len(store), 512):
        sl = slice(left, left + 512)
        xb, cb, ib = hist.features(origin[sl], target[sl], store[sl])
        xn, xc, mu = _flatten_v15(xb, cb, ib, origin[sl], target[sl], fam_chain_mu, promos_bin, store[sl])
        yb = hist.log[target[sl], store[sl]].reshape(-1)
        vb = hist.valid[target[sl], store[sl]].reshape(-1)
        bs = len(origin[sl])
        idx_all = np.arange(bs * N_FAMILIES).reshape(bs, N_FAMILIES)
        sel = np.array([rng.choice(N_FAMILIES, size=fams_per_sd, replace=False) for _ in range(bs)])
        flat_idx = idx_all[np.arange(bs)[:, None], sel].ravel()
        fi = flat_idx[vb[flat_idx] > 0.5]
        Xp.append(xn[fi].astype(np.float16))
        Cp.append(xc[fi].astype(np.int16))
        Mp.append(mu[fi].astype(np.float32))
        Yp.append(yb[fi].astype(np.float32))
    return np.concatenate(Xp, 0), np.concatenate(Cp, 0), np.concatenate(Mp, 0), np.concatenate(Yp, 0)


def _train_fold(
    hist: StoreHistoryV15,
    promos_f: np.ndarray,
    cat_cards: list[int],
    args,
    device: torch.device,
) -> np.ndarray:
    fam_chain_mu = _compute_fam_chain_mu(hist)
    T_end = hist.cutoff + HORIZON
    promos_bin = (promos_f[:T_end] > 0.0).mean(axis=2).astype(np.float32)  # (T_end, 54)

    ts = np.repeat(np.arange(hist.cutoff, T_end, dtype=np.int64), N_STORES)
    os_ = np.full_like(ts, hist.cutoff)
    ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    xb_e, cb_e, ib_e = hist.features(os_, ts, ss)
    X_ev_raw, C_ev, mu_ev = _flatten_v15(xb_e, cb_e, ib_e, os_, ts, fam_chain_mu, promos_bin, ss)

    preds_seeds = []
    for si in range(args.seeds):
        seed = 101 + si * 151 + hist.cutoff % 97
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        X_tr_raw, C_tr, mu_tr, y_tr = _sample_flat(hist, fam_chain_mu, promos_bin, rng, args.n_store_days, args.fams_per_sd)
        X_tr_f = X_tr_raw.astype(np.float32)
        del X_tr_raw

        mu_f = X_tr_f.mean(axis=0, keepdims=True)
        sd_f = np.maximum(X_tr_f.std(axis=0, keepdims=True), 1e-3)
        X_tr_s = np.clip((X_tr_f - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
        X_ev_s = np.clip((X_ev_raw - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
        del X_tr_f

        sub_idx = rng.choice(len(X_tr_s), size=min(40_000, len(X_tr_s)), replace=False)
        X_sub = X_tr_s[sub_idx]
        keep_cols = np.where((X_sub.max(axis=0) - X_sub.min(axis=0)) > 1e-5)[0]
        if len(keep_cols) < X_tr_s.shape[1]:
            X_tr_s = X_tr_s[:, keep_cols]
            X_ev_s = X_ev_s[:, keep_cols]
            X_sub = X_sub[:, keep_cols]
        bins = compute_bins(torch.from_numpy(X_sub), n_bins=24)
        num_emb = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")

        model = TabM.make(
            n_num_features=X_tr_s.shape[1],
            cat_cardinalities=cat_cards,
            d_out=1,
            k=32,
            n_blocks=args.n_blocks,
            d_block=args.d_block,
            dropout=args.dropout,
            num_embeddings=num_emb,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4e-4)
        n_tr = len(X_tr_s)
        steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.04)

        Xt = torch.from_numpy(X_tr_s).to(device)
        Ct = torch.from_numpy(C_tr.astype(np.int64)).to(device)
        Mt = torch.from_numpy(mu_tr).to(device)
        Yt = torch.from_numpy(y_tr).to(device)
        Xe = torch.from_numpy(X_ev_s).to(device)
        Ce = torch.from_numpy(C_ev.astype(np.int64)).to(device)
        Me = torch.from_numpy(mu_ev).to(device)
        del X_tr_s, C_tr, mu_tr, y_tr

        swa_state, swa_n = None, 0
        swa_ep = max(1, int(args.epochs * 0.75))
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, args.batch_size):
                idx = perm[i : i + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_k = model(Xt[idx], Ct[idx]).squeeze(-1)
                    pred_k = F.softplus(Mt[idx].unsqueeze(1) + out_k)
                    loss = ((pred_k - Yt[idx].unsqueeze(1)) ** 2).mean()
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
                ok = model(Xe[i : i + 1024], Ce[i : i + 1024]).squeeze(-1)
                pk = F.softplus(Me[i : i + 1024].unsqueeze(1) + ok).mean(dim=1)
                p_out[i : i + 1024] = pk.float().clamp(0.0, 18.0).cpu().numpy()
        preds_seeds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        del model, opt, sched, swa_state, Xt, Ct, Mt, Yt, Xe, Ce, Me
        torch.cuda.empty_cache()

    return np.mean(preds_seeds, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--d-block", type=int, default=512)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument("--n-store-days", type=int, default=18000)
    parser.add_argument("--fams-per-sd", type=int, default=14)
    parser.add_argument("--name", type=str, default="nn_tabm_big_v15")
    args = parser.parse_args()

    t0 = time.time()
    V15_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V15_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            promos = load_promos_v12(panel, fs.name)
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
            hist = StoreHistoryV15(panel, fs.cutoff, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
            cat_cards = [N_STORES, N_FAMILIES, 7, 12, int(hist.store_kind.max()) + 1, hist.n_cluster, hist.n_city, hist.n_state]
            pred = _train_fold(hist, promos, cat_cards, args, device)
            np.save(ckpt, pred)
            del hist, f13, f14
            gc.collect()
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
    e_tm14 = (np.load(V14_DIR / "nn_tabm_v14.npz")["oof"][:4] - y_log[:4]).ravel()
    e_nn13 = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, tabm_v14)={np.corrcoef(e_new, e_tm14)[0,1]:.4f} | corr({args.name}, nn13)={np.corrcoef(e_new, e_nn13)[0,1]:.4f}")
    save_model_preds(args.name, oof, test, {"family": "tabm_big_v15", "d_block": args.d_block, "n_blocks": args.n_blocks, "seeds": args.seeds, "metrics": m}, out_dir=V15_DIR)
    for p in V15_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[train_tabm_v15] Done in {(time.time()-t0)/60:.2f} min.")


if __name__ == "__main__":
    main()
