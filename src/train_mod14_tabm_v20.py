"""Track B (v20_04): 14-Month Modern Symmetric Window TabM (`k=32, PLE`) + Basket Promos.

Targets v19's 4-fold consistent 2017 trend bias (`BEAUTY -0.0477`, `LADIESWEAR +0.0435`,
`DAIRY +0.0200`, `GROCERY II -0.0878`) with:
  1. Strictly symmetric 425-day (`~14 months`) modern rolling window across all 6 folds
     (`lo_all = max(120, cutoff - 425)`, `lo_rec = max(lo_all, cutoff - 180)`, `k=1` anniversary,
     acute earthquake days excluded).
  2. 20 strictly causal cross-family basket promo spillover features (`features_basket_v20`).
  3. Zero-bias linear residual head (`pred_k = Mt + out_k`, NO `F.softplus` floor bias!).
  4. `TabM(k=32, n_blocks=3, d_block=512, dropout=0.18, PLE(n_bins=24, d_embedding=8))`,
     3 seeds, 16 epochs, SWA over final 25%.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_mod14_tabm_v20 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_mod14_tabm_v20 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_mod14_tabm_v20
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
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_fold_feats_v14
from src.panel_data_v15 import StoreHistoryV15

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"

MODEL_NAME = "mod14_tabm_v20"
MOD14_DAYS = 425


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_fam_chain_mu(hist: StoreHistoryV15) -> np.ndarray:
    cut = hist.cutoff
    op = hist.opened[:cut].astype(np.float64)
    ly = hist.log[:cut].astype(np.float64)
    cs_y = np.zeros((cut + 1, N_FAMILIES), dtype=np.float64)
    cs_c = np.zeros(cut + 1, dtype=np.float64)
    cs_y[1:] = np.cumsum((ly * op[:, :, None]).sum(axis=1), axis=0)
    cs_c[1:] = np.cumsum(op.sum(axis=1), axis=0)
    o = np.arange(cut + 1)
    lo = np.maximum(0, o - 28)
    return ((cs_y[o] - cs_y[lo]) / np.maximum((cs_c[o] - cs_c[lo])[:, None], 1.0)).astype(np.float32)


def _flatten_v20(
    x_sf: np.ndarray,
    ctx: np.ndarray,
    ids: np.ndarray,
    origin: np.ndarray,
    target: np.ndarray,
    fam_chain_mu: np.ndarray,
    promos_bin: np.ndarray,
    basket: np.ndarray,
    store: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    B, nf, _ = x_sf.shape
    mu = x_sf[:, :, 0].astype(np.float32)

    st_mean_mu = mu.mean(axis=1, keepdims=True)
    t_clip = np.clip(target, 0, basket.shape[0] - 1)
    st_pfrac = promos_bin[t_clip, store][:, None]
    b_feat = basket[t_clip, store]  # (B, 20)
    fm_chain = fam_chain_mu[np.clip(origin, 0, fam_chain_mu.shape[0] - 1)]
    mu_vs_chain = mu - fm_chain
    mu_vs_store = mu - st_mean_mu

    ctx_b = np.broadcast_to(ctx[:, None, :], (B, nf, ctx.shape[1]))
    st_m_b = np.broadcast_to(st_mean_mu[:, :, None], (B, nf, 1))
    st_p_b = np.broadcast_to(st_pfrac[:, :, None], (B, nf, 1))
    b_b = np.broadcast_to(b_feat[:, None, :], (B, nf, b_feat.shape[1]))
    h_b = np.broadcast_to(((target - origin + 1).astype(np.float32) / float(HORIZON))[:, None, None], (B, nf, 1))

    extra = np.stack([mu_vs_chain, mu_vs_store, fm_chain], axis=-1).astype(np.float32)
    x_num = np.concatenate([x_sf, extra, st_m_b, st_p_b, b_b, ctx_b, h_b], axis=-1).astype(np.float32)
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


def _sample_flat_mod14(
    hist: StoreHistoryV15,
    is_quake_acute: np.ndarray,
    fam_chain_mu: np.ndarray,
    promos_bin: np.ndarray,
    basket: np.ndarray,
    rng: np.random.Generator,
    n_store_days: int,
    fams_per_sd: int,
    win_days: int = MOD14_DAYS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lo_all = max(120, hist.cutoff - win_days)
    lo_rec = max(lo_all, hist.cutoff - 180)
    days_grid = np.arange(lo_all, hist.cutoff, dtype=np.int64)
    age = (hist.cutoff - 1 - days_grid).astype(np.float64)
    w = 0.25 + 0.75 * np.exp2(-age / 200.0)
    w += 0.60 * np.exp(-0.5 * ((age - 365.0) / 18.0) ** 2)  # k=1 anniversary inside 425d window
    p_base = w / w.sum()
    p_rec = np.where(days_grid >= lo_rec, 1.0, 0.0)
    p_rec /= max(p_rec.sum(), 1.0)
    p_mix = 0.55 * p_base + 0.45 * p_rec
    p_mix /= p_mix.sum()

    target = rng.choice(days_grid, size=n_store_days, replace=True, p=p_mix)
    origin = np.maximum(target - rng.integers(0, HORIZON, size=n_store_days), 56)
    store = rng.integers(0, N_STORES, size=n_store_days)
    keep = hist.opened[target, store] & (~is_quake_acute[target])
    target, origin, store = target[keep], origin[keep], store[keep]

    Xp, Cp, Mp, Yp = [], [], [], []
    for left in range(0, len(store), 512):
        sl = slice(left, left + 512)
        xb, cb, ib = hist.features(origin[sl], target[sl], store[sl])
        xn, xc, mu = _flatten_v20(xb, cb, ib, origin[sl], target[sl], fam_chain_mu, promos_bin, basket, store[sl])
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
    panel: PanelV11,
    hist: StoreHistoryV15,
    promos_f: np.ndarray,
    cat_cards: list[int],
    args,
    device: torch.device,
) -> np.ndarray:
    fam_chain_mu = _compute_fam_chain_mu(hist)
    T_end = hist.cutoff + HORIZON
    promos_bin = (promos_f[:T_end] > 0.0).mean(axis=2).astype(np.float32)
    basket = compute_causal_basket_promos(panel, promos_f, cutoff=hist.cutoff)

    ts = np.repeat(np.arange(hist.cutoff, T_end, dtype=np.int64), N_STORES)
    os_ = np.full_like(ts, hist.cutoff)
    ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    xb_e, cb_e, ib_e = hist.features(os_, ts, ss)
    X_ev_raw, C_ev, mu_ev = _flatten_v20(xb_e, cb_e, ib_e, os_, ts, fam_chain_mu, promos_bin, basket, ss)

    preds_seeds = []
    for si in range(args.seeds):
        seed = 2004 + si * 151 + hist.cutoff % 97
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        X_tr_raw, C_tr, mu_tr, y_tr = _sample_flat_mod14(
            hist, panel.is_quake_acute, fam_chain_mu, promos_bin, basket,
            rng, args.n_store_days, args.fams_per_sd, win_days=args.win_days,
        )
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
                    # Zero-bias linear residual head (NO softplus floor bias!)
                    pred_k = Mt[idx].unsqueeze(1) + out_k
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
                pk = (Me[i : i + 1024].unsqueeze(1) + ok).mean(dim=1)
                p_out[i : i + 1024] = pk.float().clamp(0.0, 18.0).cpu().numpy()
        preds_seeds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        del model, opt, sched, swa_state, Xt, Ct, Mt, Yt, Xe, Ce, Me
        torch.cuda.empty_cache()

    return np.mean(preds_seeds, axis=0).astype(np.float32)


def _dual_self_test(panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray) -> None:
    rng = np.random.default_rng(2004)
    for label, fs in (("F4_eval", FOLDS_V11[3]), ("S16_eval", FOLDS_V11[5])):
        pr_orig = load_promos_v12(panel, fs.name)
        pr_mut = pr_orig.copy()
        pr_mut[fs.cutoff + HORIZON :] = rng.uniform(0.0, 60.0, size=pr_mut[fs.cutoff + HORIZON :].shape).astype(np.float32)

        pan_mut = copy.copy(panel)
        rs = panel.raw_sales.copy()
        rs[fs.cutoff :] = rng.uniform(0.0, 500.0, size=rs[fs.cutoff :].shape).astype(np.float32)
        tx = panel.raw_tx.copy()
        tx[fs.cutoff :] = rng.uniform(100.0, 5000.0, size=tx[fs.cutoff :].shape).astype(np.float32)
        op = panel.opened.copy()
        op[fs.cutoff :] = ~op[fs.cutoff :]
        pan_mut.raw_sales = rs
        pan_mut.log_sales = np.log1p(rs).astype(np.float32)
        pan_mut.raw_tx = tx
        pan_mut.opened = op

        def _build(pan: PanelV11, pr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = compute_fold_feats_v14(pan, fs.name, fs.cutoff, pr)
            hist = StoreHistoryV15(pan, fs.cutoff, pr, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
            fam_mu = _compute_fam_chain_mu(hist)
            T_end = hist.cutoff + HORIZON
            pbin = (pr[:T_end] > 0.0).mean(axis=2).astype(np.float32)
            basket = compute_causal_basket_promos(pan, pr, cutoff=hist.cutoff)
            ts = np.repeat(np.arange(hist.cutoff, T_end, dtype=np.int64), N_STORES)
            os_ = np.full_like(ts, hist.cutoff)
            ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
            xb, cb, ib = hist.features(os_, ts, ss)
            xn, _, mu = _flatten_v20(xb, cb, ib, os_, ts, fam_mu, pbin, basket, ss)
            return xn, mu

        x1, m1 = _build(panel, pr_orig)
        x2, m2 = _build(pan_mut, pr_mut)
        dx = float(np.max(np.abs(x1 - x2)))
        dm = float(np.max(np.abs(m1 - m2)))
        assert dx == 0.0 and dm == 0.0, f"LEAKAGE in {MODEL_NAME} {label}: dx={dx}, dm={dm}"
        print(f"[self-test] {MODEL_NAME} {label:8s} (o={fs.cutoff}): dx={dx:.1f} dm={dm:.1f} F={x1.shape[1]}", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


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
    parser.add_argument("--win-days", type=int, default=MOD14_DAYS)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f)
        return

    t0 = time.time()
    V20_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        fs = FOLDS_V11[3]
        promos = load_promos_v12(panel, fs.name)
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
        hist = StoreHistoryV15(panel, fs.cutoff, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        cat_cards = [N_STORES, N_FAMILIES, 7, 12, int(hist.store_kind.max()) + 1, hist.n_cluster, hist.n_city, hist.n_state]
        pred = _train_fold(panel, hist, promos, cat_cards, args, device)
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        v19_f4 = np.load(V19_DIR / "oof_ensemble_v19.npy")[3]
        err = pred - yt
        sq = err ** 2
        z_mse = float(sq[yraw == 0.0].sum() / (sq.sum() + 1e-12))
        c32 = float(np.corrcoef(err[:, :, m32].ravel(), (v19_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        t_fams = ["BEAUTY", "LADIESWEAR", "GROCERY II", "DAIRY"]
        t_str = " ".join(f"{k[:4]}=(b={err[:,:,panel.family_to_idx[k]].mean():+.3f})" for k in t_fams)
        print(
            f"[smoke-test] {MODEL_NAME} ({time.time()-t0:.1f}s)\n"
            f"  F4_all33={np.sqrt(np.mean(sq)):.5f} | F4_32f={np.sqrt(np.mean(sq[:,:,m32])):.5f} | "
            f"corr32_vs_v19={c32:.4f} | z_mse={z_mse:.4f} | bias={err.mean():+.4f}\n"
            f"  Trend fams: {t_str}",
            flush=True,
        )
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V20_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            promos = load_promos_v12(panel, fs.name)
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
            hist = StoreHistoryV15(panel, fs.cutoff, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
            cat_cards = [N_STORES, N_FAMILIES, 7, 12, int(hist.store_kind.max()) + 1, hist.n_cluster, hist.n_city, hist.n_state]
            pred = _train_fold(panel, hist, promos, cat_cards, args, device)
            np.save(ckpt, pred)
            del hist, f13, f14
            gc.collect()
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{MODEL_NAME}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f} ({time.time()-tf:.1f}s)", flush=True)
        else:
            test = pred
            print(f"  [{MODEL_NAME}] TEST_logm={test.mean():.5f} ({time.time()-tf:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v19 = np.load(V19_DIR / "oof_ensemble_v19.npy")
    c32 = float(
        np.corrcoef(
            (oof[:4][..., m32] - y_log[:4][..., m32]).ravel(),
            (v19[:4][..., m32] - y_log[:4][..., m32]).ravel(),
        )[0, 1]
    )
    print(f"  corr32({MODEL_NAME}, v19) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME, oof, test,
        {
            "family": MODEL_NAME,
            "win_days": args.win_days,
            "basket_features_dim": 20,
            "linear_residual_head": True,
            "d_block": args.d_block,
            "n_blocks": args.n_blocks,
            "seeds": args.seeds,
            "corr32_vs_v19": c32,
            "metrics": m,
        },
        out_dir=V20_DIR,
    )
    for p in V20_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
