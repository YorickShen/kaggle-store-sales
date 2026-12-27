"""Direction B / Round 5 (v17): K=8 Discrete-Count Distributional TabM (no softplus floor!).

Upgrades `nn_tabm_big_v15` (`LINGERIE=0.6119` #1, but `zero_bias=+0.2450` due to `F.softplus` floor):
  1. Adds 7 strictly causal intermittency features strictly `< origin`:
       `zrate_14, zrate_28, zrate_91, zrate_180, log_adi91, log_ds_nz, last_nz_log`
  2. K=8 exact discrete-count + continuous-tail head (`d_out=10`):
       - b=0: y == 0 (z0 = 0.0, exact zero!)
       - b=1: 0 < y <= 1.5 (z1 = log1p(1.5) * sigmoid(d1))
       - b=2: 1.5 < y <= 2.5 (z2 = log1p(2.0))
       - b=3: 2.5 < y <= 3.5 (z3 = log1p(3.0))
       - b=4: 3.5 < y <= 4.5 (z4 = log1p(4.0))
       - b=5: 4.5 < y <= 5.5 (z5 = log1p(5.0))
       - b=6: 5.5 < y <= 10.5 (z6 = log1p(7.5))
       - b=7: y > 10.5 (z7 = log1p(10.5) + softplus(mu_anchor + tail_raw - log1p(10.5)))
       E[log1p(Y)] = sum_{c=1..7} p_c * z_c
  3. Per-member loss: `MSE(pred_k, y) + 0.08*CE(logits_k, b) + 0.08*tail_MSE(z7_k, y|b==7) + 0.05*BCE(1-p0_k, y>0)`
  4. `d_block=512, n_blocks=3, k=32, dropout=0.20, epochs=16, seeds=3`, final-25% SWA, AMP `bf16`.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tabm_count_v17 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tabm_count_v17 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_tabm_count_v17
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

LOG_T1 = float(np.log1p(1.5))
LOG_T2 = float(np.log1p(2.5))
LOG_T3 = float(np.log1p(3.5))
LOG_T4 = float(np.log1p(4.5))
LOG_T5 = float(np.log1p(5.5))
LOG_T6 = float(np.log1p(10.5))

LOG_B2 = float(np.log1p(2.0))
LOG_B3 = float(np.log1p(3.0))
LOG_B4 = float(np.log1p(4.0))
LOG_B5 = float(np.log1p(5.0))
LOG_B6 = float(np.log1p(7.5))


def _compute_causal_intermittency(panel: PanelV11, cutoff: int) -> np.ndarray:
    """Strictly causal `(cutoff + 1, 54, 33, 7)` intermittency array indexed by exclusive origin `o`.

    Channels: [zrate_14, zrate_28, zrate_91, zrate_180, log_adi91, log_ds_nz, last_nz_log].
    Every value at index `o` strictly reads days `< o`.
    """
    raw = panel.raw_sales[:cutoff].astype(np.float32)
    log_y = panel.log_sales[:cutoff].astype(np.float32)
    op = panel.opened[:cutoff, :, None].astype(np.float64)
    is_z = ((raw == 0.0) & (op > 0.5)).astype(np.float64)
    is_pos = ((raw > 0.0) & (op > 0.5))

    cs_z = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
    cs_o = np.zeros((cutoff + 1, N_STORES, 1), dtype=np.float64)
    cs_z[1:] = np.cumsum(is_z, axis=0)
    cs_o[1:] = np.cumsum(op, axis=0)
    o = np.arange(cutoff + 1)

    out = np.zeros((cutoff + 1, N_STORES, N_FAMILIES, 7), dtype=np.float16)
    for ci, w in enumerate((14, 28, 91, 180)):
        lo = np.maximum(0, o - w)
        oc = np.maximum(cs_o[o] - cs_o[lo], 1.0)
        zr = (cs_z[o] - cs_z[lo]) / oc
        out[..., ci] = np.clip(zr, 0.0, 1.0).astype(np.float16)

    lo91 = np.maximum(0, o - 91)
    oc91 = cs_o[o] - cs_o[lo91]
    pc91 = np.maximum(oc91 - (cs_z[o] - cs_z[lo91]), 0.5)
    adi91 = np.clip(oc91 / pc91, 1.0, 91.0)
    out[..., 4] = np.log1p(adi91).astype(np.float16)

    # Days since last non-zero sale & last non-zero log1p(sales)
    ds = np.full((N_STORES, N_FAMILIES), 90.0, dtype=np.float32)
    lnz = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
    for ti in range(cutoff):
        out[ti, :, :, 5] = np.log1p(ds).astype(np.float16)
        out[ti, :, :, 6] = lnz.astype(np.float16)
        m = is_pos[ti]
        ds = np.where(m, 0.0, np.minimum(ds + 1.0, 180.0))
        lnz = np.where(m, log_y[ti], lnz)
    out[cutoff, :, :, 5] = np.log1p(ds).astype(np.float16)
    out[cutoff, :, :, 6] = lnz.astype(np.float16)
    return out


def _append_intermittency(
    xn: np.ndarray,
    interm: np.ndarray,
    origin: np.ndarray,
    store: np.ndarray,
) -> np.ndarray:
    """Append 7 intermittency features for `(B,)` store-days flattened as `(B * 33, F)`."""
    o_c = np.clip(origin, 0, interm.shape[0] - 1)
    int_sf = interm[o_c, store].astype(np.float32).reshape(-1, 7)
    return np.concatenate([xn, int_sf], axis=1).astype(np.float32)


def _sample_flat_v17(
    hist: StoreHistoryV15,
    fam_chain_mu: np.ndarray,
    promos_bin: np.ndarray,
    interm: np.ndarray,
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
        xn = _append_intermittency(xn, interm, origin[sl], store[sl])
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


def _decode_count_head(out_k: torch.Tensor, mu_anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode `(B, k, 10)` -> `(pred_k, logits_k, probs_k, z7_k)` in float32."""
    o = out_k.float()
    logits = o[:, :, :8]
    probs = torch.softmax(logits, dim=-1)
    z1 = LOG_T1 * torch.sigmoid(o[:, :, 8])
    z7 = LOG_T6 + F.softplus(mu_anchor.float().unsqueeze(1) + o[:, :, 9] - LOG_T6)
    pred = (
        probs[:, :, 1] * z1
        + probs[:, :, 2] * LOG_B2
        + probs[:, :, 3] * LOG_B3
        + probs[:, :, 4] * LOG_B4
        + probs[:, :, 5] * LOG_B5
        + probs[:, :, 6] * LOG_B6
        + probs[:, :, 7] * z7
    )
    return pred, logits, probs, z7


def _zero_leakage_self_test(panel: PanelV11) -> None:
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    fs = FOLDS_V11[3]
    cut = fs.cutoff
    promos = load_promos_v12(panel, fs.name)
    promos_bin = (promos[: cut + HORIZON] > 0.0).mean(axis=2).astype(np.float32)
    f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
    ts = np.repeat(np.arange(cut, cut + HORIZON, dtype=np.int64), N_STORES)
    os_ = np.full_like(ts, cut)
    ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)

    def _run(pan: PanelV11) -> np.ndarray:
        hist = StoreHistoryV15(pan, cut, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        fcm = _compute_fam_chain_mu(hist)
        interm = _compute_causal_intermittency(pan, cut)
        xb, cb, ib = hist.features(os_, ts, ss)
        xn, _, _ = _flatten_v15(xb, cb, ib, os_, ts, fcm, promos_bin, ss)
        return _append_intermittency(xn, interm, os_, ss)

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
    assert np.isfinite(xc).all(), "Non-finite features in nn_tabm_count_v17!"
    assert d == 0.0, f"LEAKAGE DETECTED in nn_tabm_count_v17: max_abs_diff={d}"
    print(f"[nn_tabm_count_v17] Zero-leakage counterfactual self-test PASSED (shape={xc.shape}, max_abs_diff={d:.1f})")


def _train_fold(
    panel: PanelV11,
    hist: StoreHistoryV15,
    promos_f: np.ndarray,
    cat_cards: list[int],
    args,
    device: torch.device,
) -> np.ndarray:
    fam_chain_mu = _compute_fam_chain_mu(hist)
    interm = _compute_causal_intermittency(panel, hist.cutoff)
    T_end = hist.cutoff + HORIZON
    promos_bin = (promos_f[:T_end] > 0.0).mean(axis=2).astype(np.float32)

    ts = np.repeat(np.arange(hist.cutoff, T_end, dtype=np.int64), N_STORES)
    os_ = np.full_like(ts, hist.cutoff)
    ss = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    xb_e, cb_e, ib_e = hist.features(os_, ts, ss)
    X_ev_raw, C_ev, mu_ev = _flatten_v15(xb_e, cb_e, ib_e, os_, ts, fam_chain_mu, promos_bin, ss)
    X_ev_raw = _append_intermittency(X_ev_raw, interm, os_, ss)

    preds_seeds = []
    for si in range(args.seeds):
        seed = 503 + si * 197 + hist.cutoff % 97
        _seed_all(seed)
        rng = np.random.default_rng(seed)
        X_tr_raw, C_tr, mu_tr, y_tr = _sample_flat_v17(
            hist, fam_chain_mu, promos_bin, interm, rng, args.n_store_days, args.fams_per_sd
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
            d_out=10,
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
                yb = Yt[idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_k = model(Xt[idx], Ct[idx])  # (B, k, 10)
                pred_k, logits_k, probs_k, z7_k = _decode_count_head(out_k, Mt[idx])
                yb_k = yb.unsqueeze(1).expand_as(pred_k)
                bt = (
                    (yb > 0.0).long()
                    + (yb > LOG_T1).long()
                    + (yb > LOG_T2).long()
                    + (yb > LOG_T3).long()
                    + (yb > LOG_T4).long()
                    + (yb > LOG_T5).long()
                    + (yb > LOG_T6).long()
                )
                bt_k = bt.unsqueeze(1).expand_as(pred_k)
                mse_l = (pred_k - yb_k).square().mean()
                ce_l = F.cross_entropy(logits_k.reshape(-1, 8), bt_k.reshape(-1))
                tail_m = (bt_k == 7).float()
                tail_l = ((z7_k - yb_k).square() * tail_m).sum() / tail_m.sum().clamp_min(1.0)
                p_pos = (1.0 - probs_k[:, :, 0]).clamp(1e-6, 1.0 - 1e-6)
                bce_l = F.binary_cross_entropy(p_pos, (yb_k > 0.0).float())
                loss = mse_l + 0.08 * ce_l + 0.08 * tail_l + 0.05 * bce_l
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
        with torch.no_grad():
            for i in range(0, len(Xe), 1024):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    ok = model(Xe[i : i + 1024], Ce[i : i + 1024])
                pk, _, _, _ = _decode_count_head(ok, Me[i : i + 1024])
                p_out[i : i + 1024] = pk.mean(dim=1).clamp(0.0, 18.0).cpu().numpy()
        preds_seeds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        del model, opt, sched, swa_state, Xt, Ct, Mt, Yt, Xe, Ce, Me
        torch.cuda.empty_cache()

    return np.mean(preds_seeds, axis=0).astype(np.float32)


def _print_f4_smoke_diag(pred: np.ndarray, panel: PanelV11, name: str, elapsed: float) -> None:
    fs = FOLDS_V11[3]
    yt = panel.log_sales[fs.val_start : fs.val_end + 1]
    yraw = panel.raw_sales[fs.val_start : fs.val_end + 1]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16_f4 = np.load(V16_DIR / "oof_ensemble_v16.npy")[3]
    err = pred - yt
    sq = err ** 2
    r_all = float(np.sqrt(np.mean(sq)))
    r_32 = float(np.sqrt(np.mean(sq[:, :, m32])))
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
        f"  F4_all33={r_all:.5f} (v16=0.37391) | F4_32f={r_32:.5f} (v16=0.36624)\n"
        f"  corr_f4_32f_vs_v16={corr32:.4f} | z_mse={z_mse:.4f} | z_bias={z_bias:+.4f} | bias={err.mean():+.4f}\n"
        f"  Worst3: {w3_str}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.7e-3)
    parser.add_argument("--d-block", type=int, default=512)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--n-store-days", type=int, default=18000)
    parser.add_argument("--fams-per-sd", type=int, default=14)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--name", type=str, default="nn_tabm_count_v17")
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

    if args.smoke_test:
        args.seeds = 1
        fs = FOLDS_V11[3]
        tf = time.time()
        promos = load_promos_v12(panel, fs.name)
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
        hist = StoreHistoryV15(panel, fs.cutoff, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        cat_cards = [N_STORES, N_FAMILIES, 7, 12, int(hist.store_kind.max()) + 1, hist.n_cluster, hist.n_city, hist.n_state]
        pred_f4 = _train_fold(panel, hist, promos, cat_cards, args, device)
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
        {"family": "tabm_count_k8_v17", "d_block": args.d_block, "n_blocks": args.n_blocks, "seeds": args.seeds, "metrics": m},
        out_dir=V17_DIR,
    )
    for p in V17_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[{args.name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
