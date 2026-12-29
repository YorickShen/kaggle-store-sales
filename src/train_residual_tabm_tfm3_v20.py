"""Step 2 (v20_10): Zero-Gated Post-2016 TabM Residual over TimesFM-3.0 + Basket Promos.

Upgrades `res_tabm_tfm3_zgate_v19` (`F4_32f=0.37123, z_mse=0.1893, S15o=0.39858, S16o=0.39094`)
by injecting the 20 strictly causal cross-family basket promotion spillover features
(`src/features_basket_v20.py`) into the origin-exact numeric tensor.

Reuses read-only causal helpers from `src.train_residual_tabm_tfm3_v19` and
`data/processed/v18/tfm3_hist_anchor_v18.npz` (never modifies v18/v19!).

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_tfm3_v20 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_tfm3_v20 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_residual_tabm_tfm3_v20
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
from src.train_residual_tabm_tfm3_v19 import (
    _apply_hurdle_zero_gate,
    _build_origin_tensors,
    _causal_zr91_at_cutoff,
    _get_eval_tfm3_anchor,
    _load_tfm3_anchor_pool,
    _make_store_cats,
    _seed_all,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V19_DIR = DATA_PROCESSED_DIR / "v19"
V20_DIR = DATA_PROCESSED_DIR / "v20"
MODEL_NAME = "res_tabm_tfm3_basket_v20"


def _build_origin_tensors_basket(
    panel: PanelV11,
    promos_fold: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    store_cats: np.ndarray,
    origin: int,
    tfm3_hat: np.ndarray,
    center_resid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_num, X_cat, a_val, r_tgt, m_flat = _build_origin_tensors(
        panel, promos_fold, cal_v12, hol_v12, oil_f, store_cats, origin, tfm3_hat, center_resid=center_resid
    )
    basket = compute_causal_basket_promos(panel, promos_fold, cutoff=origin)[origin : origin + HORIZON]  # (16, 54, 20)
    b_flat = np.broadcast_to(basket[:, :, None, :], (HORIZON, N_STORES, N_FAMILIES, basket.shape[-1])).reshape(-1, basket.shape[-1])
    X_out = np.concatenate([X_num, b_flat.astype(np.float32)], axis=1).astype(np.float32)
    X_out = np.nan_to_num(X_out, nan=0.0, posinf=10.0, neginf=-10.0)
    del X_num, basket, b_flat
    return X_out, X_cat, a_val, r_tgt, m_flat


def _dual_self_test(
    panel: PanelV11, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray, store_cats: np.ndarray
) -> None:
    rng = np.random.default_rng(2010)
    dummy_a = np.full((HORIZON, N_STORES, N_FAMILIES), 2.5, dtype=np.float32)
    for label, o in (("F4_eval", FOLDS_V11[3].cutoff), ("inner_1576", 1576)):
        pr_orig = load_promos_v12(panel, "F4") if label == "F4_eval" else panel.promos.copy()
        pr_pert = pr_orig.copy()
        pr_pert[o + HORIZON :] = rng.uniform(0.0, 50.0, size=pr_pert[o + HORIZON :].shape).astype(np.float32)
        pan_p = copy.copy(panel)
        rs = panel.raw_sales.copy()
        rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy()
        tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy()
        op[o:] = ~op[o:]
        pan_p.raw_sales = rs
        pan_p.log_sales = np.log1p(rs).astype(np.float32)
        pan_p.raw_tx = tx
        pan_p.opened = op

        X1, C1, _, _, _ = _build_origin_tensors_basket(panel, pr_orig, cal_v12, hol_v12, oil_f, store_cats, o, dummy_a, center_resid=False)
        X2, C2, _, _, _ = _build_origin_tensors_basket(pan_p, pr_pert, cal_v12, hol_v12, oil_f, store_cats, o, dummy_a, center_resid=False)
        dx = float(np.max(np.abs(X1 - X2)))
        dc = float(np.max(np.abs(C1 - C2)))
        assert dx == 0.0 and dc == 0.0, f"{label} leaked: dx={dx} dc={dc}"
        assert np.isfinite(X1).all()
        print(f"[self-test] {MODEL_NAME} {label:10s} (o={o}): dx={dx:.1f} dc={dc:.1f} (n_num={X1.shape[1]}, n_cat={C1.shape[1]})", flush=True)
    print(f"[{MODEL_NAME}] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def _train_fold(
    panel: PanelV11,
    fs,
    anchor_pool: dict[int, np.ndarray],
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    store_cats: np.ndarray,
    args,
    device: torch.device,
) -> np.ndarray:
    if fs.cutoff >= 1323:
        allowed = sorted(o for o in anchor_pool if o >= 1243 and o + HORIZON <= fs.cutoff)
    else:
        allowed = sorted(o for o in anchor_pool if o < 957 and o + HORIZON <= fs.cutoff)
    if len(allowed) < 3:
        raise RuntimeError(f"Fold {fs.name} only has {len(allowed)} allowed origins: {allowed}")

    pr_ev = load_promos_v12(panel, fs.name)
    a_ev = _get_eval_tfm3_anchor(fs.name)
    X_ev_raw, C_ev, _, _, _ = _build_origin_tensors_basket(
        panel, pr_ev, cal_v12, hol_v12, oil_f, store_cats, fs.cutoff, a_ev, center_resid=False
    )
    cat_cards = [
        N_STORES, N_FAMILIES, 7, 12,
        int(store_cats[:, 0].max()) + 1, int(store_cats[:, 1].max()) + 1,
        int(store_cats[:, 2].max()) + 1, int(store_cats[:, 3].max()) + 1,
    ]

    tb = time.time()
    X_l, C_l, r_l, w_l = [], [], [], []
    for o in allowed:
        Xo, Co, _, ro, mo = _build_origin_tensors_basket(
            panel, panel.promos, cal_v12, hol_v12, oil_f, store_cats, o, anchor_pool[o], center_resid=True
        )
        age = max(0.0, float(fs.cutoff - o))
        wv = float(0.35 + 0.65 * np.exp2(-age / 240.0) + 0.45 * np.exp(-0.5 * ((age - 365.0) / 25.0) ** 2))
        X_l.append(Xo[mo].astype(np.float16))
        C_l.append(Co[mo])
        r_l.append(ro[mo])
        w_l.append(np.full(int(mo.sum()), wv, dtype=np.float32))
    print(f"    [{fs.name}] built {len(allowed)} origins in {time.time() - tb:.1f}s", flush=True)

    X_tr_f = np.concatenate(X_l, axis=0).astype(np.float32)
    C_tr = np.concatenate(C_l, axis=0)
    r_tr = np.concatenate(r_l, axis=0)
    w_tr = np.concatenate(w_l, axis=0)
    w_tr = w_tr / max(float(w_tr.mean()), 1e-6)
    del X_l, C_l, r_l, w_l
    gc.collect()

    mu_f = X_tr_f.mean(axis=0, keepdims=True)
    sd_f = np.maximum(X_tr_f.std(axis=0, keepdims=True), 1e-3)
    X_tr_s = np.clip((X_tr_f - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    X_ev_s = np.clip((X_ev_raw - mu_f) / sd_f, -8.0, 8.0).astype(np.float32)
    del X_tr_f, X_ev_raw

    r_preds = []
    for si in range(args.seeds):
        ts = time.time()
        seed = 2010 + si * 197 + fs.cutoff % 97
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
            n_blocks=3,
            d_block=384,
            dropout=0.22,
            num_embeddings=num_emb,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        n_tr = len(X_tr_u)
        steps_per_ep = max(1, (n_tr + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.04)

        Xt = torch.from_numpy(X_tr_u).to(device)
        Ct = torch.from_numpy(C_tr.astype(np.int64)).to(device)
        Rt = torch.from_numpy(r_tr).to(device)
        Wt = torch.from_numpy(w_tr).to(device)
        Xe = torch.from_numpy(X_ev_u).to(device)
        Ce = torch.from_numpy(C_ev.astype(np.int64)).to(device)

        swa_state, swa_n = None, 0
        swa_ep = max(1, int(args.epochs * 0.75))
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, args.batch_size):
                idx = perm[i : i + args.batch_size]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    r_k = model(Xt[idx], Ct[idx]).squeeze(-1)
                    loss = (((r_k - Rt[idx].unsqueeze(1)) ** 2) * Wt[idx].unsqueeze(1) + args.resid_reg * (r_k ** 2)).mean()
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
                rk = model(Xe[i : i + 1024], Ce[i : i + 1024]).squeeze(-1).mean(dim=1)
                p_out[i : i + 1024] = rk.float().cpu().numpy()
        r_preds.append(p_out.reshape(HORIZON, N_STORES, N_FAMILIES))
        print(f"    [{fs.name}] seed {si + 1}/{args.seeds} done in {time.time() - ts:.1f}s", flush=True)
        del model, opt, sched, swa_state, Xt, Ct, Rt, Wt, Xe, Ce
        torch.cuda.empty_cache()

    r_mean = np.mean(r_preds, axis=0).astype(np.float32)
    zr91 = _causal_zr91_at_cutoff(panel, fs.cutoff)
    pred = _apply_hurdle_zero_gate(a_ev, r_mean, zr91)
    del X_tr_s, X_ev_s, C_tr, r_tr, w_tr, C_ev
    gc.collect()
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--resid-reg", type=float, default=0.02)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    store_cats = _make_store_cats(panel)

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f, store_cats)
        return

    t0 = time.time()
    V20_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    anchor_pool = _load_tfm3_anchor_pool()
    print(f"[{MODEL_NAME}] device={device} origins={len(anchor_pool)} seeds={args.seeds} epochs={args.epochs}", flush=True)

    if args.smoke_test:
        tf = time.time()
        p4 = _train_fold(panel, FOLDS_V11[3], anchor_pool, cal_v12, hol_v12, oil_f, store_cats, args, device)
        fs = FOLDS_V11[3]
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        v19_f4 = np.load(V19_DIR / "oof_ensemble_v19.npy")[3]
        err = p4 - yt
        c32 = float(np.corrcoef(err[:, :, m32].ravel(), (v19_f4[:, :, m32] - yt[:, :, m32]).ravel())[0, 1])
        print(f"[smoke-test] {MODEL_NAME} ({time.time()-tf:.1f}s) F4_all33={np.sqrt(np.mean(err**2)):.5f} F4_32f={np.sqrt(np.mean(err[:,:,m32]**2)):.5f} corr32={c32:.4f} bias={err.mean():+.4f}", flush=True)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V20_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            tf = time.time()
            pred = _train_fold(panel, fs, anchor_pool, cal_v12, hol_v12, oil_f, store_cats, args, device)
            np.save(ckpt, pred)
            print(f"  [{MODEL_NAME}] {fs.name:4s} done ({time.time() - tf:.1f}s)", flush=True)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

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
            "centered": True,
            "post2016_only": True,
            "hurdle_zero_gate": "1-zr91",
            "basket_features_dim": 20,
            "seeds": args.seeds,
            "epochs": args.epochs,
            "corr32_vs_v19": c32,
            "metrics": m,
        },
        out_dir=V20_DIR,
    )
    for p in V20_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
