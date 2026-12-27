"""Direction B / Round 6 (v17): Zero-Inflated Negative Binomial (ZINB) Joint-Panel Neural Net.

Extends `CountHurdleNetV15`'s joint-store context architecture (`StoreHistoryV15`, 4 seeds,
4500 steps, final-25% SWA, zero outer-fold ES leakage) with an exact discrete ZINB likelihood head:
  - Outputs `(pi_logit, log_mu, log_theta, tail_delta, traffic)` per `(B, 33)`
  - `pi = sigmoid(pi_logit)` (structural zero probability)
  - `mu = exp(clamp(log_mu, -6, 12))`
  - `theta = softplus(log_theta) + 0.25`
  - Exact NB log-PMF for integer counts `c = 0..24` using `torch.lgamma` in float32
  - `P(0) = pi + (1 - pi) * P_NB(0)`, `P(c) = (1 - pi) * P_NB(c)` for `c=1..24`,
    `P_tail = clamp(1 - sum_{c=0..24} P(c), 0, 1)`
  - Smooth residual tail expectation `E_tail = log1p(25.0) + softplus(log1p(mu) + tail_delta - log1p(25.0))`
  - Point prediction: `z_hat = sum_{c=1..24} P(c) * log1p(c) + P_tail * E_tail`
  - Loss: `MSE(z_hat, y_log) + 0.05 * ZINB_NLL(y_raw <= 24) + 0.15 * BCE(1 - P(0), y_raw > 0) + 0.15 * tx_aux_loss`

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_zinb_panel_v17 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_zinb_panel_v17 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_zinb_panel_v17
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
import torch.nn as nn
import torch.nn.functional as F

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
from src.train_panel_nn_v13 import _swa_apply, _swa_update

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V17_DIR = DATA_PROCESSED_DIR / "v17"

MAX_COUNT = 24
LOG_TAIL_BASE = float(np.log1p(25.0))


class ZINBPanelNetV17(nn.Module):
    """Joint-panel Zero-Inflated Negative Binomial distributional network."""

    def __init__(self, hist: StoreHistoryV15, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.nfam = f
        self.register_buffer("family_ids", torch.arange(f, dtype=torch.long))
        c_grid = torch.arange(0, MAX_COUNT + 1, dtype=torch.float32)
        self.register_buffer("c_grid", c_grid)
        self.register_buffer("lgamma_c1", torch.lgamma(c_grid + 1.0))
        self.register_buffer("log1p_c", torch.log1p(c_grid))

        self.families = nn.Embedding(f, 16)
        self.series = nn.Embedding(s * f, 6)
        self.store = nn.Embedding(s, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(int(hist.store_kind.max()) + 1, 4)
        self.cluster = nn.Embedding(hist.n_cluster, 8)
        self.city = nn.Embedding(hist.n_city, 6)
        self.state = nn.Embedding(hist.n_state, 6)

        ctx_in = ncal + 12 + 6 + 4 + 4 + 8 + 6 + 6 + 4 * f
        self.context = nn.Sequential(nn.Linear(ctx_in, 104), nn.LayerNorm(104), nn.SiLU(), nn.Linear(104, 64))
        self.traffic = nn.Linear(64, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 104), nn.LayerNorm(104), nn.SiLU(), nn.Linear(104, 64))
        self.layer = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 104),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(104, 64),
        )
        # 4 params per (store, family): [pi_logit, log_mu, log_theta, tail_delta]
        self.family_read = nn.Parameter(torch.zeros(f, 4, 64))
        self.head = nn.Sequential(nn.Linear(65, 64), nn.SiLU(), nn.Linear(64, 4))
        self.skip = nn.Linear(nfeat, 4)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.bias[0] = -1.5   # mild initial zero inflation
            self.skip.weight[1, 0] = 1.0  # anchor log_mu loosely on mu_28
            self.skip.bias[2] = 1.0    # moderate overdispersion theta ~ 1.5

    def forward(
        self, x: torch.Tensor, cal: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        joint = self.context(
            torch.cat(
                (
                    cal,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    self.store_kind(ids[:, 3]),
                    self.cluster(ids[:, 4]),
                    self.city(ids[:, 5]),
                    self.state(ids[:, 6]),
                    sel,
                ),
                dim=-1,
            )
        )
        traffic = self.traffic(joint).squeeze(-1)
        f_emb = self.families(self.family_ids).expand(n, -1, -1)
        s_emb = self.series(f * ids[:, 0, None] + self.family_ids)
        h = self.local(torch.cat((x, f_emb, s_emb), dim=-1)) + joint[:, None, :]
        h = h + self.layer(h)
        raw = self.skip(x) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, f, 1)), dim=-1))
        raw = raw + torch.einsum("bfh,fkh->bfk", h, self.family_read)

        # Compute exact ZINB PMF in float32 for numerical stability
        rf = raw.float()
        pi_logit = rf[:, :, 0]
        pi = torch.sigmoid(pi_logit)
        log_mu = rf[:, :, 1].clamp(-6.0, 12.0)
        mu = torch.exp(log_mu)
        theta = F.softplus(rf[:, :, 2]) + 0.25

        # NB log-PMF over c = 0..24: (B, F, 25)
        mu_u = mu.unsqueeze(-1)
        th_u = theta.unsqueeze(-1)
        c = self.c_grid.view(1, 1, -1)
        denom = th_u + mu_u
        log_p_nb = (
            torch.lgamma(c + th_u)
            - torch.lgamma(th_u)
            - self.lgamma_c1.view(1, 1, -1)
            + th_u * (torch.log(th_u) - torch.log(denom))
            + c * (log_mu.unsqueeze(-1) - torch.log(denom))
        )
        p_nb = torch.exp(log_p_nb.clamp(-30.0, 0.0))

        p_zero = pi + (1.0 - pi) * p_nb[:, :, 0]
        p_pos_c = (1.0 - pi.unsqueeze(-1)) * p_nb[:, :, 1:]  # c = 1..24
        p_sum_0_24 = p_zero + p_pos_c.sum(dim=-1)
        p_tail = (1.0 - p_sum_0_24).clamp(0.0, 1.0)

        log1p_mu = torch.log1p(mu)
        e_tail = LOG_TAIL_BASE + F.softplus(log1p_mu + rf[:, :, 3] - LOG_TAIL_BASE)
        z_hat = (p_pos_c * self.log1p_c[1:].view(1, 1, -1)).sum(dim=-1) + p_tail * e_tail
        return z_hat, p_zero, pi, mu, theta, traffic


def _zinb_nll_low(y_raw: torch.Tensor, pi: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Exact ZINB negative log-likelihood for discrete low counts `0 <= y_raw <= 24`."""
    y_c = torch.round(y_raw.clamp(0.0, float(MAX_COUNT)))
    denom = theta + mu
    log_p_nb = (
        torch.lgamma(y_c + theta)
        - torch.lgamma(theta)
        - torch.lgamma(y_c + 1.0)
        + theta * (torch.log(theta) - torch.log(denom))
        + y_c * (torch.log(mu.clamp_min(1e-6)) - torch.log(denom))
    )
    is_z = (y_raw <= 0.0).float()
    log_p0 = torch.log((pi + (1.0 - pi) * torch.exp(log_p_nb.clamp(-30.0, 0.0))).clamp_min(1e-7))
    log_ppos = torch.log((1.0 - pi).clamp_min(1e-7)) + log_p_nb.clamp(-30.0, 0.0)
    return -(is_z * log_p0 + (1.0 - is_z) * log_ppos)


def _train_one_seed(
    hist: StoreHistoryV15,
    tensors: list[torch.Tensor],
    test_tensors: list[torch.Tensor],
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    xg, cg, ig, yg, vg, txy, txv = [t.to(device) for t in tensors]
    n_rows = xg.shape[0]
    model = ZINBPanelNetV17(hist, xg.shape[2], cg.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.7e-3, weight_decay=5.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)

    swa_start = int(steps * 0.75)
    swa_every = 20
    swa_state, swa_cnt = None, 0

    model.train()
    for step in range(steps):
        row = torch.randint(0, n_rows, (batch_size,), device=device)
        xb = xg[row].float()
        yb = yg[row].float()
        vb = vg[row].float()
        y_raw = torch.expm1(yb.clamp(0.0, 18.0))
        opt.zero_grad(set_to_none=True)

        z_hat, p_zero, pi, mu, theta, traffic = model(xb, cg[row], ig[row])
        vsum = vb.sum().clamp_min(1.0)
        fit = ((z_hat - yb).square() * vb).sum() / vsum

        low_m = (y_raw <= float(MAX_COUNT)).float() * vb
        nll = (_zinb_nll_low(y_raw, pi, mu, theta) * low_m).sum() / low_m.sum().clamp_min(1.0)
        p_pos = (1.0 - p_zero).clamp(1e-6, 1.0 - 1e-6)
        bce = (F.binary_cross_entropy(p_pos, (y_raw > 0.0).float(), reduction="none") * vb).sum() / vsum
        tx_l = ((traffic - txy[row]).square() * txv[row]).sum() / txv[row].sum().clamp_min(1.0)

        loss = fit + 0.05 * nll + 0.15 * bce + 0.15 * tx_l
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        if step >= swa_start and (step - swa_start) % swa_every == 0:
            swa_state, swa_cnt = _swa_update(swa_state, model, swa_cnt)

    _swa_apply(swa_state, model, swa_cnt)
    model.eval()
    tx, tc, ti = [t.to(device) for t in test_tensors]
    preds = []
    with torch.inference_mode():
        for l in range(0, tx.shape[0], 128):
            p, _, _, _, _, _ = model(tx[l : l + 128].float(), tc[l : l + 128], ti[l : l + 128])
            preds.append(p.clamp(0.0, 18.0))
    out = torch.cat(preds, dim=0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
    del model, swa_state, xg, cg, ig, yg, vg, txy, txv, tx, tc, ti
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _self_test(panel: PanelV11) -> None:
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    fs = FOLDS_V11[3]
    cut = fs.cutoff
    promos = load_promos_v12(panel, fs.name)
    f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
    f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
    h_clean = StoreHistoryV15(panel, cut, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
    tc, _, _ = h_clean.horizon_features()

    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.raw_sales[cut:] = 1e6
    mut.log_sales[cut:] = np.log1p(1e6)
    mut.raw_tx[cut:] = 1e6
    h_mut = StoreHistoryV15(mut, cut, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
    tm, _, _ = h_mut.horizon_features()
    d = float(np.max(np.abs(tc.numpy().astype(np.float64) - tm.numpy().astype(np.float64))))
    assert d == 0.0, f"LEAKAGE DETECTED in nn_zinb_panel_v17: {d}"

    # Verify finite ZINB forward pass on CPU
    m = ZINBPanelNetV17(h_clean, tc.shape[2], h_clean.horizon_features()[1].shape[1])
    hx, hc, hi = h_clean.horizon_features()
    z_hat, pz, pi, mu, th, tx = m(hx[:8].float(), hc[:8], hi[:8])
    assert torch.isfinite(z_hat).all() and (pz >= 0.0).all() and (pz <= 1.0).all()
    print(f"[nn_zinb_panel_v17] Self-test PASSED (leak_diff={d:.1f}, z_hat shape={tuple(z_hat.shape)}, mean={float(z_hat.mean()):.3f})")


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
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--n-samples", type=int, default=95000)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--name", type=str, default="nn_zinb_panel_v17")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _self_test(panel)
        return

    t0 = time.time()
    V17_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    seeds = (42, 137, 271, 509)[: args.seeds]

    def _run_fold(fs) -> np.ndarray:
        promos_f = load_promos_v12(panel, fs.name)
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
        hist = StoreHistoryV15(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        test_t = hist.horizon_features()
        fpreds = []
        for sd in seeds:
            rng = np.random.default_rng(sd + fs.cutoff)
            tensors = hist.sampled_training_v13(rng, n_samples=args.n_samples, half_life_days=220.0)
            fpreds.append(_train_one_seed(hist, tensors, test_t, sd, args.steps, batch_size=80, device=device))
            del tensors
            gc.collect()
        del hist, test_t, f13, f14
        gc.collect()
        return np.mean(fpreds, axis=0).astype(np.float32)

    if args.smoke_test:
        seeds = (42, 137)
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        _print_f4_smoke_diag(pred_f4, panel, args.name, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        ckpt = V17_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            p_avg = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            p_avg = _run_fold(fs)
            np.save(ckpt, p_avg)
        if fs.index >= 0:
            oof[fs.index] = p_avg
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  [{args.name}] {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean((p_avg[op] - yt[op]) ** 2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p_avg
            print(f"  [{args.name}] TEST logmean={p_avg.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=args.name)
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_v16 = (np.load(V16_DIR / "oof_ensemble_v16.npy")[:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, v16) = {np.corrcoef(e_new, e_v16)[0, 1]:.4f}")
    save_model_preds(args.name, oof, test, {"family": "zinb_panel_nn_v17", "seeds": list(seeds), "steps": args.steps, "metrics": m}, out_dir=V17_DIR)
    for p in V17_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[{args.name}] Saved in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
