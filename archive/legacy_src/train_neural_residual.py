"""Stage 6b (v0.6b): Residual Calendar & Peer-Group Neural Forecaster (PyTorch CUDA, bupt_dl).

Two-stage neural decomposition inspired by top Store Sales neural architectures:
  Stage A: Fit a smooth per-(store, family) piecewise-linear trend knot spline (spacing=30d,
           terminal knot anchored half-interval before cutoff so no future extrapolation) +
           weekday, semi-monthly phase, annual Fourier harmonics (k=1..12), and promo elasticity.
  Stage B: Compute causal residuals r = log1p(y) - base_hat up to cutoff, extract causal
           rolling residual statistics (multi-window, same-weekday, and store-type peer mean
           residuals) + YoY same-window signal, and train a Residual Hurdle/Direct MLP to
           refine forecasts on [eval_start .. eval_end].

Outputs:
  - data/processed/oof_neural_residual.csv
  - data/processed/test_neural_residual.csv
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, HORIZON, SEED


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def standardize_exog(exog_day: np.ndarray, train_end_idx: int) -> np.ndarray:
    ex = np.nan_to_num(exog_day.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = ex[: train_end_idx + 1].mean(axis=0, keepdims=True)
    sd = np.maximum(ex[: train_end_idx + 1].std(axis=0, keepdims=True), 1e-4)
    return ((ex - mu) / sd).astype(np.float32)


class BaseCalendarKnotModel(nn.Module):
    def __init__(
        self,
        n_series: int,
        n_stores: int,
        n_families: int,
        n_exog: int,
        n_hol: int,
        init_levels: np.ndarray,  # (n_knots, 54, 33)
        knot_pos: np.ndarray,     # (T,)
    ) -> None:
        super().__init__()
        n_knots = init_levels.shape[0]
        self.n_knots = n_knots
        self.register_buffer("knot_pos", torch.tensor(knot_pos, dtype=torch.float32))
        self.levels = nn.Parameter(torch.tensor(init_levels.reshape(n_knots, n_series), dtype=torch.float32))
        self.series_dow = nn.Parameter(torch.zeros(n_series, 7))
        self.series_promo = nn.Parameter(torch.zeros(n_series, 3))

        self.emb_sf = nn.Embedding(n_series, 16)
        self.emb_f = nn.Embedding(n_families, 16)
        nn.init.normal_(self.emb_sf.weight, std=0.03)
        nn.init.normal_(self.emb_f.weight, std=0.03)

        in_dim = 16 + 16 + n_exog + n_hol + 4
        self.cal_net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def eval_level(self, t_idx: torch.Tensor, sf_idx: torch.Tensor) -> torch.Tensor:
        pos = self.knot_pos[t_idx]
        k0 = pos.long().clamp(0, self.n_knots - 2)
        k1 = k0 + 1
        w = (pos - k0.float()).clamp(0.0, 1.0)
        v0 = self.levels[k0, sf_idx]
        v1 = self.levels[k1, sf_idx]
        return v0 + w * (v1 - v0)

    def forward(
        self,
        t_idx: torch.Tensor,
        f_idx: torch.Tensor,
        sf_idx: torch.Tensor,
        dow: torch.Tensor,
        exog: torch.Tensor,
        hol: torch.Tensor,
        promo_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lvl = self.eval_level(t_idx, sf_idx)
        dow_eff = self.series_dow[sf_idx, dow]
        p_eff = (self.series_promo[sf_idx] * promo_feats[:, :3]).sum(dim=-1)
        cal = self.cal_net(torch.cat([self.emb_sf(sf_idx), self.emb_f(f_idx), exog, hol, promo_feats], dim=-1)).squeeze(-1)
        pred_z = F.softplus(lvl + dow_eff + p_eff + cal)
        return pred_z, lvl

    def smoothness_loss(self) -> torch.Tensor:
        d2 = self.levels[2:] - 2.0 * self.levels[1:-1] + self.levels[:-2]
        return (d2 ** 2).mean()


class ResidualRefinerNet(nn.Module):
    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int]) -> None:
        super().__init__()
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 4) for c in n_meta])
        in_dim = n_num + 12 + 16 + 16 + 4 * len(n_meta)
        self.proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.res1 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 256))
        self.res2 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 256))
        self.norm = nn.LayerNorm(256)
        self.head_dir = nn.Linear(256, 1)
        self.head_pos = nn.Linear(256, 1)
        self.head_mag = nn.Linear(256, 1)

    def forward(self, x_num: torch.Tensor, cats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, f = cats[:, 0], cats[:, 1]
        sf = s * 33 + f
        embs = [self.emb_s(s), self.emb_f(f), self.emb_sf(sf)]
        for j, m in enumerate(self.emb_meta):
            embs.append(m(cats[:, 2 + j]))
        h = self.proj(torch.cat([x_num] + embs, dim=-1))
        h = h + self.res1(h)
        h = h + self.res2(h)
        h = F.silu(self.norm(h))
        return F.softplus(self.head_dir(h).squeeze(-1)), self.head_pos(h).squeeze(-1), F.softplus(self.head_mag(h).squeeze(-1))


def train_eval_residual_calendar(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
) -> np.ndarray:
    raw_sales = data["raw_sales"]
    valid_store = data["valid_store"]
    first_open = data["first_open_idx"]
    is_quake = data["is_quake_acute"]
    promos = data["promos"]
    promo_log = data["promo_log"]
    promo_ma7 = data["promo_ma7"]
    promo_diff1 = data["promo_diff1"]
    promo_store_sum = data["promo_store_sum"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]
    store_meta = data["store_meta"]

    T, n_stores, n_fam = raw_sales.shape
    n_series = n_stores * n_fam
    start_t = max(0, train_end_idx - 1095)

    # Knot positions anchored at train_end_idx - 15 (spacing=30d)
    spacing = 30.0
    anchor = float(train_end_idx) - spacing / 2.0
    first_knot_t = float(start_t)
    n_knots = int(np.ceil((anchor - first_knot_t) / spacing)) + 1
    knot_pos = np.clip((np.arange(T, dtype=np.float32) - first_knot_t) / spacing, 0.0, float(n_knots - 1) - 1e-4)

    # Initialize knot levels from observed clean sales bins
    z_raw = np.log1p(raw_sales).astype(np.float32)
    init_lvl = np.zeros((n_knots, n_stores, n_fam), dtype=np.float32)
    init_cnt = np.zeros((n_knots, n_stores, 1), dtype=np.float32)
    for t in range(start_t, train_end_idx + 1):
        if is_quake[t]:
            continue
        k = int(round(knot_pos[t]))
        k = max(0, min(n_knots - 1, k))
        ok = valid_store[t] & (t >= first_open)
        init_lvl[k, ok] += z_raw[t, ok]
        init_cnt[k, ok, 0] += 1.0
    global_mean = z_raw[start_t : train_end_idx + 1].mean(axis=0, keepdims=True)
    init_lvl = np.where(init_cnt > 0, init_lvl / np.maximum(init_cnt, 1.0), global_mean)

    # Stage A: Fit BaseCalendarKnotModel
    t_range = np.arange(start_t, train_end_idx + 1, dtype=np.int32)
    mask_ts = valid_store[t_range] & (~is_quake[t_range][:, None]) & (t_range[:, None] >= first_open[None, :])
    t_pos, s_pos = np.where(mask_ts)
    t_abs = t_range[t_pos]
    tr_t = np.repeat(t_abs, n_fam)
    tr_s = np.repeat(s_pos.astype(np.int64), n_fam)
    tr_f = np.tile(np.arange(n_fam, dtype=np.int64), len(t_abs))
    tr_y = z_raw[tr_t, tr_s, tr_f]
    tr_w = np.power(0.5, np.maximum(train_end_idx - tr_t, 0).astype(np.float32) / 365.0).astype(np.float32)

    exog_g = torch.tensor(exog_day, device=device)
    hol_g = torch.tensor(hol_store, device=device)
    plog_g = torch.tensor(promo_log, device=device)
    phas_g = torch.tensor((promos > 0).astype(np.float32), device=device)
    pma7_g = torch.tensor(promo_ma7, device=device)
    pd1_g = torch.tensor(promo_diff1, device=device)

    tr_t_g = torch.tensor(tr_t, device=device, dtype=torch.long)
    tr_s_g = torch.tensor(tr_s, device=device, dtype=torch.long)
    tr_f_g = torch.tensor(tr_f, device=device, dtype=torch.long)
    tr_y_g = torch.tensor(tr_y, device=device)
    tr_w_g = torch.tensor(tr_w, device=device)

    base_model = BaseCalendarKnotModel(
        n_series=n_series,
        n_stores=n_stores,
        n_families=n_fam,
        n_exog=exog_day.shape[1],
        n_hol=hol_store.shape[2],
        init_levels=init_lvl,
        knot_pos=knot_pos,
    ).to(device)
    opt_a = torch.optim.AdamW(base_model.parameters(), lr=4e-3, weight_decay=1e-4)
    epochs_a = 12
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=epochs_a)

    n_tr = len(tr_t)
    base_model.train()
    for _ in range(epochs_a):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 32768):
            idx = perm[i : i + 32768]
            bt, bs, bf = tr_t_g[idx], tr_s_g[idx], tr_f_g[idx]
            bsf = bs * n_fam + bf
            bp = torch.stack([plog_g[bt, bs, bf], phas_g[bt, bs, bf], pma7_g[bt, bs, bf], pd1_g[bt, bs, bf]], dim=-1)
            pred, _ = base_model(bt, bf, bsf, bt % 7, exog_g[bt], hol_g[bt, bs], bp)
            loss = (tr_w_g[idx] * (pred - tr_y_g[idx]) ** 2).mean() + 0.15 * base_model.smoothness_loss()
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 2.0)
            opt_a.step()
        sched_a.step()

    # Compute Stage A predictions for all [0 .. eval_origin_t0 + 16]
    base_model.eval()
    t_max_eval = eval_origin_t0 + HORIZON
    base_pred = np.zeros((t_max_eval + 1, n_stores, n_fam), dtype=np.float32)
    with torch.no_grad():
        bs_all = torch.repeat_interleave(torch.arange(n_stores, device=device), n_fam)
        bf_all = torch.tile(torch.arange(n_fam, device=device), (n_stores,))
        bsf_all = bs_all * n_fam + bf_all
        for t in range(t_max_eval + 1):
            bt = torch.full_like(bs_all, t)
            bp = torch.stack([plog_g[bt, bs_all, bf_all], phas_g[bt, bs_all, bf_all], pma7_g[bt, bs_all, bf_all], pd1_g[bt, bs_all, bf_all]], dim=-1)
            pz, _ = base_model(bt, bf_all, bsf_all, bt % 7, exog_g[bt], hol_g[bt, bs_all], bp)
            base_pred[t] = pz.view(n_stores, n_fam).cpu().numpy()

    del base_model, opt_a, sched_a, tr_t_g, tr_s_g, tr_f_g, tr_y_g, tr_w_g
    del exog_g, hol_g, plog_g, phas_g, pma7_g, pd1_g
    torch.cuda.empty_cache()

    # Stage B: Causal residual & peer-group features -> ResidualRefinerNet
    z_clean = np.zeros((T, n_stores, n_fam), dtype=np.float32)
    z_clean[: train_end_idx + 1] = z_raw[: train_end_idx + 1]
    pos_clean = np.zeros((T, n_stores, n_fam), dtype=np.float32)
    pos_clean[: train_end_idx + 1] = (raw_sales[: train_end_idx + 1] > 0).astype(np.float32)
    vs_clean = valid_store.astype(np.float32).copy()
    vs_clean[train_end_idx + 1 :] = 0.0

    resid = np.zeros((T, n_stores, n_fam), dtype=np.float32)
    resid[: train_end_idx + 1] = (z_raw[: train_end_idx + 1] - base_pred[: train_end_idx + 1]) * vs_clean[: train_end_idx + 1, :, None]

    # Store-type peer residual mean (leaving out or including peer group)
    st_types = store_meta[:, 0]
    peer_resid = np.zeros((T, n_stores, n_fam), dtype=np.float32)
    for g in np.unique(st_types):
        idx_g = st_types == g
        v_cnt = np.maximum(vs_clean[:, idx_g].sum(axis=1, keepdims=True), 1.0)[:, :, None]
        g_mean = resid[:, idx_g].sum(axis=1, keepdims=True) / v_cnt
        peer_resid[:, idx_g] = g_mean

    def csum(a):
        return np.concatenate([np.zeros((1,) + a.shape[1:], dtype=np.float32), np.cumsum(a, axis=0)], axis=0)

    pr = csum(resid)
    ppr = csum(peer_resid)
    pz = csum(z_clean)
    pp = csum(pos_clean)
    pv = csum(vs_clean)

    pr7 = np.zeros((T + 7, n_stores, n_fam), dtype=np.float32)
    pz7 = np.zeros((T + 7, n_stores, n_fam), dtype=np.float32)
    pv7 = np.zeros((T + 7, n_stores), dtype=np.float32)
    for r in range(7):
        ir = np.arange(r, T, 7)
        pr7[ir + 7] = np.cumsum(resid[ir], axis=0)
        pz7[ir + 7] = np.cumsum(z_clean[ir], axis=0)
        pv7[ir + 7] = np.cumsum(vs_clean[ir], axis=0)

    def build_res_features(origins: np.ndarray, is_tr: bool):
        o_flat = np.repeat(origins, HORIZON)
        h_flat = np.tile(np.arange(1, HORIZON + 1, dtype=np.int32), len(origins))
        t_flat = o_flat + h_flat
        n_p = len(o_flat)
        end1 = o_flat + 1

        def rw(win):
            lo = np.maximum(end1 - win, 0)
            c = np.maximum((pv[end1] - pv[lo])[:, :, None], 1.0)
            return (pr[end1] - pr[lo]) / c, (ppr[end1] - ppr[lo]) / c, (pz[end1] - pz[lo]) / c, (pp[end1] - pp[lo]) / c

        r7, g7, m7, pr_7 = rw(7)
        r14, g14, m14, pr_14 = rw(14)
        r28, g28, m28, pr_28 = rw(28)
        r91, g91, m91, pr_91 = rw(91)
        m182_c = (pz[end1] - pz[np.maximum(end1 - 182, 0)]) / np.maximum((pv[end1] - pv[np.maximum(end1 - 182, 0)])[:, :, None], 1.0)

        last_sw = t_flat - 7 * ((h_flat + 6) // 7)
        end7 = last_sw + 7
        lo7_4 = np.maximum(end7 - 28, end7 % 7)
        c7_4 = np.maximum((pv7[end7] - pv7[lo7_4])[:, :, None], 1.0)
        dr4 = (pr7[end7] - pr7[lo7_4]) / c7_4
        dm4 = (pz7[end7] - pz7[lo7_4]) / c7_4

        yoy1 = z_clean[np.maximum(t_flat - 364, 0)]
        yoy2 = z_clean[np.maximum(t_flat - 371, 0)]
        yoy3 = z_clean[np.maximum(t_flat - 357, 0)]
        yoy_m = (yoy1 + yoy2 + yoy3) / 3.0
        base_t = base_pred[t_flat]

        ex = np.broadcast_to(exog_day[t_flat][:, None, None, :], (n_p, n_stores, n_fam, exog_day.shape[1]))
        hl = np.broadcast_to(hol_store[t_flat][:, :, None, :], (n_p, n_stores, n_fam, hol_store.shape[2]))
        hf = np.broadcast_to((h_flat / 16.0)[:, None, None].astype(np.float32), (n_p, n_stores, n_fam))
        psum = np.repeat(promo_store_sum[t_flat][:, :, None], n_fam, axis=2)

        core = np.stack(
            [
                base_t,
                r7, r14, r28, r91,
                g7, g14, g28, g91,
                m7, m14, m28, m91, m182_c,
                pr_7, pr_14, pr_28, pr_91,
                dr4, dm4, resid[last_sw], z_clean[last_sw], yoy1, yoy_m,
                promo_log[t_flat], promo_ma7[t_flat], promo_diff1[t_flat],
                (promo_log[t_flat] > 0).astype(np.float32), psum, hf,
            ],
            axis=-1,
        ).astype(np.float32)
        feat = np.concatenate([core, ex, hl], axis=-1)

        sg = np.broadcast_to(np.arange(n_stores, dtype=np.int32)[None, :, None], (n_p, n_stores, n_fam))
        fg = np.broadcast_to(np.arange(n_fam, dtype=np.int32)[None, None, :], (n_p, n_stores, n_fam))
        mg = [np.broadcast_to(store_meta[:, j][None, :, None], (n_p, n_stores, n_fam)) for j in range(4)]
        cats = np.stack([sg, fg] + mg, axis=-1)

        if is_tr:
            mask = valid_store[t_flat] & (~is_quake[t_flat][:, None]) & (t_flat[:, None] >= first_open[None, :])
            km = np.broadcast_to(mask[:, :, None], (n_p, n_stores, n_fam)).ravel()
        else:
            km = slice(None)

        return (
            feat.reshape(-1, feat.shape[-1])[km],
            cats.reshape(-1, 6)[km],
            z_clean[t_flat].ravel()[km],
            np.broadcast_to(t_flat[:, None, None], (n_p, n_stores, n_fam)).ravel()[km],
        )

    last_origin = train_end_idx - 16
    yoy1 = np.arange(max(365, train_end_idx - 390), max(365, train_end_idx - 340), 2, dtype=np.int32)
    bg = np.arange(max(365, train_end_idx - 760), max(365, train_end_idx - 110), 12, dtype=np.int32)
    rec = np.arange(max(365, train_end_idx - 110), last_origin + 1, 2, dtype=np.int32)
    origins = np.unique(np.concatenate([yoy1, bg, rec]))
    origins = origins[origins <= last_origin]

    Xp, cp, yp, tp = [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, tb = build_res_features(origins[i : i + 8], is_tr=True)
        Xp.append(Xb)
        cp.append(cb)
        yp.append(yb)
        tp.append(tb)
    X_tr = np.concatenate(Xp, axis=0)
    c_tr = np.concatenate(cp, axis=0)
    y_tr = np.concatenate(yp, axis=0)
    t_tr = np.concatenate(tp, axis=0)
    del Xp, cp, yp, tp
    gc.collect()

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    X_tr = (X_tr - mu) / sd
    X_ev, c_ev, _, _ = build_res_features(np.array([eval_origin_t0], dtype=np.int32), is_tr=False)
    X_ev = (X_ev - mu) / sd
    w_tr = np.power(0.5, np.maximum(train_end_idx - t_tr, 0).astype(np.float32) / 300.0).astype(np.float32)

    X_tr_g = torch.tensor(X_tr, device=device)
    c_tr_g = torch.tensor(c_tr, device=device, dtype=torch.long)
    y_tr_g = torch.tensor(y_tr, device=device)
    w_tr_g = torch.tensor(w_tr, device=device)
    del X_tr, c_tr, y_tr, t_tr, w_tr
    gc.collect()

    n_meta = [int(store_meta[:, j].max() + 1) for j in range(4)]
    model = ResidualRefinerNet(X_tr_g.shape[1], n_stores, n_fam, n_meta).to(device)
    opt_b = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs_b = 14
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=epochs_b)

    n_tr = len(X_tr_g)
    model.train()
    for _ in range(epochs_b):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 8192):
            idx = perm[i : i + 8192]
            bx, bc, by, bw = X_tr_g[idx], c_tr_g[idx], y_tr_g[idx], w_tr_g[idx]
            bp = (by > 0.0).float()
            z_dir, logit_pos, z_mag = model(bx, bc)
            loss_dir = (bw * (z_dir - by) ** 2).mean()
            loss_bce = (bw * F.binary_cross_entropy_with_logits(logit_pos, bp, reduction="none")).mean()
            mp = (bp > 0.5).float()
            loss_mag = (bw * mp * (z_mag - by) ** 2).sum() / (bw * mp).sum().clamp(min=1.0)
            loss = loss_dir + 0.25 * loss_bce + 0.5 * loss_mag
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()
        sched_b.step()

    model.eval()
    with torch.no_grad():
        bx = torch.tensor(X_ev, device=device)
        bc = torch.tensor(c_ev, device=device, dtype=torch.long)
        z_dir, logit_pos, z_mag = model(bx, bc)
        p_pos = torch.sigmoid(logit_pos)
        z_comb = 0.5 * z_dir + 0.5 * (p_pos * z_mag)
        out = torch.expm1(z_comb).view(HORIZON, n_stores, n_fam).cpu().numpy()

    del model, opt_b, sched_b, X_tr_g, c_tr_g, y_tr_g, w_tr_g, bx, bc
    torch.cuda.empty_cache()
    return out


def main() -> None:
    t0 = time.time()
    set_seed(SEED + 20)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v0.6b ResidualCalendarNet on {device}", flush=True)

    npz = np.load(DATA_PROCESSED_DIR / "panel_tensors.npz")
    data = {k: npz[k] for k in npz.files}

    oof_rows = []
    for k in range(len(data["fold_ids"])):
        ft0 = time.time()
        fold_id = int(data["fold_ids"][k])
        tr_end = int(data["fold_train_ends"][k])
        va_start = int(data["fold_val_starts"][k])
        va_end = int(data["fold_val_ends"][k])
        pred = train_eval_residual_calendar(data, tr_end, va_start - 1, device).ravel()
        y_va = data["raw_sales"][va_start : va_end + 1].ravel()
        id_va = data["train_id_grid"][va_start : va_end + 1].ravel()
        print(f"Fold {fold_id} | ResNN={rmsle(y_va, pred):.5f} | {time.time()-ft0:.1f}s", flush=True)
        oof_rows.append(pd.DataFrame({"id": id_va, "fold": fold_id, "sales": y_va, "pred_v06b_res_nn": pred}))

    oof_df = pd.concat(oof_rows, ignore_index=True)
    print(f"4-Fold OOF ResNN: {rmsle(oof_df['sales'], oof_df['pred_v06b_res_nn']):.5f}", flush=True)
    oof_df.to_csv(DATA_PROCESSED_DIR / "oof_neural_residual.csv", index=False)

    tr_end = int(data["train_end_idx"])
    te_start = tr_end + 1
    te_end = te_start + HORIZON - 1
    pred_te = train_eval_residual_calendar(data, tr_end, tr_end, device).ravel()
    id_te = data["test_id_grid"][te_start : te_end + 1].ravel()
    pd.DataFrame({"id": id_te, "pred_v06b_res_nn": pred_te}).to_csv(DATA_PROCESSED_DIR / "test_neural_residual.csv", index=False)
    print(f"Saved v06b_res_nn Test | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
