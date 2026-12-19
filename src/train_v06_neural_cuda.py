"""Stage 6 (v0.6): PyTorch CUDA Neural Panel Suite (RTX 4060, bupt_dl).

Trains 3 diverse neural architectures on repaired panel_tensors.npz across 4 Rolling CV folds + full test:
  1. AdaptiveCalendarSpline: piecewise-linear time-knot spline per (store, family) + weekday/Fourier/promo
  2. DirectSeqConvGRU: 56-day causal Conv1D+GRU encoder + 16-day future schedule decoder with Hurdle+Direct heads
  3. PanelHurdleResidualNet: causal multi-scale & promo-bin summary MLP/ResNet with Entity Embeddings + Hurdle heads

Outputs:
  - data/processed/oof_v06_neural.parquet
  - data/processed/test_v06_neural.parquet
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


# ---------------------------------------------------------------------------
# Model 1: AdaptiveCalendarSpline (Global Panel Piecewise-Linear Knot Spline)
# ---------------------------------------------------------------------------
class AdaptiveCalendarSpline(nn.Module):
    def __init__(
        self,
        n_series: int,
        n_stores: int,
        n_families: int,
        n_exog: int,
        n_hol: int,
        t_max: int,
        n_knots: int = 18,
    ) -> None:
        super().__init__()
        self.n_knots = n_knots
        self.register_buffer("knots", torch.linspace(0.0, float(t_max), n_knots))

        # Per-series piecewise-linear trend & level
        self.series_knots = nn.Parameter(torch.zeros(n_series, n_knots))
        self.series_dow = nn.Parameter(torch.zeros(n_series, 7))
        self.series_promo = nn.Parameter(torch.zeros(n_series, 3))  # promo_log, has_promo, promo_ma7

        # Shared embeddings for smooth generalization & seasonal/exog interactions
        self.emb_sf = nn.Embedding(n_series, 24)
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_families, 16)
        nn.init.normal_(self.emb_sf.weight, std=0.05)
        nn.init.normal_(self.emb_s.weight, std=0.05)
        nn.init.normal_(self.emb_f.weight, std=0.05)

        in_dim = 24 + 12 + 16 + n_exog + n_hol + 4  # +4 promo features
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def spline_eval(self, t_idx: torch.Tensor, sf_idx: torch.Tensor) -> torch.Tensor:
        # Linear interpolation between adjacent knots
        t_f = t_idx.float().clamp(0.0, self.knots[-1])
        step = self.knots[1] - self.knots[0]
        pos = (t_f / step).clamp(0.0, float(self.n_knots - 1) - 1e-5)
        k0 = pos.long()
        k1 = k0 + 1
        w1 = pos - k0.float()
        w0 = 1.0 - w1
        v0 = self.series_knots[sf_idx, k0]
        v1 = self.series_knots[sf_idx, k1]
        return w0 * v0 + w1 * v1

    def forward(
        self,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        f_idx: torch.Tensor,
        dow: torch.Tensor,
        exog: torch.Tensor,
        hol: torch.Tensor,
        promo_feats: torch.Tensor,  # (B, 4): [promo_log, has_promo, promo_ma7, promo_diff1]
    ) -> torch.Tensor:
        sf_idx = s_idx * 33 + f_idx
        base = self.spline_eval(t_idx, sf_idx) + self.series_dow[sf_idx, dow]
        p_eff = (self.series_promo[sf_idx] * promo_feats[:, :3]).sum(dim=-1)

        h_in = torch.cat(
            [self.emb_sf(sf_idx), self.emb_s(s_idx), self.emb_f(f_idx), exog, hol, promo_feats],
            dim=-1,
        )
        res = self.net(h_in).squeeze(-1)
        return F.softplus(base + p_eff + res)

    def smoothness_loss(self) -> torch.Tensor:
        # Second-difference penalty on piecewise-linear knot slopes
        d2 = self.series_knots[:, 2:] - 2.0 * self.series_knots[:, 1:-1] + self.series_knots[:, :-2]
        return (d2 ** 2).mean()


def train_eval_spline(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_start_idx: int,
    eval_end_idx: int,
    device: torch.device,
) -> np.ndarray:
    """Train AdaptiveCalendarSpline on [max(0, train_end-800) .. train_end], predict [eval_start..eval_end]."""
    raw_sales = data["raw_sales"]
    valid_store = data["valid_store"]
    first_open = data["first_open_idx"]
    is_quake = data["is_quake_acute"]
    promo_log = data["promo_log"]
    promos = data["promos"]
    promo_ma7 = data["promo_ma7"]
    promo_diff1 = data["promo_diff1"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]

    T, n_stores, n_fam = raw_sales.shape
    n_series = n_stores * n_fam
    start_t = max(0, train_end_idx - 820)

    # Build clean training mask (T_sub, 54, 33)
    t_range = np.arange(start_t, train_end_idx + 1, dtype=np.int32)
    mask_ts = valid_store[t_range] & (~is_quake[t_range][:, None]) & (t_range[:, None] >= first_open[None, :])
    t_pos, s_pos = np.where(mask_ts)
    t_abs = t_range[t_pos]

    # Expand across 33 families
    n_ts = len(t_abs)
    tr_t = np.repeat(t_abs, n_fam)
    tr_s = np.repeat(s_pos.astype(np.int64), n_fam)
    tr_f = np.tile(np.arange(n_fam, dtype=np.int64), n_ts)
    tr_y = np.log1p(raw_sales[tr_t, tr_s, tr_f])

    # Recency weights
    age = np.maximum(train_end_idx - tr_t, 0).astype(np.float32)
    tr_w = np.power(0.5, age / 300.0).astype(np.float32)

    # Move static lookup tables to GPU for zero-copy indexing!
    exog_g = torch.tensor(exog_day, device=device, dtype=torch.float32)
    hol_g = torch.tensor(hol_store, device=device, dtype=torch.float32)
    plog_g = torch.tensor(promo_log, device=device, dtype=torch.float32)
    phas_g = torch.tensor((promos > 0).astype(np.float32), device=device, dtype=torch.float32)
    pma7_g = torch.tensor(promo_ma7, device=device, dtype=torch.float32)
    pd1_g = torch.tensor(promo_diff1, device=device, dtype=torch.float32)

    tr_t_g = torch.tensor(tr_t, device=device, dtype=torch.long)
    tr_s_g = torch.tensor(tr_s, device=device, dtype=torch.long)
    tr_f_g = torch.tensor(tr_f, device=device, dtype=torch.long)
    tr_y_g = torch.tensor(tr_y, device=device, dtype=torch.float32)
    tr_w_g = torch.tensor(tr_w, device=device, dtype=torch.float32)

    model = AdaptiveCalendarSpline(
        n_series=n_series,
        n_stores=n_stores,
        n_families=n_fam,
        n_exog=exog_day.shape[1],
        n_hol=hol_store.shape[2],
        t_max=train_end_idx,
        n_knots=24,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    epochs = 18
    batch_size = 32768
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(tr_t)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            bt = tr_t_g[idx]
            bs = tr_s_g[idx]
            bf = tr_f_g[idx]
            by = tr_y_g[idx]
            bw = tr_w_g[idx]
            bdow = bt % 7
            bp = torch.stack(
                [plog_g[bt, bs, bf], phas_g[bt, bs, bf], pma7_g[bt, bs, bf], pd1_g[bt, bs, bf]],
                dim=-1,
            )
            pred = model(bt, bs, bf, bdow, exog_g[bt], hol_g[bt, bs], bp)
            loss = (bw * (pred - by) ** 2).mean() + 0.05 * model.smoothness_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # Predict on [eval_start_idx .. eval_end_idx] for all (54, 33)
    model.eval()
    ev_t_arr = np.arange(eval_start_idx, eval_end_idx + 1, dtype=np.int64)
    out = np.zeros((len(ev_t_arr), n_stores, n_fam), dtype=np.float32)
    with torch.no_grad():
        for k, t_val in enumerate(ev_t_arr):
            bs = torch.repeat_interleave(torch.arange(n_stores, device=device), n_fam)
            bf = torch.tile(torch.arange(n_fam, device=device), (n_stores,))
            bt = torch.full_like(bs, int(t_val))
            bdow = bt % 7
            bp = torch.stack(
                [plog_g[bt, bs, bf], phas_g[bt, bs, bf], pma7_g[bt, bs, bf], pd1_g[bt, bs, bf]],
                dim=-1,
            )
            pred_z = model(bt, bs, bf, bdow, exog_g[bt], hol_g[bt, bs], bp)
            out[k] = torch.expm1(pred_z).view(n_stores, n_fam).cpu().numpy()

    del model, opt, sched, tr_t_g, tr_s_g, tr_f_g, tr_y_g, tr_w_g
    del exog_g, hol_g, plog_g, phas_g, pma7_g, pd1_g
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Model 2: DirectSeqConvGRU (56d Causal Encoder -> 16d Future Schedule Decoder)
# ---------------------------------------------------------------------------
class DirectSeqConvGRU(nn.Module):
    def __init__(self, hist_dim: int, fut_dim: int, n_stores: int, n_families: int) -> None:
        super().__init__()
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_families, 16)
        self.emb_sf = nn.Embedding(n_stores * n_families, 16)

        self.conv = nn.Sequential(
            nn.Conv1d(hist_dim, 48, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.gru = nn.GRU(48, 64, num_layers=1, batch_first=True)

        dec_in = 64 + 12 + 16 + 16 + fut_dim
        self.dec = nn.Sequential(
            nn.Linear(dec_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.head_dir = nn.Linear(64, 1)
        self.head_pos = nn.Linear(64, 1)
        self.head_mag = nn.Linear(64, 1)

    def forward(
        self,
        x_hist: torch.Tensor,  # (B, 56, hist_dim)
        x_fut: torch.Tensor,   # (B, 16, fut_dim)
        s_idx: torch.Tensor,   # (B,)
        f_idx: torch.Tensor,   # (B,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_c = self.conv(x_hist.transpose(1, 2)).transpose(1, 2)
        _, h_last = self.gru(h_c)  # (1, B, 64)
        h_enc = h_last.squeeze(0)

        sf_idx = s_idx * 33 + f_idx
        static = torch.cat([h_enc, self.emb_s(s_idx), self.emb_f(f_idx), self.emb_sf(sf_idx)], dim=-1)
        static_exp = static.unsqueeze(1).expand(-1, x_fut.shape[1], -1)
        dec_out = self.dec(torch.cat([static_exp, x_fut], dim=-1))

        z_dir = F.softplus(self.head_dir(dec_out).squeeze(-1))
        logit_pos = self.head_pos(dec_out).squeeze(-1)
        z_mag = F.softplus(self.head_mag(dec_out).squeeze(-1))
        return z_dir, logit_pos, z_mag


def train_eval_seqgru(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
) -> np.ndarray:
    """Train DirectSeqConvGRU on multi-year origins, predict 16 horizons from eval_origin_t0."""
    raw_sales = data["raw_sales"]
    valid_store = data["valid_store"]
    first_open = data["first_open_idx"]
    is_quake = data["is_quake_acute"]
    promo_log = data["promo_log"]
    promo_diff1 = data["promo_diff1"]
    promo_store_sum = data["promo_store_sum"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]

    T, n_stores, n_fam = raw_sales.shape
    z_all = np.log1p(raw_sales).astype(np.float32)
    z_all[train_end_idx + 1 :] = 0.0  # strict causal masking!
    pos_all = (raw_sales > 0).astype(np.float32)
    pos_all[train_end_idx + 1 :] = 0.0

    # Precompute daily tensors on GPU for fast slice assembly
    z_g = torch.tensor(z_all, device=device)  # (T, 54, 33)
    pos_g = torch.tensor(pos_all, device=device)
    vs_g = torch.tensor(valid_store.astype(np.float32), device=device)
    vs_g[train_end_idx + 1 :] = 0.0
    plog_g = torch.tensor(promo_log, device=device)
    pd1_g = torch.tensor(promo_diff1, device=device)
    psum_g = torch.tensor(promo_store_sum, device=device)
    exog_g = torch.tensor(exog_day[:, :18], device=device)  # first 18 exog cols (calendar/Fourier/oil/payday)
    hol_any_g = torch.tensor((hol_store.sum(axis=-1) > 0).astype(np.float32), device=device)  # (T, 54)

    # Origins: sparse 2015-2016/early-2017 + dense recent 120d
    last_origin = train_end_idx - 16
    old_start = max(120, train_end_idx - 760)
    mid_start = max(old_start, train_end_idx - 120)
    origins = np.concatenate([
        np.arange(old_start, mid_start, 10, dtype=np.int32),
        np.arange(mid_start, last_origin + 1, 2, dtype=np.int32),
    ])

    # Filter valid (origin, store) pairs where at least 12 of 16 horizon days are open & non-quake
    valid_pairs = []
    for o in origins:
        fut_t = np.arange(o + 1, o + 17)
        ok_s = (
            valid_store[fut_t].all(axis=0)
            & (~is_quake[fut_t].any())
            & (o >= first_open)
        )
        for s in np.where(ok_s)[0]:
            valid_pairs.append((o, int(s)))
    valid_pairs = np.array(valid_pairs, dtype=np.int32)

    # Expand across 33 families -> (N, 3): [origin, store, family]
    n_vp = len(valid_pairs)
    all_o = np.repeat(valid_pairs[:, 0], n_fam)
    all_s = np.repeat(valid_pairs[:, 1], n_fam)
    all_f = np.tile(np.arange(n_fam, dtype=np.int32), n_vp)

    all_o_g = torch.tensor(all_o, device=device, dtype=torch.long)
    all_s_g = torch.tensor(all_s, device=device, dtype=torch.long)
    all_f_g = torch.tensor(all_f, device=device, dtype=torch.long)

    hist_len = 56
    hist_dim = 4 + 18 + 1  # z, pos, valid_store, plog, exog(18), hol_any
    fut_dim = 4 + 18 + 1   # plog, pd1, psum, horizon_norm, exog(18), hol_any

    model = DirectSeqConvGRU(hist_dim, fut_dim, n_stores, n_fam).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 18
    batch_size = 2048
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    h_offsets = torch.arange(-hist_len + 1, 1, device=device, dtype=torch.long)  # [-55..0]
    f_offsets = torch.arange(1, HORIZON + 1, device=device, dtype=torch.long)   # [1..16]
    h_norm = (f_offsets.float() / 16.0).view(1, HORIZON, 1)

    def gather_batch(bo: torch.Tensor, bs: torch.Tensor, bf: torch.Tensor):
        ht = bo.unsqueeze(1) + h_offsets.unsqueeze(0)  # (B, 56)
        bs_h = bs.unsqueeze(1).expand(-1, hist_len)
        bf_h = bf.unsqueeze(1).expand(-1, hist_len)
        xh = torch.cat(
            [
                z_g[ht, bs_h, bf_h].unsqueeze(-1),
                pos_g[ht, bs_h, bf_h].unsqueeze(-1),
                vs_g[ht, bs_h].unsqueeze(-1),
                plog_g[ht, bs_h, bf_h].unsqueeze(-1),
                exog_g[ht],
                hol_any_g[ht, bs_h].unsqueeze(-1),
            ],
            dim=-1,
        )

        ft = bo.unsqueeze(1) + f_offsets.unsqueeze(0)  # (B, 16)
        bs_f = bs.unsqueeze(1).expand(-1, HORIZON)
        bf_f = bf.unsqueeze(1).expand(-1, HORIZON)
        xf = torch.cat(
            [
                plog_g[ft, bs_f, bf_f].unsqueeze(-1),
                pd1_g[ft, bs_f, bf_f].unsqueeze(-1),
                psum_g[ft, bs_f].unsqueeze(-1),
                h_norm.expand(len(bo), -1, -1),
                exog_g[ft],
                hol_any_g[ft, bs_f].unsqueeze(-1),
            ],
            dim=-1,
        )
        return xh, xf, ft, bs_f, bf_f

    n_tr = len(all_o_g)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            bo, bs, bf = all_o_g[idx], all_s_g[idx], all_f_g[idx]
            xh, xf, ft, bs_f, bf_f = gather_batch(bo, bs, bf)
            yt = z_g[ft, bs_f, bf_f]
            yp = pos_g[ft, bs_f, bf_f]

            age = (train_end_idx - bo).float().clamp(min=0.0)
            bw = torch.pow(0.5, age / 270.0).unsqueeze(1)

            z_dir, logit_pos, z_mag = model(xh, xf, bs, bf)
            loss_dir = (bw * (z_dir - yt) ** 2).mean()
            loss_bce = (bw * F.binary_cross_entropy_with_logits(logit_pos, yp, reduction="none")).mean()
            mask_p = (yp > 0.5).float()
            loss_mag = (bw * mask_p * (z_mag - yt) ** 2).sum() / (bw * mask_p).sum().clamp(min=1.0)
            loss = loss_dir + 0.25 * loss_bce + 0.5 * loss_mag

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    # Predict from eval_origin_t0 for all (54, 33)
    model.eval()
    with torch.no_grad():
        bs = torch.repeat_interleave(torch.arange(n_stores, device=device), n_fam)
        bf = torch.tile(torch.arange(n_fam, device=device), (n_stores,))
        bo = torch.full_like(bs, int(eval_origin_t0))
        xh, xf, _, _, _ = gather_batch(bo, bs, bf)
        z_dir, logit_pos, z_mag = model(xh, xf, bs, bf)
        p_pos = torch.sigmoid(logit_pos)
        z_comb = 0.5 * z_dir + 0.5 * (p_pos * z_mag)
        # Reshape (54*33, 16) -> (16, 54, 33)
        out = torch.expm1(z_comb).view(n_stores, n_fam, HORIZON).permute(2, 0, 1).cpu().numpy()

    del model, opt, sched, z_g, pos_g, vs_g, plog_g, pd1_g, psum_g, exog_g, hol_any_g
    del all_o_g, all_s_g, all_f_g
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Model 3: PanelHurdleResidualNet (Causal Summary + Entity Embeddings + Hurdle)
# ---------------------------------------------------------------------------
class PanelHurdleResidualNet(nn.Module):
    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int]) -> None:
        super().__init__()
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 6) for c in n_meta])

        in_dim = n_num + 12 + 16 + 16 + 6 * len(n_meta)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.block1 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 256))
        self.block2 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 256))
        self.norm_out = nn.LayerNorm(256)

        self.head_dir = nn.Linear(256, 1)
        self.head_pos = nn.Linear(256, 1)
        self.head_mag = nn.Linear(256, 1)

    def forward(self, x_num: torch.Tensor, cats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_idx, f_idx = cats[:, 0], cats[:, 1]
        sf_idx = s_idx * 33 + f_idx
        embs = [self.emb_s(s_idx), self.emb_f(f_idx), self.emb_sf(sf_idx)]
        for j, m in enumerate(self.emb_meta):
            embs.append(m(cats[:, 2 + j]))
        h = self.in_proj(torch.cat([x_num] + embs, dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        h = F.silu(self.norm_out(h))
        return F.softplus(self.head_dir(h).squeeze(-1)), self.head_pos(h).squeeze(-1), F.softplus(self.head_mag(h).squeeze(-1))


def train_eval_hurdlenet(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
) -> np.ndarray:
    """Train PanelHurdleResidualNet using GPU-computed causal rolling features."""
    raw_sales = data["raw_sales"]
    valid_store = data["valid_store"]
    first_open = data["first_open_idx"]
    is_quake = data["is_quake_acute"]
    promo_log = data["promo_log"]
    promo_ma7 = data["promo_ma7"]
    promo_diff1 = data["promo_diff1"]
    promo_store_sum = data["promo_store_sum"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]
    store_meta = data["store_meta"]

    T, n_stores, n_fam = raw_sales.shape
    z_all = np.log1p(raw_sales).astype(np.float32)
    z_all[train_end_idx + 1 :] = 0.0
    pos_all = (raw_sales > 0).astype(np.float32)
    pos_all[train_end_idx + 1 :] = 0.0
    vs_clean = valid_store.astype(np.float32).copy()
    vs_clean[train_end_idx + 1 :] = 0.0

    # Causal prefix sums (T+1, 54, 33) on CPU float32
    pz = np.concatenate([np.zeros((1, n_stores, n_fam), dtype=np.float32), np.cumsum(z_all, axis=0)], axis=0)
    pp = np.concatenate([np.zeros((1, n_stores, n_fam), dtype=np.float32), np.cumsum(pos_all, axis=0)], axis=0)
    pv = np.concatenate([np.zeros((1, n_stores), dtype=np.float32), np.cumsum(vs_clean, axis=0)], axis=0)

    # Same-weekday prefix sums
    pz7 = np.zeros((T + 7, n_stores, n_fam), dtype=np.float32)
    pp7 = np.zeros((T + 7, n_stores, n_fam), dtype=np.float32)
    pv7 = np.zeros((T + 7, n_stores), dtype=np.float32)
    for r in range(7):
        idx_r = np.arange(r, T, 7)
        pz7[idx_r + 7] = np.cumsum(z_all[idx_r], axis=0)
        pp7[idx_r + 7] = np.cumsum(pos_all[idx_r], axis=0)
        pv7[idx_r + 7] = np.cumsum(vs_clean[idx_r], axis=0)

    def build_pairs_features(origins: np.ndarray, is_tr: bool):
        o_flat = np.repeat(origins, HORIZON)
        h_flat = np.tile(np.arange(1, HORIZON + 1, dtype=np.int32), len(origins))
        t_flat = o_flat + h_flat
        n_p = len(o_flat)
        end1 = o_flat + 1

        def w1(win):
            lo = np.maximum(end1 - win, 0)
            c = np.maximum((pv[end1] - pv[lo])[:, :, None], 1.0)
            return (pz[end1] - pz[lo]) / c, (pp[end1] - pp[lo]) / c

        m7, pr7 = w1(7)
        m28, pr28 = w1(28)
        m91, pr91 = w1(91)
        m182, pr182 = w1(182)
        m365, _ = w1(365)

        last_sw = t_flat - 7 * ((h_flat + 6) // 7)
        end7 = last_sw + 7

        def w7(nw):
            lo7 = np.maximum(end7 - 7 * nw, end7 % 7)
            c7 = np.maximum((pv7[end7] - pv7[lo7])[:, :, None], 1.0)
            return (pz7[end7] - pz7[lo7]) / c7, (pp7[end7] - pp7[lo7]) / c7

        dm4, dpr4 = w7(4)
        dm16, _ = w7(16)
        sw1 = z_all[last_sw]
        sw2 = z_all[np.maximum(last_sw - 7, 0)]
        yoy = z_all[np.maximum(t_flat - 364, 0)]
        fam28 = np.repeat(m28.mean(axis=1, keepdims=True), n_stores, axis=1)

        ex = np.broadcast_to(exog_day[t_flat][:, None, None, :], (n_p, n_stores, n_fam, exog_day.shape[1]))
        hl = np.broadcast_to(hol_store[t_flat][:, :, None, :], (n_p, n_stores, n_fam, hol_store.shape[2]))
        hf = np.broadcast_to((h_flat / 16.0)[:, None, None].astype(np.float32), (n_p, n_stores, n_fam))
        psum = np.repeat(promo_store_sum[t_flat][:, :, None], n_fam, axis=2)

        core = np.stack(
            [
                m7, m28, m91, m182, m365, pr7, pr28, pr91, pr182,
                dm4, dpr4, dm16, sw1, sw2, yoy, fam28,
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

        X_out = feat.reshape(-1, feat.shape[-1])[km]
        c_out = cats.reshape(-1, 6)[km]
        y_out = z_all[t_flat].ravel()[km]
        t_out = np.broadcast_to(t_flat[:, None, None], (n_p, n_stores, n_fam)).ravel()[km]
        return X_out, c_out, y_out, t_out

    last_origin = train_end_idx - 16
    old_start = max(365, train_end_idx - 760)
    mid_start = max(old_start, train_end_idx - 120)
    origins = np.concatenate([
        np.arange(old_start, mid_start, 10, dtype=np.int32),
        np.arange(mid_start, last_origin + 1, 2, dtype=np.int32),
    ])

    Xp, cp, yp, tp = [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, tb = build_pairs_features(origins[i : i + 8], is_tr=True)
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

    X_ev, c_ev, _, _ = build_pairs_features(np.array([eval_origin_t0], dtype=np.int32), is_tr=False)
    X_ev = (X_ev - mu) / sd

    w_tr = np.power(0.5, np.maximum(train_end_idx - t_tr, 0).astype(np.float32) / 270.0).astype(np.float32)

    X_tr_g = torch.tensor(X_tr, device=device, dtype=torch.float32)
    c_tr_g = torch.tensor(c_tr, device=device, dtype=torch.long)
    y_tr_g = torch.tensor(y_tr, device=device, dtype=torch.float32)
    w_tr_g = torch.tensor(w_tr, device=device, dtype=torch.float32)
    del X_tr, c_tr, y_tr, t_tr, w_tr
    gc.collect()

    n_meta = [int(store_meta[:, j].max() + 1) for j in range(4)]
    model = PanelHurdleResidualNet(X_tr_g.shape[1], n_stores, n_fam, n_meta).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 16
    batch_size = 8192
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(X_tr_g)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            bx, bc, by, bw = X_tr_g[idx], c_tr_g[idx], y_tr_g[idx], w_tr_g[idx]
            bp = (by > 0.0).float()
            z_dir, logit_pos, z_mag = model(bx, bc)
            loss_dir = (bw * (z_dir - by) ** 2).mean()
            loss_bce = (bw * F.binary_cross_entropy_with_logits(logit_pos, bp, reduction="none")).mean()
            mp = (bp > 0.5).float()
            loss_mag = (bw * mp * (z_mag - by) ** 2).sum() / (bw * mp).sum().clamp(min=1.0)
            loss = loss_dir + 0.25 * loss_bce + 0.5 * loss_mag
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        bx = torch.tensor(X_ev, device=device, dtype=torch.float32)
        bc = torch.tensor(c_ev, device=device, dtype=torch.long)
        z_dir, logit_pos, z_mag = model(bx, bc)
        p_pos = torch.sigmoid(logit_pos)
        z_comb = 0.5 * z_dir + 0.5 * (p_pos * z_mag)
        out = torch.expm1(z_comb).view(HORIZON, n_stores, n_fam).cpu().numpy()

    del model, opt, sched, X_tr_g, c_tr_g, y_tr_g, w_tr_g, bx, bc
    torch.cuda.empty_cache()
    return out


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v0.6 PyTorch Neural Suite on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    npz = np.load(DATA_PROCESSED_DIR / "panel_tensors.npz")
    data = {k: npz[k] for k in npz.files}

    oof_rows = []
    for k in range(len(data["fold_ids"])):
        ft0 = time.time()
        fold_id = int(data["fold_ids"][k])
        tr_end = int(data["fold_train_ends"][k])
        va_start = int(data["fold_val_starts"][k])
        va_end = int(data["fold_val_ends"][k])
        eval_origin = va_start - 1

        p_spline = train_eval_spline(data, tr_end, va_start, va_end, device)
        p_seqgru = train_eval_seqgru(data, tr_end, eval_origin, device)
        p_hurdle = train_eval_hurdlenet(data, tr_end, eval_origin, device)

        y_va = data["raw_sales"][va_start : va_end + 1].ravel()
        id_va = data["train_id_grid"][va_start : va_end + 1].ravel()
        ps, pg, ph = p_spline.ravel(), p_seqgru.ravel(), p_hurdle.ravel()
        pm = np.expm1((np.log1p(ps) + np.log1p(pg) + np.log1p(ph)) / 3.0)

        print(
            f"Fold {fold_id} | Spline={rmsle(y_va, ps):.5f} | SeqGRU={rmsle(y_va, pg):.5f} | "
            f"HurdleNet={rmsle(y_va, ph):.5f} | NN_Mean={rmsle(y_va, pm):.5f} | {time.time()-ft0:.1f}s",
            flush=True,
        )

        oof_rows.append(
            pd.DataFrame(
                {
                    "id": id_va,
                    "fold": fold_id,
                    "sales": y_va,
                    "pred_v06_nn_spline": ps,
                    "pred_v06_nn_seqgru": pg,
                    "pred_v06_nn_hurdle": ph,
                    "pred_v06_nn_mean": pm,
                }
            )
        )

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v0.6 PyTorch Neural 4-Fold OOF Summary ===", flush=True)
    for col in ["pred_v06_nn_spline", "pred_v06_nn_seqgru", "pred_v06_nn_hurdle", "pred_v06_nn_mean"]:
        print(f"  {col}: {rmsle(y_all, oof_df[col].to_numpy()):.5f}", flush=True)
    oof_df.to_csv(DATA_PROCESSED_DIR / "oof_v06_neural.csv", index=False)

    # Full test
    tt0 = time.time()
    tr_end = int(data["train_end_idx"])
    te_start = tr_end + 1
    te_end = te_start + HORIZON - 1
    p_spline_te = train_eval_spline(data, tr_end, te_start, te_end, device)
    p_seqgru_te = train_eval_seqgru(data, tr_end, tr_end, device)
    p_hurdle_te = train_eval_hurdlenet(data, tr_end, tr_end, device)

    ps, pg, ph = p_spline_te.ravel(), p_seqgru_te.ravel(), p_hurdle_te.ravel()
    pm = np.expm1((np.log1p(ps) + np.log1p(pg) + np.log1p(ph)) / 3.0)
    id_te = data["test_id_grid"][te_start : te_end + 1].ravel()
    test_df = pd.DataFrame(
        {
            "id": id_te,
            "pred_v06_nn_spline": ps,
            "pred_v06_nn_seqgru": pg,
            "pred_v06_nn_hurdle": ph,
            "pred_v06_nn_mean": pm,
        }
    )
    test_df.to_csv(DATA_PROCESSED_DIR / "test_v06_neural.csv", index=False)
    print(f"Saved v0.6 Neural Test ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
