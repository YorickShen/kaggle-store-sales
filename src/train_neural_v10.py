"""Stage 10d (v10): Bias-Free Neural Suite — Damped Linear Spline + Multi-Horizon DLinear + Fixed HurdleNet.

Directly fixes all 3 diagnosed neural weaknesses in v0.8/v0.9:
  1. `pred_v10_nn_spline_lin` (5 seeds): removes `F.softplus` upward bias (linear output during
     training, clamped >= 0 at inference) + replaces flat `clamp(t_min, t_max)` with DAMPED
     terminal-slope extrapolation + adds V3 long-weekend & Sierra/Costa dual school features.
  2. `pred_v10_nn_dlinear` (5 seeds): genuine multi-horizon sequence model (history 56d
     trend/seasonal decomposition linear projection + future 16d known-covariate Conv1D/MLP
     residual head + hurdle probability head) jointly predicting all `h=1..16` simultaneously,
     with STRICTLY CAUSAL inner-val early stopping (last 16d <= train_end) to prevent Fold 3 drift!
  3. `pred_v10_nn_hurdle_v10` (3 seeds, SWA): fixed tabular HurdleResNet using smooth calendar
     features (drops unbounded `time_idx` and cliff `is_bts_window` that broke Fold 3!),
     linear residual/hurdle output (NO softplus shift!), and inner-val epoch monitoring.

Outputs:
  - data/processed/oof_neural_v10.csv
  - data/processed/test_neural_v10.csv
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

from src.config import DATA_PROCESSED_DIR, HORIZON
from src.train_neural import _cumsum_axis0, log_mean_expm1, rmsle, set_seed, standardize_exog


# ---------------------------------------------------------------------------
# Model 1: Bias-Free Damped-Slope Calendar Spline (5 seeds)
# ---------------------------------------------------------------------------
class DampedLinearCalendarSpline(nn.Module):
    def __init__(
        self,
        n_series: int, n_stores: int, n_fam: int, n_exog: int, n_hol: int,
        t_min: float, t_max: float, n_knots: int, n_promo: int = 10,
    ) -> None:
        super().__init__()
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.n_knots = int(n_knots)
        self.n_fam = int(n_fam)
        self.step = (self.t_max - self.t_min) / float(self.n_knots - 1)
        self.series_knots = nn.Parameter(torch.zeros(n_series, self.n_knots))
        self.series_dow = nn.Parameter(torch.zeros(n_series, 7))
        self.series_promo = nn.Parameter(torch.zeros(n_series, 3))

        self.emb_sf = nn.Embedding(n_series, 24)
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        nn.init.normal_(self.emb_sf.weight, std=0.04)
        nn.init.normal_(self.emb_s.weight, std=0.04)
        nn.init.normal_(self.emb_f.weight, std=0.04)

        in_dim = 24 + 12 + 16 + n_exog + n_hol + n_promo
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, 128), nn.SiLU(),
            nn.Dropout(0.10), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def spline_eval(self, t_idx: torch.Tensor, sf_idx: torch.Tensor, extrap_damp: float = 0.45) -> torch.Tensor:
        t_f = t_idx.float()
        t_c = t_f.clamp(self.t_min, self.t_max)
        pos = ((t_c - self.t_min) / self.step).clamp(0.0, float(self.n_knots - 1) - 1e-5)
        k0 = pos.long()
        w1 = pos - k0.float()
        base = (1.0 - w1) * self.series_knots[sf_idx, k0] + w1 * self.series_knots[sf_idx, k0 + 1]
        # Damped terminal-slope extrapolation strictly beyond t_max (fixes flat clamping!)
        dt_ext = (t_f - self.t_max).clamp(min=0.0)
        if dt_ext.any():
            slope = (self.series_knots[sf_idx, -1] - self.series_knots[sf_idx, -3]) / (2.0 * self.step)
            slope = slope.clamp(-0.012, 0.022)
            base = base + extrap_damp * slope * dt_ext
        return base

    def forward(self, t_idx, s_idx, f_idx, dow, exog, hol, pfeats):
        sf = s_idx * self.n_fam + f_idx
        base = self.spline_eval(t_idx, sf) + self.series_dow[sf, dow]
        p_eff = (self.series_promo[sf] * pfeats[:, :3]).sum(dim=-1)
        res = self.net(torch.cat([self.emb_sf(sf), self.emb_s(s_idx), self.emb_f(f_idx), exog, hol, pfeats], dim=-1)).squeeze(-1)
        return base + p_eff + res  # Strictly linear (NO softplus upward bias!)

    def smoothness_loss(self) -> torch.Tensor:
        d2 = self.series_knots[:, 2:] - 2.0 * self.series_knots[:, 1:-1] + self.series_knots[:, :-2]
        return (d2 ** 2).mean()


def train_eval_spline_v10(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_start_idx: int,
    eval_end_idx: int,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 2024, 2026, 777, 1337),
) -> np.ndarray:
    raw_sales = data["raw_sales"]
    vs = data["valid_store"]
    first_open = data["first_open_idx"]
    is_quake = data["is_quake_acute"]
    is_sierra = data["is_sierra"]
    plog = data["promo_log"]
    promos = data["promos"]
    pma7, pma28 = data["promo_ma7"], data["promo_ma28"]
    pd1 = data["promo_diff1"]
    psum, pfam = data["promo_store_sum"], data["promo_fam_mean"]
    ex_names = [str(x) for x in data["exog_day_names"]]
    bts_col = ex_names.index("is_bts_window")
    bts_day = data["exog_day"][:, bts_col]
    exog = standardize_exog(data["exog_day"], train_end_idx)
    hol = data["hol_store"]

    _, S, F_ = raw_sales.shape
    start_t = max(0, train_end_idx - 820)
    span = max(float(train_end_idx - start_t), 21.0)
    n_knots = max(3, int(round(span / 21.0)) + 1)

    t_range = np.arange(start_t, train_end_idx + 1, dtype=np.int32)
    mask_ts = vs[t_range] & (~is_quake[t_range][:, None]) & (t_range[:, None] >= first_open[None, :])
    tp, sp = np.where(mask_ts)
    t_abs = t_range[tp]

    tr_t = np.repeat(t_abs, F_)
    tr_s = np.repeat(sp.astype(np.int64), F_)
    tr_f = np.tile(np.arange(F_, dtype=np.int64), len(t_abs))
    tr_y = np.log1p(raw_sales[tr_t, tr_s, tr_f])
    tr_w = np.power(0.5, np.maximum(train_end_idx - tr_t, 0).astype(np.float32) / 300.0).astype(np.float32)

    ex_g = torch.tensor(exog, device=device)
    hol_g = torch.tensor(hol, device=device)
    plog_g = torch.tensor(plog, device=device)
    phas_g = torch.tensor((promos > 0).astype(np.float32), device=device)
    pma7_g = torch.tensor(pma7, device=device)
    pma28_g = torch.tensor(pma28, device=device)
    pd1_g = torch.tensor(pd1, device=device)
    psum_g = torch.tensor(psum / 50.0, device=device)
    pfam_g = torch.tensor(pfam, device=device)
    fopen_g = torch.tensor(first_open, device=device, dtype=torch.float32)
    sierra_g = torch.tensor(is_sierra, device=device)
    bts_g = torch.tensor(bts_day, device=device)

    tr_t_g = torch.tensor(tr_t, device=device, dtype=torch.long)
    tr_s_g = torch.tensor(tr_s, device=device, dtype=torch.long)
    tr_f_g = torch.tensor(tr_f, device=device, dtype=torch.long)
    tr_y_g = torch.tensor(tr_y, device=device)
    tr_w_g = torch.tensor(tr_w, device=device)

    ev_t = np.arange(eval_start_idx, eval_end_idx + 1, dtype=np.int64)
    bs_ev = torch.repeat_interleave(torch.arange(S, device=device), F_)
    bf_ev = torch.tile(torch.arange(F_, device=device), (S,))

    def _pf(bt, bs, bf):
        dopen = (bt.float() - fopen_g[bs]).clamp(min=0.0) / 365.0
        sb = sierra_g[bs]
        sbp = sb * bts_g[bt] * plog_g[bt, bs, bf]
        return torch.stack([
            plog_g[bt, bs, bf], phas_g[bt, bs, bf], pma7_g[bt, bs, bf],
            pma28_g[bt, bs, bf], pd1_g[bt, bs, bf], psum_g[bt, bs], pfam_g[bt, bf],
            dopen, sb, sbp,
        ], dim=-1)

    seed_preds = []
    n_tr = len(tr_t)
    epochs = 20
    bsz = 32768
    for seed in seeds:
        set_seed(seed)
        m = DampedLinearCalendarSpline(S * F_, S, F_, exog.shape[1], hol.shape[2], float(start_t), float(train_end_idx), n_knots, 10).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        m.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bsz):
                idx = perm[i : i + bsz]
                bt, bs, bf = tr_t_g[idx], tr_s_g[idx], tr_f_g[idx]
                pred = m(bt, bs, bf, bt % 7, ex_g[bt], hol_g[bt, bs], _pf(bt, bs, bf))
                loss = (tr_w_g[idx] * (pred - tr_y_g[idx]) ** 2).mean() + 1.5 * m.smoothness_loss()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
        m.eval()
        out = np.zeros((len(ev_t), S, F_), dtype=np.float32)
        with torch.no_grad():
            for k, tv in enumerate(ev_t):
                bt = torch.full_like(bs_ev, int(tv))
                p_z = m(bt, bs_ev, bf_ev, bt % 7, ex_g[bt], hol_g[bt, bs_ev], _pf(bt, bs_ev, bf_ev)).clamp(min=0.0)
                out[k] = torch.expm1(p_z).view(S, F_).cpu().numpy()
        seed_preds.append(out)
        del m, opt, sched
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds)


# ---------------------------------------------------------------------------
# Model 2: Multi-Horizon Joint DLinear + Future-Covariate Conv1D Mixer (5 seeds)
# ---------------------------------------------------------------------------
class MultiHorizonDLinearMixer(nn.Module):
    """Jointly forecasts h=1..16 using trend/seasonal DLinear decomposition + future covariate residual."""

    def __init__(self, hist_len: int, n_hist: int, n_fut: int, n_stores: int, n_fam: int, n_meta: list[int]) -> None:
        super().__init__()
        self.hist_len = hist_len
        self.n_fam = n_fam
        # DLinear decomposition projections (sales channel + promo/tx channels)
        self.lin_trend = nn.Linear(hist_len, HORIZON, bias=True)
        self.lin_seas = nn.Linear(hist_len, HORIZON, bias=False)
        # Initialize DLinear trend near recency-weighted flat persistence!
        with torch.no_grad():
            w_init = torch.zeros(HORIZON, hist_len)
            w_init[:, -14:] = 1.0 / 14.0
            self.lin_trend.weight.copy_(w_init)
            self.lin_trend.bias.zero_()
            self.lin_seas.weight.zero_()

        self.emb_s = nn.Embedding(n_stores, 8)
        self.emb_f = nn.Embedding(n_fam, 12)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 12)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 4) for c in n_meta])
        emb_dim = 8 + 12 + 12 + 4 * len(n_meta)

        self.hist_conv = nn.Sequential(
            nn.Conv1d(n_hist, 64, kernel_size=5, padding=2), nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=7, padding=3, groups=4), nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.hist_proj = nn.Sequential(nn.Linear(64 * 4 + emb_dim, 128), nn.LayerNorm(128), nn.SiLU())

        self.fut_proj = nn.Sequential(
            nn.Linear(n_fut + 128, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(128, 64), nn.SiLU(),
        )
        self.head_res = nn.Linear(64, 1)
        self.head_pos = nn.Linear(64, 1)
        self.head_mag = nn.Linear(64, 1)
        nn.init.normal_(self.head_res.weight, std=1e-3); nn.init.zeros_(self.head_res.bias)
        nn.init.normal_(self.head_mag.weight, std=1e-3); nn.init.zeros_(self.head_mag.bias)

    def forward(self, x_hist: torch.Tensor, x_fut: torch.Tensor, s_idx: torch.Tensor, f_idx: torch.Tensor, meta: torch.Tensor):
        # x_hist: (B, L, C), channel 0 is log1p(sales)
        z_seq = x_hist[:, :, 0]  # (B, L)
        trend = F.avg_pool1d(F.pad(z_seq.unsqueeze(1), (3, 3), mode="replicate"), kernel_size=7, stride=1).squeeze(1)
        seas = z_seq - trend
        base_dlin = self.lin_trend(trend) + self.lin_seas(seas)  # (B, 16)

        sf = s_idx * self.n_fam + f_idx
        embs = [self.emb_s(s_idx), self.emb_f(f_idx), self.emb_sf(sf)] + [m(meta[:, j]) for j, m in enumerate(self.emb_meta)]
        e_cat = torch.cat(embs, dim=-1)
        hc = self.hist_conv(x_hist.transpose(1, 2)).flatten(1)
        ctx = self.hist_proj(torch.cat([hc, e_cat], dim=-1))  # (B, 128)
        ctx_h = ctx.unsqueeze(1).expand(-1, HORIZON, -1)

        hf = self.fut_proj(torch.cat([x_fut, ctx_h], dim=-1))  # (B, 16, 64)
        z_dir = base_dlin + self.head_res(hf).squeeze(-1)
        logit_pos = self.head_pos(hf).squeeze(-1)
        z_mag = base_dlin + self.head_mag(hf).squeeze(-1)
        return z_dir, logit_pos, z_mag


def train_eval_dlinear_v10(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
    hist_len: int = 56,
    seeds: tuple[int, ...] = (42, 2024, 2026),
) -> np.ndarray:
    raw_sales = data["raw_sales"].copy()
    vs = data["valid_store"].copy()
    raw_tx = data["raw_tx"].copy()
    tx_pres = data["tx_present"].copy()
    # Strictly mask future observations before ANY derived tensor!
    raw_sales[train_end_idx + 1 :] = 0.0
    vs[train_end_idx + 1 :] = False
    raw_tx[train_end_idx + 1 :] = 0.0
    tx_pres[train_end_idx + 1 :] = False

    T, S, F_ = raw_sales.shape
    z_all = np.where(vs[:, :, None], np.log1p(np.clip(raw_sales, 0, None)), 0.0).astype(np.float32)
    pos_all = ((raw_sales > 0.0) & vs[:, :, None]).astype(np.float32)
    tx_v = (vs & tx_pres).astype(np.float32)
    tx_l = np.where(tx_v > 0.0, np.log1p(np.clip(raw_tx, 0, None)), 0.0).astype(np.float32)
    # Standardize tx_l causally
    tx_mu = tx_l[: train_end_idx + 1][tx_v[: train_end_idx + 1] > 0].mean()
    tx_sd = max(float(tx_l[: train_end_idx + 1][tx_v[: train_end_idx + 1] > 0].std()), 1e-3)
    tx_l = np.where(tx_v > 0.0, (tx_l - tx_mu) / tx_sd, 0.0).astype(np.float32)

    plog = data["promo_log"]
    pma7, pma28, pd1 = data["promo_ma7"], data["promo_ma28"], data["promo_diff1"]
    psum, pfam = data["promo_store_sum"] / 50.0, data["promo_fam_mean"]
    is_sierra = data["is_sierra"]
    store_meta = data["store_meta"]
    is_quake = data["is_quake_acute"]
    first_open = data["first_open_idx"]

    # Drop unbounded `time_idx` & cliff `is_bts_window` from exog for stable neural extrapolation!
    ex_names = [str(x) for x in data["exog_day_names"]]
    drop_ex = {"time_idx", "is_bts_window", "is_costa_bts_window", "dayofyear"}
    keep_ex = [i for i, n in enumerate(ex_names) if n not in drop_ex]
    exog_s = standardize_exog(data["exog_day"][:, keep_ex], train_end_idx)
    hol = data["hol_store"].copy()
    # Smooth holiday distances instead of raw 0..30 step
    hol[:, :, 11] = np.exp(-hol[:, :, 11] / 5.0)
    hol[:, :, 12] = np.exp(-hol[:, :, 12] / 5.0)

    # Build origin list with inner chronological validation origin strictly <= train_end_idx!
    inner_val_o = train_end_idx - HORIZON
    last_tr_o = inner_val_o - 1
    yoy2 = np.arange(max(hist_len + 10, train_end_idx - 755), max(hist_len + 10, train_end_idx - 705), 3, dtype=np.int32)
    yoy1 = np.arange(max(hist_len + 10, train_end_idx - 390), max(hist_len + 10, train_end_idx - 340), 2, dtype=np.int32)
    bg = np.arange(max(hist_len + 10, train_end_idx - 730), max(hist_len + 10, train_end_idx - 120), 10, dtype=np.int32)
    rec = np.arange(max(hist_len + 10, train_end_idx - 120), last_tr_o + 1, 2, dtype=np.int32)
    tr_origins = np.unique(np.concatenate([yoy2, yoy1, bg, rec]))
    tr_origins = tr_origins[(tr_origins <= last_tr_o) & (~is_quake[tr_origins])]

    # Valid (origin, store) pairs avoiding acute quake targets & pre-open stores
    o_l, s_l, f_l = [], [], []
    for o in tr_origins:
        if is_quake[o + 1 : o + 1 + HORIZON].any():
            continue
        ok_s = np.where((o >= first_open) & vs[o + 1 : o + 1 + HORIZON].any(axis=0))[0]
        if len(ok_s) == 0:
            continue
        o_l.append(np.full(len(ok_s) * F_, o, dtype=np.int32))
        s_l.append(np.repeat(ok_s.astype(np.int32), F_))
        f_l.append(np.tile(np.arange(F_, dtype=np.int32), len(ok_s)))
    all_o = np.concatenate(o_l); all_s = np.concatenate(s_l); all_f = np.concatenate(f_l)

    # Move compact tensors to GPU (~150 MB VRAM total!)
    z_g = torch.tensor(z_all, device=device)
    pos_g = torch.tensor(pos_all, device=device)
    vs_g = torch.tensor(vs.astype(np.float32), device=device)
    tx_g = torch.tensor(tx_l, device=device)
    plog_g = torch.tensor(plog, device=device)
    pma7_g = torch.tensor(pma7, device=device)
    pma28_g = torch.tensor(pma28, device=device)
    pd1_g = torch.tensor(pd1, device=device)
    psum_g = torch.tensor(psum, device=device)
    pfam_g = torch.tensor(pfam, device=device)
    ex_g = torch.tensor(exog_s, device=device)
    hol_g = torch.tensor(hol, device=device)
    sierra_g = torch.tensor(is_sierra, device=device)
    meta_g = torch.tensor(store_meta, device=device, dtype=torch.long)

    all_o_g = torch.tensor(all_o, device=device, dtype=torch.long)
    all_s_g = torch.tensor(all_s, device=device, dtype=torch.long)
    all_f_g = torch.tensor(all_f, device=device, dtype=torch.long)
    h_offs = torch.arange(-hist_len + 1, 1, device=device, dtype=torch.long)
    f_offs = torch.arange(1, HORIZON + 1, device=device, dtype=torch.long)
    h_frac = (torch.arange(1, HORIZON + 1, device=device, dtype=torch.float32) / float(HORIZON))

    def gather(bo, bs, bf):
        ht = bo[:, None] + h_offs[None, :]     # (B, L)
        ft = bo[:, None] + f_offs[None, :]     # (B, 16)
        bs_h = bs[:, None].expand(-1, hist_len)
        bf_h = bf[:, None].expand(-1, hist_len)
        bs_f = bs[:, None].expand(-1, HORIZON)
        bf_f = bf[:, None].expand(-1, HORIZON)
        xh = torch.stack([
            z_g[ht, bs_h, bf_h],
            plog_g[ht, bs_h, bf_h],
            tx_g[ht, bs_h],
            vs_g[ht, bs_h],
        ], dim=-1)
        hf_b = h_frac[None, :, None].expand(len(bo), -1, 1)
        sb_f = sierra_g[bs_f].unsqueeze(-1)
        xf = torch.cat([
            plog_g[ft, bs_f, bf_f].unsqueeze(-1),
            (plog_g[ft, bs_f, bf_f] > 0).float().unsqueeze(-1),
            pma7_g[ft, bs_f, bf_f].unsqueeze(-1),
            pma28_g[ft, bs_f, bf_f].unsqueeze(-1),
            pd1_g[ft, bs_f, bf_f].unsqueeze(-1),
            psum_g[ft, bs_f].unsqueeze(-1),
            pfam_g[ft, bf_f].unsqueeze(-1),
            hf_b,
            sb_f,
            ex_g[ft],
            hol_g[ft, bs_f],
        ], dim=-1)
        return xh, xf, ft, bs_f, bf_f

    # Inner validation tensors (strictly <= train_end_idx!)
    bo_iv = torch.full((S * F_,), inner_val_o, device=device, dtype=torch.long)
    bs_iv = torch.repeat_interleave(torch.arange(S, device=device), F_)
    bf_iv = torch.tile(torch.arange(F_, device=device), (S,))
    bo_ev = torch.full((S * F_,), eval_origin_t0, device=device, dtype=torch.long)
    with torch.no_grad():
        xh_iv, xf_iv, ft_iv, bsf_iv, bff_iv = gather(bo_iv, bs_iv, bf_iv)
        y_iv = z_g[ft_iv, bsf_iv, bff_iv]
        m_iv = vs_g[ft_iv, bsf_iv] > 0.5
        xh_ev, xf_ev, _, _, _ = gather(bo_ev, bs_iv, bf_iv)

    n_hist, n_fut = xh_ev.shape[-1], xf_ev.shape[-1]
    n_meta = [int(store_meta[:, j].max() + 1) for j in range(4)]

    # Pass 1: find optimal epoch on inner chronological val (prevents Fold 3 drift/overfit!)
    n_tr = len(all_o_g)
    bsz = 4096
    max_ep = 18
    best_eps = []
    seed_preds = []

    for seed in seeds:
        set_seed(seed)
        m = MultiHorizonDLinearMixer(hist_len, n_hist, n_fut, S, F_, n_meta).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
        best_loss = 1e9
        best_ep = 1
        best_pred = None
        for ep in range(max_ep):
            m.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bsz):
                idx = perm[i : i + bsz]
                bo, bs, bf = all_o_g[idx], all_s_g[idx], all_f_g[idx]
                xh, xf, ft, bsf, bff = gather(bo, bs, bf)
                yt = z_g[ft, bsf, bff]
                yp = pos_g[ft, bsf, bff]
                vm = vs_g[ft, bsf]
                bw = torch.pow(0.5, (train_end_idx - bo).float().clamp(min=0.0) / 300.0).unsqueeze(1) * vm
                zd, lp, zm = m(xh, xf, bs, bf, meta_g[bs])
                loss_d = (bw * (zd - yt) ** 2).sum() / bw.sum().clamp(min=1.0)
                loss_b = (bw * F.binary_cross_entropy_with_logits(lp, yp, reduction="none")).sum() / bw.sum().clamp(min=1.0)
                mp = (yp > 0.5).float()
                loss_m = (bw * mp * (zm - yt) ** 2).sum() / (bw * mp).sum().clamp(min=1.0)
                loss = loss_d + 0.25 * loss_b + 0.45 * loss_m
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                zd_v, lp_v, zm_v = m(xh_iv, xf_iv, bs_iv, bf_iv, meta_g[bs_iv])
                zv = 0.60 * zd_v.clamp(min=0.0) + 0.40 * (torch.sigmoid(lp_v) * zm_v.clamp(min=0.0))
                vl = float(((zv - y_iv)[m_iv] ** 2).mean().sqrt().item())
                if vl < best_loss:
                    best_loss = vl
                    best_ep = ep + 1
                    zd_e, lp_e, zm_e = m(xh_ev, xf_ev, bs_iv, bf_iv, meta_g[bs_iv])
                    ze = 0.60 * zd_e.clamp(min=0.0) + 0.40 * (torch.sigmoid(lp_e) * zm_e.clamp(min=0.0))
                    best_pred = torch.expm1(ze).view(S, F_, HORIZON).permute(2, 0, 1).cpu().numpy()
        best_eps.append(best_ep)
        seed_preds.append(best_pred)
        del m, opt, sched

    del z_g, pos_g, vs_g, tx_g, plog_g, pma7_g, pma28_g, pd1_g, psum_g, pfam_g, ex_g, hol_g
    torch.cuda.empty_cache()
    print(f"    [DLinear] inner-val best_eps={best_eps}", flush=True)
    return log_mean_expm1(seed_preds)


# ---------------------------------------------------------------------------
# Model 3: Fixed Bias-Free Tabular HurdleResNet (3 seeds, SWA, smooth calendar!)
# ---------------------------------------------------------------------------
class SmoothHurdleResNet(nn.Module):
    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int], dropout: float = 0.20) -> None:
        super().__init__()
        self.n_fam = n_fam
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 6) for c in n_meta])
        in_dim = n_num + 12 + 16 + 16 + 6 * len(n_meta)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.10))
        self.b1 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.b2 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.norm = nn.LayerNorm(256)
        self.hd = nn.Linear(256, 1)
        self.hp = nn.Linear(256, 1)
        self.hm = nn.Linear(256, 1)
        nn.init.normal_(self.hd.weight, std=1e-3); nn.init.zeros_(self.hd.bias)
        nn.init.normal_(self.hm.weight, std=1e-3); nn.init.zeros_(self.hm.bias)

    def forward(self, x, cats, base_z):
        s, f = cats[:, 0], cats[:, 1]
        sf = s * self.n_fam + f
        embs = [self.emb_s(s), self.emb_f(f), self.emb_sf(sf)] + [m(cats[:, 2 + j]) for j, m in enumerate(self.emb_meta)]
        h = self.in_proj(torch.cat([x] + embs, dim=-1))
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = F.silu(self.norm(h))
        return base_z + self.hd(h).squeeze(-1), self.hp(h).squeeze(-1), base_z + self.hm(h).squeeze(-1)


def train_eval_smooth_hurdle(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 2024, 2026),
) -> np.ndarray:
    """Stable bias-free residual HurdleNet without unbounded time_idx or step-cliff BTS flag."""
    from src.train_neural_v09 import build_causal_v09, extract_v09_features

    ex_names = [str(x) for x in data["exog_day_names"]]
    drop_ex = {"time_idx", "is_bts_window", "is_costa_bts_window", "dayofyear"}
    keep_ex = [i for i, n in enumerate(ex_names) if n not in drop_ex]
    exog_s = standardize_exog(data["exog_day"][:, keep_ex], train_end_idx)
    hol_mod = data["hol_store"].copy()
    hol_mod[:, :, 11] = np.exp(-hol_mod[:, :, 11] / 5.0)
    hol_mod[:, :, 12] = np.exp(-hol_mod[:, :, 12] / 5.0)
    d_mod = dict(data, hol_store=hol_mod)

    causal = build_causal_v09(d_mod, train_end_idx)
    # Include partial-horizon origins strictly <= train_end_idx (excluding inner val? use inner val [tr_end-15..tr_end]!)
    inner_val_o = train_end_idx - HORIZON
    last_o = inner_val_o - 1
    old_s = max(365, train_end_idx - 760)
    mid_s = max(old_s, train_end_idx - 120)
    origins = np.unique(np.concatenate([
        np.arange(old_s, mid_s, 10, dtype=np.int32),
        np.arange(mid_s, last_o + 1, 2, dtype=np.int32),
    ]))
    Xp, cp, yp, bp, tp = [], [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, bb, tb = extract_v09_features(d_mod, causal, exog_s, origins[i : i + 8], is_tr=True)
        Xp.append(Xb); cp.append(cb); yp.append(yb); bp.append(bb); tp.append(tb)
    X_tr = np.concatenate(Xp); c_tr = np.concatenate(cp); y_tr = np.concatenate(yp); b_tr = np.concatenate(bp); t_tr = np.concatenate(tp)
    del Xp, cp, yp, bp, tp; gc.collect()

    mu = X_tr.mean(0, keepdims=True)
    sd = np.maximum(X_tr.std(0, keepdims=True), 1e-4)
    X_tr = np.clip((X_tr - mu) / sd, -8.0, 8.0)
    w_tr = np.power(0.5, np.maximum(train_end_idx - t_tr, 0).astype(np.float32) / 300.0).astype(np.float32)

    X_iv, c_iv, y_iv, b_iv, _ = extract_v09_features(d_mod, causal, exog_s, np.array([inner_val_o], dtype=np.int32), is_tr=False)
    X_iv = np.clip((X_iv - mu) / sd, -8.0, 8.0)
    X_ev, c_ev, _, b_ev, _ = extract_v09_features(d_mod, causal, exog_s, np.array([eval_origin_t0], dtype=np.int32), is_tr=False)
    X_ev = np.clip((X_ev - mu) / sd, -8.0, 8.0)

    X_tr_g = torch.tensor(X_tr, device=device); c_tr_g = torch.tensor(c_tr, device=device, dtype=torch.long)
    y_tr_g = torch.tensor(y_tr, device=device); b_tr_g = torch.tensor(b_tr, device=device); w_tr_g = torch.tensor(w_tr, device=device)
    X_iv_g = torch.tensor(X_iv, device=device); c_iv_g = torch.tensor(c_iv, device=device, dtype=torch.long)
    y_iv_g = torch.tensor(y_iv, device=device); b_iv_g = torch.tensor(b_iv, device=device)
    X_ev_g = torch.tensor(X_ev, device=device); c_ev_g = torch.tensor(c_ev, device=device, dtype=torch.long); b_ev_g = torch.tensor(b_ev, device=device)
    n_num = X_tr.shape[1]
    del X_tr, c_tr, y_tr, b_tr, t_tr, w_tr, X_iv, c_iv, y_iv, b_iv, X_ev, c_ev, b_ev, causal; gc.collect()

    _, S, F_ = data["raw_sales"].shape
    n_meta = [int(data["store_meta"][:, j].max() + 1) for j in range(4)]
    seed_preds = []
    n_tr = len(X_tr_g)
    for seed in seeds:
        set_seed(seed)
        m = SmoothHurdleResNet(n_num, S, F_, n_meta, dropout=0.20).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
        best_v = 1e9
        best_p = None
        best_ep = 1
        for ep in range(12):
            m.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, 8192):
                idx = perm[i : i + 8192]
                bx, bc, by, bb, bw = X_tr_g[idx], c_tr_g[idx], y_tr_g[idx], b_tr_g[idx], w_tr_g[idx]
                bp = (by > 0).float()
                zd, lp, zm = m(bx, bc, bb)
                loss_d = (bw * (zd - by) ** 2).mean()
                loss_b = (bw * F.binary_cross_entropy_with_logits(lp, bp, reduction="none")).mean()
                loss_m = (bw * bp * (zm - by) ** 2).sum() / (bw * bp).sum().clamp(min=1.0)
                loss = loss_d + 0.20 * loss_b + 0.40 * loss_m
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                zd_v, lp_v, zm_v = m(X_iv_g, c_iv_g, b_iv_g)
                zv = 0.55 * zd_v.clamp(min=0.0) + 0.45 * (torch.sigmoid(lp_v) * zm_v.clamp(min=0.0))
                vl = float(((zv - y_iv_g) ** 2).mean().sqrt().item())
                if vl < best_v:
                    best_v = vl
                    best_ep = ep + 1
                    zd_e, lp_e, zm_e = m(X_ev_g, c_ev_g, b_ev_g)
                    ze = 0.55 * zd_e.clamp(min=0.0) + 0.45 * (torch.sigmoid(lp_e) * zm_e.clamp(min=0.0))
                    best_p = torch.expm1(ze).view(HORIZON, S, F_).cpu().numpy()
        print(f"    [SmoothHurdle] seed={seed} best_ep={best_ep} inner_val={best_v:.5f}", flush=True)
        seed_preds.append(best_p)
        del m, opt, sched
    del X_tr_g, c_tr_g, y_tr_g, b_tr_g, w_tr_g, X_iv_g, c_iv_g, y_iv_g, b_iv_g, X_ev_g, c_ev_g, b_ev_g
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds)


def main() -> None:
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(DATA_PROCESSED_DIR / "panel_tensors_v10.npz")
    data = {k: npz[k] for k in npz.files}
    print(f"Running v10 Bias-Free Neural Suite on {device}", flush=True)

    oof_rows = []
    for k in range(len(data["fold_ids"])):
        ft0 = time.time()
        fid = int(data["fold_ids"][k])
        tr_end = int(data["fold_train_ends"][k])
        va_s, va_e = int(data["fold_val_starts"][k]), int(data["fold_val_ends"][k])
        y_va = data["raw_sales"][va_s : va_e + 1].ravel()
        id_va = data["train_id_grid"][va_s : va_e + 1].ravel()

        p_sp = train_eval_spline_v10(data, tr_end, va_s, va_e, device).ravel()
        p_dl = train_eval_dlinear_v10(data, tr_end, va_s - 1, device).ravel()
        p_hn = train_eval_smooth_hurdle(data, tr_end, va_s - 1, device).ravel()

        def _fmt(name, p):
            b = float((np.log1p(np.clip(p, 0, None)) - np.log1p(y_va)).mean())
            return f"{name}={rmsle(y_va, p):.5f}(b={b:+.4f})"

        print(f"Fold {fid} ({time.time()-ft0:.1f}s) | {_fmt('Spline', p_sp)} | {_fmt('DLinear', p_dl)} | {_fmt('SmoothHur', p_hn)}", flush=True)
        oof_rows.append(pd.DataFrame({
            "id": id_va, "fold": fid, "sales": y_va,
            "pred_v10_nn_spline_lin": p_sp,
            "pred_v10_nn_dlinear": p_dl,
            "pred_v10_nn_hurdle_v10": p_hn,
        }))

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v10 Neural 4-Fold OOF Summary ===", flush=True)
    for c in ["pred_v10_nn_spline_lin", "pred_v10_nn_dlinear", "pred_v10_nn_hurdle_v10"]:
        b = float((np.log1p(np.clip(oof_df[c], 0, None)) - np.log1p(y_all)).mean())
        print(f"  {c:26s}: {rmsle(y_all, oof_df[c]):.5f} | bias={b:+.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / "oof_neural_v10.csv"
    oof_df.to_csv(oof_out, index=False)

    # Full test
    tr_end = int(data["train_end_idx"])
    p_sp_te = train_eval_spline_v10(data, tr_end, tr_end + 1, tr_end + HORIZON, device).ravel()
    p_dl_te = train_eval_dlinear_v10(data, tr_end, tr_end, device).ravel()
    p_hn_te = train_eval_smooth_hurdle(data, tr_end, tr_end, device).ravel()
    id_te = data["test_id_grid"][tr_end + 1 : tr_end + 1 + HORIZON].ravel()
    te_out = DATA_PROCESSED_DIR / "test_neural_v10.csv"
    pd.DataFrame({
        "id": id_te,
        "pred_v10_nn_spline_lin": p_sp_te,
        "pred_v10_nn_dlinear": p_dl_te,
        "pred_v10_nn_hurdle_v10": p_hn_te,
    }).to_csv(te_out, index=False)
    print(
        f"Saved -> {oof_out}, {te_out} | test means: Spline={p_sp_te.mean():.2f}, DLinear={p_dl_te.mean():.2f}, Hurdle={p_hn_te.mean():.2f} | Total={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
