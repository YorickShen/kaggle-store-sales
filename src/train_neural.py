"""Stage 6/7 (v0.7): Upgraded PyTorch CUDA Neural Panel Suite (RTX 4060, bupt_dl).

Key fixes & upgrades over v0.6:
  1. DirectSeqConvGRU: uses FULL 35-dim exog_day (all annual harmonics k=1..12, semi_phase,
     calendar) and FULL 10-dim store-level deduplicated hol_store (no truncation/collapse),
     plus causal tx_log, zero_streak, promo_ma7/ma28/fam_mean, days_since_open, and causal
     promo-bin conditional expectations (cond_bin_z, promo_bin_lift).
  2. AdaptiveCalendarSpline: places knots uniformly across the ACTIVE training span
     [start_t, train_end] (no dead knots in [0, start_t]) at ~21-day spacing, plus leak-free
     promo context (promo_ma28, promo_store_sum, promo_fam_mean) and days_since_open.
  3. PanelHurdleResidualNet: adds missing CausalPanelEngine features strictly masked at
     <= train_end (cond_bin_z, cond_bin_pr, cond_z0, promo_bin_lift, streak_t0, tx_m14,
     tx_m28, tx_dow4, days_since_open, promo_ma28, promo_fam_mean, z_at_t0, z_at_t0_m1, sw3,
     and 3-week open-day YoY average).
  4. 3-seed bagging (42, 2024, 2026) averaged in log1p-space, saving to new *_v07.csv files
     without overwriting baseline oof_neural.csv / test_neural.csv.

Outputs (default):
  - data/processed/oof_neural_v07.csv
  - data/processed/test_neural_v07.csv
"""

from __future__ import annotations

import argparse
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

DEFAULT_SEEDS = (42, 2024, 2026)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def log_mean_expm1(preds_list: list[np.ndarray]) -> np.ndarray:
    """Average predictions in log1p space (optimal for RMSLE)."""
    stack = np.stack([np.log1p(np.clip(p, 0.0, None)) for p in preds_list], axis=0)
    return np.expm1(stack.mean(axis=0)).astype(np.float32)


def standardize_exog(exog_day: np.ndarray, train_end_idx: int) -> np.ndarray:
    ex = np.nan_to_num(exog_day.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu = ex[: train_end_idx + 1].mean(axis=0, keepdims=True)
    sd = np.maximum(ex[: train_end_idx + 1].std(axis=0, keepdims=True), 1e-4)
    return ((ex - mu) / sd).astype(np.float32)


def _cumsum_axis0(arr: np.ndarray, stride: int = 1) -> np.ndarray:
    """Exclusive prefix sum along axis 0: prefix[end] sums indices < end matching end % stride."""
    prefix = np.zeros((arr.shape[0] + stride, *arr.shape[1:]), dtype=np.float32)
    for off in range(stride):
        np.cumsum(arr[off::stride], axis=0, dtype=np.float32, out=prefix[off + stride :: stride])
    return prefix


def compute_causal_tables(data: dict[str, np.ndarray], train_end_idx: int) -> dict[str, np.ndarray]:
    """Compute strictly leak-free causal prefix sums, promo-bin tables, tx sums, and zero streaks.

    Every observation with t > train_end_idx is physically masked out before cumsum.
    """
    raw_sales = data["raw_sales"]
    valid_store = data["valid_store"].copy()
    promo_bins = data["promo_bins"]
    n_promo_bins = int(data["n_promo_bins"])
    raw_tx = data["raw_tx"].copy()
    tx_present = data["tx_present"].copy()

    T, n_stores, n_fam = raw_sales.shape

    sales = raw_sales.copy()
    sales[train_end_idx + 1 :] = 0.0
    valid_store[train_end_idx + 1 :] = False
    raw_tx[train_end_idx + 1 :] = 0.0
    tx_present[train_end_idx + 1 :] = False

    valid_3d = valid_store[:, :, None]
    z_log = np.where(valid_3d, np.log1p(np.clip(sales, 0.0, None)), 0.0).astype(np.float32)
    pos_mask = ((sales > 0.0) & valid_3d).astype(np.float32)
    val_f = valid_store.astype(np.float32)

    pref_z_1 = _cumsum_axis0(z_log, stride=1)
    pref_p_1 = _cumsum_axis0(pos_mask, stride=1)
    pref_v_1 = _cumsum_axis0(val_f, stride=1)

    pref_z_7 = _cumsum_axis0(z_log, stride=7)
    pref_p_7 = _cumsum_axis0(pos_mask, stride=7)
    pref_v_7 = _cumsum_axis0(val_f, stride=7)

    # Promo-bin conditional prefix sums: (N_PROMO_BINS, T+1, 54, 33)
    pref_bin_z = np.zeros((n_promo_bins, T + 1, n_stores, n_fam), dtype=np.float32)
    pref_bin_v = np.zeros((n_promo_bins, T + 1, n_stores, n_fam), dtype=np.float32)
    pref_bin_p = np.zeros((n_promo_bins, T + 1, n_stores, n_fam), dtype=np.float32)
    for b in range(n_promo_bins):
        inc = ((promo_bins == b) & valid_3d).astype(np.float32)
        pref_bin_z[b] = _cumsum_axis0(z_log * inc, stride=1)
        pref_bin_v[b] = _cumsum_axis0(inc, stride=1)
        pref_bin_p[b] = _cumsum_axis0(pos_mask * inc, stride=1)

    # Store transactions prefix sums (strictly <= train_end_idx)
    tx_valid = (valid_store & tx_present).astype(np.float32)
    tx_log = np.where(tx_valid > 0.0, np.log1p(np.clip(raw_tx, 0.0, None)), 0.0).astype(np.float32)
    pref_tx_1 = _cumsum_axis0(tx_log, stride=1)
    pref_tx_v1 = _cumsum_axis0(tx_valid, stride=1)
    pref_tx_7 = _cumsum_axis0(tx_log, stride=7)
    pref_tx_v7 = _cumsum_axis0(tx_valid, stride=7)

    # Trailing zero-sales streak capped at 120 (computed strictly up to train_end_idx)
    zero_streak = np.zeros((T, n_stores, n_fam), dtype=np.float32)
    cur_streak = np.zeros((n_stores, n_fam), dtype=np.float32)
    for t in range(train_end_idx + 1):
        is_zero = (sales[t] <= 0.0) & valid_store[t, :, None]
        is_pos = (sales[t] > 0.0) & valid_store[t, :, None]
        cur_streak = np.where(is_pos, 0.0, np.where(is_zero, cur_streak + 1.0, cur_streak))
        zero_streak[t] = np.minimum(cur_streak, 120.0)

    # First open day index per store (strictly from <= train_end_idx)
    first_open_idx = np.zeros(n_stores, dtype=np.int32)
    for s in range(n_stores):
        pos_t = np.where(valid_store[:, s])[0]
        first_open_idx[s] = int(pos_t[0]) if len(pos_t) > 0 else T

    return {
        "z_log": z_log,
        "pos_mask": pos_mask,
        "valid_store": valid_store,
        "first_open_idx": first_open_idx,
        "pref_z_1": pref_z_1,
        "pref_p_1": pref_p_1,
        "pref_v_1": pref_v_1,
        "pref_z_7": pref_z_7,
        "pref_p_7": pref_p_7,
        "pref_v_7": pref_v_7,
        "pref_bin_z": pref_bin_z,
        "pref_bin_v": pref_bin_v,
        "pref_bin_p": pref_bin_p,
        "tx_log": tx_log,
        "pref_tx_1": pref_tx_1,
        "pref_tx_v1": pref_tx_v1,
        "pref_tx_7": pref_tx_7,
        "pref_tx_v7": pref_tx_v7,
        "zero_streak": zero_streak,
        "n_promo_bins": np.int32(n_promo_bins),
    }


# ---------------------------------------------------------------------------
# Model 1: AdaptiveCalendarSpline (Active-Span Knot Spline, ~21d spacing)
# ---------------------------------------------------------------------------
class AdaptiveCalendarSpline(nn.Module):
    def __init__(
        self,
        n_series: int,
        n_stores: int,
        n_families: int,
        n_exog: int,
        n_hol: int,
        t_min: float,
        t_max: float,
        n_knots: int,
        n_promo: int = 8,
    ) -> None:
        super().__init__()
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.n_knots = int(n_knots)
        self.n_families = int(n_families)
        self.register_buffer("knots", torch.linspace(self.t_min, self.t_max, self.n_knots))

        # Per-series piecewise-linear trend & level strictly over [t_min, t_max]
        self.series_knots = nn.Parameter(torch.zeros(n_series, self.n_knots))
        self.series_dow = nn.Parameter(torch.zeros(n_series, 7))
        self.series_promo = nn.Parameter(torch.zeros(n_series, 3))  # promo_log, has_promo, promo_ma7

        # Shared embeddings for smooth generalization & seasonal/exog interactions
        self.emb_sf = nn.Embedding(n_series, 24)
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_families, 16)
        nn.init.normal_(self.emb_sf.weight, std=0.05)
        nn.init.normal_(self.emb_s.weight, std=0.05)
        nn.init.normal_(self.emb_f.weight, std=0.05)

        in_dim = 24 + 12 + 16 + n_exog + n_hol + n_promo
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
        # Linear interpolation strictly within active [t_min, t_max]; flat-clamped outside
        t_f = t_idx.float().clamp(self.t_min, self.t_max)
        step = (self.knots[-1] - self.knots[0]) / float(self.n_knots - 1)
        pos = ((t_f - self.t_min) / step).clamp(0.0, float(self.n_knots - 1) - 1e-5)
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
        promo_feats: torch.Tensor,
    ) -> torch.Tensor:
        sf_idx = s_idx * self.n_families + f_idx
        base = self.spline_eval(t_idx, sf_idx) + self.series_dow[sf_idx, dow]
        p_eff = (self.series_promo[sf_idx] * promo_feats[:, :3]).sum(dim=-1)

        h_in = torch.cat(
            [self.emb_sf(sf_idx), self.emb_s(s_idx), self.emb_f(f_idx), exog, hol, promo_feats],
            dim=-1,
        )
        res = self.net(h_in).squeeze(-1)
        return F.softplus(base + p_eff + res)

    def smoothness_loss(self) -> torch.Tensor:
        if self.n_knots < 3:
            return self.series_knots.new_tensor(0.0)
        d2 = self.series_knots[:, 2:] - 2.0 * self.series_knots[:, 1:-1] + self.series_knots[:, :-2]
        return (d2 ** 2).mean()


def train_eval_spline_bag(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_start_idx: int,
    eval_end_idx: int,
    device: torch.device,
    seeds: tuple[int, ...],
    knot_spacing_days: float = 21.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Train 3-seed bagged AdaptiveCalendarSpline with knots strictly in [start_t, train_end]."""
    raw_sales = data["raw_sales"]
    valid_store = data["valid_store"]
    first_open = data["first_open_idx"]
    is_quake = data["is_quake_acute"]
    promo_log = data["promo_log"]
    promos = data["promos"]
    promo_ma7 = data["promo_ma7"]
    promo_ma28 = data["promo_ma28"]
    promo_diff1 = data["promo_diff1"]
    promo_store_sum = data["promo_store_sum"]
    promo_fam_mean = data["promo_fam_mean"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]

    T, n_stores, n_fam = raw_sales.shape
    n_series = n_stores * n_fam
    start_t = max(0, train_end_idx - 820)
    span = max(float(train_end_idx - start_t), knot_spacing_days)
    n_knots = max(3, int(round(span / knot_spacing_days)) + 1)

    t_range = np.arange(start_t, train_end_idx + 1, dtype=np.int32)
    mask_ts = valid_store[t_range] & (~is_quake[t_range][:, None]) & (t_range[:, None] >= first_open[None, :])
    t_pos, s_pos = np.where(mask_ts)
    t_abs = t_range[t_pos]

    n_ts = len(t_abs)
    tr_t = np.repeat(t_abs, n_fam)
    tr_s = np.repeat(s_pos.astype(np.int64), n_fam)
    tr_f = np.tile(np.arange(n_fam, dtype=np.int64), n_ts)
    tr_y = np.log1p(raw_sales[tr_t, tr_s, tr_f])

    age = np.maximum(train_end_idx - tr_t, 0).astype(np.float32)
    tr_w = np.power(0.5, age / 300.0).astype(np.float32)

    # Move static leak-free lookup tables to GPU once for all seeds
    exog_g = torch.tensor(exog_day, device=device, dtype=torch.float32)
    hol_g = torch.tensor(hol_store, device=device, dtype=torch.float32)
    plog_g = torch.tensor(promo_log, device=device, dtype=torch.float32)
    phas_g = torch.tensor((promos > 0).astype(np.float32), device=device, dtype=torch.float32)
    pma7_g = torch.tensor(promo_ma7, device=device, dtype=torch.float32)
    pma28_g = torch.tensor(promo_ma28, device=device, dtype=torch.float32)
    pd1_g = torch.tensor(promo_diff1, device=device, dtype=torch.float32)
    psum_g = torch.tensor(promo_store_sum / 50.0, device=device, dtype=torch.float32)
    pfam_g = torch.tensor(promo_fam_mean, device=device, dtype=torch.float32)
    fopen_g = torch.tensor(first_open, device=device, dtype=torch.float32)

    tr_t_g = torch.tensor(tr_t, device=device, dtype=torch.long)
    tr_s_g = torch.tensor(tr_s, device=device, dtype=torch.long)
    tr_f_g = torch.tensor(tr_f, device=device, dtype=torch.long)
    tr_y_g = torch.tensor(tr_y, device=device, dtype=torch.float32)
    tr_w_g = torch.tensor(tr_w, device=device, dtype=torch.float32)

    ev_t_arr = np.arange(eval_start_idx, eval_end_idx + 1, dtype=np.int64)
    bs_ev = torch.repeat_interleave(torch.arange(n_stores, device=device), n_fam)
    bf_ev = torch.tile(torch.arange(n_fam, device=device), (n_stores,))

    def _promo_pack(bt: torch.Tensor, bs: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        dopen = (bt.float() - fopen_g[bs]).clamp(min=0.0) / 365.0
        return torch.stack(
            [
                plog_g[bt, bs, bf],
                phas_g[bt, bs, bf],
                pma7_g[bt, bs, bf],
                pma28_g[bt, bs, bf],
                pd1_g[bt, bs, bf],
                psum_g[bt, bs],
                pfam_g[bt, bf],
                dopen,
            ],
            dim=-1,
        )

    seed_preds: list[np.ndarray] = []
    n_tr = len(tr_t)
    epochs = 18
    batch_size = 32768

    for seed in seeds:
        set_seed(seed)
        model = AdaptiveCalendarSpline(
            n_series=n_series,
            n_stores=n_stores,
            n_families=n_fam,
            n_exog=exog_day.shape[1],
            n_hol=hol_store.shape[2],
            t_min=float(start_t),
            t_max=float(train_end_idx),
            n_knots=n_knots,
            n_promo=8,
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                bt, bs, bf = tr_t_g[idx], tr_s_g[idx], tr_f_g[idx]
                by, bw = tr_y_g[idx], tr_w_g[idx]
                bp = _promo_pack(bt, bs, bf)
                pred = model(bt, bs, bf, bt % 7, exog_g[bt], hol_g[bt, bs], bp)
                loss = (bw * (pred - by) ** 2).mean() + 0.15 * model.smoothness_loss()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        out = np.zeros((len(ev_t_arr), n_stores, n_fam), dtype=np.float32)
        with torch.no_grad():
            for k, t_val in enumerate(ev_t_arr):
                bt = torch.full_like(bs_ev, int(t_val))
                bp = _promo_pack(bt, bs_ev, bf_ev)
                pred_z = model(bt, bs_ev, bf_ev, bt % 7, exog_g[bt], hol_g[bt, bs_ev], bp)
                out[k] = torch.expm1(pred_z).view(n_stores, n_fam).cpu().numpy()
        seed_preds.append(out)
        del model, opt, sched

    del tr_t_g, tr_s_g, tr_f_g, tr_y_g, tr_w_g, bs_ev, bf_ev
    del exog_g, hol_g, plog_g, phas_g, pma7_g, pma28_g, pd1_g, psum_g, pfam_g, fopen_g
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds), seed_preds


# ---------------------------------------------------------------------------
# Model 2: DirectSeqConvGRU (Full Exog + 10d Hol + Causal Tx/Streak/PromoBin)
# ---------------------------------------------------------------------------
class DirectSeqConvGRU(nn.Module):
    def __init__(self, hist_dim: int, fut_dim: int, n_stores: int, n_families: int) -> None:
        super().__init__()
        self.n_families = int(n_families)
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_families, 16)
        self.emb_sf = nn.Embedding(n_stores * n_families, 16)

        self.conv = nn.Sequential(
            nn.Conv1d(hist_dim, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.gru = nn.GRU(64, 96, num_layers=1, batch_first=True)

        dec_in = 96 + 12 + 16 + 16 + fut_dim
        self.dec = nn.Sequential(
            nn.Linear(dec_in, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(192, 96),
            nn.SiLU(),
        )
        self.head_dir = nn.Linear(96, 1)
        self.head_pos = nn.Linear(96, 1)
        self.head_mag = nn.Linear(96, 1)

    def forward(
        self,
        x_hist: torch.Tensor,  # (B, 56, hist_dim)
        x_fut: torch.Tensor,   # (B, 16, fut_dim)
        s_idx: torch.Tensor,   # (B,)
        f_idx: torch.Tensor,   # (B,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_c = self.conv(x_hist.transpose(1, 2)).transpose(1, 2)
        _, h_last = self.gru(h_c)  # (1, B, 96)
        h_enc = h_last.squeeze(0)

        sf_idx = s_idx * self.n_families + f_idx
        static = torch.cat([h_enc, self.emb_s(s_idx), self.emb_f(f_idx), self.emb_sf(sf_idx)], dim=-1)
        static_exp = static.unsqueeze(1).expand(-1, x_fut.shape[1], -1)
        dec_out = self.dec(torch.cat([static_exp, x_fut], dim=-1))

        z_dir = F.softplus(self.head_dir(dec_out).squeeze(-1))
        logit_pos = self.head_pos(dec_out).squeeze(-1)
        z_mag = F.softplus(self.head_mag(dec_out).squeeze(-1))
        return z_dir, logit_pos, z_mag


def train_eval_seqgru_bag(
    data: dict[str, np.ndarray],
    causal: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
    seeds: tuple[int, ...],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Train 3-seed bagged DirectSeqConvGRU with full exog(35), full hol(10), and causal engine features."""
    valid_store = causal["valid_store"]
    first_open = causal["first_open_idx"]
    is_quake = data["is_quake_acute"]
    promo_log = data["promo_log"]
    promo_ma7 = data["promo_ma7"]
    promo_ma28 = data["promo_ma28"]
    promo_diff1 = data["promo_diff1"]
    promo_store_sum = data["promo_store_sum"]
    promo_fam_mean = data["promo_fam_mean"]
    promo_bins = data["promo_bins"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]

    T, n_stores, n_fam = data["raw_sales"].shape
    n_exog = exog_day.shape[1]
    n_hol = hol_store.shape[2]

    # Strict causal GPU lookup tables (already masked at train_end_idx in compute_causal_tables)
    z_g = torch.tensor(causal["z_log"], device=device, dtype=torch.float32)
    pos_g = torch.tensor(causal["pos_mask"], device=device, dtype=torch.float32)
    vs_g = torch.tensor(valid_store.astype(np.float32), device=device, dtype=torch.float32)
    tx_g = torch.tensor(causal["tx_log"], device=device, dtype=torch.float32)
    streak_g = torch.tensor(causal["zero_streak"] / 30.0, device=device, dtype=torch.float32)

    pref_z1_g = torch.tensor(causal["pref_z_1"], device=device, dtype=torch.float32)
    pref_v1_g = torch.tensor(causal["pref_v_1"], device=device, dtype=torch.float32)
    pref_bz_g = torch.tensor(causal["pref_bin_z"], device=device, dtype=torch.float32)
    pref_bv_g = torch.tensor(causal["pref_bin_v"], device=device, dtype=torch.float32)
    pbin_g = torch.tensor(promo_bins.astype(np.int64), device=device, dtype=torch.long)

    plog_g = torch.tensor(promo_log, device=device, dtype=torch.float32)
    pma7_g = torch.tensor(promo_ma7, device=device, dtype=torch.float32)
    pma28_g = torch.tensor(promo_ma28, device=device, dtype=torch.float32)
    pd1_g = torch.tensor(promo_diff1, device=device, dtype=torch.float32)
    psum_g = torch.tensor(promo_store_sum / 50.0, device=device, dtype=torch.float32)
    pfam_g = torch.tensor(promo_fam_mean, device=device, dtype=torch.float32)
    fopen_g = torch.tensor(first_open, device=device, dtype=torch.float32)

    # Full 35-dim exog & full 10-dim store-level deduplicated holidays
    exog_g = torch.tensor(exog_day, device=device, dtype=torch.float32)
    hol_g = torch.tensor(hol_store, device=device, dtype=torch.float32)

    # Origin schedule: sparse 2015-2016/early-2017 + dense recent 120d
    last_origin = train_end_idx - HORIZON
    old_start = max(120, train_end_idx - 760)
    mid_start = max(old_start, train_end_idx - 120)
    origins = np.concatenate([
        np.arange(old_start, mid_start, 10, dtype=np.int32),
        np.arange(mid_start, last_origin + 1, 2, dtype=np.int32),
    ])

    valid_pairs = []
    for o in origins:
        fut_t = np.arange(o + 1, o + HORIZON + 1)
        ok_s = valid_store[fut_t].all(axis=0) & (~is_quake[fut_t].any()) & (o >= first_open)
        for s in np.where(ok_s)[0]:
            valid_pairs.append((o, int(s)))
    valid_pairs = np.array(valid_pairs, dtype=np.int32)

    n_vp = len(valid_pairs)
    all_o = np.repeat(valid_pairs[:, 0], n_fam)
    all_s = np.repeat(valid_pairs[:, 1], n_fam)
    all_f = np.tile(np.arange(n_fam, dtype=np.int32), n_vp)

    all_o_g = torch.tensor(all_o, device=device, dtype=torch.long)
    all_s_g = torch.tensor(all_s, device=device, dtype=torch.long)
    all_f_g = torch.tensor(all_f, device=device, dtype=torch.long)

    hist_len = 56
    # hist: z, pos, vs, tx_log, streak, plog, pma7, pfam (8) + exog(35) + hol(10) = 53
    hist_dim = 8 + n_exog + n_hol
    # fut: plog, pd1, pma7, pma28, psum, pfam, h_norm, dopen, cond_bin_z, promo_bin_lift (10) + exog(35) + hol(10) = 55
    fut_dim = 10 + n_exog + n_hol

    h_offsets = torch.arange(-hist_len + 1, 1, device=device, dtype=torch.long)  # [-55..0]
    f_offsets = torch.arange(1, HORIZON + 1, device=device, dtype=torch.long)   # [1..16]
    h_norm = (f_offsets.float() / float(HORIZON)).view(1, HORIZON, 1)
    alpha_smooth = 3.0

    def gather_batch(bo: torch.Tensor, bs: torch.Tensor, bf: torch.Tensor):
        ht = bo.unsqueeze(1) + h_offsets.unsqueeze(0)  # (B, 56)
        bs_h = bs.unsqueeze(1).expand(-1, hist_len)
        bf_h = bf.unsqueeze(1).expand(-1, hist_len)
        xh = torch.cat(
            [
                z_g[ht, bs_h, bf_h].unsqueeze(-1),
                pos_g[ht, bs_h, bf_h].unsqueeze(-1),
                vs_g[ht, bs_h].unsqueeze(-1),
                tx_g[ht, bs_h].unsqueeze(-1),
                streak_g[ht, bs_h, bf_h].unsqueeze(-1),
                plog_g[ht, bs_h, bf_h].unsqueeze(-1),
                pma7_g[ht, bs_h, bf_h].unsqueeze(-1),
                pfam_g[ht, bf_h].unsqueeze(-1),
                exog_g[ht],
                hol_g[ht, bs_h],
            ],
            dim=-1,
        )

        ft = bo.unsqueeze(1) + f_offsets.unsqueeze(0)  # (B, 16)
        bs_f = bs.unsqueeze(1).expand(-1, HORIZON)
        bf_f = bf.unsqueeze(1).expand(-1, HORIZON)

        # Strictly causal promo-bin conditional expectations ending at origin bo (<= train_end_idx)
        end_1 = (bo + 1).unsqueeze(1).expand(-1, HORIZON)
        lo_365 = (end_1 - 365).clamp(min=0)
        lo_182 = (end_1 - 182).clamp(min=0)
        cnt_182 = (pref_v1_g[end_1, bs_f] - pref_v1_g[lo_182, bs_f]).clamp(min=1.0)
        m182 = (pref_z1_g[end_1, bs_f, bf_f] - pref_z1_g[lo_182, bs_f, bf_f]) / cnt_182

        tb = pbin_g[ft, bs_f, bf_f]
        bv = (pref_bv_g[tb, end_1, bs_f, bf_f] - pref_bv_g[tb, lo_365, bs_f, bf_f]).clamp(min=0.0)
        bz = pref_bz_g[tb, end_1, bs_f, bf_f] - pref_bz_g[tb, lo_365, bs_f, bf_f]
        cond_bin_z = (bz + alpha_smooth * m182) / (bv + alpha_smooth)

        bv0 = (pref_bv_g[0, end_1, bs_f, bf_f] - pref_bv_g[0, lo_365, bs_f, bf_f]).clamp(min=0.0)
        bz0 = pref_bz_g[0, end_1, bs_f, bf_f] - pref_bz_g[0, lo_365, bs_f, bf_f]
        cond_z0 = (bz0 + alpha_smooth * m182) / (bv0 + alpha_smooth)
        promo_bin_lift = cond_bin_z - cond_z0

        dopen_f = (ft.float() - fopen_g[bs_f]).clamp(min=0.0) / 365.0

        xf = torch.cat(
            [
                plog_g[ft, bs_f, bf_f].unsqueeze(-1),
                pd1_g[ft, bs_f, bf_f].unsqueeze(-1),
                pma7_g[ft, bs_f, bf_f].unsqueeze(-1),
                pma28_g[ft, bs_f, bf_f].unsqueeze(-1),
                psum_g[ft, bs_f].unsqueeze(-1),
                pfam_g[ft, bf_f].unsqueeze(-1),
                h_norm.expand(len(bo), -1, -1),
                dopen_f.unsqueeze(-1),
                cond_bin_z.unsqueeze(-1),
                promo_bin_lift.unsqueeze(-1),
                exog_g[ft],
                hol_g[ft, bs_f],
            ],
            dim=-1,
        )
        return xh, xf, ft, bs_f, bf_f

    bs_ev = torch.repeat_interleave(torch.arange(n_stores, device=device), n_fam)
    bf_ev = torch.tile(torch.arange(n_fam, device=device), (n_stores,))
    bo_ev = torch.full_like(bs_ev, int(eval_origin_t0))
    with torch.no_grad():
        xh_ev, xf_ev, _, _, _ = gather_batch(bo_ev, bs_ev, bf_ev)

    seed_preds: list[np.ndarray] = []
    n_tr = len(all_o_g)
    epochs = 18
    batch_size = 2048

    for seed in seeds:
        set_seed(seed)
        model = DirectSeqConvGRU(hist_dim, fut_dim, n_stores, n_fam).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        model.train()
        for _ in range(epochs):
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

        model.eval()
        with torch.no_grad():
            z_dir, logit_pos, z_mag = model(xh_ev, xf_ev, bs_ev, bf_ev)
            p_pos = torch.sigmoid(logit_pos)
            z_comb = 0.5 * z_dir + 0.5 * (p_pos * z_mag)
            out = torch.expm1(z_comb).view(n_stores, n_fam, HORIZON).permute(2, 0, 1).cpu().numpy()
        seed_preds.append(out)
        del model, opt, sched

    del z_g, pos_g, vs_g, tx_g, streak_g, pref_z1_g, pref_v1_g, pref_bz_g, pref_bv_g, pbin_g
    del plog_g, pma7_g, pma28_g, pd1_g, psum_g, pfam_g, fopen_g, exog_g, hol_g
    del all_o_g, all_s_g, all_f_g, bs_ev, bf_ev, bo_ev, xh_ev, xf_ev
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds), seed_preds


# ---------------------------------------------------------------------------
# Model 3: PanelHurdleResidualNet (+ Promo-Bin, Streak, Tx, Days-Open)
# ---------------------------------------------------------------------------
class PanelHurdleResidualNet(nn.Module):
    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int]) -> None:
        super().__init__()
        self.n_fam = int(n_fam)
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 6) for c in n_meta])

        in_dim = n_num + 12 + 16 + 16 + 6 * len(n_meta)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 256)
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.15), nn.Linear(256, 256)
        )
        self.norm_out = nn.LayerNorm(256)

        self.head_dir = nn.Linear(256, 1)
        self.head_pos = nn.Linear(256, 1)
        self.head_mag = nn.Linear(256, 1)

    def forward(self, x_num: torch.Tensor, cats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_idx, f_idx = cats[:, 0], cats[:, 1]
        sf_idx = s_idx * self.n_fam + f_idx
        embs = [self.emb_s(s_idx), self.emb_f(f_idx), self.emb_sf(sf_idx)]
        for j, m in enumerate(self.emb_meta):
            embs.append(m(cats[:, 2 + j]))
        h = self.in_proj(torch.cat([x_num] + embs, dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        h = F.silu(self.norm_out(h))
        return F.softplus(self.head_dir(h).squeeze(-1)), self.head_pos(h).squeeze(-1), F.softplus(self.head_mag(h).squeeze(-1))


def train_eval_hurdlenet_bag(
    data: dict[str, np.ndarray],
    causal: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    device: torch.device,
    seeds: tuple[int, ...],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Train 3-seed bagged PanelHurdleResidualNet with full CausalPanelEngine tabular features."""
    valid_store = causal["valid_store"]
    first_open = causal["first_open_idx"]
    is_quake = data["is_quake_acute"]
    z_all = causal["z_log"]
    pz = causal["pref_z_1"]
    pp = causal["pref_p_1"]
    pv = causal["pref_v_1"]
    pz7 = causal["pref_z_7"]
    pp7 = causal["pref_p_7"]
    pv7 = causal["pref_v_7"]
    pref_bz = causal["pref_bin_z"]
    pref_bv = causal["pref_bin_v"]
    pref_bp = causal["pref_bin_p"]
    ptx1 = causal["pref_tx_1"]
    ptxv1 = causal["pref_tx_v1"]
    ptx7 = causal["pref_tx_7"]
    ptxv7 = causal["pref_tx_v7"]
    zero_streak = causal["zero_streak"]
    n_promo_bins = int(causal["n_promo_bins"])

    promo_log = data["promo_log"]
    promo_ma7 = data["promo_ma7"]
    promo_ma28 = data["promo_ma28"]
    promo_diff1 = data["promo_diff1"]
    promo_store_sum = data["promo_store_sum"]
    promo_fam_mean = data["promo_fam_mean"]
    promo_bins = data["promo_bins"]
    exog_day = standardize_exog(data["exog_day"], train_end_idx)
    hol_store = data["hol_store"]
    store_meta = data["store_meta"]

    _, n_stores, n_fam = z_all.shape

    def build_pairs_features(origins: np.ndarray, is_tr: bool):
        o_flat = np.repeat(origins, HORIZON)
        h_flat = np.tile(np.arange(1, HORIZON + 1, dtype=np.int32), len(origins))
        t_flat = o_flat + h_flat
        n_p = len(o_flat)
        end1 = o_flat + 1

        def w1(win: int):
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

        def w7(nw: int):
            lo7 = np.maximum(end7 - 7 * nw, end7 % 7)
            c7 = np.maximum((pv7[end7] - pv7[lo7])[:, :, None], 1.0)
            return (pz7[end7] - pz7[lo7]) / c7, (pp7[end7] - pp7[lo7]) / c7

        dm4, dpr4 = w7(4)
        dm16, _ = w7(16)
        sw1 = z_all[last_sw]
        sw2 = z_all[np.maximum(last_sw - 7, 0)]
        sw3 = z_all[np.maximum(last_sw - 14, 0)]
        z_t0 = z_all[o_flat]
        z_t0_m1 = z_all[np.maximum(o_flat - 1, 0)]
        streak_t0 = zero_streak[o_flat]

        # Open-day 3-week centered YoY average (matches CausalPanelEngine)
        vs_f = valid_store[:, :, None].astype(np.float32)
        y1 = np.maximum(t_flat - 364, 0)
        y2 = np.maximum(t_flat - 371, 0)
        y3 = np.maximum(t_flat - 357, 0)
        yoy_cnt = np.maximum(vs_f[y1] + vs_f[y2] + vs_f[y3], 1.0)
        yoy = (z_all[y1] + z_all[y2] + z_all[y3]) / yoy_cnt

        # Bayesian-smoothed promo-bin conditional expectations (last 365d ending at t0)
        lo_365 = np.maximum(end1 - 365, 0)
        t_bins = promo_bins[t_flat]
        cond_bin_z = np.empty((n_p, n_stores, n_fam), dtype=np.float32)
        cond_bin_pr = np.empty((n_p, n_stores, n_fam), dtype=np.float32)
        alpha = np.float32(3.0)

        bv0 = np.maximum(pref_bv[0, end1] - pref_bv[0, lo_365], 0.0)
        bz0 = pref_bz[0, end1] - pref_bz[0, lo_365]
        cond_z0 = (bz0 + alpha * m182) / (bv0 + alpha)

        for b in range(n_promo_bins):
            mb = t_bins == b
            if not np.any(mb):
                continue
            bv = np.maximum(pref_bv[b, end1] - pref_bv[b, lo_365], 0.0)
            bz = pref_bz[b, end1] - pref_bz[b, lo_365]
            bp = pref_bp[b, end1] - pref_bp[b, lo_365]
            cz = (bz + alpha * m182) / (bv + alpha)
            cpr = (bp + alpha * pr182) / (bv + alpha)
            cond_bin_z[mb] = cz[mb]
            cond_bin_pr[mb] = cpr[mb]
        promo_bin_lift = cond_bin_z - cond_z0

        # Store transactions history strictly <= t0
        lo_tx14 = np.maximum(end1 - 14, 0)
        lo_tx28 = np.maximum(end1 - 28, 0)
        lo_tx7 = np.maximum(end7 - 28, end7 % 7)
        tx_m14 = np.repeat(
            ((ptx1[end1] - ptx1[lo_tx14]) / np.maximum(ptxv1[end1] - ptxv1[lo_tx14], 1.0))[:, :, None],
            n_fam,
            axis=2,
        )
        tx_m28 = np.repeat(
            ((ptx1[end1] - ptx1[lo_tx28]) / np.maximum(ptxv1[end1] - ptxv1[lo_tx28], 1.0))[:, :, None],
            n_fam,
            axis=2,
        )
        tx_dow4 = np.repeat(
            ((ptx7[end7] - ptx7[lo_tx7]) / np.maximum(ptxv7[end7] - ptxv7[lo_tx7], 1.0))[:, :, None],
            n_fam,
            axis=2,
        )

        fam28 = np.repeat(m28.mean(axis=1, keepdims=True), n_stores, axis=1)
        days_open = np.broadcast_to(
            np.maximum(t_flat[:, None] - first_open[None, :], 0).astype(np.float32)[:, :, None],
            (n_p, n_stores, n_fam),
        )

        ex = np.broadcast_to(exog_day[t_flat][:, None, None, :], (n_p, n_stores, n_fam, exog_day.shape[1]))
        hl = np.broadcast_to(hol_store[t_flat][:, :, None, :], (n_p, n_stores, n_fam, hol_store.shape[2]))
        hf = np.broadcast_to((h_flat / float(HORIZON))[:, None, None].astype(np.float32), (n_p, n_stores, n_fam))
        psum = np.repeat(promo_store_sum[t_flat][:, :, None], n_fam, axis=2)
        pfam = np.repeat(promo_fam_mean[t_flat][:, None, :], n_stores, axis=1)

        core = np.stack(
            [
                m7, m28, m91, m182, m365,
                pr7, pr28, pr91, pr182,
                dm4, dpr4, dm16,
                sw1, sw2, sw3, z_t0, z_t0_m1, streak_t0, yoy,
                cond_bin_z, cond_bin_pr, cond_z0, promo_bin_lift,
                fam28, tx_m14, tx_m28, tx_dow4,
                promo_log[t_flat], promo_ma7[t_flat], promo_ma28[t_flat], promo_diff1[t_flat],
                (promo_log[t_flat] > 0).astype(np.float32), psum, pfam,
                hf, days_open,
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

    last_origin = train_end_idx - HORIZON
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
    X_ev_g = torch.tensor(X_ev, device=device, dtype=torch.float32)
    c_ev_g = torch.tensor(c_ev, device=device, dtype=torch.long)
    del X_tr, c_tr, y_tr, t_tr, w_tr, X_ev, c_ev
    gc.collect()

    n_meta = [int(store_meta[:, j].max() + 1) for j in range(4)]
    n_tr = len(X_tr_g)
    epochs = 16
    batch_size = 8192
    seed_preds: list[np.ndarray] = []

    for seed in seeds:
        set_seed(seed)
        model = PanelHurdleResidualNet(X_tr_g.shape[1], n_stores, n_fam, n_meta).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        model.train()
        for _ in range(epochs):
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
            z_dir, logit_pos, z_mag = model(X_ev_g, c_ev_g)
            p_pos = torch.sigmoid(logit_pos)
            z_comb = 0.5 * z_dir + 0.5 * (p_pos * z_mag)
            out = torch.expm1(z_comb).view(HORIZON, n_stores, n_fam).cpu().numpy()
        seed_preds.append(out)
        del model, opt, sched

    del X_tr_g, c_tr_g, y_tr_g, w_tr_g, X_ev_g, c_ev_g
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds), seed_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run upgraded v0.7 PyTorch CUDA Neural Panel Suite.")
    parser.add_argument("--input-npz", type=str, default="panel_tensors_v07.npz")
    parser.add_argument("--suffix", type=str, default="_v07")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--knot-spacing", type=float, default=21.0)
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    suf = args.suffix
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running v0.7 PyTorch Neural Suite on {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | "
        f"seeds={seeds} | knot_spacing={args.knot_spacing}d | input={args.input_npz}",
        flush=True,
    )

    npz = np.load(DATA_PROCESSED_DIR / args.input_npz)
    data = {k: npz[k] for k in npz.files}
    print(
        f"Loaded tensors | exog_dim={data['exog_day'].shape[1]} | hol_dim={data['hol_store'].shape[2]} | "
        f"n_promo_bins={int(data['n_promo_bins'])}",
        flush=True,
    )

    c_spline = f"pred{suf}_nn_spline"
    c_seqgru = f"pred{suf}_nn_seqgru"
    c_hurdle = f"pred{suf}_nn_hurdle"
    c_mean = f"pred{suf}_nn_mean"

    oof_rows = []
    for k in range(len(data["fold_ids"])):
        ft0 = time.time()
        fold_id = int(data["fold_ids"][k])
        tr_end = int(data["fold_train_ends"][k])
        va_start = int(data["fold_val_starts"][k])
        va_end = int(data["fold_val_ends"][k])
        eval_origin = va_start - 1

        causal = compute_causal_tables(data, tr_end)

        p_spline, sp_seeds = train_eval_spline_bag(
            data, tr_end, va_start, va_end, device, seeds, knot_spacing_days=args.knot_spacing
        )
        p_seqgru, sg_seeds = train_eval_seqgru_bag(data, causal, tr_end, eval_origin, device, seeds)
        p_hurdle, hd_seeds = train_eval_hurdlenet_bag(data, causal, tr_end, eval_origin, device, seeds)
        del causal
        gc.collect()

        y_va = data["raw_sales"][va_start : va_end + 1].ravel()
        id_va = data["train_id_grid"][va_start : va_end + 1].ravel()
        ps, pg, ph = p_spline.ravel(), p_seqgru.ravel(), p_hurdle.ravel()
        pm = np.expm1((np.log1p(ps) + np.log1p(pg) + np.log1p(ph)) / 3.0)

        sp_s = "/".join(f"{rmsle(y_va, p.ravel()):.5f}" for p in sp_seeds)
        sg_s = "/".join(f"{rmsle(y_va, p.ravel()):.5f}" for p in sg_seeds)
        hd_s = "/".join(f"{rmsle(y_va, p.ravel()):.5f}" for p in hd_seeds)
        print(
            f"Fold {fold_id} | Spline={rmsle(y_va, ps):.5f} [{sp_s}] | "
            f"SeqGRU={rmsle(y_va, pg):.5f} [{sg_s}] | "
            f"HurdleNet={rmsle(y_va, ph):.5f} [{hd_s}] | "
            f"NN_Mean={rmsle(y_va, pm):.5f} | {time.time()-ft0:.1f}s",
            flush=True,
        )

        oof_rows.append(
            pd.DataFrame(
                {
                    "id": id_va,
                    "fold": fold_id,
                    "sales": y_va,
                    c_spline: ps,
                    c_seqgru: pg,
                    c_hurdle: ph,
                    c_mean: pm,
                }
            )
        )

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print(f"\n=== PyTorch Neural{suf} 4-Fold OOF Summary ===", flush=True)
    for col in [c_spline, c_seqgru, c_hurdle, c_mean]:
        print(f"  {col}: {rmsle(y_all, oof_df[col].to_numpy()):.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / f"oof_neural{suf}.csv"
    oof_df.to_csv(oof_out, index=False)
    print(f"Saved OOF -> {oof_out}", flush=True)

    # Full test training
    tt0 = time.time()
    tr_end = int(data["train_end_idx"])
    te_start = tr_end + 1
    te_end = te_start + HORIZON - 1
    causal_full = compute_causal_tables(data, tr_end)

    p_spline_te, _ = train_eval_spline_bag(
        data, tr_end, te_start, te_end, device, seeds, knot_spacing_days=args.knot_spacing
    )
    p_seqgru_te, _ = train_eval_seqgru_bag(data, causal_full, tr_end, tr_end, device, seeds)
    p_hurdle_te, _ = train_eval_hurdlenet_bag(data, causal_full, tr_end, tr_end, device, seeds)
    del causal_full
    gc.collect()

    ps, pg, ph = p_spline_te.ravel(), p_seqgru_te.ravel(), p_hurdle_te.ravel()
    pm = np.expm1((np.log1p(ps) + np.log1p(pg) + np.log1p(ph)) / 3.0)
    id_te = data["test_id_grid"][te_start : te_end + 1].ravel()
    test_df = pd.DataFrame(
        {
            "id": id_te,
            c_spline: ps,
            c_seqgru: pg,
            c_hurdle: ph,
            c_mean: pm,
        }
    )
    te_out = DATA_PROCESSED_DIR / f"test_neural{suf}.csv"
    test_df.to_csv(te_out, index=False)
    print(f"Saved Test -> {te_out} ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
