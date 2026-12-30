"""Step 2 (v16): 3-Axis Factorized Spatiotemporal Axial Panel Transformer (`AxialPanelNetV16`).

Models the ENTIRE `(54 stores x 33 families x 16 forecast days)` panel jointly in one pass:
  1. Multi-scale causal Conv1D encoder (`k=3, 7, 14, 28`) over 112-day raw history strictly `< o`
     `[log_sales - mu28, is_zero, is_open, lpromo, store_log_tx_centered, oil_centered]`
  2. Conv1D encoder over 21-day YoY same-season window strictly at `[o-367 .. o-347]` (masked 0 if `<0` or `>=o`)
     `[log_sales_yoy - mu28, lpromo_yoy]`
  3. Known-future 16-day covariates at `[o .. o+15]` (NO right-boundary `p_lead1` cliff!):
     `[lpromo, p_lag1, dow_sin/cos, month_sin/cos, is_payday, eff_payday, days_to_payday/15,
       hol_nat, hol_loc, hol_evt, bts, payday_clock_tx_te, stage1_tx_pred,
       mu28, mu7-mu28, q50_28-mu28, q20_28-mu28, q80_28-mu28, eb_vel, ets_level-mu28,
       promo_lift_eb, beta_promo, is_sierra_school, h_norm]`
  4. 2x 3-Axis Axial Transformer Blocks (Pre-LN + MHA + SwiGLU FFN):
       - Temporal Attention along `H=16`
       - Cross-Store Attention along `S=54` (models `day x store` shocks!)
       - Cross-Family Attention along `F=33` (models `day x family` shocks!)
  5. Multi-Task Dual Head:
       - Hurdle prediction `sigmoid(logit) * softplus(mu28 + delta)`
       - Discrete-count 6-bucket auxiliary CE (`{0, (0,1.5], 2, 3, 4, >=5}`)
       - Store-level `log1p(tx)` shock auxiliary MSE (strictly `< cutoff` targets in training!)

Zero val-fold early-stopping leakage: training origins are strictly in `[max(120, cutoff-730), cutoff-16]`
so ALL 16 target days `o..o+15` are strictly `< cutoff`. Fixed cosine AdamW + final-25% SWA.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_axial_panel_v16 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_axial_panel_v16 --smoke-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_axial_panel_v16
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
import pandas as pd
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

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V16_DIR = DATA_PROCESSED_DIR / "v16"

HIST_LEN = 112
YOY_LEN = 21
C_HIST = 6
C_YOY = 2
C_FUT = 26


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encode_store_meta(panel: PanelV11) -> tuple[np.ndarray, list[int]]:
    """Return int64 `(54, 5)` store metadata IDs `[store, type, cluster, city, state]` and cardinalities."""
    sm = panel.store_meta.sort_values("store_nbr").reset_index(drop=True)
    cols = []
    cards = [N_STORES]
    cols.append(np.arange(N_STORES, dtype=np.int64))
    for cname in ("type", "cluster", "city", "state"):
        codes = pd.Categorical(sm[cname]).codes.astype(np.int64)
        cols.append(codes)
        cards.append(int(codes.max()) + 1)
    return np.stack(cols, axis=1), cards


class FoldPanelData:
    """Precomputed strictly causal arrays for one fold (`cutoff`)."""

    def __init__(
        self,
        panel: PanelV11,
        fold_name: str,
        cutoff: int,
        cal_v12: np.ndarray,
        hol_v12: np.ndarray,
        oil_f: np.ndarray,
        f13: dict[str, np.ndarray],
        f14: dict[str, np.ndarray],
    ) -> None:
        self.cutoff = cutoff
        T_end = cutoff + HORIZON
        self.T_end = T_end

        # Sales & masks strictly < cutoff
        self.log_sales = panel.log_sales[:cutoff].astype(np.float32)  # (cut, 54, 33)
        self.is_zero = (panel.raw_sales[:cutoff] <= 0.0).astype(np.float32)
        self.opened = panel.opened[:cutoff].astype(np.float32)  # (cut, 54)
        self.valid_sf = (panel.opened[:cutoff, :, None] & (~panel.is_quake_acute[:cutoff, None, None])).astype(np.float32)
        # Prefix sums for instant O(1) strictly causal mu28, mu7 at any origin o <= cutoff
        self.cs_y = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float64)
        self.cs_c = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
        op_f = self.opened.astype(np.float64)
        self.cs_y[1:] = np.cumsum(self.log_sales.astype(np.float64) * op_f[:, :, None], axis=0)
        self.cs_c[1:] = np.cumsum(op_f, axis=0)

        # Causal store log(tx) strictly < cutoff
        tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
        ltx = np.zeros((cutoff, N_STORES), dtype=np.float32)
        ltx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])
        self.tx_ok = tx_ok.astype(np.float32)
        self.raw_ltx = ltx
        self.cs_tx = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
        self.cs_tx_c = np.zeros((cutoff + 1, N_STORES), dtype=np.float64)
        self.cs_tx[1:] = np.cumsum(ltx * self.tx_ok, axis=0)
        self.cs_tx_c[1:] = np.cumsum(self.tx_ok, axis=0)

        # Oil strictly < cutoff (history) and centered
        oil_h = oil_f[:cutoff, 0].astype(np.float32)
        oil_m = float(oil_h.mean())
        self.oil_c = (oil_h - oil_m) / max(float(oil_h.std()), 1.0)

        # Promos truncated at cutoff + HORIZON (backward p_lag1 -> zero h=16 cliff!)
        promos = load_promos_v12(panel, fold_name)[:T_end].astype(np.float32)
        self.lpromo = np.log1p(np.clip(promos, 0.0, None))
        p_lag1 = np.zeros_like(self.lpromo)
        p_lag1[1:] = self.lpromo[:-1]
        self.p_lag1 = p_lag1

        # Deterministic calendar strictly on dates[:T_end]
        dt = panel.dates[:T_end]
        dow = dt.dayofweek.to_numpy(dtype=np.float32)
        mon = (dt.month.to_numpy(dtype=np.float32) - 1.0)
        day = dt.day.to_numpy(dtype=np.float32)
        dim = dt.days_in_month.to_numpy(dtype=np.float32)
        d_left = np.where(day >= 15.0, day - 15.0, day)
        d_right = np.where(day >= 15.0, dim - day, 15.0 - day)
        days_to_pd = np.minimum(d_left, d_right) / 15.0
        is_pd = ((day == 15.0) | (day == dim)).astype(np.float32)

        self.cal_day = np.stack([
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(2.0 * np.pi * mon / 12.0),
            np.cos(2.0 * np.pi * mon / 12.0),
            is_pd,
            cal_v12[:T_end, 18].astype(np.float32),  # eff_pd
            days_to_pd.astype(np.float32),
        ], axis=1).astype(np.float32)  # (T_end, 7)

        self.hol_day = np.stack([
            hol_v12[:T_end, :, 0].astype(np.float32),
            hol_v12[:T_end, :, 1].astype(np.float32),
            (hol_v12[:T_end, :, 9] + hol_v12[:T_end, :, 10]).astype(np.float32),
            hol_v12[:T_end, :, 12].astype(np.float32),
        ], axis=-1).astype(np.float32)  # (T_end, 54, 4)

        self.pte = f14["payday_clock_tx_te"][:T_end].astype(np.float32)  # (T_end, 54)
        self.tx_pred3 = f13["pred_log_tx_3b"][:T_end].astype(np.float32)  # (T_end, 54, 3)

        # Origin-indexed strictly causal snapshots (cutoff+1, 54, 33)
        self.q50_28 = f13["q50_28"].astype(np.float32)
        self.q20_28 = f13["q20_28"].astype(np.float32)
        self.q80_28 = f13["q80_28"].astype(np.float32)
        self.eb_vel = f13["eb_vel"].astype(np.float32)
        self.ets_level = f13["ets_level"].astype(np.float32)
        self.beta_promo = f13["beta_promo"].astype(np.float32)
        self.promo_lift_eb = f14["cond_promo_v14"][:, :, :, 3].astype(np.float32)

        self.sierra_sch = np.zeros((N_STORES, N_FAMILIES), dtype=np.float32)
        self.sierra_sch[:, panel.school_idx] = (panel.is_sierra > 0.5).astype(np.float32)
        self.h_norm = ((np.arange(HORIZON, dtype=np.float32) + 1.0) / float(HORIZON)) - 0.5

    def _window_mean(self, o: int, win: int) -> np.ndarray:
        lo = max(0, o - win)
        cnt = np.maximum(self.cs_c[o] - self.cs_c[lo], 1.0)[:, None]
        return ((self.cs_y[o] - self.cs_y[lo]) / cnt).astype(np.float32)

    def _tx_mean(self, o: int, win: int = 56) -> np.ndarray:
        lo = max(0, o - win)
        cnt = np.maximum(self.cs_tx_c[o] - self.cs_tx_c[lo], 1.0)
        return ((self.cs_tx[o] - self.cs_tx[lo]) / cnt).astype(np.float32)

    def build_origin(self, o: int, include_targets: bool = False):
        """Build strictly causal tensors for one origin `o` (observes sales/tx strictly `< o`)."""
        assert 0 <= o <= self.cutoff
        mu28 = self._window_mean(o, 28)  # (54, 33)
        mu7 = self._window_mean(o, 7)
        tx_m = self._tx_mean(o, 56)  # (54,)

        # 1. Raw 112-day daily history strictly [o - 112, o)
        hist = np.zeros((N_STORES, N_FAMILIES, HIST_LEN, C_HIST), dtype=np.float32)
        lo = max(0, o - HIST_LEN)
        L = o - lo
        if L > 0:
            dst = HIST_LEN - L
            y_sub = np.transpose(self.log_sales[lo:o], (1, 2, 0))  # (54, 33, L)
            z_sub = np.transpose(self.is_zero[lo:o], (1, 2, 0))
            op_sub = np.broadcast_to(self.opened[lo:o].T[:, None, :], (N_STORES, N_FAMILIES, L))
            lp_sub = np.transpose(self.lpromo[lo:o], (1, 2, 0))
            tx_sub = ((self.raw_ltx[lo:o] - tx_m[None, :]) * self.tx_ok[lo:o]).T[:, None, :]
            tx_sub = np.broadcast_to(tx_sub, (N_STORES, N_FAMILIES, L))
            oil_sub = np.broadcast_to(self.oil_c[lo:o][None, None, :], (N_STORES, N_FAMILIES, L))
            hist[:, :, dst:, 0] = (y_sub - mu28[:, :, None]) * op_sub
            hist[:, :, dst:, 1] = z_sub * op_sub
            hist[:, :, dst:, 2] = op_sub
            hist[:, :, dst:, 3] = lp_sub
            hist[:, :, dst:, 4] = np.clip(tx_sub, -3.0, 3.0)
            hist[:, :, dst:, 5] = np.clip(oil_sub, -3.0, 3.0)

        # 2. 21-day YoY same-season window strictly at [o - 367, o - 346), masked 0 if <0 or >=o
        yoy = np.zeros((N_STORES, N_FAMILIES, YOY_LEN, C_YOY), dtype=np.float32)
        y_idx = o - 365 - 2 + np.arange(YOY_LEN)
        ok_y = (y_idx >= 0) & (y_idx < o)
        if ok_y.any():
            yi = y_idx[ok_y]
            op_y = np.broadcast_to(self.opened[yi].T[:, None, :], (N_STORES, N_FAMILIES, len(yi)))
            yoy[:, :, ok_y, 0] = (np.transpose(self.log_sales[yi], (1, 2, 0)) - mu28[:, :, None]) * op_y
            yoy[:, :, ok_y, 1] = np.transpose(self.lpromo[yi], (1, 2, 0))

        # 3. Known-future 16-day covariates at [o, o + 16)
        fut = np.zeros((N_STORES, N_FAMILIES, HORIZON, C_FUT), dtype=np.float32)
        t0, t1 = o, o + HORIZON
        # Choose horizon-matched Stage-1 tx channel: 0 for h=1..2, 1 for h=3..6, 2 for h=7..16
        tx_p = np.empty((HORIZON, N_STORES), dtype=np.float32)
        tx_p[:2] = self.tx_pred3[t0 : t0 + 2, :, 0]
        tx_p[2:6] = self.tx_pred3[t0 + 2 : t0 + 6, :, 1]
        tx_p[6:] = self.tx_pred3[t0 + 6 : t1, :, 2]
        tx_p = np.clip(tx_p - tx_m[None, :], -2.0, 2.0)

        fut[:, :, :, 0] = np.transpose(self.lpromo[t0:t1], (1, 2, 0))
        fut[:, :, :, 1] = np.transpose(self.p_lag1[t0:t1], (1, 2, 0))
        fut[:, :, :, 2:9] = self.cal_day[t0:t1][None, None, :, :]
        fut[:, :, :, 9:13] = np.transpose(self.hol_day[t0:t1], (1, 0, 2))[:, None, :, :]
        fut[:, :, :, 13] = self.pte[t0:t1].T[:, None, :]
        fut[:, :, :, 14] = tx_p.T[:, None, :]
        fut[:, :, :, 15] = mu28[:, :, None]
        fut[:, :, :, 16] = (mu7 - mu28)[:, :, None]
        fut[:, :, :, 17] = (self.q50_28[o] - mu28)[:, :, None]
        fut[:, :, :, 18] = (self.q20_28[o] - mu28)[:, :, None]
        fut[:, :, :, 19] = (self.q80_28[o] - mu28)[:, :, None]
        fut[:, :, :, 20] = self.eb_vel[o][:, :, None]
        fut[:, :, :, 21] = (self.ets_level[o] - mu28)[:, :, None]
        fut[:, :, :, 22] = self.promo_lift_eb[o][:, :, None]
        fut[:, :, :, 23] = self.beta_promo[o][:, :, None]
        fut[:, :, :, 24] = self.sierra_sch[:, :, None]
        fut[:, :, :, 25] = self.h_norm[None, None, :]

        hist = np.nan_to_num(hist, nan=0.0, posinf=8.0, neginf=-8.0)
        yoy = np.nan_to_num(yoy, nan=0.0, posinf=8.0, neginf=-8.0)
        fut = np.nan_to_num(fut, nan=0.0, posinf=8.0, neginf=-8.0)

        if not include_targets:
            return hist, yoy, fut, mu28

        # Strict target masking: allow origins up to cutoff-1 so the most recent 15d get supervision!
        t_end_ok = min(t1, self.cutoff)
        n_ok = max(0, t_end_ok - t0)
        y_t = np.zeros((N_STORES, N_FAMILIES, HORIZON), dtype=np.float32)
        v_t = np.zeros((N_STORES, N_FAMILIES, HORIZON), dtype=np.float32)
        tx_y = np.zeros((N_STORES, HORIZON), dtype=np.float32)
        tx_v = np.zeros((N_STORES, HORIZON), dtype=np.float32)
        if n_ok > 0:
            y_t[:, :, :n_ok] = np.transpose(self.log_sales[t0:t_end_ok], (1, 2, 0)).astype(np.float32)
            v_t[:, :, :n_ok] = np.broadcast_to(
                np.transpose(self.valid_sf[t0:t_end_ok], (1, 2, 0)).astype(np.float32),
                (N_STORES, N_FAMILIES, n_ok),
            )
            tx_y[:, :n_ok] = (self.raw_ltx[t0:t_end_ok] - tx_m[None, :]).T.astype(np.float32)
            tx_v[:, :n_ok] = self.tx_ok[t0:t_end_ok].T.astype(np.float32)
        return hist, yoy, fut, mu28, y_t, v_t, tx_y, tx_v


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: int = 2, drop: float = 0.08):
        super().__init__()
        h = d * mult
        self.w12 = nn.Linear(d, 2 * h)
        self.w3 = nn.Linear(h, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class AxialBlock(nn.Module):
    """3-Axis Factorized Attention: H=16 (time) -> S=54 (cross-store) -> F=33 (cross-family) -> SwiGLU."""

    def __init__(self, d: int = 64, n_heads: int = 4, drop: float = 0.08):
        super().__init__()
        self.n_h = nn.LayerNorm(d)
        self.a_h = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.n_s = nn.LayerNorm(d)
        self.a_s = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.n_f = nn.LayerNorm(d)
        self.a_f = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.n_ff = nn.LayerNorm(d)
        self.ff = SwiGLU(d, mult=2, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, nF, H, D)
        B, S, nF, H, D = x.shape

        # 1. Temporal attention along H=16
        t = self.n_h(x).reshape(B * S * nF, H, D)
        t, _ = self.a_h(t, t, t, need_weights=False)
        x = x + t.reshape(B, S, nF, H, D)

        # 2. Cross-store attention along S=54
        st = self.n_s(x).permute(0, 2, 3, 1, 4).reshape(B * nF * H, S, D)
        st, _ = self.a_s(st, st, st, need_weights=False)
        x = x + st.reshape(B, nF, H, S, D).permute(0, 3, 1, 2, 4)

        # 3. Cross-family attention along nF=33
        fa = self.n_f(x).permute(0, 1, 3, 2, 4).reshape(B * S * H, nF, D)
        fa, _ = self.a_f(fa, fa, fa, need_weights=False)
        x = x + fa.reshape(B, S, H, nF, D).permute(0, 1, 3, 2, 4)

        # 4. SwiGLU FFN
        x = x + self.ff(self.n_ff(x))
        return x


class AxialPanelNetV16(nn.Module):
    def __init__(self, cat_cards: list[int], d: int = 64, n_layers: int = 2, n_heads: int = 4, drop: float = 0.08):
        super().__init__()
        self.d = d
        # Multi-scale causal Conv1D encoders over 112d history
        self.c3 = nn.Conv1d(C_HIST, 24, kernel_size=3, padding=1)
        self.c7 = nn.Conv1d(C_HIST, 24, kernel_size=7, padding=3)
        self.c14 = nn.Conv1d(C_HIST, 24, kernel_size=14, padding=7)
        self.c28 = nn.Conv1d(C_HIST, 24, kernel_size=28, padding=14)
        self.hist_proj = nn.Sequential(nn.Linear(96 * 2, d), nn.LayerNorm(d), nn.SiLU())

        # YoY 21d encoder
        self.yoy_c = nn.Conv1d(C_YOY, 16, kernel_size=5, padding=2)
        self.yoy_proj = nn.Sequential(nn.Linear(16 * 2, d // 2), nn.LayerNorm(d // 2), nn.SiLU())

        # Static entity embeddings
        self.e_store = nn.Embedding(cat_cards[0], 10)
        self.e_type = nn.Embedding(cat_cards[1], 4)
        self.e_cluster = nn.Embedding(cat_cards[2], 6)
        self.e_city = nn.Embedding(cat_cards[3], 6)
        self.e_state = nn.Embedding(cat_cards[4], 6)
        self.e_fam = nn.Embedding(N_FAMILIES, 16)
        self.e_sf = nn.Embedding(N_STORES * N_FAMILIES, 6)

        self.register_buffer("f_ids", torch.arange(N_FAMILIES, dtype=torch.long))
        self.register_buffer("s_ids", torch.arange(N_STORES, dtype=torch.long))

        in_dim = d + (d // 2) + C_FUT + 10 + 4 + 6 + 6 + 6 + 16 + 6
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.blocks = nn.ModuleList([AxialBlock(d=d, n_heads=n_heads, drop=drop) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d)

        # Heads: hurdle (occ_logit, pos_delta) + linear skip + per-family readout, 6-bucket count, store tx aux
        self.hurdle_head = nn.Linear(d, 2)
        self.fut_skip = nn.Linear(C_FUT, 2)
        self.family_read = nn.Parameter(torch.zeros(N_FAMILIES, 2, d))
        self.count_head = nn.Linear(d, 6)
        self.tx_head = nn.Linear(d, 1)
        with torch.no_grad():
            self.hurdle_head.weight.mul_(0.1)
            self.hurdle_head.bias.zero_()
            self.hurdle_head.bias[0] = 1.5  # start mostly open
            self.fut_skip.weight.zero_()
            self.fut_skip.bias.zero_()

    def forward(
        self,
        hist: torch.Tensor,   # (B, 54, 33, 112, C_HIST)
        yoy: torch.Tensor,    # (B, 54, 33, 21, C_YOY)
        fut: torch.Tensor,    # (B, 54, 33, 16, C_FUT)
        mu28: torch.Tensor,   # (B, 54, 33)
        store_ids: torch.Tensor,  # (54, 5)
    ):
        B, S, nF, L, _ = hist.shape
        H = fut.shape[3]

        # History Conv1D encoding (take last-7 mean + full recent-28 mean!)
        hc = hist.reshape(B * S * nF, L, C_HIST).transpose(1, 2)
        z = torch.cat([
            F.silu(self.c3(hc)[:, :, :L]),
            F.silu(self.c7(hc)[:, :, :L]),
            F.silu(self.c14(hc)[:, :, :L]),
            F.silu(self.c28(hc)[:, :, :L]),
        ], dim=1)  # (BSF, 96, L)
        z_last7 = z[:, :, -7:].mean(dim=-1)
        z_last28 = z[:, :, -28:].mean(dim=-1)
        h_vec = self.hist_proj(torch.cat([z_last7, z_last28], dim=-1)).reshape(B, S, nF, self.d)

        # YoY encoding (mean over full 21d + max pool)
        yc = yoy.reshape(B * S * nF, YOY_LEN, C_YOY).transpose(1, 2)
        yz = F.silu(self.yoy_c(yc))
        y_vec = self.yoy_proj(torch.cat([yz.mean(dim=-1), yz.amax(dim=-1)], dim=-1)).reshape(B, S, nF, self.d // 2)

        # Entity embeddings broadcast to (B, S, nF, H, E)
        s_emb = torch.cat([
            self.e_store(store_ids[:, 0]),
            self.e_type(store_ids[:, 1]),
            self.e_cluster(store_ids[:, 2]),
            self.e_city(store_ids[:, 3]),
            self.e_state(store_ids[:, 4]),
        ], dim=-1)[None, :, None, None, :].expand(B, S, nF, H, -1)
        f_emb = self.e_fam(self.f_ids)[None, None, :, None, :].expand(B, S, nF, H, -1)
        sf_idx = self.s_ids[:, None] * nF + self.f_ids[None, :]
        sf_emb = self.e_sf(sf_idx)[None, :, :, None, :].expand(B, S, nF, H, -1)

        tok = torch.cat([
            h_vec[:, :, :, None, :].expand(B, S, nF, H, -1),
            y_vec[:, :, :, None, :].expand(B, S, nF, H, -1),
            fut,
            s_emb,
            f_emb,
            sf_emb,
        ], dim=-1)
        x = self.in_proj(tok)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_out(x)  # (B, S, F, H, D)

        hh = self.hurdle_head(x) + self.fut_skip(fut) + torch.einsum("bsfhd,fkd->bsfhk", x, self.family_read)
        occ_logit = hh[:, :, :, :, 0]
        pos_mag = F.softplus(mu28[:, :, :, None] + hh[:, :, :, :, 1])
        pred = torch.sigmoid(occ_logit) * pos_mag
        cnt_logits = self.count_head(x)
        tx_pred = self.tx_head(x.mean(dim=2)).squeeze(-1)  # (B, S, H)
        return pred, occ_logit, pos_mag, cnt_logits, tx_pred


def _swa_update(swa_state, model, swa_n):
    if swa_state is None:
        return {k: v.detach().float().clone() for k, v in model.state_dict().items()}, 1
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            swa_state[k].add_(v.detach().float())
    return swa_state, swa_n + 1


def _swa_apply(swa_state, model, swa_n):
    if swa_state is not None and swa_n > 0:
        model.load_state_dict({k: (v / swa_n).to(model.state_dict()[k].dtype) for k, v in swa_state.items()})


def _train_fold(
    fd: FoldPanelData,
    store_ids_np: np.ndarray,
    cat_cards: list[int],
    seeds: tuple[int, ...],
    steps: int,
    batch_origins: int,
    grad_accum: int,
    lr: float,
    d: int,
    n_layers: int,
    device: torch.device,
) -> np.ndarray:
    # Strictly leak-free origins up to cutoff - 1 (targets >= cutoff are masked v_t=0, tx_v=0!)
    o_lo = max(120, fd.cutoff - 760)
    o_hi = fd.cutoff - 1
    origins = np.arange(o_lo, o_hi + 1, dtype=np.int64)
    age = (o_hi - origins).astype(np.float64)
    w = 0.20 + 0.80 * np.exp2(-age / 220.0)
    for k in (1, 2):
        w += 0.60 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)
    probs = w / w.sum()

    # Pre-build evaluation tensor at origin = cutoff
    eh, ey, ef, em = fd.build_origin(fd.cutoff, include_targets=False)
    eh_t = torch.from_numpy(eh[None]).to(device)
    ey_t = torch.from_numpy(ey[None]).to(device)
    ef_t = torch.from_numpy(ef[None]).to(device)
    em_t = torch.from_numpy(em[None]).to(device)
    sid_t = torch.from_numpy(store_ids_np).to(device)

    t_b1, t_b2, t_b3, t_b4 = [float(np.log1p(v)) for v in (1.5, 2.5, 3.5, 4.5)]
    preds_s = []

    for sd in seeds:
        _seed_all(sd + fd.cutoff)
        rng = np.random.default_rng(sd + fd.cutoff * 13)
        model = AxialPanelNetV16(cat_cards=cat_cards, d=d, n_layers=n_layers, n_heads=4, drop=0.15).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

        swa_start = int(steps * 0.75)
        swa_state, swa_n = None, 0

        chosen = rng.choice(origins, size=(steps, grad_accum, batch_origins), replace=True, p=probs)
        model.train()
        running_fit = 0.0
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            step_fit = 0.0
            for ga in range(grad_accum):
                bh, by, bf, bm, bY, bV, bTX, bTV = [], [], [], [], [], [], [], []
                for oi in chosen[step, ga]:
                    hi, yi, fi, mi, yti, vti, txi, tvi = fd.build_origin(int(oi), include_targets=True)
                    bh.append(hi); by.append(yi); bf.append(fi); bm.append(mi)
                    bY.append(yti); bV.append(vti); bTX.append(txi); bTV.append(tvi)

                ht = torch.from_numpy(np.stack(bh, 0)).to(device, non_blocking=True)
                yt_in = torch.from_numpy(np.stack(by, 0)).to(device, non_blocking=True)
                ft = torch.from_numpy(np.stack(bf, 0)).to(device, non_blocking=True)
                mt = torch.from_numpy(np.stack(bm, 0)).to(device, non_blocking=True)
                Yt = torch.from_numpy(np.stack(bY, 0)).to(device, non_blocking=True)
                Vt = torch.from_numpy(np.stack(bV, 0)).to(device, non_blocking=True)
                TXt = torch.from_numpy(np.stack(bTX, 0)).to(device, non_blocking=True)
                TVt = torch.from_numpy(np.stack(bTV, 0)).to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pred, occ_l, pos_m, cnt_l, tx_p = model(ht, yt_in, ft, mt, sid_t)
                    fit = ((pred - Yt).square() * Vt).sum() / Vt.sum().clamp_min(1.0)
                    inc = (Yt > 0.0).float() * Vt
                    occ = (F.binary_cross_entropy_with_logits(occ_l, (Yt > 0.0).float(), reduction="none") * Vt).sum() / Vt.sum().clamp_min(1.0)
                    pos = ((pos_m - Yt).square() * inc).sum() / inc.sum().clamp_min(1.0)
                    bt = (
                        (Yt > 0.0).long()
                        + (Yt > t_b1).long()
                        + (Yt > t_b2).long()
                        + (Yt > t_b3).long()
                        + (Yt > t_b4).long()
                    )
                    ce = (F.cross_entropy(cnt_l.reshape(-1, 6), bt.reshape(-1), reduction="none").reshape_as(Vt) * Vt).sum() / Vt.sum().clamp_min(1.0)
                    tx_l = ((tx_p - TXt).square() * TVt).sum() / TVt.sum().clamp_min(1.0)
                    loss = (fit + 0.16 * occ + 0.10 * pos + 0.05 * ce + 0.12 * tx_l) / float(grad_accum)
                loss.backward()
                step_fit += float(fit.detach()) / float(grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            sched.step()
            running_fit += step_fit
            if (step + 1) % 150 == 0:
                print(f"    [seed={sd}] step {step+1:4d}/{steps} fit_MSE={running_fit/150:.5f} (RMSE~{np.sqrt(running_fit/150):.4f})", flush=True)
                running_fit = 0.0
            if step >= swa_start and (step - swa_start) % 10 == 0:
                swa_state, swa_n = _swa_update(swa_state, model, swa_n)

        _swa_apply(swa_state, model, swa_n)
        model.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_ev, _, _, _, _ = model(eh_t, ey_t, ef_t, em_t, sid_t)  # (1, 54, 33, 16)
            p_np = p_ev[0].float().clamp(0.0, 18.0).permute(2, 0, 1).cpu().numpy()  # (16, 54, 33)
        preds_s.append(p_np)
        del model, opt, sched, swa_state
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del eh_t, ey_t, ef_t, em_t, sid_t
    return np.mean(preds_s, axis=0).astype(np.float32)


def _self_test(panel: PanelV11, cal_v12, hol_v12, oil_f) -> None:
    f13 = dict(np.load(V13_DIR / "feats_TEST.npz"))
    f14 = dict(np.load(V14_DIR / "feats_TEST.npz"))
    cut = 1688
    fd_c = FoldPanelData(panel, "TEST", cut, cal_v12, hol_v12, oil_f, f13, f14)
    hc, yc, fc, mc = fd_c.build_origin(cut, include_targets=False)

    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.raw_sales[cut:] = 1e6
    mut.log_sales[cut:] = np.log1p(1e6)
    mut.raw_tx[cut:] = 1e6
    fd_m = FoldPanelData(mut, "TEST", cut, cal_v12, hol_v12, oil_f, f13, f14)
    hm, ym, fm, mm = fd_m.build_origin(cut, include_targets=False)

    dh = float(np.max(np.abs(hc - hm)))
    dy = float(np.max(np.abs(yc - ym)))
    df = float(np.max(np.abs(fc - fm)))
    dm = float(np.max(np.abs(mc - mm)))
    assert dh == 0.0 and dy == 0.0 and df == 0.0 and dm == 0.0, f"LEAKAGE: {dh},{dy},{df},{dm}"
    assert np.isfinite(hc).all() and np.isfinite(yc).all() and np.isfinite(fc).all()
    print(f"[axial_v16] Zero-leakage self-test PASSED: hist={hc.shape} yoy={yc.shape} fut={fc.shape} diff=({dh},{dy},{df},{dm})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--batch-origins", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--name", type=str, default="nn_axial_panel_v16")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    V16_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]

    if args.self_test:
        _self_test(panel, cal_v12, hol_v12, oil_f)
        return

    store_ids_np, cat_cards = _encode_store_meta(panel)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = (42, 137, 271, 509)[: args.seeds]

    if args.smoke_test:
        fs = FOLDS_V11[3]  # F4
        tf = time.time()
        f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
        fd = FoldPanelData(panel, fs.name, fs.cutoff, cal_v12, hol_v12, oil_f, f13, f14)
        pred = _train_fold(fd, store_ids_np, cat_cards, seeds=(42, 137), steps=args.steps, batch_origins=args.batch_origins, grad_accum=args.grad_accum, lr=args.lr, d=args.d, n_layers=args.n_layers, device=device)
        yt = panel.log_sales[fs.val_start : fs.val_end + 1]
        m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
        r_all = float(np.sqrt(np.mean((pred - yt) ** 2)))
        r_32 = float(np.sqrt(np.mean((pred[:, :, m32] - yt[:, :, m32]) ** 2)))
        e_new = (pred - yt).ravel()
        e_nn = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][3] - yt).ravel()
        print(f"[smoke-test] {args.name} F4_all33={r_all:.5f} F4_32f={r_32:.5f} corr_nn13={np.corrcoef(e_new, e_nn)[0,1]:.4f} time={time.time()-tf:.1f}s")
        return

    t0 = time.time()
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        ckpt = V16_DIR / f"_ckpt_{args.name}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{args.name}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
            fd = FoldPanelData(panel, fs.name, fs.cutoff, cal_v12, hol_v12, oil_f, f13, f14)
            pred = _train_fold(fd, store_ids_np, cat_cards, seeds=seeds, steps=args.steps, batch_origins=args.batch_origins, grad_accum=args.grad_accum, lr=args.lr, d=args.d, n_layers=args.n_layers, device=device)
            np.save(ckpt, pred)
            del fd, f13, f14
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
    e_nn = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    print(f"  corr({args.name}, nn_hurdle_matched_v13) = {np.corrcoef(e_new, e_nn)[0, 1]:.4f}")
    save_model_preds(args.name, oof, test, {"family": "axial_panel_transformer_v16", "d": args.d, "n_layers": args.n_layers, "seeds": list(seeds), "steps": args.steps, "metrics": m}, out_dir=V16_DIR)
    for p in V16_DIR.glob(f"_ckpt_{args.name}_*.npy"):
        p.unlink()
    print(f"[axial_v16] Saved {args.name}.npz in {(time.time()-t0)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
