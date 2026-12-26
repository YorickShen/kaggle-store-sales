"""Step 2 (v14): True raw-sequence deep learning models (GPU PyTorch, zero new deps).

Two structurally distinct sequence architectures adapted from Favorita 2nd & 5th place solutions:
  1. `--arch wavenet`: Favorita 2nd Place (Kechyn et al., arXiv:1803.04037)
     - 7-layer Gated Dilated Causal Conv1D encoder (dilations [1,2,4,8,16,32,64], k=2/3)
       reading raw 256-day continuous history + macro family/store/tx/oil/calendar channels.
     - Unshared multi-horizon decoder combining encoder multi-scale context, horizon-aligned
       same-DOW encoder states (-7, -14, -21, -28), static embeddings (incl. series_id,
       cluster, city, state), and all 16 known future covariates -> 2-layer BiGRU -> Hurdle head.
  2. `--arch gru`: Favorita 5th Place (LenzDu / Arthur Suilin Seq2Seq)
     - 2-layer causal GRU encoder over last 140 days + Horizon-Aligned same-DOW attention
       over offsets (-7, -14, -21, -28, -35, -56) -> unshared 2-layer BiGRU decoder -> Hurdle head.

Zero-leakage guarantee:
  - Slices sales/tx arrays strictly to [:cutoff].
  - Training origins t0 satisfy t0 + 16 <= cutoff (every target < cutoff).
  - No early stopping on validation fold; fixed cosine schedule + final-25% SWA + 3 seeds.
  - All tensors live on GPU (tiny ~12 MB raw panel) -> minimal host RAM (<0.5 GB)!

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_wavenet_v14 --arch wavenet --inner-check
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_wavenet_v14 --arch wavenet
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_wavenet_v14 --arch gru
"""

from __future__ import annotations

import argparse
import gc
import math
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

SAME_DOW_OFFSETS_WN = (-7, -14, -21, -28)
SAME_DOW_OFFSETS_GRU = (-7, -14, -21, -28, -35, -56)


def _seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _origin_probs(o_min: int, o_max: int, ref_cutoff: int, half_life: float = 220.0) -> tuple[np.ndarray, np.ndarray]:
    origins = np.arange(o_min, o_max + 1, dtype=np.int64)
    age = np.maximum(0.0, (ref_cutoff - (origins + HORIZON)).astype(np.float64))
    w = np.power(0.5, age / half_life)
    for k in (1, 2, 3):
        w += 0.70 * np.exp(-0.5 * ((age - 365.0 * k) / 20.0) ** 2)
    p = (w / w.sum()).astype(np.float64)
    return origins, p


class GatedDilatedBlock(nn.Module):
    def __init__(self, d: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(d, 2 * d, kernel_size=kernel_size, dilation=dilation)
        self.res_proj = nn.Conv1d(d, d, kernel_size=1)
        self.skip_proj = nn.Conv1d(d, d, kernel_size=1)
        self.norm = nn.GroupNorm(8, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, d, L)
        h = F.pad(x, (self.pad, 0))
        h = self.conv(h)
        f, g = h.chunk(2, dim=1)
        z = torch.tanh(f) * torch.sigmoid(g)
        z = self.drop(z)
        res = self.norm(x + self.res_proj(z))
        skip = self.skip_proj(z)
        return res, skip


class StaticMetaEmbed(nn.Module):
    def __init__(self, n_clusters: int, n_cities: int, n_states: int, n_types: int) -> None:
        super().__init__()
        self.e_store = nn.Embedding(N_STORES, 12)
        self.e_fam = nn.Embedding(N_FAMILIES, 16)
        self.e_ser = nn.Embedding(N_STORES * N_FAMILIES, 16)
        self.e_clu = nn.Embedding(n_clusters, 8)
        self.e_cit = nn.Embedding(n_cities, 8)
        self.e_sta = nn.Embedding(n_states, 6)
        self.e_typ = nn.Embedding(n_types, 4)
        self.out_dim = 12 + 16 + 16 + 8 + 8 + 6 + 4

    def forward(self, s_idx: torch.Tensor, f_idx: torch.Tensor, meta_codes: torch.Tensor) -> torch.Tensor:
        # meta_codes: (54, 4) -> [type, cluster, city, state]
        mc = meta_codes[s_idx]
        ser = s_idx * N_FAMILIES + f_idx
        return torch.cat([
            self.e_store(s_idx),
            self.e_fam(f_idx),
            self.e_ser(ser),
            self.e_typ(mc[:, 0]),
            self.e_clu(mc[:, 1]),
            self.e_cit(mc[:, 2]),
            self.e_sta(mc[:, 3]),
        ], dim=-1)


class Seq2SeqWaveNetV14(nn.Module):
    def __init__(
        self,
        c_hist: int,
        c_fut: int,
        meta_dims: tuple[int, int, int, int],
        d_model: int = 96,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        n_typ, n_clu, n_cit, n_sta = meta_dims
        self.stat_emb = StaticMetaEmbed(n_clu, n_cit, n_sta, n_typ)
        d_stat = self.stat_emb.out_dim
        self.d_model = d_model

        self.in_proj = nn.Linear(c_hist + d_stat, d_model)
        self.blocks = nn.ModuleList([
            GatedDilatedBlock(d_model, kernel_size=2, dilation=dil, dropout=dropout)
            for dil in (1, 2, 4, 8, 16, 32, 64)
        ])
        self.enc_norm = nn.LayerNorm(d_model)

        # Fuse multi-scale context (last, m7, m28) + 4 same-DOW states + fut covariates + static emb
        dec_in = c_fut + d_stat + d_model * (3 + len(SAME_DOW_OFFSETS_WN))
        self.dec_proj = nn.Sequential(
            nn.Linear(dec_in, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.dec_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.dec_norm = nn.LayerNorm(d_model * 2)
        self.head_p = nn.Linear(d_model * 2, 1)
        self.head_d = nn.Linear(d_model * 2, 1)
        self.head_direct = nn.Linear(d_model * 2, 1)
        self.head_gate = nn.Linear(d_model * 2, 1)

    def forward(
        self,
        x_hist: torch.Tensor,   # (B, L, c_hist)
        x_fut: torch.Tensor,    # (B, 16, c_fut)
        anchor28: torch.Tensor, # (B,)
        s_idx: torch.Tensor,
        f_idx: torch.Tensor,
        meta_codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x_hist.shape
        st = self.stat_emb(s_idx, f_idx, meta_codes)  # (B, d_stat)
        st_l = st.unsqueeze(1).expand(B, L, -1)
        h = self.in_proj(torch.cat([x_hist, st_l], dim=-1)).transpose(1, 2)  # (B, d, L)

        skip_sum = torch.zeros_like(h)
        for blk in self.blocks:
            h, sk = blk(h)
            skip_sum = skip_sum + sk
        enc = self.enc_norm(F.gelu(skip_sum).transpose(1, 2))  # (B, L, d)

        # Multi-scale summary
        ctx_last = enc[:, -1, :]
        ctx_7 = enc[:, -7:, :].mean(dim=1)
        ctx_28 = enc[:, -28:, :].mean(dim=1)
        ctx_ms = torch.cat([ctx_last, ctx_7, ctx_28], dim=-1).unsqueeze(1).expand(B, HORIZON, -1)

        # Horizon-aligned same-DOW encoder states strictly inside [0..L-1]
        h_arr = torch.arange(HORIZON, device=enc.device)  # 0..15
        sd_feats = []
        for off in SAME_DOW_OFFSETS_WN:
            # Target h relative to cutoff (index L) is L + h. Latest same DOW < L is:
            pos = L + h_arr - 7 * (1 + h_arr // 7) + (off + 7)
            pos = pos.clamp(0, L - 1)
            sd_feats.append(enc[:, pos, :])  # (B, 16, d)
        sd_cat = torch.cat(sd_feats, dim=-1)

        st_h = st.unsqueeze(1).expand(B, HORIZON, -1)
        dec_x = self.dec_proj(torch.cat([x_fut, st_h, ctx_ms, sd_cat], dim=-1))
        dec_out, _ = self.dec_gru(dec_x)
        dec_out = self.dec_norm(dec_out)

        p_logit = self.head_p(dec_out).squeeze(-1)  # (B, 16)
        p_nz = torch.sigmoid(p_logit)
        y_pos = F.softplus(anchor28.unsqueeze(1) + self.head_d(dec_out).squeeze(-1))
        y_hurdle = p_nz * y_pos
        y_dir = F.softplus(anchor28.unsqueeze(1) + self.head_direct(dec_out).squeeze(-1))
        g = torch.sigmoid(self.head_gate(dec_out).squeeze(-1))
        pred = g * y_hurdle + (1.0 - g) * y_dir
        return pred, p_logit


class Seq2SeqGRUV14(nn.Module):
    def __init__(
        self,
        c_hist: int,
        c_fut: int,
        meta_dims: tuple[int, int, int, int],
        d_model: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        n_typ, n_clu, n_cit, n_sta = meta_dims
        self.stat_emb = StaticMetaEmbed(n_clu, n_cit, n_sta, n_typ)
        d_stat = self.stat_emb.out_dim
        self.d_model = d_model

        self.in_proj = nn.Linear(c_hist + d_stat, d_model)
        self.enc_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # Learned attention over same-DOW offsets (-7..-56) per horizon step
        self.attn_q = nn.Linear(c_fut + d_stat, d_model)
        self.attn_k = nn.Linear(d_model, d_model)
        self.attn_v = nn.Linear(d_model, d_model)

        dec_in = c_fut + d_stat + d_model * 4
        self.dec_proj = nn.Sequential(
            nn.Linear(dec_in, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.dec_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.dec_norm = nn.LayerNorm(d_model * 2)
        self.head_p = nn.Linear(d_model * 2, 1)
        self.head_d = nn.Linear(d_model * 2, 1)
        self.head_direct = nn.Linear(d_model * 2, 1)
        self.head_gate = nn.Linear(d_model * 2, 1)

    def forward(
        self,
        x_hist: torch.Tensor,
        x_fut: torch.Tensor,
        anchor28: torch.Tensor,
        s_idx: torch.Tensor,
        f_idx: torch.Tensor,
        meta_codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x_hist.shape
        st = self.stat_emb(s_idx, f_idx, meta_codes)
        st_l = st.unsqueeze(1).expand(B, L, -1)
        hin = self.in_proj(torch.cat([x_hist, st_l], dim=-1))
        enc, _ = self.enc_gru(hin)
        enc = self.enc_norm(enc)  # (B, L, d)

        ctx_last = enc[:, -1, :]
        ctx_7 = enc[:, -7:, :].mean(dim=1)
        ctx_28 = enc[:, -28:, :].mean(dim=1)
        ctx_ms = torch.cat([ctx_last, ctx_7, ctx_28], dim=-1).unsqueeze(1).expand(B, HORIZON, -1)

        # Gather same-DOW positions: (16, K_off)
        h_arr = torch.arange(HORIZON, device=enc.device)
        offs = torch.tensor(SAME_DOW_OFFSETS_GRU, device=enc.device)
        base_pos = (L + h_arr - 7 * (1 + h_arr // 7))[:, None]  # (16, 1)
        pos = (base_pos + offs[None, :] + 7).clamp(0, L - 1)    # (16, K_off)
        enc_sd = enc[:, pos, :]  # (B, 16, K_off, d)

        st_h = st.unsqueeze(1).expand(B, HORIZON, -1)
        q = self.attn_q(torch.cat([x_fut, st_h], dim=-1)).unsqueeze(2)  # (B, 16, 1, d)
        k = self.attn_k(enc_sd)
        v = self.attn_v(enc_sd)
        att = torch.softmax((q * k).sum(dim=-1) / math.sqrt(self.d_model), dim=-1)  # (B, 16, K_off)
        ctx_sd = (att.unsqueeze(-1) * v).sum(dim=2)  # (B, 16, d)

        dec_x = self.dec_proj(torch.cat([x_fut, st_h, ctx_ms, ctx_sd], dim=-1))
        dec_out, _ = self.dec_gru(dec_x)
        dec_out = self.dec_norm(dec_out)

        p_logit = self.head_p(dec_out).squeeze(-1)
        p_nz = torch.sigmoid(p_logit)
        y_pos = F.softplus(anchor28.unsqueeze(1) + self.head_d(dec_out).squeeze(-1))
        y_hurdle = p_nz * y_pos
        y_dir = F.softplus(anchor28.unsqueeze(1) + self.head_direct(dec_out).squeeze(-1))
        g = torch.sigmoid(self.head_gate(dec_out).squeeze(-1))
        pred = g * y_hurdle + (1.0 - g) * y_dir
        return pred, p_logit


class FoldGPUData:
    """Compact GPU-resident fold tensors with strict [:cutoff] slicing for zero leakage."""

    def __init__(
        self,
        panel: PanelV11,
        fold_name: str,
        cutoff: int,
        cal_v12: np.ndarray,
        hol_v12: np.ndarray,
        oil_f: np.ndarray,
        device: torch.device,
    ) -> None:
        self.cutoff = cutoff
        self.T_end = cutoff + HORIZON
        self.device = device

        # Slice strictly < cutoff for ALL target-derived arrays!
        log_y = panel.log_sales[:cutoff].astype(np.float32)  # (cut, 54, 33)
        opened = panel.opened[:cutoff].astype(np.float32)    # (cut, 54)
        self.warm_mask = panel.opened[:cutoff].any(axis=0)   # (54,)

        # Prefix sums for instant O(1) causal rolling anchors at any origin t0
        cs_y = np.zeros((cutoff + 1, N_STORES, N_FAMILIES), dtype=np.float32)
        cs_c = np.zeros((cutoff + 1, N_STORES), dtype=np.float32)
        cs_y[1:] = np.cumsum(log_y * opened[:, :, None], axis=0)
        cs_c[1:] = np.cumsum(opened, axis=0)
        self.cs_y = torch.from_numpy(cs_y).to(device)
        self.cs_c = torch.from_numpy(cs_c).to(device)

        # Chain-family & store mean-log strictly < cutoff
        fam_den = np.maximum(opened.sum(axis=1, keepdims=True), 1.0)
        fam_mean = (log_y * opened[:, :, None]).sum(axis=1) / fam_den  # (cut, 33)
        sto_mean = log_y.mean(axis=2)                                  # (cut, 54)

        # Causal log_tx strictly < cutoff
        tx_ok = (panel.raw_tx[:cutoff] > 0) & panel.tx_present[:cutoff]
        ltx = np.zeros((cutoff, N_STORES), dtype=np.float32)
        ltx[tx_ok] = np.log(panel.raw_tx[:cutoff][tx_ok])
        # Simple causal standardization per store using < cutoff stats
        tx_mu = np.zeros(N_STORES, dtype=np.float32)
        tx_sd = np.ones(N_STORES, dtype=np.float32)
        for s in range(N_STORES):
            if tx_ok[:, s].sum() > 5:
                tx_mu[s] = float(ltx[tx_ok[:, s], s].mean())
                tx_sd[s] = max(float(ltx[tx_ok[:, s], s].std()), 0.1)
        ltx_z = np.where(tx_ok, (ltx - tx_mu[None, :]) / tx_sd[None, :], 0.0).astype(np.float32)

        # Known promos strictly truncated at cutoff + HORIZON
        promos = load_promos_v12(panel, fold_name)[: self.T_end].astype(np.float32)
        lpromos = np.log1p(np.clip(promos, 0.0, None))

        # v13 + v14 causal caches
        z13 = np.load(V13_DIR / f"feats_{fold_name}.npz")
        z14 = np.load(V14_DIR / f"feats_{fold_name}.npz")
        pred_tx_3b = z13["pred_log_tx_3b"][: self.T_end].astype(np.float32)  # (T_end, 54, 3)
        promo_life = z13["promo_life"][: self.T_end].astype(np.float32)      # (T_end, 54, 33, 5)
        pte_tx = z14["payday_clock_tx_te"][: self.T_end].astype(np.float32)  # (T_end, 54)
        promo_lead = z14["promo_lead_v14"][: self.T_end].astype(np.float32)  # (T_end, 54, 33, 8)
        cond_p = z14["cond_promo_v14"][: cutoff + 1].astype(np.float32)      # (cut+1, 54, 33, 4)

        # Normalize oil strictly using < cutoff stats
        oil_c = oil_f[: self.T_end].copy()
        o_mu = oil_c[:cutoff].mean(axis=0, keepdims=True)
        o_sd = np.maximum(oil_c[:cutoff].std(axis=0, keepdims=True), 1e-3)
        oil_z = ((oil_c - o_mu) / o_sd).astype(np.float32)

        # Compact calendar channels: pick 14 clean deterministic cols from cal_v12 + oil
        cal_c = cal_v12[: self.T_end].astype(np.float32)
        hol_c = hol_v12[: self.T_end].astype(np.float32)  # (T_end, 54, 13)

        # Causal promo 28d rolling mean prefix for promo_delta_vs_28d
        cs_lp = np.zeros((self.T_end + 1, N_STORES, N_FAMILIES), dtype=np.float32)
        cs_lp[1:] = np.cumsum(lpromos, axis=0)

        # Store tensors on GPU
        self.log_y = torch.from_numpy(log_y).to(device)
        self.nz_y = (self.log_y > 0).float()
        self.opened = torch.from_numpy(opened).to(device)
        self.fam_mean = torch.from_numpy(fam_mean.astype(np.float32)).to(device)
        self.sto_mean = torch.from_numpy(sto_mean.astype(np.float32)).to(device)
        self.ltx_z = torch.from_numpy(ltx_z).to(device)
        self.tx_ok = torch.from_numpy(tx_ok.astype(np.float32)).to(device)
        self.lpromos = torch.from_numpy(lpromos).to(device)
        self.cs_lp = torch.from_numpy(cs_lp).to(device)
        self.promo_life = torch.from_numpy(promo_life).to(device)
        self.promo_lead = torch.from_numpy(promo_lead).to(device)
        self.cond_p = torch.from_numpy(cond_p).to(device)
        self.pred_tx_3b = torch.from_numpy(pred_tx_3b).to(device)
        self.pte_tx = torch.from_numpy(pte_tx).to(device)
        self.tx_mu = torch.from_numpy(tx_mu).to(device)
        self.tx_sd = torch.from_numpy(tx_sd).to(device)
        self.oil_z = torch.from_numpy(oil_z).to(device)
        self.cal_c = torch.from_numpy(cal_c).to(device)
        self.hol_c = torch.from_numpy(hol_c).to(device)

        # Store meta codes: [type, cluster, city, state]
        sm = panel.store_meta
        mc = np.column_stack([
            pd.Categorical(sm["type"]).codes,
            pd.Categorical(sm["cluster"]).codes,
            pd.Categorical(sm["city"]).codes,
            pd.Categorical(sm["state"]).codes,
        ]).astype(np.int64)
        self.meta_codes = torch.from_numpy(mc).to(device)
        self.meta_dims = (
            int(mc[:, 0].max()) + 1,
            int(mc[:, 1].max()) + 1,
            int(mc[:, 2].max()) + 1,
            int(mc[:, 3].max()) + 1,
        )

        # Keep clean channel dims (computed dynamically below)
        self.c_hist = 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 4 + 8 + 5  # 25
        # Wait: let's verify exact concat counts in build_batch!
        # Hist: y_res, y_raw, nz, lpromo, fam_res, sto_res, ltx_z, tx_ok, opened (9)
        #     + oil_z (4) + cal_sel (8) + hol_sel (5) = 26
        self.c_hist = 26
        # Fut: lpromo, p_delta28, promo_life (5), promo_lead (8), cal_c (22 -> 14 sel), hol_c (13),
        #      oil_z (4), pte_tx, pred_tx_z, cond_p (4), anchor28, yoy_364, yoy_ok, h_norm = 55
        # Let's compute exact count programmatically via dry run on 1 sample!
        xh, xf, _ = self.build_batch(
            torch.tensor([max(300, cutoff - 20)], device=device),
            torch.tensor([0], device=device),
            torch.tensor([0], device=device),
            L=16,
        )
        self.c_hist = xh.shape[-1]
        self.c_fut = xf.shape[-1]

    def anchor_28(self, t0: torch.Tensor, s: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        lo = (t0 - 28).clamp(min=0)
        num = self.cs_y[t0, s, f] - self.cs_y[lo, s, f]
        den = (self.cs_c[t0, s] - self.cs_c[lo, s]).clamp(min=1.0)
        return num / den

    def build_batch(
        self,
        t0: torch.Tensor,   # (B,) exclusive origin index
        s: torch.Tensor,    # (B,)
        f: torch.Tensor,    # (B,)
        L: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = t0.shape[0]
        anc28 = self.anchor_28(t0, s, f)  # (B,)

        # Past window [t0 - L .. t0 - 1]
        offs_h = torch.arange(-L, 0, device=self.device)  # (L,)
        idx_h = (t0[:, None] + offs_h[None, :]).clamp(min=0)  # (B, L)
        sb_h = s[:, None].expand(B, L)
        fb_h = f[:, None].expand(B, L)

        yh = self.log_y[idx_h, sb_h, fb_h]
        nzh = self.nz_y[idx_h, sb_h, fb_h]
        lph = self.lpromos[idx_h, sb_h, fb_h]
        famh = self.fam_mean[idx_h, fb_h]
        stoh = self.sto_mean[idx_h, sb_h]
        oph = self.opened[idx_h, sb_h]
        txh = self.ltx_z[idx_h, sb_h]
        txokh = self.tx_ok[idx_h, sb_h]

        # Residualize fam/sto against their causal anchors approximated by batch mean over last 28
        anc_fam = famh[:, -28:].mean(dim=1, keepdim=True)
        anc_sto = stoh[:, -28:].mean(dim=1, keepdim=True)
        y_res = (yh - anc28[:, None]) * oph
        fam_res = (famh - anc_fam) * oph
        sto_res = (stoh - anc_sto) * oph

        # Oil & selected deterministic calendar + holiday channels (zero-leakage)
        # cal_v12 has 22 cols; take all 22? Even cleaner: take sin/cos/payday/weekend/bts = cols 0..17 + 18..21
        cal_h = self.cal_c[idx_h]  # (B, L, 22)
        hol_h = self.hol_c[idx_h, sb_h, :]  # (B, L, 13)
        oil_h = self.oil_z[idx_h]  # (B, L, 4)

        x_hist = torch.cat([
            torch.stack([y_res, yh, nzh, lph, fam_res, sto_res, txh, txokh, oph], dim=-1),
            cal_h[:, :, :14],
            hol_h[:, :, [0, 1, 2, 9, 10]],
            oil_h[:, :, :2],
        ], dim=-1)

        # Future window [t0 .. t0 + 15]
        offs_f = torch.arange(HORIZON, device=self.device)  # 0..15
        idx_f = (t0[:, None] + offs_f[None, :]).clamp(max=self.T_end - 1)
        sb_f = s[:, None].expand(B, HORIZON)
        fb_f = f[:, None].expand(B, HORIZON)

        lpf = self.lpromos[idx_f, sb_f, fb_f]
        lo_p28 = (t0 - 28).clamp(min=0)
        lp28 = (self.cs_lp[t0, s, f] - self.cs_lp[lo_p28, s, f]) / (t0 - lo_p28).clamp(min=1).float()
        p_delta = lpf - lp28[:, None]
        plife_f = self.promo_life[idx_f, sb_f, fb_f, :]   # (B, 16, 5)
        plead_f = self.promo_lead[idx_f, sb_f, fb_f, :]   # (B, 16, 8)
        cal_f = self.cal_c[idx_f]                         # (B, 16, 22)
        hol_f = self.hol_c[idx_f, sb_f, :]                # (B, 16, 13)
        oil_f_t = self.oil_z[idx_f]                       # (B, 16, 4)
        pte_f = self.pte_tx[idx_f, sb_f]                  # (B, 16)

        # Horizon-matched pred_log_tx_3b normalized with < cutoff store tx_mu/sd
        ch = torch.where(offs_f < 4, 0, torch.where(offs_f < 10, 1, 2))  # (16,)
        ptx_raw = self.pred_tx_3b[idx_f, sb_f, ch[None, :].expand(B, HORIZON)]
        ptx_z = (ptx_raw - self.tx_mu[s][:, None]) / self.tx_sd[s][:, None]

        # Conditional promo historical means & lift strictly at origin t0
        cp = self.cond_p[t0, s, f, :].unsqueeze(1).expand(B, HORIZON, -1)  # (B, 16, 4)

        # Exact DOW-aligned YoY (364d ago, strictly < t0!)
        yoy_idx = idx_f - 364
        yoy_ok = (yoy_idx >= 0).float()
        yoy_val = self.log_y[yoy_idx.clamp(min=0, max=self.cutoff - 1), sb_f, fb_f] * yoy_ok
        yoy_res = (yoy_val - anc28[:, None]) * yoy_ok

        h_norm = ((offs_f.float() + 1.0) / float(HORIZON))[None, :].expand(B, HORIZON)
        anc_f = anc28[:, None].expand(B, HORIZON)

        # Scale days_to_next / days_since_last cleanly
        plead_scaled = plead_f.clone()
        plead_scaled[:, :, 6] = plead_scaled[:, :, 6] / 16.0
        plead_scaled[:, :, 7] = plead_scaled[:, :, 7] / 60.0

        x_fut = torch.cat([
            torch.stack([lpf, p_delta, pte_f, ptx_z, anc_f, yoy_res, yoy_ok, h_norm], dim=-1),
            plife_f,
            plead_scaled,
            cp,
            cal_f,
            hol_f,
            oil_f_t,
        ], dim=-1)
        return x_hist, x_fut, anc28


def _predict_full_grid(
    model: nn.Module,
    fd: FoldGPUData,
    t0_val: int,
    L: int,
    device: torch.device,
) -> np.ndarray:
    """Predict exact (16, 54, 33) at exclusive origin `t0_val`."""
    model.eval()
    all_s = torch.arange(N_STORES, device=device).repeat_interleave(N_FAMILIES)
    all_f = torch.arange(N_FAMILIES, device=device).repeat(N_STORES)
    n_ser = N_STORES * N_FAMILIES
    preds = np.zeros((n_ser, HORIZON), dtype=np.float32)
    bs = 594
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i in range(0, n_ser, bs):
            sb = all_s[i : i + bs]
            fb = all_f[i : i + bs]
            tb = torch.full((len(sb),), t0_val, dtype=torch.long, device=device)
            xh, xf, anc = fd.build_batch(tb, sb, fb, L)
            p, _ = model(xh, xf, anc, sb, fb, fd.meta_codes)
            preds[i : i + bs] = p.float().clamp(0.0, 18.0).cpu().numpy()
    return preds.reshape(N_STORES, N_FAMILIES, HORIZON).transpose(2, 0, 1)


def _train_one_seed(
    arch: str,
    fd: FoldGPUData,
    cutoff_train: int,
    L: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    eval_every: int = 0,
    y_inner: np.ndarray | None = None,
    m_inner: np.ndarray | None = None,
) -> np.ndarray:
    _seed_all(seed)
    if arch == "wavenet":
        model = Seq2SeqWaveNetV14(fd.c_hist, fd.c_fut, fd.meta_dims, d_model=96, dropout=0.15).to(device)
    elif arch == "gru":
        model = Seq2SeqGRUV14(fd.c_hist, fd.c_fut, fd.meta_dims, d_model=128, dropout=0.15).to(device)
    else:
        raise ValueError(arch)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    o_min = max(L, cutoff_train - 730)
    o_max = cutoff_train - HORIZON
    origins_np, probs_np = _origin_probs(o_min, o_max, cutoff_train, half_life=220.0)
    origins_t = torch.from_numpy(origins_np).to(device)
    probs_t = torch.from_numpy(probs_np.astype(np.float32)).to(device)

    # Warm stores strictly < cutoff_train
    warm_s = np.where(fd.opened[:cutoff_train].sum(dim=0).cpu().numpy() > 0)[0]
    warm_s_t = torch.from_numpy(warm_s).to(device)

    swa_start = int(steps * 0.75)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_n = 0

    model.train()
    rng = torch.Generator(device=device)
    rng.manual_seed(seed + 1000)
    offs_f = torch.arange(HORIZON, device=device)

    for st in range(1, steps + 1):
        oi = torch.multinomial(probs_t, batch_size, replacement=True, generator=rng)
        t0 = origins_t[oi]
        si = warm_s_t[torch.randint(0, len(warm_s_t), (batch_size,), device=device, generator=rng)]
        fi = torch.randint(0, N_FAMILIES, (batch_size,), device=device, generator=rng)

        idx_y = t0[:, None] + offs_f[None, :]
        sb = si[:, None].expand(batch_size, HORIZON)
        fb = fi[:, None].expand(batch_size, HORIZON)
        y_tgt = fd.log_y[idx_y, sb, fb]
        op_mask = fd.opened[idx_y, sb]
        nz_tgt = (y_tgt > 0).float()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            xh, xf, anc = fd.build_batch(t0, si, fi, L)
            pred, p_logit = model(xh, xf, anc, si, fi, fd.meta_codes)
            diff2 = (pred - y_tgt) ** 2
            mse_loss = (diff2 * op_mask).sum() / op_mask.sum().clamp(min=1.0)
            bce_loss = (F.binary_cross_entropy_with_logits(p_logit, nz_tgt, reduction="none") * op_mask).sum() / op_mask.sum().clamp(min=1.0)
            loss = mse_loss + 0.04 * bce_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if st >= swa_start and (st % 20 == 0 or st == steps):
            if swa_state is None:
                swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                swa_n = 1
            else:
                for k, v in model.state_dict().items():
                    swa_state[k].add_(v.detach().float())
                swa_n += 1

        if eval_every > 0 and y_inner is not None and (st % eval_every == 0 or st == steps):
            p_ev = _predict_full_grid(model, fd, cutoff_train, L, device)
            r_ev = float(np.sqrt(np.mean(((p_ev - y_inner)[m_inner]) ** 2)))
            print(f"    [inner] step={st:4d}/{steps} loss={float(mse_loss):.5f} inner_rmsle={r_ev:.5f}", flush=True)
            model.train()

    if swa_state is not None and swa_n > 0:
        avg_sd = {k: (v / swa_n).to(model.state_dict()[k].dtype) for k, v in swa_state.items()}
        model.load_state_dict(avg_sd)

    pred = _predict_full_grid(model, fd, cutoff_train, L, device)
    del model, opt, sched, swa_state
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["wavenet", "gru"], required=True)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--inner-check", action="store_true")
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_wavenet_v14] arch={args.arch} device={device} steps={args.steps} bs={args.batch_size} seeds={args.seeds}")

    L = 256 if args.arch == "wavenet" else 140
    panel = load_panel_v11(verify_dates=True)
    zcal = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12 = zcal["cal_v12"].astype(np.float32)
    hol_v12 = zcal["hol_v12"].astype(np.float32)
    oil_f = zcal["oil_f"].astype(np.float32)

    if args.inner_check:
        # Strict inner holdout on F4: train < 1656, eval [1656..1671] (NEVER touches 1672..1687!)
        fd = FoldGPUData(panel, "F4", 1672, cal_v12, hol_v12, oil_f, device)
        inner_cut = 1656
        y_in = panel.log_sales[inner_cut : inner_cut + HORIZON]
        m_in = np.broadcast_to(panel.opened[inner_cut : inner_cut + HORIZON, :, None], y_in.shape)
        ti = time.time()
        p = _train_one_seed(
            args.arch, fd, inner_cut, L, args.steps, args.batch_size, args.lr,
            seed=42, device=device, eval_every=max(200, args.steps // 6), y_inner=y_in, m_inner=m_in,
        )
        r_swa = float(np.sqrt(np.mean(((p - y_in)[m_in]) ** 2)))
        print(f"[inner-check] {args.arch} SWA inner_rmsle={r_swa:.5f} in {time.time() - ti:.1f}s")
        return

    name = args.name or f"nn_{args.arch}_seq2seq_v14"
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        tf = time.time()
        fd = FoldGPUData(panel, fs.name, fs.cutoff, cal_v12, hol_v12, oil_f, device)
        fold_preds = []
        for si in range(args.seeds):
            seed = 42 + si * 101 + (fs.index + 2) * 17
            p = _train_one_seed(
                args.arch, fd, fs.cutoff, L, args.steps, args.batch_size, args.lr,
                seed=seed, device=device,
            )
            fold_preds.append(p)
        pred_mean = np.mean(fold_preds, axis=0).astype(np.float32)
        if fs.index >= 0:
            oof[fs.index] = pred_mean
            y_true = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], y_true.shape)
            r = float(np.sqrt(np.mean(((pred_mean - y_true)[wm]) ** 2)))
            print(f"  [{name}] {fs.name:4s} open_RMSLE={r:.5f} ({time.time() - tf:.1f}s)", flush=True)
        else:
            test = pred_mean
            print(f"  [{name}] TEST mean={test.mean():.4f} ({time.time() - tf:.1f}s)", flush=True)
        del fd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics = evaluate_oof_v11(oof, panel, label=name, verbose=True)

    # Print pairwise residual correlation vs v13 anchors
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    print(f"\n[{name}] Residual corr vs v13 anchors (F1-F4):")
    for ref_m, rel in [
        ("nn_hurdle_matched_v13", "v13/nn_hurdle_matched_v13.npz"),
        ("nn_adaptive_cal_v12", "v12/nn_adaptive_cal_v12.npz"),
        ("gbdt_xgb_hurdle_8b_v13", "v13/gbdt_xgb_hurdle_8b_v13.npz"),
    ]:
        rp = DATA_PROCESSED_DIR / rel
        if rp.exists():
            e_ref = (np.load(rp)["oof"][:4] - y_log[:4]).ravel()
            print(f"  corr({name}, {ref_m}) = {np.corrcoef(e_new, e_ref)[0, 1]:.4f}")

    out_path = save_model_preds(
        name, oof, test,
        meta={"arch": args.arch, "L": L, "steps": args.steps, "seeds": args.seeds, "batch_size": args.batch_size, "lr": args.lr, "metrics": metrics},
        out_dir=V14_DIR,
    )
    print(f"[train_wavenet_v14] Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
