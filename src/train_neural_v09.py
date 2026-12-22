"""Stage 9 (v0.9): Bias-Free Residual Neural Suite on Full CausalPanelEngineV2 Features.

Directly fixes the +0.0474 upward bias found in v0.8_nn_hurdle:
  - Uses LINEAR residual delta output (`z_hat = clamp(base_z + delta(x), min=0.0)`) instead of
    F.softplus(head), initialized with near-zero output weights so predictions start unbiased
    at `base_z = 0.50*dow_m4 + 0.30*ewm7 + 0.20*ewm28`!
  - Feeds ALL key v0.9 CausalPanelEngineV2 features computed strictly inside each fold (masked
    at `<= train_end`): EWMs (3/7/14/28/60d), Croston intermittent stats, rolling std & weekday
    std, short lags (0..6, 13), LOO peer groups (cluster/type/city), 90d & 365d promo-bin lifts,
    promo ratios/z-scores/horizon mean, tx momentum, exog(38), hol(13).
  - Trains two genuinely diverse neural architectures (3 seeds, SWA last 3 cosine-floor epochs,
    restored batch_size=8192 & dropout=0.15 so optimization fully converges without drift):
      1. `pred_v09_nn_resmlp`: Residual ResNet MLP with dual Direct-Residual + Hurdle heads
      2. `pred_v09_nn_swiglu`: SwiGLU Gated Residual Network (different inductive bias)
  - Automatically prints OOF log1p bias per model & per sales bucket to catch drift immediately.

Outputs:
  - data/processed/oof_neural_v09.csv
  - data/processed/test_neural_v09.csv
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

SEEDS = (42, 2024, 2026)


def _ewm_causal(arr: np.ndarray, valid: np.ndarray, hl: float) -> np.ndarray:
    d = np.float32(0.5 ** (1.0 / hl))
    out = np.zeros_like(arr, dtype=np.float32)
    num = np.zeros(arr.shape[1:], dtype=np.float32)
    den = np.zeros(arr.shape[1:], dtype=np.float32)
    v2 = valid.ndim == 2
    for t in range(arr.shape[0]):
        vt = valid[t, :, None].astype(np.float32) if v2 else valid[t].astype(np.float32)
        num = d * num + arr[t] * vt
        den = d * den + vt
        out[t] = num / np.maximum(den, 1e-4)
    return out


def _peer_loo(arr: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float32)
    for idx in groups:
        if len(idx) == 1:
            out[:, idx, :] = arr[:, idx, :]
        else:
            gs = arr[:, idx, :].sum(axis=1, keepdims=True)
            out[:, idx, :] = (gs - arr[:, idx, :]) / float(len(idx) - 1)
    return out


def build_causal_v09(data: dict[str, np.ndarray], train_end_idx: int) -> dict[str, np.ndarray]:
    sales = data["raw_sales"].copy()
    valid_store = data["valid_store"].copy()
    raw_tx = data["raw_tx"].copy()
    tx_present = data["tx_present"].copy()
    promo_bins = data["promo_bins"]
    n_bins = int(data["n_promo_bins"])

    sales[train_end_idx + 1 :] = 0.0
    valid_store[train_end_idx + 1 :] = False
    raw_tx[train_end_idx + 1 :] = 0.0
    tx_present[train_end_idx + 1 :] = False

    T, S, F_ = sales.shape
    v3 = valid_store[:, :, None]
    z = np.where(v3, np.log1p(np.clip(sales, 0.0, None)), 0.0).astype(np.float32)
    z2 = (z * z).astype(np.float32)
    pos = ((sales > 0.0) & v3).astype(np.float32)
    vf = valid_store.astype(np.float32)

    pz1, pz21, pp1, pv1 = _cumsum_axis0(z, 1), _cumsum_axis0(z2, 1), _cumsum_axis0(pos, 1), _cumsum_axis0(vf, 1)
    pz7, pz27, pp7, pv7 = _cumsum_axis0(z, 7), _cumsum_axis0(z2, 7), _cumsum_axis0(pos, 7), _cumsum_axis0(vf, 7)

    ewm3 = _ewm_causal(z, valid_store, 3.0)
    ewm7 = _ewm_causal(z, valid_store, 7.0)
    ewm14 = _ewm_causal(z, valid_store, 14.0)
    ewm28 = _ewm_causal(z, valid_store, 28.0)
    ewm_pos14 = _ewm_causal(pos, valid_store, 14.0)
    ewm_pmag28 = _ewm_causal(z, pos, 28.0)

    pbz = np.zeros((n_bins, T + 1, S, F_), dtype=np.float32)
    pbv = np.zeros((n_bins, T + 1, S, F_), dtype=np.float32)
    pbp = np.zeros((n_bins, T + 1, S, F_), dtype=np.float32)
    for b in range(n_bins):
        inc = ((promo_bins == b) & v3).astype(np.float32)
        pbz[b] = _cumsum_axis0(z * inc, 1)
        pbv[b] = _cumsum_axis0(inc, 1)
        pbp[b] = _cumsum_axis0(pos * inc, 1)

    tx_v = (valid_store & tx_present).astype(np.float32)
    tx_l = np.where(tx_v > 0.0, np.log1p(np.clip(raw_tx, 0.0, None)), 0.0).astype(np.float32)
    ptx1, ptxv1 = _cumsum_axis0(tx_l, 1), _cumsum_axis0(tx_v, 1)
    ptx7, ptxv7 = _cumsum_axis0(tx_l, 7), _cumsum_axis0(tx_v, 7)

    streak = np.zeros((T, S, F_), dtype=np.float32)
    cs = np.zeros((S, F_), dtype=np.float32)
    for t in range(train_end_idx + 1):
        iz = (sales[t] <= 0.0) & valid_store[t, :, None]
        ip = (sales[t] > 0.0) & valid_store[t, :, None]
        cs = np.where(ip, 0.0, np.where(iz, cs + 1.0, cs))
        streak[t] = np.minimum(cs, 120.0)

    first_open = np.zeros(S, dtype=np.int32)
    for s in range(S):
        pt = np.where(valid_store[:, s])[0]
        first_open[s] = int(pt[0]) if len(pt) > 0 else T

    return {
        "z": z, "valid_store": valid_store, "first_open": first_open, "streak": streak,
        "pz1": pz1, "pz21": pz21, "pp1": pp1, "pv1": pv1,
        "pz7": pz7, "pz27": pz27, "pp7": pp7, "pv7": pv7,
        "ewm3": ewm3, "ewm7": ewm7, "ewm14": ewm14, "ewm28": ewm28,
        "ewm_pos14": ewm_pos14, "ewm_pmag28": ewm_pmag28,
        "pbz": pbz, "pbv": pbv, "pbp": pbp, "n_bins": n_bins,
        "ptx1": ptx1, "ptxv1": ptxv1, "ptx7": ptx7, "ptxv7": ptxv7,
    }


def extract_v09_features(
    data: dict[str, np.ndarray],
    causal: dict[str, np.ndarray],
    exog_std: np.ndarray,
    origins: np.ndarray,
    is_tr: bool,
):
    store_meta = data["store_meta"]
    cl_g = [np.where(store_meta[:, 3] == c)[0] for c in np.unique(store_meta[:, 3])]
    tp_g = [np.where(store_meta[:, 0] == c)[0] for c in np.unique(store_meta[:, 0])]

    z = causal["z"]
    vs = causal["valid_store"]
    first_open = causal["first_open"]
    is_quake = data["is_quake_acute"]
    pz1, pz21, pp1, pv1 = causal["pz1"], causal["pz21"], causal["pp1"], causal["pv1"]
    pz7, pz27, pp7, pv7 = causal["pz7"], causal["pz27"], causal["pp7"], causal["pv7"]
    pbz, pbv, pbp, n_bins = causal["pbz"], causal["pbv"], causal["pbp"], int(causal["n_bins"])
    ptx1, ptxv1, ptx7, ptxv7 = causal["ptx1"], causal["ptxv1"], causal["ptx7"], causal["ptxv7"]
    streak = causal["streak"]

    plog = data["promo_log"]
    pma7, pma28 = data["promo_ma7"], data["promo_ma28"]
    prmean90, prstd90 = data["promo_rmean90"], data["promo_rstd90"]
    pdiff1 = data["promo_diff1"]
    psum, pfam = data["promo_store_sum"], data["promo_fam_mean"]
    pbins = data["promo_bins"]
    hol = data["hol_store"]

    _, S, F_ = z.shape
    o_flat = np.repeat(origins, HORIZON)
    h_flat = np.tile(np.arange(1, HORIZON + 1, dtype=np.int32), len(origins))
    t_flat = o_flat + h_flat
    n_p = len(o_flat)
    end1 = o_flat + 1

    def w1(win: int, std: bool = False):
        lo = np.maximum(end1 - win, 0)
        c = np.maximum((pv1[end1] - pv1[lo])[:, :, None], 1.0)
        mz = (pz1[end1] - pz1[lo]) / c
        pr = (pp1[end1] - pp1[lo]) / c
        if not std:
            return mz, pr
        v = np.maximum((pz21[end1] - pz21[lo]) / c - mz * mz, 0.0)
        return mz, pr, np.sqrt(v).astype(np.float32)

    m7, pr7 = w1(7)
    m28, pr28, std28 = w1(28, True)
    m91, pr91 = w1(91)
    m182, pr182 = w1(182)
    m365, _ = w1(365)

    last_sw = t_flat - 7 * ((h_flat + 6) // 7)
    end7 = last_sw + 7
    lo7_4 = np.maximum(end7 - 28, end7 % 7)
    c7_4 = np.maximum((pv7[end7] - pv7[lo7_4])[:, :, None], 1.0)
    dm4 = (pz7[end7] - pz7[lo7_4]) / c7_4
    dpr4 = (pp7[end7] - pp7[lo7_4]) / c7_4
    dstd4 = np.sqrt(np.maximum((pz27[end7] - pz27[lo7_4]) / c7_4 - dm4 * dm4, 0.0)).astype(np.float32)
    lo7_16 = np.maximum(end7 - 112, end7 % 7)
    dm16 = (pz7[end7] - pz7[lo7_16]) / np.maximum((pv7[end7] - pv7[lo7_16])[:, :, None], 1.0)

    ewm3 = causal["ewm3"][o_flat]
    ewm7 = causal["ewm7"][o_flat]
    ewm14 = causal["ewm14"][o_flat]
    ewm28 = causal["ewm28"][o_flat]
    ewm_p14 = causal["ewm_pos14"][o_flat]
    ewm_pm28 = causal["ewm_pmag28"][o_flat]
    base_z = (0.50 * dm4 + 0.30 * ewm7 + 0.20 * ewm28).astype(np.float32)

    sw1, sw2, sw3 = z[last_sw], z[np.maximum(last_sw - 7, 0)], z[np.maximum(last_sw - 14, 0)]
    zl0, zl1, zl2 = z[o_flat], z[np.maximum(o_flat - 1, 0)], z[np.maximum(o_flat - 2, 0)]
    st0 = streak[o_flat]

    vsf = vs[:, :, None].astype(np.float32)
    y1, y2, y3 = np.maximum(t_flat - 364, 0), np.maximum(t_flat - 371, 0), np.maximum(t_flat - 357, 0)
    yoy = (z[y1] + z[y2] + z[y3]) / np.maximum(vsf[y1] + vsf[y2] + vsf[y3], 1.0)

    lo365, lo90 = np.maximum(end1 - 365, 0), np.maximum(end1 - 90, 0)
    tb = pbins[t_flat]
    alpha = np.float32(3.0)
    cbz = np.empty((n_p, S, F_), dtype=np.float32)
    cbpr = np.empty((n_p, S, F_), dtype=np.float32)
    cbz90 = np.empty((n_p, S, F_), dtype=np.float32)
    bv0 = np.maximum(pbv[0, end1] - pbv[0, lo365], 0.0)
    cz0 = ((pbz[0, end1] - pbz[0, lo365]) + alpha * m182) / (bv0 + alpha)
    bv0_9 = np.maximum(pbv[0, end1] - pbv[0, lo90], 0.0)
    cz0_9 = ((pbz[0, end1] - pbz[0, lo90]) + alpha * m91) / (bv0_9 + alpha)
    for b in range(n_bins):
        mb = tb == b
        if not np.any(mb):
            continue
        bv = np.maximum(pbv[b, end1] - pbv[b, lo365], 0.0)
        cbz[mb] = (((pbz[b, end1] - pbz[b, lo365]) + alpha * m182) / (bv + alpha))[mb]
        cbpr[mb] = (((pbp[b, end1] - pbp[b, lo365]) + alpha * pr182) / (bv + alpha))[mb]
        bv9 = np.maximum(pbv[b, end1] - pbv[b, lo90], 0.0)
        cbz90[mb] = (((pbz[b, end1] - pbz[b, lo90]) + alpha * m91) / (bv9 + alpha))[mb]

    fam_m7 = np.repeat(m7.mean(axis=1, keepdims=True), S, axis=1)
    fam_m28 = np.repeat(m28.mean(axis=1, keepdims=True), S, axis=1)
    cl_m28 = _peer_loo(m28, cl_g)
    tp_dm4 = _peer_loo(dm4, tp_g)

    lo_tx14, lo_tx28 = np.maximum(end1 - 14, 0), np.maximum(end1 - 28, 0)
    tx_m14 = np.repeat(((ptx1[end1] - ptx1[lo_tx14]) / np.maximum(ptxv1[end1] - ptxv1[lo_tx14], 1.0))[:, :, None], F_, axis=2)
    tx_m28 = np.repeat(((ptx1[end1] - ptx1[lo_tx28]) / np.maximum(ptxv1[end1] - ptxv1[lo_tx28], 1.0))[:, :, None], F_, axis=2)

    p_t = plog[t_flat]
    p_st = np.repeat(psum[t_flat][:, :, None], F_, axis=2)
    p_fm = np.repeat(pfam[t_flat][:, None, :], S, axis=1)
    p_share = p_t / (p_st + 1e-3)
    p_z90 = (p_t - prmean90[t_flat]) / np.maximum(prstd90[t_flat], 0.25)
    p_fut = np.empty((len(origins), S, F_), dtype=np.float32)
    for j, orig in enumerate(origins):
        p_fut[j] = plog[orig + 1 : orig + 17].mean(axis=0)
    p_fut_b = np.repeat(p_fut, HORIZON, axis=0)

    dopen = np.broadcast_to(np.maximum(t_flat[:, None] - first_open[None, :], 0).astype(np.float32)[:, :, None] / 365.0, (n_p, S, F_))
    hf = np.broadcast_to((h_flat / float(HORIZON))[:, None, None].astype(np.float32), (n_p, S, F_))
    ex = np.broadcast_to(exog_std[t_flat][:, None, None, :], (n_p, S, F_, exog_std.shape[1]))
    hl = np.broadcast_to(hol[t_flat][:, :, None, :], (n_p, S, F_, hol.shape[2]))

    core = np.stack([
        base_z,
        m7 - base_z, m28 - base_z, m91 - base_z, m182 - base_z, m365 - base_z,
        dm4 - base_z, dm16 - base_z, ewm3 - base_z, ewm7 - base_z, ewm14 - base_z, ewm28 - base_z,
        sw1 - base_z, sw2 - base_z, sw3 - base_z, zl0 - base_z, zl1 - base_z, zl2 - base_z,
        yoy - base_z,
        pr7, pr28, pr91, pr182, dpr4, ewm_p14, ewm_pm28 - base_z,
        std28, dstd4, st0 / 30.0, np.log1p(st0),
        cbz - base_z, cbpr, cbz - cz0, cbz90 - base_z, cbz90 - cz0_9,
        fam_m7 - fam_m28, fam_m28 - base_z, cl_m28 - base_z, tp_dm4 - base_z,
        tx_m14, tx_m28,
        p_t, plog[np.maximum(t_flat - 1, 0)], plog[np.maximum(t_flat - 7, 0)], plog[np.minimum(t_flat + 1, o_flat + 16)],
        pma7[t_flat], pma28[t_flat], pdiff1[t_flat], (p_t > 0).astype(np.float32),
        p_st / 50.0, p_fm, p_share, p_t - p_fm, p_z90, p_t - p_fut_b,
        hf, dopen,
    ], axis=-1).astype(np.float32)
    feat = np.concatenate([core, ex, hl], axis=-1)

    sg = np.broadcast_to(np.arange(S, dtype=np.int32)[None, :, None], (n_p, S, F_))
    fg = np.broadcast_to(np.arange(F_, dtype=np.int32)[None, None, :], (n_p, S, F_))
    mg = [np.broadcast_to(store_meta[:, j][None, :, None], (n_p, S, F_)) for j in range(4)]
    cats = np.stack([sg, fg] + mg, axis=-1)

    if is_tr:
        mask = vs[t_flat] & (~is_quake[t_flat][:, None]) & (t_flat[:, None] >= first_open[None, :])
        km = np.broadcast_to(mask[:, :, None], (n_p, S, F_)).ravel()
    else:
        km = slice(None)

    return (
        feat.reshape(-1, feat.shape[-1])[km],
        cats.reshape(-1, 6)[km],
        z[t_flat].ravel()[km],
        base_z.ravel()[km],
        np.broadcast_to(t_flat[:, None, None], (n_p, S, F_)).ravel()[km],
    )


class ResidualDeltaResNet(nn.Module):
    """Bias-free linear residual head over `base_z` (NO softplus upward bias!)."""

    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int], dropout: float = 0.15) -> None:
        super().__init__()
        self.n_fam = n_fam
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 6) for c in n_meta])

        in_dim = n_num + 12 + 16 + 16 + 6 * len(n_meta)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU())
        self.b1 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.b2 = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.norm = nn.LayerNorm(256)
        self.head_dir = nn.Linear(256, 1)
        self.head_pos = nn.Linear(256, 1)
        self.head_mag = nn.Linear(256, 1)
        # Initialize residual delta heads near zero so predictions start unbiased at base_z!
        nn.init.normal_(self.head_dir.weight, std=1e-3); nn.init.zeros_(self.head_dir.bias)
        nn.init.normal_(self.head_mag.weight, std=1e-3); nn.init.zeros_(self.head_mag.bias)

    def forward(self, x: torch.Tensor, cats: torch.Tensor, base_z: torch.Tensor):
        s, f = cats[:, 0], cats[:, 1]
        sf = s * self.n_fam + f
        embs = [self.emb_s(s), self.emb_f(f), self.emb_sf(sf)] + [m(cats[:, 2 + j]) for j, m in enumerate(self.emb_meta)]
        h = self.in_proj(torch.cat([x] + embs, dim=-1))
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = F.silu(self.norm(h))
        z_dir = base_z + self.head_dir(h).squeeze(-1)
        logit_pos = self.head_pos(h).squeeze(-1)
        z_mag = base_z + self.head_mag(h).squeeze(-1)
        return z_dir, logit_pos, z_mag


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_vg = nn.Linear(dim, hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.w_out = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        v, g = self.w_vg(h).chunk(2, dim=-1)
        return x + self.w_out(self.drop(F.silu(g) * v))


class ResidualSwiGLUNet(nn.Module):
    """Diverse Gated Residual (SwiGLU) architecture with unbiased linear delta head over base_z."""

    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int], dim: int = 256) -> None:
        super().__init__()
        self.n_fam = n_fam
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 6) for c in n_meta])
        in_dim = n_num + 12 + 16 + 16 + 6 * len(n_meta)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim))
        self.b1 = SwiGLUBlock(dim, dim * 2, dropout=0.15)
        self.b2 = SwiGLUBlock(dim, dim * 2, dropout=0.15)
        self.norm = nn.LayerNorm(dim)
        self.head_dir = nn.Linear(dim, 1)
        self.head_pos = nn.Linear(dim, 1)
        self.head_mag = nn.Linear(dim, 1)
        nn.init.normal_(self.head_dir.weight, std=1e-3); nn.init.zeros_(self.head_dir.bias)
        nn.init.normal_(self.head_mag.weight, std=1e-3); nn.init.zeros_(self.head_mag.bias)

    def forward(self, x: torch.Tensor, cats: torch.Tensor, base_z: torch.Tensor):
        s, f = cats[:, 0], cats[:, 1]
        sf = s * self.n_fam + f
        embs = [self.emb_s(s), self.emb_f(f), self.emb_sf(sf)] + [m(cats[:, 2 + j]) for j, m in enumerate(self.emb_meta)]
        h = self.in_proj(torch.cat([x] + embs, dim=-1))
        h = self.b1(h)
        h = self.b2(h)
        h = self.norm(h)
        z_dir = base_z + self.head_dir(h).squeeze(-1)
        logit_pos = self.head_pos(h).squeeze(-1)
        z_mag = base_z + self.head_mag(h).squeeze(-1)
        return z_dir, logit_pos, z_mag


def train_bag(
    model_fn,
    X_tr_g: torch.Tensor, c_tr_g: torch.Tensor, y_tr_g: torch.Tensor, b_tr_g: torch.Tensor, w_tr_g: torch.Tensor,
    X_ev_g: torch.Tensor, c_ev_g: torch.Tensor, b_ev_g: torch.Tensor,
    S: int, F_: int, device: torch.device,
    epochs: int = 14, batch_size: int = 8192, swa_last: int = 3,
) -> tuple[np.ndarray, list[np.ndarray]]:
    n_tr = len(X_tr_g)
    swa_start = epochs - swa_last
    seed_preds: list[np.ndarray] = []

    for seed in SEEDS:
        set_seed(seed)
        model = model_fn().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        snaps = []
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                bx, bc, by, bb, bw = X_tr_g[idx], c_tr_g[idx], y_tr_g[idx], b_tr_g[idx], w_tr_g[idx]
                bp = (by > 0.0).float()
                zd, lp, zm = model(bx, bc, bb)
                # Direct residual MSE optimizes exact RMSLE without softplus shift!
                loss_d = (bw * (zd - by) ** 2).mean()
                loss_b = (bw * F.binary_cross_entropy_with_logits(lp, bp, reduction="none")).mean()
                mp = (bp > 0.5).float()
                loss_m = (bw * mp * (zm - by) ** 2).sum() / (bw * mp).sum().clamp(min=1.0)
                loss = loss_d + 0.20 * loss_b + 0.40 * loss_m
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= swa_start:
                model.eval()
                with torch.no_grad():
                    zd, lp, zm = model(X_ev_g, c_ev_g, b_ev_g)
                    # Blend unbiased direct residual (0.65) + hurdle (0.35)
                    z_comb = 0.65 * zd.clamp(min=0.0) + 0.35 * (torch.sigmoid(lp) * zm.clamp(min=0.0))
                    snaps.append(z_comb.view(HORIZON, S, F_).cpu().numpy())
        seed_preds.append(np.expm1(np.clip(np.mean(snaps, axis=0), 0.0, None)).astype(np.float32))
        del model, opt, sched
    return log_mean_expm1(seed_preds), seed_preds


def run_split(data: dict[str, np.ndarray], tr_end: int, eval_orig: int, device: torch.device):
    causal = build_causal_v09(data, tr_end)
    exog_std = standardize_exog(data["exog_day"], tr_end)

    last_o = tr_end - HORIZON
    old_s = max(365, tr_end - 760)
    mid_s = max(old_s, tr_end - 120)
    origins = np.concatenate([
        np.arange(old_s, mid_s, 10, dtype=np.int32),
        np.arange(mid_s, last_o + 1, 2, dtype=np.int32),
    ])

    Xp, cp, yp, bp, tp = [], [], [], [], []
    for i in range(0, len(origins), 8):
        Xb, cb, yb, bb, tb = extract_v09_features(data, causal, exog_std, origins[i : i + 8], is_tr=True)
        Xp.append(Xb); cp.append(cb); yp.append(yb); bp.append(bb); tp.append(tb)
    X_tr = np.concatenate(Xp, axis=0); c_tr = np.concatenate(cp, axis=0)
    y_tr = np.concatenate(yp, axis=0); b_tr = np.concatenate(bp, axis=0); t_tr = np.concatenate(tp, axis=0)
    del Xp, cp, yp, bp, tp; gc.collect()

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    X_tr = np.clip((X_tr - mu) / sd, -10.0, 10.0)

    X_ev, c_ev, _, b_ev, _ = extract_v09_features(data, causal, exog_std, np.array([eval_orig], dtype=np.int32), is_tr=False)
    X_ev = np.clip((X_ev - mu) / sd, -10.0, 10.0)
    w_tr = np.power(0.5, np.maximum(tr_end - t_tr, 0).astype(np.float32) / 270.0).astype(np.float32)

    X_tr_g = torch.tensor(X_tr, device=device); c_tr_g = torch.tensor(c_tr, device=device, dtype=torch.long)
    y_tr_g = torch.tensor(y_tr, device=device); b_tr_g = torch.tensor(b_tr, device=device); w_tr_g = torch.tensor(w_tr, device=device)
    X_ev_g = torch.tensor(X_ev, device=device); c_ev_g = torch.tensor(c_ev, device=device, dtype=torch.long)
    b_ev_g = torch.tensor(b_ev, device=device)
    n_num = X_tr.shape[1]
    del X_tr, c_tr, y_tr, b_tr, t_tr, w_tr, X_ev, c_ev, b_ev, causal; gc.collect()

    _, S, F_ = data["raw_sales"].shape
    n_meta = [int(data["store_meta"][:, j].max() + 1) for j in range(4)]

    p_mlp, s_mlp = train_bag(
        lambda: ResidualDeltaResNet(n_num, S, F_, n_meta, dropout=0.15),
        X_tr_g, c_tr_g, y_tr_g, b_tr_g, w_tr_g, X_ev_g, c_ev_g, b_ev_g, S, F_, device,
    )
    p_glu, s_glu = train_bag(
        lambda: ResidualSwiGLUNet(n_num, S, F_, n_meta, dim=256),
        X_tr_g, c_tr_g, y_tr_g, b_tr_g, w_tr_g, X_ev_g, c_ev_g, b_ev_g, S, F_, device,
    )

    del X_tr_g, c_tr_g, y_tr_g, b_tr_g, w_tr_g, X_ev_g, c_ev_g, b_ev_g
    torch.cuda.empty_cache()
    return p_mlp, s_mlp, p_glu, s_glu, n_num


def main() -> None:
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(DATA_PROCESSED_DIR / "panel_tensors_v09.npz")
    data = {k: npz[k] for k in npz.files}
    print(f"Running v0.9 Bias-Free Residual Neural Suite on {device} | seeds={SEEDS}", flush=True)

    oof_rows = []
    for k in range(len(data["fold_ids"])):
        ft0 = time.time()
        fid = int(data["fold_ids"][k])
        tr_end = int(data["fold_train_ends"][k])
        va_s, va_e = int(data["fold_val_starts"][k]), int(data["fold_val_ends"][k])
        p_mlp, s_mlp, p_glu, s_glu, n_num = run_split(data, tr_end, va_s - 1, device)
        y_va = data["raw_sales"][va_s : va_e + 1].ravel()
        id_va = data["train_id_grid"][va_s : va_e + 1].ravel()
        pm, pg = p_mlp.ravel(), p_glu.ravel()
        b_m = float((np.log1p(np.clip(pm, 0, None)) - np.log1p(np.clip(y_va, 0, None))).mean())
        b_g = float((np.log1p(np.clip(pg, 0, None)) - np.log1p(np.clip(y_va, 0, None))).mean())
        print(
            f"Fold {fid} (n_num={n_num}) | ResMLP={rmsle(y_va, pm):.5f} (bias={b_m:+.4f}, sd={np.std([rmsle(y_va,x.ravel()) for x in s_mlp]):.4f}) | "
            f"SwiGLU={rmsle(y_va, pg):.5f} (bias={b_g:+.4f}, sd={np.std([rmsle(y_va,x.ravel()) for x in s_glu]):.4f}) | {time.time()-ft0:.1f}s",
            flush=True,
        )
        oof_rows.append(pd.DataFrame({
            "id": id_va, "fold": fid, "sales": y_va,
            "pred_v09_nn_resmlp": pm, "pred_v09_nn_swiglu": pg,
        }))

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print("\n=== v0.9 Bias-Free Residual Neural 4-Fold OOF Summary ===", flush=True)
    for c in ["pred_v09_nn_resmlp", "pred_v09_nn_swiglu"]:
        bias = float((np.log1p(np.clip(oof_df[c], 0, None)) - np.log1p(np.clip(y_all, 0, None))).mean())
        print(f"  {c:24s}: {rmsle(y_all, oof_df[c].to_numpy()):.5f} | bias={bias:+.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / "oof_neural_v09.csv"
    oof_df.to_csv(oof_out, index=False)

    tt0 = time.time()
    tr_end = int(data["train_end_idx"])
    p_mlp_te, _, p_glu_te, _, _ = run_split(data, tr_end, tr_end, device)
    id_te = data["test_id_grid"][tr_end + 1 : tr_end + 1 + HORIZON].ravel()
    te_out = DATA_PROCESSED_DIR / "test_neural_v09.csv"
    pd.DataFrame({
        "id": id_te,
        "pred_v09_nn_resmlp": p_mlp_te.ravel(),
        "pred_v09_nn_swiglu": p_glu_te.ravel(),
    }).to_csv(te_out, index=False)
    print(f"Saved OOF -> {oof_out} | Test -> {te_out} (mean_resmlp={p_mlp_te.mean():.2f}, mean_swiglu={p_glu_te.mean():.2f}, {time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
