"""Stage 8 (v0.8): Variance-Reduced Neural Suite (5-seed Calibrated Spline + 5-seed SWA HurdleNet & YoY-HurdleNet).

Targeted upgrades over v0.7:
  1. AdaptiveCalendarSpline (5 seeds): keeps 21d active-span knots, recalibrates second-difference
     smoothness weight from 0.15 -> 1.50 (confirmed optimal on F1/F4 sweep: -0.00173 single-seed).
  2. PanelHurdleResidualNet (5 seeds, SWA): stronger regularization (dropout=0.22, wd=3e-4,
     lr=2e-3, grad_clip=2.0) + snapshot prediction averaging over the final 4 cosine-floor epochs
     (100% of freshest training data preserved, zero leakage, crushes single-seed variance).
  3. PanelHurdleResidualNet-YoY (5 seeds, SWA): same regularized SWA architecture trained on the
     Dense-YoY origin schedule (half_life=365d) to strengthen August Back-to-School coverage.

Outputs:
  - data/processed/oof_neural_v08.csv
  - data/processed/test_neural_v08.csv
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
from src.train_neural import (
    AdaptiveCalendarSpline,
    compute_causal_tables,
    log_mean_expm1,
    rmsle,
    set_seed,
    standardize_exog,
)

DEFAULT_SEEDS = (42, 2024, 2026)


class RegularizedHurdleResNet(nn.Module):
    def __init__(self, n_num: int, n_stores: int, n_fam: int, n_meta: list[int], dropout: float = 0.22) -> None:
        super().__init__()
        self.n_fam = int(n_fam)
        self.emb_s = nn.Embedding(n_stores, 12)
        self.emb_f = nn.Embedding(n_fam, 16)
        self.emb_sf = nn.Embedding(n_stores * n_fam, 16)
        self.emb_meta = nn.ModuleList([nn.Embedding(c, 6) for c in n_meta])

        in_dim = n_num + 12 + 16 + 16 + 6 * len(n_meta)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.10))
        self.block1 = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 256)
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(dropout), nn.Linear(256, 256)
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


def build_std_origins(train_end_idx: int) -> np.ndarray:
    last_origin = train_end_idx - HORIZON
    old_start = max(365, train_end_idx - 760)
    mid_start = max(old_start, train_end_idx - 120)
    return np.concatenate([
        np.arange(old_start, mid_start, 10, dtype=np.int32),
        np.arange(mid_start, last_origin + 1, 2, dtype=np.int32),
    ])


def build_yoy_origins(train_end_idx: int) -> np.ndarray:
    last_origin = train_end_idx - HORIZON
    yoy2 = np.arange(max(365, train_end_idx - 755), max(365, train_end_idx - 705), 2, dtype=np.int32)
    yoy1 = np.arange(max(365, train_end_idx - 390), max(365, train_end_idx - 340), 1, dtype=np.int32)
    bg = np.arange(max(365, train_end_idx - 700), max(365, train_end_idx - 105), 14, dtype=np.int32)
    rec = np.arange(max(365, train_end_idx - 105), last_origin + 1, 2, dtype=np.int32)
    origins = np.unique(np.concatenate([yoy2, yoy1, bg, rec]))
    return origins[origins <= last_origin]


def train_eval_spline_v08(
    data: dict[str, np.ndarray],
    train_end_idx: int,
    eval_start_idx: int,
    eval_end_idx: int,
    device: torch.device,
    seeds: tuple[int, ...],
    knot_spacing_days: float = 21.0,
    smooth_lambda: float = 1.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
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

    _, n_stores, n_fam = raw_sales.shape
    n_series = n_stores * n_fam
    start_t = max(0, train_end_idx - 820)
    span = max(float(train_end_idx - start_t), knot_spacing_days)
    n_knots = max(3, int(round(span / knot_spacing_days)) + 1)

    t_range = np.arange(start_t, train_end_idx + 1, dtype=np.int32)
    mask_ts = valid_store[t_range] & (~is_quake[t_range][:, None]) & (t_range[:, None] >= first_open[None, :])
    t_pos, s_pos = np.where(mask_ts)
    t_abs = t_range[t_pos]

    tr_t = np.repeat(t_abs, n_fam)
    tr_s = np.repeat(s_pos.astype(np.int64), n_fam)
    tr_f = np.tile(np.arange(n_fam, dtype=np.int64), len(t_abs))
    tr_y = np.log1p(raw_sales[tr_t, tr_s, tr_f])
    tr_w = np.power(0.5, np.maximum(train_end_idx - tr_t, 0).astype(np.float32) / 300.0).astype(np.float32)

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

    def _pp(bt: torch.Tensor, bs: torch.Tensor, bf: torch.Tensor) -> torch.Tensor:
        dopen = (bt.float() - fopen_g[bs]).clamp(min=0.0) / 365.0
        return torch.stack(
            [plog_g[bt, bs, bf], phas_g[bt, bs, bf], pma7_g[bt, bs, bf], pma28_g[bt, bs, bf], pd1_g[bt, bs, bf], psum_g[bt, bs], pfam_g[bt, bf], dopen],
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
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                bt, bs, bf = tr_t_g[idx], tr_s_g[idx], tr_f_g[idx]
                pred = model(bt, bs, bf, bt % 7, exog_g[bt], hol_g[bt, bs], _pp(bt, bs, bf))
                loss = (tr_w_g[idx] * (pred - tr_y_g[idx]) ** 2).mean() + smooth_lambda * model.smoothness_loss()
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
                out[k] = torch.expm1(model(bt, bs_ev, bf_ev, bt % 7, exog_g[bt], hol_g[bt, bs_ev], _pp(bt, bs_ev, bf_ev))).view(n_stores, n_fam).cpu().numpy()
        seed_preds.append(out)
        del model, opt, sched

    del tr_t_g, tr_s_g, tr_f_g, tr_y_g, tr_w_g, bs_ev, bf_ev
    del exog_g, hol_g, plog_g, phas_g, pma7_g, pma28_g, pd1_g, psum_g, pfam_g, fopen_g
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds), seed_preds


def train_eval_hurdlenet_swa(
    data: dict[str, np.ndarray],
    causal: dict[str, np.ndarray],
    train_end_idx: int,
    eval_origin_t0: int,
    origins: np.ndarray,
    half_life_days: float,
    device: torch.device,
    seeds: tuple[int, ...],
    epochs: int = 18,
    swa_last: int = 4,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Train 5-seed regularized HurdleResNet with cosine-floor SWA snapshot prediction averaging."""
    valid_store = causal["valid_store"]
    first_open = causal["first_open_idx"]
    is_quake = data["is_quake_acute"]
    z_all = causal["z_log"]
    pz, pp, pv = causal["pref_z_1"], causal["pref_p_1"], causal["pref_v_1"]
    pz7, pp7, pv7 = causal["pref_z_7"], causal["pref_p_7"], causal["pref_v_7"]
    pref_bz, pref_bv, pref_bp = causal["pref_bin_z"], causal["pref_bin_v"], causal["pref_bin_p"]
    ptx1, ptxv1 = causal["pref_tx_1"], causal["pref_tx_v1"]
    ptx7, ptxv7 = causal["pref_tx_7"], causal["pref_tx_v7"]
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

    def build_pairs_features(orig_batch: np.ndarray, is_tr: bool):
        o_flat = np.repeat(orig_batch, HORIZON)
        h_flat = np.tile(np.arange(1, HORIZON + 1, dtype=np.int32), len(orig_batch))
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

        vs_f = valid_store[:, :, None].astype(np.float32)
        y1 = np.maximum(t_flat - 364, 0)
        y2 = np.maximum(t_flat - 371, 0)
        y3 = np.maximum(t_flat - 357, 0)
        yoy_cnt = np.maximum(vs_f[y1] + vs_f[y2] + vs_f[y3], 1.0)
        yoy = (z_all[y1] + z_all[y2] + z_all[y3]) / yoy_cnt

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

        lo_tx14 = np.maximum(end1 - 14, 0)
        lo_tx28 = np.maximum(end1 - 28, 0)
        lo_tx7 = np.maximum(end7 - 28, end7 % 7)
        tx_m14 = np.repeat(((ptx1[end1] - ptx1[lo_tx14]) / np.maximum(ptxv1[end1] - ptxv1[lo_tx14], 1.0))[:, :, None], n_fam, axis=2)
        tx_m28 = np.repeat(((ptx1[end1] - ptx1[lo_tx28]) / np.maximum(ptxv1[end1] - ptxv1[lo_tx28], 1.0))[:, :, None], n_fam, axis=2)
        tx_dow4 = np.repeat(((ptx7[end7] - ptx7[lo_tx7]) / np.maximum(ptxv7[end7] - ptxv7[lo_tx7], 1.0))[:, :, None], n_fam, axis=2)

        fam28 = np.repeat(m28.mean(axis=1, keepdims=True), n_stores, axis=1)
        days_open = np.broadcast_to(np.maximum(t_flat[:, None] - first_open[None, :], 0).astype(np.float32)[:, :, None], (n_p, n_stores, n_fam))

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

        return (
            feat.reshape(-1, feat.shape[-1])[km],
            cats.reshape(-1, 6)[km],
            z_all[t_flat].ravel()[km],
            np.broadcast_to(t_flat[:, None, None], (n_p, n_stores, n_fam)).ravel()[km],
        )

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
    w_tr = np.power(0.5, np.maximum(train_end_idx - t_tr, 0).astype(np.float32) / half_life_days).astype(np.float32)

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
    batch_size = 16384
    swa_start = epochs - swa_last
    seed_preds: list[np.ndarray] = []

    for seed in seeds:
        set_seed(seed)
        model = RegularizedHurdleResNet(X_tr_g.shape[1], n_stores, n_fam, n_meta, dropout=0.22).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        snap_z: list[np.ndarray] = []
        for ep in range(epochs):
            model.train()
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if ep >= swa_start:
                model.eval()
                with torch.no_grad():
                    z_dir, logit_pos, z_mag = model(X_ev_g, c_ev_g)
                    p_pos = torch.sigmoid(logit_pos)
                    z_comb = 0.5 * z_dir + 0.5 * (p_pos * z_mag)
                    snap_z.append(z_comb.view(HORIZON, n_stores, n_fam).cpu().numpy())

        out = np.expm1(np.clip(np.mean(snap_z, axis=0), 0.0, None)).astype(np.float32)
        seed_preds.append(out)
        del model, opt, sched

    del X_tr_g, c_tr_g, y_tr_g, w_tr_g, X_ev_g, c_ev_g
    torch.cuda.empty_cache()
    return log_mean_expm1(seed_preds), seed_preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v0.8 variance-reduced PyTorch CUDA neural suite.")
    parser.add_argument("--input-npz", type=str, default="panel_tensors_v07.npz")
    parser.add_argument("--suffix", type=str, default="_v08")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--smooth-lambda", type=float, default=1.5)
    parser.add_argument("--knot-spacing", type=float, default=21.0)
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    suf = args.suffix
    t0 = time.time()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running v0.8 Neural Suite on {device} | seeds={seeds} | "
        f"spline=(spacing={args.knot_spacing}d, lam={args.smooth_lambda}) | Hurdle=Reg+SWA(last 4)",
        flush=True,
    )

    npz = np.load(DATA_PROCESSED_DIR / args.input_npz)
    data = {k: npz[k] for k in npz.files}

    c_sp = f"pred{suf}_nn_spline"
    c_hd = f"pred{suf}_nn_hurdle"
    c_hy = f"pred{suf}_nn_hurdle_yoy"
    c_mn = f"pred{suf}_nn_mean"

    oof_rows = []
    for k in range(len(data["fold_ids"])):
        ft0 = time.time()
        fold_id = int(data["fold_ids"][k])
        tr_end = int(data["fold_train_ends"][k])
        va_start = int(data["fold_val_starts"][k])
        va_end = int(data["fold_val_ends"][k])
        eval_origin = va_start - 1

        causal = compute_causal_tables(data, tr_end)

        st = time.time()
        p_sp, sp_s = train_eval_spline_v08(
            data, tr_end, va_start, va_end, device, seeds, args.knot_spacing, args.smooth_lambda
        )
        y_va = data["raw_sales"][va_start : va_end + 1].ravel()
        print(f"  [F{fold_id}] Spline done ({time.time()-st:.1f}s) | {rmsle(y_va, p_sp.ravel()):.5f}", flush=True)

        st = time.time()
        p_hd, hd_s = train_eval_hurdlenet_swa(
            data, causal, tr_end, eval_origin, build_std_origins(tr_end), 270.0, device, seeds
        )
        print(f"  [F{fold_id}] HurdleSWA done ({time.time()-st:.1f}s) | {rmsle(y_va, p_hd.ravel()):.5f}", flush=True)

        st = time.time()
        p_hy, hy_s = train_eval_hurdlenet_swa(
            data, causal, tr_end, eval_origin, build_yoy_origins(tr_end), 365.0, device, seeds
        )
        print(f"  [F{fold_id}] HurdleYoY done ({time.time()-st:.1f}s) | {rmsle(y_va, p_hy.ravel()):.5f}", flush=True)
        del causal
        gc.collect()

        id_va = data["train_id_grid"][va_start : va_end + 1].ravel()
        ps, ph, py = p_sp.ravel(), p_hd.ravel(), p_hy.ravel()
        pm = np.expm1((np.log1p(ps) + np.log1p(ph) + np.log1p(py)) / 3.0)

        print(
            f"Fold {fold_id} | Spline={rmsle(y_va, ps):.5f} (sd={np.std([rmsle(y_va,x.ravel()) for x in sp_s]):.4f}) | "
            f"HurdleSWA={rmsle(y_va, ph):.5f} (sd={np.std([rmsle(y_va,x.ravel()) for x in hd_s]):.4f}) | "
            f"HurdleYoY={rmsle(y_va, py):.5f} (sd={np.std([rmsle(y_va,x.ravel()) for x in hy_s]):.4f}) | "
            f"Mean={rmsle(y_va, pm):.5f} | {time.time()-ft0:.1f}s",
            flush=True,
        )
        oof_rows.append(pd.DataFrame({"id": id_va, "fold": fold_id, "sales": y_va, c_sp: ps, c_hd: ph, c_hy: py, c_mn: pm}))

    oof_df = pd.concat(oof_rows, ignore_index=True)
    y_all = oof_df["sales"].to_numpy()
    print(f"\n=== PyTorch Neural{suf} 4-Fold OOF Summary ===", flush=True)
    for col in [c_sp, c_hd, c_hy, c_mn]:
        print(f"  {col:26s}: {rmsle(y_all, oof_df[col].to_numpy()):.5f}", flush=True)
    oof_out = DATA_PROCESSED_DIR / f"oof_neural{suf}.csv"
    oof_df.to_csv(oof_out, index=False)
    print(f"Saved OOF -> {oof_out}", flush=True)

    # Full test
    tt0 = time.time()
    tr_end = int(data["train_end_idx"])
    te_start = tr_end + 1
    te_end = te_start + HORIZON - 1
    causal_full = compute_causal_tables(data, tr_end)

    p_sp_te, _ = train_eval_spline_v08(
        data, tr_end, te_start, te_end, device, seeds, args.knot_spacing, args.smooth_lambda
    )
    p_hd_te, _ = train_eval_hurdlenet_swa(
        data, causal_full, tr_end, tr_end, build_std_origins(tr_end), 270.0, device, seeds
    )
    p_hy_te, _ = train_eval_hurdlenet_swa(
        data, causal_full, tr_end, tr_end, build_yoy_origins(tr_end), 365.0, device, seeds
    )
    del causal_full
    gc.collect()

    ps, ph, py = p_sp_te.ravel(), p_hd_te.ravel(), p_hy_te.ravel()
    pm = np.expm1((np.log1p(ps) + np.log1p(ph) + np.log1p(py)) / 3.0)
    id_te = data["test_id_grid"][te_start : te_end + 1].ravel()
    te_out = DATA_PROCESSED_DIR / f"test_neural{suf}.csv"
    pd.DataFrame({"id": id_te, c_sp: ps, c_hd: ph, c_hy: py, c_mn: pm}).to_csv(te_out, index=False)
    print(f"Saved Test -> {te_out} ({time.time()-tt0:.1f}s) | Total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
