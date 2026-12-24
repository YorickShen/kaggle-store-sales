"""Step 5 (v11): 4 genuinely diverse orthogonal models across ALL 6 strict folds + TEST.

Models:
  1. `local_demand_v11`    : Pure NumPy vectorized rolling per-series Ridge regressions (13w + 39w blend).
                             Ultra-low variance, low residual correlation with trees & deep nets.
  2. `nn_panel_factor_v11` : Smooth spline per-series level + low-rank panel factors + promo network,
                             fast recency sampling (half-life 110d, floor 0.15), smoothness penalty.
  3. `nn_adaptive_cal_v11` : Two-stage `StructuralCalendarNet` + `AdaptiveLevelNet` over strictly causal
                             residuals (targets the 16.7% series-fold level offset!).
  4. `nn_family_graph_v11` : Transposed cross-store attention graph `(B, 54, F)` with learnable `(4,54,54)`
                             store-pair bias + adaptive mixture over observed pre-origin means + zero-point
                             mass output head (`sigmoid(logit)*mag + shift`).

All models strictly truncate sales at `cutoff`, mask closed store-days, use per-fold causally
repaired promotions from `promos_repaired_v11.npz`, and use fixed step schedules (zero ES leakage).

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_diverse_v11`.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    PanelV11,
    evaluate_oof_v11,
    get_repaired_promos_for_fold,
    load_panel_v11,
    save_model_preds,
)
from src.panel_data_v11 import build_known_calendar_v11, cumulative

BASKET_FAMILIES = (
    "BEVERAGES",
    "BREAD/BAKERY",
    "CLEANING",
    "DAIRY",
    "DELI",
    "EGGS",
    "FROZEN FOODS",
    "GROCERY I",
    "HOME CARE",
    "MEATS",
    "PERSONAL CARE",
    "POULTRY",
    "PRODUCE",
    "SCHOOL AND OFFICE SUPPLIES",
)


# ---------------------------------------------------------------------------
# 1. Local Demand (Vectorized Per-Series Rolling Ridge, 13w & 39w)
# ---------------------------------------------------------------------------

def _predict_local_demand_fold(
    panel: PanelV11,
    cutoff: int,
    promos_repaired: np.ndarray,
    cal: np.ndarray,
    hol: np.ndarray,
) -> np.ndarray:
    """Strictly causal rolling 13w/39w per-series Ridge regression."""
    ns, nf = N_STORES, N_FAMILIES
    n_series = ns * nf
    fams = [str(f) for f in panel.families]
    basket_idx = np.array([fams.index(k) for k in BASKET_FAMILIES], dtype=np.int64)

    sales = panel.raw_sales[:cutoff]
    opened = panel.opened[:cutoff]
    valid = (np.isfinite(sales) & opened[:, :, None]).reshape(cutoff, n_series)
    logs = np.where(valid, np.log1p(np.clip(sales, 0.0, None)).reshape(cutoff, n_series), 0.0).astype(np.float32)

    promo_full = np.log1p(np.clip(promos_repaired[: cutoff + HORIZON], 0.0, None)).astype(np.float32)
    promo_flat = promo_full.reshape(cutoff + HORIZON, n_series)
    fam_promo = promo_full.mean(axis=1)  # (T, 33)
    basket_p = promo_full[:, :, basket_idx]  # (T, 54, 14)
    traffic = basket_p.mean(axis=2)  # (T, 54)
    rel_basket = basket_p - traffic[:, :, None]  # (T, 54, 14)
    dow = panel.dates[: cutoff + HORIZON].dayofweek.to_numpy(dtype=np.int64)
    dow_oh = np.eye(7, dtype=np.float32)

    def _design(t_arr: np.ndarray, s_arr: np.ndarray) -> np.ndarray:
        st, fm = np.divmod(s_arr, nf)
        lp = promo_flat[t_arr, s_arr]
        rb = rel_basket[t_arr, st]
        return np.column_stack(
            [
                np.ones(len(s_arr), dtype=np.float32),
                dow_oh[dow[t_arr]],
                lp,
                np.minimum(lp, 1.0),
                fam_promo[t_arr, fm],
                traffic[t_arr, st],
                rb[:, [0, 3, 7, 12]],
                hol[t_arr, st, :2],
                cal[t_arr, 5:9],
            ]
        ).astype(np.float32)

    n_dim = _design(np.array([0]), np.array([0])).shape[1]
    windows = (13, 39)
    n_weeks = cutoff // 7
    rings: deque[np.ndarray] = deque(maxlen=max(windows))
    mom = {w: np.zeros((n_series, n_dim, n_dim + 1), dtype=np.float64) for w in windows}
    dates_w = np.tile(np.arange(7, dtype=np.int64), n_series)
    ser_w = np.repeat(np.arange(n_series, dtype=np.int64), 7)
    diag = np.arange(n_dim)

    start_w = max(0, n_weeks - max(windows) - 2)
    for w in range(start_w, n_weeks):
        tt = w * 7 + dates_w
        x = _design(tt, ser_w).reshape(n_series, 7, n_dim)
        keep = valid[tt, ser_w].reshape(n_series, 7, 1).astype(np.float32)
        y = logs[tt, ser_w].reshape(n_series, 7, 1)
        xy = np.concatenate((x, y), axis=2)
        block = np.swapaxes(x * keep, 1, 2) @ xy
        for win in windows:
            if len(rings) >= win:
                mom[win] -= rings[-win]
            mom[win] += block
        rings.append(block)

    # Also include the remaining (cutoff - n_weeks*7) days right up to cutoff-1 so freshest data enters!
    rem = cutoff - n_weeks * 7
    if rem > 0:
        tt = np.tile(np.arange(n_weeks * 7, cutoff, dtype=np.int64), n_series)
        sr = np.repeat(np.arange(n_series, dtype=np.int64), rem)
        x = _design(tt, sr).reshape(n_series, rem, n_dim)
        keep = valid[tt, sr].reshape(n_series, rem, 1).astype(np.float32)
        y = logs[tt, sr].reshape(n_series, rem, 1)
        xy = np.concatenate((x, y), axis=2)
        block = np.swapaxes(x * keep, 1, 2) @ xy
        for win in windows:
            mom[win] += block

    coefs = {}
    for win in windows:
        gram = mom[win][:, :, :n_dim].copy()
        penalty = np.maximum(gram[:, diag, diag], 0.0) * 0.015 + 2.2
        penalty[:, 0] = 0.05
        gram[:, diag, diag] += penalty
        coefs[win] = np.linalg.solve(gram, mom[win][:, :, n_dim:])[:, :, 0].astype(np.float32)

    # Predict horizon [cutoff, cutoff+HORIZON)
    t_ev = np.repeat(np.arange(cutoff, cutoff + HORIZON, dtype=np.int64), n_series)
    s_ev = np.tile(np.arange(n_series, dtype=np.int64), HORIZON)
    x_ev = _design(t_ev, s_ev)
    p13 = np.sum(x_ev * coefs[13][s_ev], axis=1)
    p39 = np.sum(x_ev * coefs[39][s_ev], axis=1)
    # 55% short (13w) + 45% long (39w) blend
    pred = np.clip(0.55 * p13 + 0.45 * p39, 0.0, 18.0).reshape(HORIZON, ns, nf).astype(np.float32)
    return pred


def run_local_demand(panel: PanelV11, cal: np.ndarray, hol: np.ndarray) -> dict:
    t0 = time.time()
    print("\n================ [local_demand_v11] vectorized 13w/39w per-series Ridge ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        promos_f = get_repaired_promos_for_fold(panel, fs.name)
        p = _predict_local_demand_fold(panel, fs.cutoff, promos_f, cal, hol)
        if fs.index >= 0:
            oof[fs.index] = p
        else:
            test = p
    m = evaluate_oof_v11(oof, panel, label="local_demand_v11")
    save_model_preds("local_demand_v11", oof, test, {"family": "local_ridge", "windows": [13, 39], "metrics": m})
    print(f"  Saved local_demand_v11.npz in {time.time()-t0:.1f}s.", flush=True)
    return m


# ---------------------------------------------------------------------------
# 2. PanelFactorNet (Low-Rank Panel Factors + Smooth Knot Levels)
# ---------------------------------------------------------------------------

def _mlp(inp: int, hid: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, out))


class PanelFactorNet(nn.Module):
    def __init__(self, data: dict[str, torch.Tensor]):
        super().__init__()
        self.data = data
        init = data["init"]
        _, ns, nf = init.shape
        self.nf = nf
        self.level = nn.Parameter(init.clone())
        self.register_buffer("level_init", init.clone())
        self.week = nn.Parameter(torch.zeros(ns, 7, nf))
        self.week_store = nn.Parameter(torch.zeros(ns, 7))
        self.store = nn.Embedding(ns, 12)
        self.kind = nn.Embedding(int(data["kind"].max().item()) + 1, 5)
        self.cluster = nn.Embedding(int(data["cluster"].max().item()) + 1, 6)
        self.state = nn.Embedding(int(data["state"].max().item()) + 1, 6)
        self.weekday = nn.Embedding(7, 5)
        self.loading = nn.Parameter(torch.zeros(ns, nf, 5))
        self.family_loading = nn.Parameter(torch.zeros(nf, 5))
        nc = data["common"].shape[-1]
        self.store_net = _mlp(12 + 5 + 6 + 6 + 5 + nc + nf * 2, 72, 5)
        self.fam_net = _mlp(5 + 6 + 6 + 5 + nc + nf, 80, nf)
        self.family = nn.Embedding(nf, 10)
        self.promo_net = _mlp(10 + 6 + 5 + 1 + 2, 40, 1)
        self.promo_slopes = nn.Parameter(torch.zeros(ns, nf, 3))
        self.family_promo = nn.Parameter(torch.zeros(nf, 3))
        self.register_buffer("families", torch.arange(nf, dtype=torch.long))

    def forward(self, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d = self.data
        pos = d["position"][t]
        idx = pos.long()
        frac = (pos - idx)[:, None]
        level = (1.0 - frac) * self.level[idx, s] + frac * self.level[(idx + 1).clamp_max(self.level.shape[0] - 1), s]
        p = d["promo"][t, s]
        cal = d["common"][t, s]
        dow = d["dow"][t]
        loc = torch.cat((self.kind(d["kind"][s]), self.state(d["state"][s]), self.cluster(d["cluster"][s]), self.weekday(dow), cal), dim=-1)
        traffic = self.store_net(torch.cat((self.store(s), loc, p[:, :, 0], p[:, :, 0] - p[:, :, 2]), dim=-1))
        load = self.loading[s] + self.family_loading
        traffic_term = traffic[:, 0, None] + (traffic[:, None, :] * load).sum(-1)
        family_term = self.fam_net(torch.cat((loc, p[:, :, 1]), dim=-1))
        slopes = self.promo_slopes[s] + self.family_promo
        raw = p[:, :, 0]
        linear = (slopes * torch.stack((raw, (raw > 0).float(), raw - p[:, :, 2]), dim=-1)).sum(-1)
        dow_vec = self.weekday(dow)[:, None, :].expand(-1, self.nf, -1)
        pfeat = torch.cat(
            (p, self.family(self.families).expand(t.shape[0], -1, -1), dow_vec, level[:, :, None],
             (raw - p[:, :, 4])[:, :, None], (raw - p[:, :, 5])[:, :, None]),
            dim=-1,
        )
        local = self.promo_net(pfeat).squeeze(-1)
        return level + self.week[s, dow] + self.week_store[s, dow, None] + traffic_term + family_term + linear + local

    def penalty(self) -> torch.Tensor:
        delta = self.level[1:] - self.level[:-1]
        smooth = (delta.square() + 0.0025).sqrt().mean()
        return (
            0.047 * smooth
            + 0.009 * (self.level - self.level_init).square().mean()
            + 0.08 * self.week.square().mean()
            + 0.075 * self.promo_slopes.square().mean()
            + 0.06 * self.loading.square().mean()
        )


def _train_panel_factor_fold(
    panel: PanelV11,
    cutoff: int,
    promos_repaired: np.ndarray,
    cal_base: np.ndarray,
    hol_base: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = (161, 261),
    steps: int = 2800,
    span: int = 760,
    spacing: int = 27,
) -> np.ndarray:
    start = max(0, cutoff - span)
    end = cutoff + HORIZON
    raw = panel.raw_sales[start:cutoff]
    keep = np.isfinite(raw) & (raw.sum(axis=2, keepdims=True) > 0.0)
    logs = np.where(keep, np.log1p(np.clip(raw, 0.0, None)), 0.0).astype(np.float32)

    kind = pd.Categorical(panel.store_meta["type"]).codes.astype(np.int64)
    state = pd.Categorical(panel.store_meta["state"]).codes.astype(np.int64)
    cluster = pd.Categorical(panel.store_meta["cluster"]).codes.astype(np.int64)

    dates = panel.dates[start:end]
    theta = 2.0 * np.pi * dates.dayofyear.to_numpy(dtype=np.float32) / 365.25
    day = dates.day.to_numpy(dtype=np.float32)
    mlen = dates.days_in_month.to_numpy(dtype=np.float32)
    semi = np.where(day < 16.0, (day - 1.0) / 15.0, (day - 16.0) / np.maximum(mlen - 15.0, 1.0))
    extras = [fn(k * theta) for k in (3, 4, 6, 9, 12) for fn in (np.cos, np.sin)]
    extras += [fn(k * 2.0 * np.pi * semi) for k in (1, 2, 3) for fn in (np.cos, np.sin)]
    cal = np.column_stack([cal_base[start:end], *extras]).astype(np.float32)
    # Use store-mean holiday flags to match (T, C) common per store-day efficiently
    h = hol_base[start:end]  # (T, S, 7)
    common = np.concatenate((np.broadcast_to(cal[:, None, :], (len(dates), N_STORES, cal.shape[-1])), h), axis=-1)

    promo = np.log1p(np.clip(promos_repaired[start:end], 0.0, None)).astype(np.float32)
    same = np.empty_like(promo)
    for g in np.unique(kind):
        idx = kind == g
        same[:, idx] = promo[:, idx].mean(axis=1, keepdims=True)
    prep = np.stack(
        (promo, np.broadcast_to(promo.mean(axis=1, keepdims=True), promo.shape), same,
         np.broadcast_to(promo.mean(axis=2, keepdims=True), promo.shape)),
        axis=-1,
    )
    for age_w in (7, 28):
        hist_p = np.concatenate([promo[:1].repeat(age_w, 0), promo], axis=0).cumsum(axis=0, dtype=np.float64)
        trailing = ((hist_p[age_w:] - hist_p[:-age_w]) / float(age_w)).astype(np.float32)
        prep = np.concatenate((prep, trailing[:, :, :, None]), axis=-1)

    train_days = len(logs)
    last_k = train_days - 1 - spacing // 2
    knots = np.arange(last_k, -1, -spacing)[::-1].copy()
    positions = np.interp(np.arange(len(dates)), knots, np.arange(len(knots))).astype(np.float32)
    init = []
    for k in knots:
        sl = slice(max(0, k - spacing), min(train_days, k + spacing + 1))
        init.append(logs[sl].sum(0) / np.maximum(keep[sl].sum(0), 1.0))

    valid_store = keep.any(axis=2)
    t_all, s_all = np.where(valid_store)
    age = train_days - 1 - t_all
    weights = (0.15 + 0.85 * np.exp2(-age / 110.0)).astype(np.float64)
    weights /= weights.sum()

    # Keep common per-day (T, C) and per-store holiday separate? Already compact (~25 MB on GPU!)
    data = {
        "promo": torch.from_numpy(np.ascontiguousarray(prep)).to(device),
        "common": torch.from_numpy(np.ascontiguousarray(common)).to(device),
        "dow": torch.from_numpy(dates.dayofweek.to_numpy(dtype=np.int64)).to(device),
        "position": torch.from_numpy(positions).to(device),
        "kind": torch.from_numpy(kind).to(device),
        "state": torch.from_numpy(state).to(device),
        "cluster": torch.from_numpy(cluster).to(device),
        "logs": torch.from_numpy(np.ascontiguousarray(logs)).to(device),
        "valid": torch.from_numpy(np.ascontiguousarray(keep.astype(np.float32))).to(device),
        "init": torch.from_numpy(np.ascontiguousarray(np.stack(init).astype(np.float32))).to(device),
    }

    t_ev = torch.repeat_interleave(torch.arange(train_days, train_days + HORIZON, device=device), N_STORES)
    s_ev = torch.arange(N_STORES, device=device).repeat(HORIZON)

    preds = []
    for seed in seeds:
        torch.manual_seed(seed + cutoff)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + cutoff)
        rng = np.random.default_rng(seed + cutoff)
        mod = PanelFactorNet(data).to(device)
        specific = (mod.level, mod.week, mod.week_store, mod.loading, mod.promo_slopes, mod.family_loading, mod.family_promo)
        ids = set(map(id, specific))
        opt = torch.optim.AdamW(
            [
                {"params": list(specific), "lr": 0.024, "weight_decay": 2e-4},
                {"params": [p for p in mod.parameters() if id(p) not in ids], "lr": 1.8e-3, "weight_decay": 7e-3},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
        idx_mat = rng.choice(len(t_all), size=(steps, 128), p=weights)
        t_mat = torch.from_numpy(t_all[idx_mat]).to(device)
        s_mat = torch.from_numpy(s_all[idx_mat]).to(device)
        mod.train()
        for step in range(steps):
            td = t_mat[step]
            sd = s_mat[step]
            out = mod(td, sd)
            vb = data["valid"][td, sd]
            loss = ((out - data["logs"][td, sd]).square() * vb).sum() / vb.sum().clamp_min(1.0) + mod.penalty()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(mod.parameters(), 3.0)
            opt.step()
            sched.step()
        mod.eval()
        with torch.inference_mode():
            pr = mod(t_ev, s_ev).clamp(0.0, 18.0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
        preds.append(pr)
        del mod, t_mat, s_mat, idx_mat
    del data
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.mean(preds, axis=0).astype(np.float32)


def run_panel_factor(panel: PanelV11, cal: np.ndarray, hol: np.ndarray, device: torch.device, seeds: tuple[int, ...]) -> dict:
    t0 = time.time()
    print(f"\n================ [nn_panel_factor_v11] seeds={seeds} ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = get_repaired_promos_for_fold(panel, fs.name)
        p = _train_panel_factor_fold(panel, fs.cutoff, promos_f, cal, hol, device, seeds=seeds)
        if fs.index >= 0:
            oof[fs.index] = p
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            op = np.broadcast_to(panel.opened[fs.val_start : fs.val_end + 1, :, None], yt.shape)
            print(f"  {fs.name:3s} open_RMSLE={float(np.sqrt(np.mean((p[op]-yt[op])**2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p
            print(f"  TEST logmean={p.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)
    m = evaluate_oof_v11(oof, panel, label="nn_panel_factor_v11")
    save_model_preds("nn_panel_factor_v11", oof, test, {"family": "panel_factor", "seeds": list(seeds), "metrics": m})
    print(f"  Saved nn_panel_factor_v11.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


# ---------------------------------------------------------------------------
# 3. StructuralCalendarNet + AdaptiveLevelNet
# ---------------------------------------------------------------------------

class StructuralCalendarNet(nn.Module):
    def __init__(self, init_levels: torch.Tensor, ns: int, nf: int, n_type: int, n_state: int, n_cal: int, n_hol: int, n_promo: int, n_wide: int):
        super().__init__()
        self.levels = nn.Parameter(init_levels.clone())
        self.nknots = init_levels.shape[0]
        self.week = nn.Parameter(torch.zeros(ns, 7, nf))
        self.promo_slope = nn.Parameter(torch.zeros(ns, nf))
        self.series = nn.Parameter(torch.zeros(ns, nf, 10))
        self.family = nn.Parameter(torch.randn(1, nf, 14) * 0.2)
        self.dow = nn.Embedding(7, 6)
        self.store = nn.Embedding(ns, 8)
        self.kind = nn.Embedding(n_type, 5)
        self.state = nn.Embedding(n_state, 5)
        self.schedule = nn.Sequential(nn.Linear(n_wide, 48), nn.SiLU(), nn.Linear(48, 24))
        nc = n_cal + n_hol + 6 + 8 + 5 + 5 + 24
        self.calendar = nn.Sequential(nn.Linear(nc, 64), nn.SiLU(), nn.Linear(64, 48))
        self.response = nn.Sequential(nn.Linear(n_promo + 14 + 10, 48), nn.SiLU(), nn.Linear(48, 48))
        self.hidden = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 48))
        self.readout = nn.Linear(48, 1)
        self.family_head = nn.Parameter(torch.zeros(1, nf, 48))

    def forward(self, pos, dow, store, kind, state, cal, hol, p, wide):
        left = pos.long()
        right = (left + 1).clamp_max(self.nknots - 1)
        frac = pos.remainder(1.0).unsqueeze(1)
        level = self.levels[left, store] * (1.0 - frac) + self.levels[right, store] * frac
        inp = torch.cat((self.dow(dow), self.store(store), self.kind(kind), self.state(state), cal, hol, self.schedule(wide)), dim=1)
        fam = self.family.expand(store.shape[0], -1, -1)
        h = self.calendar(inp).unsqueeze(1) + self.response(torch.cat((p, fam, self.series[store]), dim=-1))
        h = h + self.hidden(h)
        effect = self.readout(h).squeeze(-1) + (self.family_head * h).sum(-1)
        return level + self.week[store, dow] + self.promo_slope[store] * p[..., 0] + effect

    def penalty(self, knot: torch.Tensor, store: torch.Tensor, coef: float) -> torch.Tensor:
        k1 = (knot - 1).clamp_min(0)
        k2 = (knot - 2).clamp_min(0)
        d1 = self.levels[knot, store] - self.levels[k1, store]
        d2 = d1 - (self.levels[k1, store] - self.levels[k2, store])
        return coef * (d1.square().mean() + 0.35 * d2.square().mean()) + 0.05 * self.week.square().mean() + 0.04 * self.promo_slope.square().mean()


class AdaptiveLevelNet(nn.Module):
    def __init__(self, nv: int, nfam: int, nstore: int):
        super().__init__()
        self.family = nn.Parameter(torch.randn(1, nfam, 10) * 0.15)
        self.store = nn.Embedding(nstore, 8)
        self.series = nn.Embedding(nstore, nfam * 5)
        self.weekday = nn.Embedding(7, 4)
        self.local = nn.Sequential(nn.Linear(nv + 10 + 5, 64), nn.SiLU(), nn.Linear(64, 48))
        self.context = nn.Sequential(nn.Linear(8 + 4 + 1 + nfam * 2, 48), nn.SiLU(), nn.Linear(48, 48))
        self.block = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 48))
        self.out = nn.Linear(48, 1)
        self.family_head = nn.Parameter(torch.zeros(1, nfam, 48))
        self.linear = nn.Linear(nv, 1)
        with torch.no_grad():
            self.linear.weight.zero_()
            self.linear.weight[0, :2] = 1.0
            self.linear.bias.zero_()

    def forward(self, x: torch.Tensor, store: torch.Tensor, dow: torch.Tensor, lead: torch.Tensor) -> torch.Tensor:
        token = self.family.expand(x.shape[0], -1, -1)
        local = self.local(torch.cat([x, token, self.series(store).reshape(x.shape[0], x.shape[1], 5)], dim=-1))
        allpromo = x[:, :, -7:-5].flatten(1)
        ctx = self.context(torch.cat([self.store(store), self.weekday(dow), lead[:, None], allpromo], dim=1))
        h = local + ctx[:, None]
        h = h + self.block(h)
        return self.linear(x).squeeze(-1) + self.out(h).squeeze(-1) + (h * self.family_head).sum(-1)


def _train_adaptive_cal_fold(
    panel: PanelV11,
    cutoff: int,
    promos_repaired: np.ndarray,
    cal_base: np.ndarray,
    hol_base: np.ndarray,
    device: torch.device,
    seed: int = 919,
    base_steps: int = 2000,
    steps: int = 2000,
    spacing: int = 21,
) -> np.ndarray:
    start = max(0, cutoff - 1095)
    end = cutoff + HORIZON
    nt = cutoff - start
    raw = panel.raw_sales[start:cutoff]
    valid_np = (np.isfinite(raw) & (raw.sum(axis=2, keepdims=True) > 0.0))
    y_np = np.where(valid_np, np.log1p(np.clip(raw, 0.0, None)), 0.0).astype(np.float32)

    dates = panel.dates[start:end]
    md = dates.day.to_numpy(dtype=np.float32)
    dim = dates.days_in_month.to_numpy(dtype=np.float32)
    wp = np.where(md < 16.0, (md - 1.0) / 15.0, (md - 16.0) / np.maximum(dim - 15.0, 1.0)) * 2.0 * np.pi
    an = 2.0 * np.pi * dates.dayofyear.to_numpy(dtype=np.float32) / 365.25
    fourier = [fn(k * b) for b, n in ((wp, 4), (an, 4)) for k in range(1, n + 1) for fn in (np.sin, np.cos)]
    cal_np = np.column_stack([cal_base[start:end], *fourier]).astype(np.float32)
    hol_np = hol_base[start:end]
    dow_np = dates.dayofweek.to_numpy(dtype=np.int64)
    st_type_np = pd.factorize(panel.store_meta["type"], sort=True)[0].astype(np.int64)
    st_state_np = pd.factorize(panel.store_meta["state"], sort=True)[0].astype(np.int64)

    p_np = np.log1p(np.clip(promos_repaired[start:end], 0.0, None)).astype(np.float32)
    peers = np.empty_like(p_np)
    for g in np.unique(st_type_np):
        ch = st_type_np == g
        peers[:, ch] = p_np[:, ch].mean(axis=1, keepdims=True)
    lag = np.maximum(np.arange(len(dates)) - 7, 0)
    chain = p_np.mean(axis=1, keepdims=True)
    promo_7 = np.stack(np.broadcast_arrays(p_np, p_np - chain, p_np - peers, p_np[lag], chain, peers, (p_np > 0).astype(np.float32)), axis=-1).astype(np.float32)
    wide_np = np.concatenate([p_np - chain, np.broadcast_to(chain, p_np.shape)], axis=-1).astype(np.float32)

    last_k = nt - 1 - spacing // 2
    knots_idx = np.arange(last_k, -1, -spacing)[::-1].copy()
    pos_np = np.interp(np.arange(len(dates)), knots_idx, np.arange(len(knots_idx))).astype(np.float32)
    init_l = []
    for k in knots_idx:
        sl = slice(max(0, k - spacing), min(nt, k + spacing + 1))
        init_l.append(y_np[sl].sum(0) / np.maximum(valid_np[sl].sum(0), 1.0))
    init_levels = torch.from_numpy(np.stack(init_l).astype(np.float32)).to(device)

    pos_t = torch.from_numpy(pos_np).to(device)
    dow_t = torch.from_numpy(dow_np).to(device)
    st_type_t = torch.from_numpy(st_type_np).to(device)
    st_state_t = torch.from_numpy(st_state_np).to(device)
    cal_t = torch.from_numpy(cal_np).to(device)
    hol_t = torch.from_numpy(hol_np).to(device)
    promo_t = torch.from_numpy(promo_7).to(device)
    wide_t = torch.from_numpy(wide_np).to(device)
    y_t = torch.from_numpy(y_np).to(device)
    v_t = torch.from_numpy(valid_np.astype(np.float32)).to(device)

    # Stage A: StructuralCalendarNet
    torch.manual_seed(313 + cutoff)
    rng_a = np.random.default_rng(313 + cutoff)
    net = StructuralCalendarNet(
        init_levels, N_STORES, N_FAMILIES, int(st_type_np.max()) + 1, int(st_state_np.max()) + 1,
        cal_np.shape[1], hol_np.shape[2], promo_7.shape[-1], wide_np.shape[-1],
    ).to(device)
    opt_a = torch.optim.AdamW(
        [
            {"params": [p for n, p in net.named_parameters() if n != "levels"], "lr": 2.2e-3, "weight_decay": 4e-3},
            {"params": [net.levels], "lr": 0.023, "weight_decay": 0.0},
        ]
    )
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=base_steps, eta_min=2e-4)
    day_arr, store_arr = np.where(valid_np.any(axis=2))
    w_a = (0.25 + 0.75 * np.exp2((day_arr - nt) / 220.0)).astype(np.float64)
    w_a /= w_a.sum()
    idx_a = rng_a.choice(len(day_arr), size=(base_steps, 128), p=w_a)
    d_mat = torch.from_numpy(day_arr[idx_a]).to(device)
    s_mat = torch.from_numpy(store_arr[idx_a]).to(device)
    net.train()
    for step in range(base_steps):
        db, sb = d_mat[step], s_mat[step]
        pred = net(pos_t[db], dow_t[db], sb, st_type_t[sb], st_state_t[sb], cal_t[db], hol_t[db, sb], promo_t[db, sb], wide_t[db, sb])
        vb = v_t[db, sb]
        loss = ((pred - y_t[db, sb]).square() * vb).sum() / vb.sum().clamp_min(1.0)
        knot_b = pos_t[db].long().clamp(0, net.nknots - 1)
        loss = loss + net.penalty(knot_b, sb, 0.16)
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt_a.step()
        sched_a.step()

    # Extract causal effect = prediction - spline level
    net.eval()
    d_all = torch.arange(len(dates), device=device).repeat_interleave(N_STORES)
    s_all = torch.arange(N_STORES, device=device).repeat(len(dates))
    outs = []
    with torch.inference_mode():
        for da, sa in zip(d_all.split(512), s_all.split(512)):
            ps = pos_t[da]
            lf = ps.long()
            rt = (lf + 1).clamp_max(net.nknots - 1)
            lvl = torch.lerp(net.levels[lf, sa], net.levels[rt, sa], ps.remainder(1.0).unsqueeze(1))
            pr = net(ps, dow_t[da], sa, st_type_t[sa], st_state_t[sa], cal_t[da], hol_t[da, sa], promo_t[da, sa], wide_t[da, sa])
            outs.append(pr - lvl)
    effect = torch.cat(outs, dim=0).reshape(len(dates), N_STORES, N_FAMILIES).cpu().numpy().astype(np.float32)
    del net, opt_a, d_mat, s_mat, idx_a, outs

    # Stage B: ResidualHistory + AdaptiveLevelNet
    r_np = np.where(valid_np, y_np - effect[:nt], 0.0).astype(np.float32)
    r_sum = cumulative(r_np, 1)
    r_sq = cumulative(r_np * r_np, 1)
    v_sum = cumulative(valid_np.astype(np.float32), 1)
    r_wk = cumulative(r_np, 7)
    v_wk = cumulative(valid_np.astype(np.float32), 7)
    pos_sum = cumulative((valid_np & (y_np > 0.0)).astype(np.float32), 1)
    raw_sum = cumulative(y_np, 1)
    peer_r = []
    for g in np.unique(st_type_np):
        ix = st_type_np == g
        vg = valid_np[:, ix].sum(axis=1)
        gm = r_np[:, ix].sum(axis=1) / np.maximum(vg, 1.0)
        peer_r.append(cumulative(gm, 1))

    def _res_feats(orig: np.ndarray, targ: np.ndarray, st: np.ndarray) -> np.ndarray:
        def rm(e_arr, l):
            lo = np.maximum(e_arr - l, 0)
            return (r_sum[e_arr, st] - r_sum[lo, st]) / np.maximum(v_sum[e_arr, st] - v_sum[lo, st], 1.0)
        def rw(e_arr, l):
            lo = np.maximum(e_arr - l, 0)
            return (raw_sum[e_arr, st] - raw_sum[lo, st]) / np.maximum(v_sum[e_arr, st] - v_sum[lo, st], 1.0)
        m = rm(orig, 35)
        xs = [m, effect[targ, st], rw(orig, 28)]
        for n in (3, 7, 14, 21, 56, 91, 182, 365):
            xs.append(rm(orig, n) - m)
        al = orig + (targ - orig) % 7
        for n in (3, 7, 15, 28):
            lo = np.maximum(al - n * 7, al % 7)
            xs.append((r_wk[al, st] - r_wk[lo, st]) / np.maximum(v_wk[al, st] - v_wk[lo, st], 1.0) - m)
        for n in (14, 56):
            lo = np.maximum(orig - n, 0)
            cnt = np.maximum(v_sum[orig, st] - v_sum[lo, st], 1.0)
            var = np.maximum(0.0, (r_sq[orig, st] - r_sq[lo, st]) / cnt - rm(orig, n) ** 2)
            xs.extend([np.sqrt(var), (pos_sum[orig, st] - pos_sum[lo, st]) / cnt])
        for ago in (364, 728):
            sub = np.maximum(targ - ago + 8, 0)
            xs.extend([rm(sub, 15) - m, rw(sub, 15), rm(sub, 15) - rm(np.maximum(orig - ago, 0), 28)])
        for n in (1, 2, 3):
            lg = np.clip(al - n * 7, 0, nt - 1)
            xs.append(r_np[lg, st] - m)
        pt = p_np[targ, st]
        xs.extend([pt, p_np[targ].mean(axis=1), p_np[np.maximum(targ - 7, 0), st]])
        for offs in ((-3, -2, -1, 0, 1, 2, 3), (-14, -7, 0, 7, 14)):
            ix = np.clip(targ[:, None] + np.array(offs), 0, orig[:, None] + HORIZON - 1)
            xs.append(p_np[ix, st[:, None]].mean(axis=1))
        grp = st_type_np[st]
        ann = np.zeros_like(m)
        wk = np.zeros_like(m)
        for g, prf in enumerate(peer_r):
            mk = grp == g
            if not mk.any():
                continue
            ls = np.maximum(targ[mk] - 364 + 8, 0)
            pv = np.maximum(orig[mk] - 364, 0)
            ann[mk] = (prf[ls] - prf[np.maximum(ls - 15, 0)]) / 15.0 - (prf[pv] - prf[np.maximum(pv - 28, 0)]) / 28.0
            wk[mk] = (prf[orig[mk]] - prf[np.maximum(orig[mk] - 7, 0)]) / 7.0 - (prf[orig[mk]] - prf[np.maximum(orig[mk] - 35, 0)]) / 35.0
        xs.extend([ann, wk])
        return np.stack(xs, axis=-1).astype(np.float32)

    rng_b = np.random.default_rng(seed + cutoff)
    torch.manual_seed(seed + cutoff)
    mask_160 = day_arr >= 160
    d160, s160 = day_arr[mask_160], store_arr[mask_160]
    w_b = (0.3 + 0.7 * np.exp2((d160 - nt) / 220.0)).astype(np.float64)
    w_b /= w_b.sum()
    n_b = 62000
    ix_b = rng_b.choice(len(d160), size=n_b, replace=True, p=w_b)
    tb, sb = d160[ix_b], s160[ix_b]
    ob = np.maximum(tb - rng_b.integers(0, HORIZON, size=n_b), 40)

    x_buf = np.empty((n_b, N_FAMILIES, _res_feats(ob[:1], tb[:1], sb[:1]).shape[-1]), dtype=np.float16)
    for l in range(0, n_b, 512):
        sl = slice(l, l + 512)
        x_buf[sl] = np.clip(_res_feats(ob[sl], tb[sl], sb[sl]), -6e4, 6e4).astype(np.float16)

    xg = torch.from_numpy(x_buf).to(device)
    yg = torch.from_numpy(y_np[tb, sb]).to(device)
    vg = torch.from_numpy(valid_np[tb, sb].astype(np.float32)).to(device)
    sg = torch.from_numpy(sb).to(device)
    dg = torch.from_numpy(dow_np[tb]).to(device)
    lg = torch.from_numpy(((tb - ob + 1) / float(HORIZON)).astype(np.float32)).to(device)

    lvl_net = AdaptiveLevelNet(x_buf.shape[-1], N_FAMILIES, N_STORES).to(device)
    opt_b = torch.optim.AdamW(lvl_net.parameters(), lr=1.5e-3, weight_decay=6e-3)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps, eta_min=9e-5)
    lvl_net.train()
    for _ in range(steps):
        ii = torch.randint(0, n_b, (96,), device=device)
        pr = lvl_net(xg[ii].float(), sg[ii], dg[ii], lg[ii])
        vb = vg[ii]
        loss = ((pr - yg[ii]).square() * vb).sum() / vb.sum().clamp_min(1.0)
        opt_b.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(lvl_net.parameters(), 2.0)
        opt_b.step()
        sched_b.step()

    t_ev = np.repeat(np.arange(nt, nt + HORIZON, dtype=np.int64), N_STORES)
    s_ev = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    o_ev = np.full_like(t_ev, nt)
    z_ev = torch.from_numpy(_res_feats(o_ev, t_ev, s_ev)).to(device)
    lvl_net.eval()
    with torch.inference_mode():
        pred = lvl_net(
            z_ev,
            torch.from_numpy(s_ev).to(device),
            torch.from_numpy(dow_np[t_ev]).to(device),
            torch.from_numpy(((t_ev - o_ev + 1) / float(HORIZON)).astype(np.float32)).to(device),
        )
    out = pred.clamp(0.0, 18.0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
    del lvl_net, xg, yg, vg, sg, dg, lg, z_ev, x_buf, pos_t, dow_t, st_type_t, st_state_t, cal_t, hol_t, promo_t, wide_t, y_t, v_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_adaptive_cal(panel: PanelV11, cal: np.ndarray, hol: np.ndarray, device: torch.device, seeds: tuple[int, ...]) -> dict:
    t0 = time.time()
    print(f"\n================ [nn_adaptive_cal_v11] seeds={seeds} ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = get_repaired_promos_for_fold(panel, fs.name)
        ps = [_train_adaptive_cal_fold(panel, fs.cutoff, promos_f, cal, hol, device, seed=sd) for sd in seeds]
        p = np.mean(ps, axis=0).astype(np.float32)
        if fs.index >= 0:
            oof[fs.index] = p
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            op = np.broadcast_to(panel.opened[fs.val_start : fs.val_end + 1, :, None], yt.shape)
            print(f"  {fs.name:3s} open_RMSLE={float(np.sqrt(np.mean((p[op]-yt[op])**2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p
            print(f"  TEST logmean={p.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)
    m = evaluate_oof_v11(oof, panel, label="nn_adaptive_cal_v11")
    save_model_preds("nn_adaptive_cal_v11", oof, test, {"family": "adaptive_calendar", "seeds": list(seeds), "metrics": m})
    print(f"  Saved nn_adaptive_cal_v11.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


# ---------------------------------------------------------------------------
# 4. FamilyGraph (Cross-Store 54-Node Attention Graph + Zero-Point Mixture)
# ---------------------------------------------------------------------------

class FamilyGraphHistory:
    def __init__(self, panel: PanelV11, cutoff: int, promos_repaired: np.ndarray, cal_base: np.ndarray, hol_base: np.ndarray):
        self.cutoff = int(cutoff)
        self.h = HORIZON
        self.ns, self.nf = N_STORES, N_FAMILIES

        sales = panel.raw_sales[:cutoff]
        opened = panel.opened[:cutoff]
        self.valid = (np.isfinite(sales) & opened[:, :, None]).transpose(0, 2, 1)  # (T, F, S)
        self.unit = np.where(self.valid, np.log1p(np.clip(sales.transpose(0, 2, 1), 0.0, None)), 0.0).astype(np.float32)
        self.promo = np.log1p(np.clip(promos_repaired[: cutoff + self.h], 0.0, None)).transpose(0, 2, 1).astype(np.float32)
        self.chain = self.promo.mean(axis=-1)  # (T, F)
        self.std = self.promo.std(axis=-1).mean(axis=-1)
        self.high = np.quantile(self.promo, 0.9, axis=2).astype(np.float32)

        vals = {
            "unit": self.unit,
            "observed": self.valid.astype(np.float32),
            "pos": (self.unit > 0.0).astype(np.float32),
            "square": self.unit * self.unit,
            "promo": self.promo[:cutoff] * self.valid,
            "promoted": ((self.promo[:cutoff] > 0.0) & self.valid).astype(np.float32),
            "onpromo": self.unit * (self.promo[:cutoff] > 0.0),
            "sales_promo": self.unit * self.promo[:cutoff],
            "promo_square": (self.promo[:cutoff] ** 2) * self.valid,
        }
        self.sums: dict[tuple[str, int], np.ndarray] = {}
        for k, v in vals.items():
            for st in ([1, 7] if k in ("unit", "observed", "pos", "promo") else [1]):
                self.sums[k, st] = cumulative(v, st)

        dt = panel.dates[: cutoff + self.h]
        self.dow = dt.dayofweek.to_numpy(dtype=np.int64)
        cyc = (dt.dayofyear.to_numpy()[:, None] - np.arange(0, 365, 10) + 182) % 365 - 182
        self.cal = np.column_stack(
            [cal_base[: cutoff + self.h], np.exp(-0.5 * (cyc / 10.0) ** 2), np.eye(7)[self.dow], np.eye(31)[dt.day.to_numpy() - 1]]
        ).astype(np.float32)
        self.holiday = hol_base[: cutoff + self.h]  # (T, S, 7)

        meta = panel.store_meta
        self.meta = np.column_stack([pd.get_dummies(meta[c]).to_numpy(dtype=np.float32) for c in ("state", "type", "cluster")]).astype(np.float32)
        fams = [str(f) for f in panel.families]
        self.basket = np.array([fams.index(k) for k in BASKET_FAMILIES], dtype=np.int64)

    def features(self, target: np.ndarray, origin: np.ndarray, fam: np.ndarray, damage: np.ndarray | None = None):
        def total(key, end, n, stride=1):
            ptr = self.sums[key, stride]
            ec = np.clip(end, 0, len(ptr) - 1)
            sc = np.maximum(ec - n * stride, ec % stride)
            return ptr[ec, fam] - ptr[sc, fam]

        def average(key, end, n, stride=1):
            return total(key, end, n, stride) / np.maximum(total("observed", end, n, stride), 1.0)

        week = origin + (target - origin) % 7
        mu = average("unit", origin, 28)
        pos = average("pos", origin, 28)
        x = [mu, pos]
        for n in (3, 7, 14, 56, 91, 182, 365):
            x.extend([average("unit", origin, n) - mu, average("pos", origin, n) - pos])
        for n in (2, 4, 8, 13, 26):
            x.extend([average("unit", week, n, 7) - mu, average("pos", week, n, 7) - pos])
        for n in (28, 91):
            pcount = total("promoted", origin, n)
            var = np.maximum(0.0, average("square", origin, n) - average("unit", origin, n) ** 2)
            x.extend([np.sqrt(var), (total("onpromo", origin, n) + 4.0 * mu) / (pcount + 4.0) - mu,
                      pcount / np.maximum(total("observed", origin, n), 1.0)])
        for lag in (364, 728):
            previous = average("unit", origin - lag, 28)
            for width in (7, 21, 49):
                prev = average("unit", target - lag + width // 2 + 1, width)
                x.extend([prev - mu, prev - previous])
        p = self.promo[target, fam]
        b = self.promo[target[:, None], self.basket].transpose(0, 2, 1)  # (B, S, 14)
        chain = self.chain[target, fam]
        spread = self.std[target]
        if damage is not None:
            p = np.where(damage[:, None], self.high[target, fam, None], p)
            b = np.where(damage[:, None, None], self.high[target[:, None], self.basket][:, None, :], b)
            chain = np.where(damage, self.high[target, fam], chain)
            spread = np.where(damage, 0.0, spread)
        past = np.stack([self.promo[np.maximum(target - 7 * k, 0), fam] for k in range(1, 5)], axis=-1)
        x.extend([
            p, p - chain[:, None], p - average("promo", origin, 28), average("promo", origin, 28),
            p - np.median(past, axis=-1),
            self.promo[np.maximum(target - 1, 0), fam] - p,
            self.promo[np.minimum(origin + self.h - 1, target + 1), fam] - p,
            total("observed", origin, 28) / 28.0,
        ])
        for n in (56, 182):
            pmu = average("promo", origin, n)
            pvar = np.maximum(0.0, average("promo_square", origin, n) - pmu ** 2)
            pcov = average("sales_promo", origin, n) - average("unit", origin, n) * pmu
            x.extend([pmu, np.sqrt(pvar), pcov])
        for days in (7, 14, 28, 56):
            age = np.maximum(target[:, None] - np.arange(1, days // 7 + 1) * 7, 0)
            wp = self.promo[age, fam[:, None]].mean(axis=1)
            x.append(wp - p)
        for width in (7, 21, 49):
            sp = average("unit", target - 364 + width // 2 + 1, width) - average("unit", origin - 364, 28)
            rec = average("unit", origin, 7) - mu
            x.append(sp - rec)
        nums = np.concatenate([np.stack(x, axis=-1), b, self.holiday[target]], axis=-1)
        cal = np.column_stack([self.cal[target], (target - origin) / float(self.h), spread, self.chain[target].mean(axis=1)])
        return nums.astype(np.float32), cal.astype(np.float32), fam.astype(np.int64)

    def training(self, rng: np.random.Generator, samples: int):
        lows = np.where(rng.random(samples) < 0.5, max(200, self.cutoff - 290), max(200, self.cutoff - 1030))
        target = rng.integers(lows, self.cutoff)
        origin = np.maximum(target - rng.integers(self.h, size=samples), 60)
        fam = rng.integers(self.nf, size=samples)
        arrays = None
        for j in range(0, samples, 256):
            sl = slice(j, j + 256)
            batch = self.features(target[sl], origin[sl], fam[sl], rng.random(len(fam[sl])) < 0.05)
            if arrays is None:
                arrays = [
                    np.empty((samples, *v.shape[1:]), dtype=(np.float16 if v.dtype == np.float32 else v.dtype))
                    for v in batch
                ]
            for arr, v in zip(arrays, batch):
                arr[sl] = np.clip(v, -6e4, 6e4) if v.dtype == np.float32 else v
        return [
            torch.from_numpy(arrays[0]),
            torch.from_numpy(arrays[1]),
            torch.from_numpy(arrays[2]),
            torch.from_numpy(self.unit[target, fam]),
            torch.from_numpy(self.valid[target, fam].astype(np.float32)),
        ]


class FamilyGraph(nn.Module):
    def __init__(self, nx: int, ncal: int, meta: np.ndarray, nfam: int):
        super().__init__()
        ns = len(meta)
        self.register_buffer("meta", torch.from_numpy(meta))
        self.store = nn.Parameter(torch.randn(ns, 12) * 0.3)
        self.family = nn.Embedding(nfam, 16)
        self.sf = nn.Parameter(torch.randn(nfam, ns, 6) * 0.15)
        self.clock = nn.Sequential(nn.Linear(ncal + 16, 48), nn.SiLU(), nn.Linear(48, 32))
        self.local = nn.Sequential(nn.Linear(nx + meta.shape[-1] + 12 + 6 + 16, 80), nn.SiLU(), nn.Linear(80, 56))
        self.q = nn.Linear(56, 24)
        self.k = nn.Linear(56, 24)
        self.v = nn.Linear(56, 48)
        self.pair = nn.Parameter(torch.zeros(4, ns, ns))
        self.hidden = nn.Sequential(
            nn.Linear(56 + 48 + 32, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.06), nn.Linear(96, 56), nn.SiLU()
        )
        self.family_head = nn.Embedding(nfam, 56 * 3)
        nn.init.zeros_(self.family_head.weight)
        self.head = nn.Linear(56, 3)
        self.linear = nn.Linear(nx, 2)
        self.selector = nn.Linear(56, 10)
        for m in (self.selector, self.head, self.linear):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, cal: torch.Tensor, fam: torch.Tensor):
        b, ns, _ = x.shape
        x = x.float()
        cal = cal.float()
        f = self.family(fam)
        shared = self.clock(torch.cat([cal, f], dim=-1))
        st = torch.cat([self.meta, self.store], dim=-1).expand(b, -1, -1)
        h = self.local(torch.cat([x, st, self.sf[fam], f[:, None].expand(-1, ns, -1)], dim=-1))
        q = self.q(h).reshape(b, ns, 4, 6).transpose(1, 2)
        k = self.k(h).reshape(b, ns, 4, 6).permute(0, 2, 3, 1)
        v = self.v(h).reshape(b, ns, 4, 12).transpose(1, 2)
        scores = (q @ k) / (6.0 ** 0.5) + self.pair
        neighbors = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, ns, 48)
        h = self.hidden(torch.cat([h, neighbors, shared[:, None].expand(-1, ns, -1)], dim=-1))
        heads = self.head(h) + torch.einsum("bsh,bhk->bsk", h, self.family_head(fam).reshape(b, 56, 3))
        lin = self.linear(x)
        prob_logit = heads[:, :, 0] + lin[:, :, 0]
        mag = heads[:, :, 1] + lin[:, :, 1]
        sel = self.selector(h).reshape(b, ns, 2, 5).softmax(-1)
        valid_logs = x[:, :, [0]] + x[:, :, [4, 8, 16, 18, 22]]
        rates = x[:, :, [1]] + x[:, :, [5, 9, 17, 19, 23]]
        level = (sel[:, :, 0] * valid_logs).sum(-1)
        rate = (sel[:, :, 1] * rates).sum(-1).clamp(0.025, 0.975)
        prob_logit = prob_logit + torch.logit(rate)
        mag = mag + level / rate.clamp_min(0.08)
        est = torch.sigmoid(prob_logit) * mag + heads[:, :, 2]
        return est, prob_logit, mag


def _train_family_graph_fold(
    panel: PanelV11,
    cutoff: int,
    promos_repaired: np.ndarray,
    cal_base: np.ndarray,
    hol_base: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = (721, 821),
    steps: int = 3600,
    samples: int = 44000,
    batch_size: int = 44,
) -> np.ndarray:
    hist = FamilyGraphHistory(panel, cutoff, promos_repaired, cal_base, hol_base)
    day_ev = np.repeat(np.arange(cutoff, cutoff + HORIZON, dtype=np.int64), N_FAMILIES)
    f_ev = np.tile(np.arange(N_FAMILIES, dtype=np.int64), HORIZON)
    ev_x, ev_c, ev_f = hist.features(day_ev, np.full_like(day_ev, cutoff), f_ev)
    ev_xt = torch.from_numpy(ev_x).to(device)
    ev_ct = torch.from_numpy(ev_c).to(device)
    ev_ft = torch.from_numpy(ev_f).to(device)

    preds = []
    for seed in seeds:
        torch.manual_seed(seed + cutoff)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + cutoff)
        rng = np.random.default_rng(seed + cutoff)
        xb, cb, fb, yb, vb = hist.training(rng, samples)
        xg = xb.to(device)
        cg = cb.to(device)
        fg = fb.to(device)
        yg = yb.to(device)
        vg = vb.to(device)
        del xb, cb, fb, yb, vb

        model = FamilyGraph(xg.shape[-1], cg.shape[-1], hist.meta, N_FAMILIES).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=8e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)
        n_rows = fg.shape[0]
        model.train()
        for _ in range(steps):
            idx = torch.randint(0, n_rows, (batch_size,), device=device)
            pr, logit, pos = model(xg[idx], cg[idx], fg[idx])
            y = yg[idx]
            active = (y > 0.0).float()
            ce = F.binary_cross_entropy_with_logits(logit, active, reduction="none")
            err = (pr - y).square() + 0.09 * ce + 0.09 * (pos - y).square() * active
            loss = (err * vg[idx]).sum() / vg[idx].sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
        model.eval()
        out_l = []
        with torch.inference_mode():
            for l in range(0, len(day_ev), 64):
                out_l.append(model(ev_xt[l : l + 64], ev_ct[l : l + 64], ev_ft[l : l + 64])[0].clamp(0.0, 18.0))
        pr_np = torch.cat(out_l, dim=0).cpu().numpy().reshape(HORIZON, N_FAMILIES, N_STORES).transpose(0, 2, 1).astype(np.float32)
        preds.append(pr_np)
        del model, xg, cg, fg, yg, vg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del ev_xt, ev_ct, ev_ft, hist
    gc.collect()
    return np.mean(preds, axis=0).astype(np.float32)


def run_family_graph(panel: PanelV11, cal: np.ndarray, hol: np.ndarray, device: torch.device, seeds: tuple[int, ...]) -> dict:
    t0 = time.time()
    print(f"\n================ [nn_family_graph_v11] seeds={seeds} ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = get_repaired_promos_for_fold(panel, fs.name)
        p = _train_family_graph_fold(panel, fs.cutoff, promos_f, cal, hol, device, seeds=seeds)
        if fs.index >= 0:
            oof[fs.index] = p
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            op = np.broadcast_to(panel.opened[fs.val_start : fs.val_end + 1, :, None], yt.shape)
            print(f"  {fs.name:3s} open_RMSLE={float(np.sqrt(np.mean((p[op]-yt[op])**2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p
            print(f"  TEST logmean={p.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)
    m = evaluate_oof_v11(oof, panel, label="nn_family_graph_v11")
    save_model_preds("nn_family_graph_v11", oof, test, {"family": "family_graph", "seeds": list(seeds), "metrics": m})
    print(f"  Saved nn_family_graph_v11.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="local,factor,adaptive,graph")
    parser.add_argument("--seeds", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_diverse_v11] device={device} models={args.models} seeds={args.seeds}", flush=True)
    panel = load_panel_v11(verify_dates=True)
    cal, hol = build_known_calendar_v11(panel)
    sel = {m.strip() for m in args.models.split(",") if m.strip()}

    if "local" in sel:
        run_local_demand(panel, cal, hol)
    if "factor" in sel:
        run_panel_factor(panel, cal, hol, device, seeds=tuple(161 + 100 * k for k in range(args.seeds)))
    if "adaptive" in sel:
        run_adaptive_cal(panel, cal, hol, device, seeds=tuple(919 + 100 * k for k in range(args.seeds)))
    if "graph" in sel:
        run_family_graph(panel, cal, hol, device, seeds=tuple(721 + 100 * k for k in range(args.seeds)))


if __name__ == "__main__":
    main()
