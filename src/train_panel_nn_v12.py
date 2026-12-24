"""Step 4b (v12): Upgraded Joint-Panel PyTorch NNs with TRUE tx supervision, oil, cluster/city/state & SWA.

Trains 3 upgraded models across ALL 6 strict folds (F1..F4, S15, S16) + TEST:
  1. `nn_hurdle_matched_v12` (4 seeds + final-20% SWA, promo-matched + tx/oil/local/EB/promo_life)
  2. `nn_hurdle_store_v12`   (4 seeds + final-20% SWA, tx/oil/local/EB/promo_life)
  3. `nn_adaptive_cal_v12`   (3 seeds + final-20% SWA, enhanced Event/local+-2d/eff_payday calendar + oil)

Key upgrades over v11:
  - `HurdleNetV12` adds `cluster (8d)`, `city (6d)`, `state (6d)` embeddings into store context.
  - Auxiliary `traffic` head is supervised directly against TRUE `log1p(transactions) - tx_m28`
    (masked by `tx_valid`), replacing the 8-staple sales proxy!
  - Final-20% step weight averaging (SWA/EMA) cuts neural variance at zero extra training cost.
  - Anniversary-aware recency sampling (`0.25 + 0.75 * 2^(-age/220) + 0.5 * gauss(365k, 18d)`).

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_panel_nn_v12`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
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
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    evaluate_oof_v11,
    load_panel_v11,
    save_model_preds,
)
from src.features_v12 import load_promos_v12
from src.panel_data_v11 import cumulative
from src.panel_data_v12 import StoreHistoryV12
from src.train_diverse_v11 import AdaptiveLevelNet, StructuralCalendarNet

V12_DIR = DATA_PROCESSED_DIR / "v12"


class HurdleNetV12(nn.Module):
    """Upgraded HurdleNet with cluster/city/state embeddings & TRUE transactions traffic head."""

    def __init__(self, hist: StoreHistoryV12, nfeat: int, ncal: int):
        super().__init__()
        f, s = hist.nfam, hist.nstore
        self.nfam = f
        self.register_buffer("family_ids", torch.arange(f, dtype=torch.long))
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
        self.context = nn.Sequential(nn.Linear(ctx_in, 96), nn.SiLU(), nn.Linear(96, 56))
        self.traffic = nn.Linear(56, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 96), nn.SiLU(), nn.Linear(96, 56))
        self.layer = nn.Sequential(
            nn.LayerNorm(56),
            nn.Linear(56, 96),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(96, 56),
        )
        self.family_read = nn.Parameter(torch.zeros(f, 2, 56))
        self.head = nn.Sequential(nn.Linear(57, 56), nn.SiLU(), nn.Linear(56, 2))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(
        self, x: torch.Tensor, cal: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        z = self.skip(x) + self.head(torch.cat((h, traffic[:, None, None].expand(-1, f, 1)), dim=-1))
        z = z + torch.einsum("bfh,fkh->bfk", h, self.family_read)
        return z[:, :, 0], F.softplus(z[:, :, 1]), traffic


def _train_hurdle_v12_one(
    hist: StoreHistoryV12,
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
    model = HurdleNetV12(hist, xg.shape[2], cg.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.7e-3, weight_decay=5.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)

    swa_start = int(steps * 0.80)
    swa_every = 20
    swa_state: dict[str, torch.Tensor] | None = None
    swa_cnt = 0

    model.train()
    for step in range(steps):
        row = torch.randint(0, n_rows, (batch_size,), device=device)
        xb = xg[row].float()
        yb = yg[row]
        vb = vg[row]
        inc = (yb > 0.0).float() * vb
        sale_logit, pos_mag, traffic = model(xb, cg[row], ig[row])
        pred = torch.sigmoid(sale_logit) * pos_mag
        fit = ((pred - yb).square() * vb).sum() / vb.sum().clamp_min(1.0)
        occ = (F.binary_cross_entropy_with_logits(sale_logit, (yb > 0.0).float(), reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
        sale = ((pos_mag - yb).square() * inc).sum() / inc.sum().clamp_min(1.0)
        tx_loss = ((traffic - txy[row]).square() * txv[row]).sum() / txv[row].sum().clamp_min(1.0)
        loss = fit + 0.22 * occ + 0.14 * sale + 0.15 * tx_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

        if step >= swa_start and (step - swa_start) % swa_every == 0:
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        swa_state[k].add_(v.detach())
            swa_cnt += 1

    if swa_state is not None and swa_cnt > 1:
        for k, v in swa_state.items():
            if v.is_floating_point():
                v.div_(float(swa_cnt))
        model.load_state_dict(swa_state)

    model.eval()
    tx, tc, ti = [t.to(device) for t in test_tensors]
    preds = []
    with torch.inference_mode():
        for l in range(0, tx.shape[0], 128):
            occ_l, pos_l, _ = model(tx[l : l + 128].float(), tc[l : l + 128], ti[l : l + 128])
            preds.append((torch.sigmoid(occ_l) * pos_l).clamp(0.0, 18.0))
    out = torch.cat(preds, dim=0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
    del model, swa_state, xg, cg, ig, yg, vg, txy, txv, tx, tc, ti
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_hurdle_v12(
    name: str,
    panel,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    matched: bool,
    seeds: tuple[int, ...],
    steps: int,
    n_samples: int,
    device: torch.device,
) -> dict:
    t0 = time.time()
    print(f"\n================ [{name}] matched={matched} seeds={seeds} steps={steps} SWA=final20% ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        ff = dict(np.load(V12_DIR / f"feats_{fs.name}.npz"))
        hist = StoreHistoryV12(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, ff, matched=matched)
        test_t = hist.horizon_features()
        fpreds = []
        for sd in seeds:
            rng = np.random.default_rng(sd + fs.cutoff)
            tensors = hist.sampled_training_v12(rng, n_samples=n_samples, half_life_days=220.0)
            p = _train_hurdle_v12_one(hist, tensors, test_t, sd, steps, batch_size=80, device=device)
            fpreds.append(p)
            del tensors
            gc.collect()
        p_avg = np.mean(fpreds, axis=0).astype(np.float32)
        del hist, test_t, ff
        gc.collect()

        if fs.index >= 0:
            oof[fs.index] = p_avg
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            r = float(np.sqrt(np.mean((p_avg[op] - yt[op]) ** 2)))
            b = float(np.mean((p_avg - yt)[op]))
            print(f"  {fs.name:4s} open_RMSLE={r:.5f} bias={b:+.4f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p_avg
            print(f"  TEST logmean={p_avg.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=name)
    save_model_preds(name, oof, test, {"family": "panel_nn_v12", "matched": matched, "seeds": list(seeds), "swa": True, "metrics": m}, out_dir=V12_DIR)
    print(f"  Saved {name}.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


def _train_adaptive_cal_v12_fold(
    panel,
    cutoff: int,
    promos_repaired: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    feats_f: dict[str, np.ndarray],
    device: torch.device,
    seeds: tuple[int, ...],
    base_steps: int = 2100,
    steps: int = 2100,
    spacing: int = 21,
) -> np.ndarray:
    start = max(0, cutoff - 1095)
    end = cutoff + HORIZON
    nt = cutoff - start
    raw = panel.raw_sales[start:cutoff]
    valid_np = np.isfinite(raw) & (raw.sum(axis=2, keepdims=True) > 0.0)
    y_np = np.where(valid_np, np.log1p(np.clip(raw, 0.0, None)), 0.0).astype(np.float32)

    dates = panel.dates[start:end]
    md = dates.day.to_numpy(dtype=np.float32)
    dim = dates.days_in_month.to_numpy(dtype=np.float32)
    wp = np.where(md < 16.0, (md - 1.0) / 15.0, (md - 16.0) / np.maximum(dim - 15.0, 1.0)) * 2.0 * np.pi
    an = 2.0 * np.pi * dates.dayofyear.to_numpy(dtype=np.float32) / 365.25
    fourier = [fn(k * b) for b, n in ((wp, 4), (an, 4)) for k in range(1, n + 1) for fn in (np.sin, np.cos)]
    cal_np = np.column_stack([cal_v12[start:end], oil_f[start:end], *fourier]).astype(np.float32)
    hol_np = hol_v12[start:end]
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
    init_l = [y_np[max(0, k - spacing) : min(nt, k + spacing + 1)].sum(0) / np.maximum(valid_np[max(0, k - spacing) : min(nt, k + spacing + 1)].sum(0), 1.0) for k in knots_idx]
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

    # Stage A: StructuralCalendarNet (with enhanced v12 Event/local+-2d/oil calendar!)
    torch.manual_seed(313 + cutoff)
    rng_a = np.random.default_rng(313 + cutoff)
    net = StructuralCalendarNet(init_levels, N_STORES, N_FAMILIES, int(st_type_np.max()) + 1, int(st_state_np.max()) + 1, cal_np.shape[1], hol_np.shape[2], promo_7.shape[-1], wide_np.shape[-1]).to(device)
    opt_a = torch.optim.AdamW([{"params": [p for n, p in net.named_parameters() if n != "levels"], "lr": 2.2e-3, "weight_decay": 4e-3}, {"params": [net.levels], "lr": 0.023, "weight_decay": 0.0}])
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
        loss = ((pred - y_t[db, sb]).square() * vb).sum() / vb.sum().clamp_min(1.0) + net.penalty(pos_t[db].long().clamp(0, net.nknots - 1), sb, 0.16)
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt_a.step()
        sched_a.step()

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
            outs.append(net(ps, dow_t[da], sa, st_type_t[sa], st_state_t[sa], cal_t[da], hol_t[da, sa], promo_t[da, sa], wide_t[da, sa]) - lvl)
    effect = torch.cat(outs, dim=0).reshape(len(dates), N_STORES, N_FAMILIES).cpu().numpy().astype(np.float32)
    del net, opt_a, d_mat, s_mat, idx_a, outs

    # Stage B residual + tx/eb/promo_life features (keep promo features in [-7:-5] by placing new feats earlier!)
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
        gm = r_np[:, ix].sum(axis=1) / np.maximum(valid_np[:, ix].sum(axis=1), 1.0)
        peer_r.append(cumulative(gm, 1))

    pred_tx = feats_f["pred_log_tx"].astype(np.float32)
    tx_dow4 = feats_f["tx_dow4"].astype(np.float32)
    eb_vel = feats_f["eb_vel"].astype(np.float32)
    plife = feats_f["promo_life"].astype(np.float32)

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
        # New causal signals BEFORE the [-7:-5] promo slots expected by AdaptiveLevelNet
        t_abs = np.clip(start + targ, 0, pred_tx.shape[0] - 1)
        o_abs = np.clip(start + orig, 0, eb_vel.shape[0] - 1)
        td4 = tx_dow4[t_abs, st]
        tx_sh_raw = np.where(td4 > 0.5, np.clip(pred_tx[t_abs, st] - td4, -0.5, 0.5), 0.0)
        tx_sh = np.broadcast_to(tx_sh_raw[:, None], m.shape)
        pl_tx = np.broadcast_to(pred_tx[t_abs, st][:, None], m.shape)
        ebv = eb_vel[o_abs, st]
        pl_s = plife[np.clip(start + targ, 0, plife.shape[0] - 1), st]  # (B, 33, 5)
        xs.extend([pl_tx, tx_sh, ebv, pl_s[:, :, 0], pl_s[:, :, 1], pl_s[:, :, 2]])
        pt = p_np[targ, st]
        xs.extend([pt, p_np[targ].mean(axis=1), p_np[np.maximum(targ - 7, 0), st]])
        for offs in ((-3, -2, -1, 0, 1, 2, 3), (-14, -7, 0, 7, 14)):
            ix = np.clip(targ[:, None] + np.array(offs), 0, orig[:, None] + HORIZON - 1)
            xs.append(p_np[ix, st[:, None]].mean(axis=1))
        grp = st_type_np[st]
        ann, wk = np.zeros_like(m), np.zeros_like(m)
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

    t_ev = np.repeat(np.arange(nt, nt + HORIZON, dtype=np.int64), N_STORES)
    s_ev = np.tile(np.arange(N_STORES, dtype=np.int64), HORIZON)
    o_ev = np.full_like(t_ev, nt)
    z_ev = torch.from_numpy(_res_feats(o_ev, t_ev, s_ev)).to(device)
    se_t = torch.from_numpy(s_ev).to(device)
    de_t = torch.from_numpy(dow_np[t_ev]).to(device)
    le_t = torch.from_numpy(((t_ev - o_ev + 1) / float(HORIZON)).astype(np.float32)).to(device)

    seed_preds = []
    mask_160 = day_arr >= 160
    d160, s160 = day_arr[mask_160], store_arr[mask_160]
    w_b = (0.3 + 0.7 * np.exp2((d160 - nt) / 220.0)).astype(np.float64)
    w_b /= w_b.sum()
    n_b = 64000
    for sd in seeds:
        rng_b = np.random.default_rng(sd + cutoff)
        torch.manual_seed(sd + cutoff)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(sd + cutoff)
        ix_b = rng_b.choice(len(d160), size=n_b, replace=True, p=w_b)
        tb, sb = d160[ix_b], s160[ix_b]
        ob = np.maximum(tb - rng_b.integers(0, HORIZON, size=n_b), 40)
        x_buf = np.empty((n_b, N_FAMILIES, z_ev.shape[-1]), dtype=np.float16)
        for l in range(0, n_b, 512):
            sl = slice(l, l + 512)
            x_buf[sl] = np.clip(_res_feats(ob[sl], tb[sl], sb[sl]), -6e4, 6e4).astype(np.float16)
        xg = torch.from_numpy(x_buf).to(device)
        yg = torch.from_numpy(y_np[tb, sb]).to(device)
        vg = torch.from_numpy(valid_np[tb, sb].astype(np.float32)).to(device)
        sg = torch.from_numpy(sb).to(device)
        dg = torch.from_numpy(dow_np[tb]).to(device)
        lg = torch.from_numpy(((tb - ob + 1) / float(HORIZON)).astype(np.float32)).to(device)
        del x_buf

        lvl_net = AdaptiveLevelNet(z_ev.shape[-1], N_FAMILIES, N_STORES).to(device)
        opt_b = torch.optim.AdamW(lvl_net.parameters(), lr=1.5e-3, weight_decay=6e-3)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps, eta_min=9e-5)
        swa_start, swa_every = int(steps * 0.80), 20
        swa_state, swa_cnt = None, 0
        lvl_net.train()
        for step in range(steps):
            ii = torch.randint(0, n_b, (96,), device=device)
            pr = lvl_net(xg[ii].float(), sg[ii], dg[ii], lg[ii])
            vb = vg[ii]
            loss = ((pr - yg[ii]).square() * vb).sum() / vb.sum().clamp_min(1.0)
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(lvl_net.parameters(), 2.0)
            opt_b.step()
            sched_b.step()
            if step >= swa_start and (step - swa_start) % swa_every == 0:
                if swa_state is None:
                    swa_state = {k: v.detach().clone() for k, v in lvl_net.state_dict().items()}
                else:
                    for k, v in lvl_net.state_dict().items():
                        if v.is_floating_point():
                            swa_state[k].add_(v.detach())
                swa_cnt += 1
        if swa_state is not None and swa_cnt > 1:
            for k, v in swa_state.items():
                if v.is_floating_point():
                    v.div_(float(swa_cnt))
            lvl_net.load_state_dict(swa_state)

        lvl_net.eval()
        with torch.inference_mode():
            pred = lvl_net(z_ev, se_t, de_t, le_t)
        seed_preds.append(pred.clamp(0.0, 18.0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32))
        del lvl_net, swa_state, xg, yg, vg, sg, dg, lg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del z_ev, se_t, de_t, le_t, pos_t, dow_t, st_type_t, st_state_t, cal_t, hol_t, promo_t, wide_t, y_t, v_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.mean(seed_preds, axis=0).astype(np.float32)


def run_adaptive_cal_v12(
    panel,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    seeds: tuple[int, ...],
    device: torch.device,
) -> dict:
    t0 = time.time()
    print(f"\n================ [nn_adaptive_cal_v12] seeds={seeds} SWA=final20% ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        ff = dict(np.load(V12_DIR / f"feats_{fs.name}.npz"))
        p = _train_adaptive_cal_v12_fold(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, ff, device, seeds=seeds)
        del ff
        gc.collect()
        if fs.index >= 0:
            oof[fs.index] = p
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean((p[op]-yt[op])**2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p
            print(f"  TEST logmean={p.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)
    m = evaluate_oof_v11(oof, panel, label="nn_adaptive_cal_v12")
    save_model_preds("nn_adaptive_cal_v12", oof, test, {"family": "adaptive_cal_v12", "seeds": list(seeds), "swa": True, "metrics": m}, out_dir=V12_DIR)
    print(f"  Saved nn_adaptive_cal_v12.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="hurdle_matched,hurdle,adaptive")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=95000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    sel = {m.strip() for m in args.models.split(",") if m.strip()}
    print(f"[train_panel_nn_v12] device={device} models={args.models} seeds={args.seeds} samples={args.samples}", flush=True)

    if "hurdle_matched" in sel:
        seeds = tuple(892 + 100 * k for k in range(args.seeds))
        run_hurdle_v12("nn_hurdle_matched_v12", panel, cal_v12, hol_v12, oil_f, matched=True, seeds=seeds, steps=4400, n_samples=args.samples, device=device)
    if "hurdle" in sel:
        seeds = tuple(411 + 100 * k for k in range(args.seeds))
        run_hurdle_v12("nn_hurdle_store_v12", panel, cal_v12, hol_v12, oil_f, matched=False, seeds=seeds, steps=4400, n_samples=args.samples, device=device)
    if "adaptive" in sel:
        n_a = max(2, min(args.seeds, 3))
        seeds = tuple(919 + 100 * k for k in range(n_a))
        run_adaptive_cal_v12(panel, cal_v12, hol_v12, oil_f, seeds=seeds, device=device)


if __name__ == "__main__":
    main()
