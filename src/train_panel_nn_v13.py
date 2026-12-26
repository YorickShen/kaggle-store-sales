"""Step 2b (v13): Upgraded Joint-Panel PyTorch NNs with origin-exact features, LayerNorm, Sierra routing & SWA.

Trains 4 models across ALL 6 strict folds (F1..F4, S15, S16) + TEST, saving to `data/processed/v13/`:
  1. `nn_hurdle_matched_v13` (4 seeds + final-20% SWA, HurdleNetV13 + LayerNorm, matched=True)
  2. `nn_hurdle_store_v13`   (4 seeds + final-20% SWA, HurdleNetV13 + LayerNorm, matched=False)
  3. `nn_adaptive_cal_v13`   (3 seeds + final-20% SWA, origin-exact tx_sh + quantiles + promo_life)
  4. `nn_family_graph_v13`   (2 seeds + final-20% SWA, cross-store attention graph + v13 calendar/tx/quantiles)

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_panel_nn_v13`.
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
from src.panel_data_v13 import StoreHistoryV13
from src.train_diverse_v11 import (
    BASKET_FAMILIES,
    AdaptiveLevelNet,
    FamilyGraph,
    StructuralCalendarNet,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"


class HurdleNetV13(nn.Module):
    """HurdleNetV13: adds LayerNorm inside local branch + centered ctx tx/oil/meta + Sierra in x."""

    def __init__(self, hist: StoreHistoryV13, nfeat: int, ncal: int):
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
        self.context = nn.Sequential(nn.Linear(ctx_in, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 56))
        self.traffic = nn.Linear(56, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 56))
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


def _swa_update(swa_state: dict[str, torch.Tensor] | None, model: nn.Module, swa_cnt: int):
    if swa_state is None:
        return {k: v.detach().clone() for k, v in model.state_dict().items()}, 1
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            swa_state[k].add_(v.detach())
    return swa_state, swa_cnt + 1


def _swa_apply(swa_state: dict[str, torch.Tensor] | None, model: nn.Module, swa_cnt: int) -> None:
    if swa_state is not None and swa_cnt > 1:
        for k, v in swa_state.items():
            if v.is_floating_point():
                v.div_(float(swa_cnt))
        model.load_state_dict(swa_state)


def _train_hurdle_v13_one(
    hist: StoreHistoryV13,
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
    model = HurdleNetV13(hist, xg.shape[2], cg.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.7e-3, weight_decay=5.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)

    swa_start = int(steps * 0.80)
    swa_every = 20
    swa_state, swa_cnt = None, 0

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
            swa_state, swa_cnt = _swa_update(swa_state, model, swa_cnt)

    _swa_apply(swa_state, model, swa_cnt)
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


def run_hurdle_v13(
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
        ff = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        hist = StoreHistoryV13(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, ff, matched=matched)
        test_t = hist.horizon_features()
        fpreds = []
        for sd in seeds:
            rng = np.random.default_rng(sd + fs.cutoff)
            tensors = hist.sampled_training_v13(rng, n_samples=n_samples, half_life_days=220.0)
            p = _train_hurdle_v13_one(hist, tensors, test_t, sd, steps, batch_size=80, device=device)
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
    save_model_preds(
        name, oof, test,
        {"family": "panel_nn_v13", "matched": matched, "seeds": list(seeds), "swa": True, "metrics": m},
        out_dir=V13_DIR,
    )
    print(f"  Saved {name}.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


# ---------------------------------------------------------------------------
# 3. Upgraded AdaptiveLevelNet v13 (origin-exact tx_sh + quantiles + promo_life)
# ---------------------------------------------------------------------------

def _train_adaptive_cal_v13_fold(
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
    init_l = [
        y_np[max(0, k - spacing) : min(nt, k + spacing + 1)].sum(0)
        / np.maximum(valid_np[max(0, k - spacing) : min(nt, k + spacing + 1)].sum(0), 1.0)
        for k in knots_idx
    ]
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

    # Strictly causal tx prefix sums (< cutoff) for origin-exact tx_dow4
    raw_tx_c = panel.raw_tx[:cutoff]
    tx_v_c = panel.opened[:cutoff] & panel.tx_present[:cutoff] & (raw_tx_c > 0.0)
    log_tx_c = np.where(tx_v_c, np.log1p(np.clip(raw_tx_c, 0.0, None)), 0.0).astype(np.float32)
    tx_sum7 = cumulative(log_tx_c, 7)
    tx_cnt7 = cumulative(tx_v_c.astype(np.float32), 7)

    # Stage B residual + origin-exact tx_sh + centered eb_vel + quantiles + promo_life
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

    pred_3b = feats_f["pred_log_tx_3b"].astype(np.float32)
    eb_vel = feats_f["eb_vel"].astype(np.float32)
    q50_28 = feats_f["q50_28"].astype(np.float32)
    q20_28 = feats_f["q20_28"].astype(np.float32)
    q80_28 = feats_f["q80_28"].astype(np.float32)
    plife = feats_f["promo_life"].astype(np.float32)

    def _res_feats(orig: np.ndarray, targ: np.ndarray, st: np.ndarray) -> np.ndarray:
        def rm(e_arr, l):
            lo = np.maximum(e_arr - l, 0)
            return (r_sum[e_arr, st] - r_sum[lo, st]) / np.maximum(v_sum[e_arr, st] - v_sum[lo, st], 1.0)

        def rw(e_arr, l):
            lo = np.maximum(e_arr - l, 0)
            return (raw_sum[e_arr, st] - raw_sum[lo, st]) / np.maximum(v_sum[e_arr, st] - v_sum[lo, st], 1.0)

        m = rm(orig, 35)
        rw28 = rw(orig, 28)
        xs = [m, effect[targ, st], rw28]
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

        # Origin-exact centered v13 signals placed BEFORE the [-7:-5] promo slots!
        t_abs = np.clip(start + targ, 0, pred_3b.shape[0] - 1)
        o_abs = np.clip(start + orig, 0, eb_vel.shape[0] - 1)
        al_abs = np.clip(o_abs + (t_abs - o_abs) % 7, 0, tx_sum7.shape[0] - 1)
        lo_tx = np.maximum(al_abs - 28, al_abs % 7)
        tx_d4 = (tx_sum7[al_abs, st] - tx_sum7[lo_tx, st]) / np.maximum(tx_cnt7[al_abs, st] - tx_cnt7[lo_tx, st], 1.0)
        h_val = t_abs - o_abs + 1
        ch = np.where(h_val <= 4, 0, np.where(h_val <= 10, 1, 2))
        tx_sh_raw = np.where(tx_d4 > 0.5, np.clip(pred_3b[t_abs, st, ch] - tx_d4, -0.5, 0.5), 0.0)
        tx_sh = np.broadcast_to(tx_sh_raw[:, None], m.shape)
        ebv = eb_vel[o_abs, st]
        q_med = q50_28[o_abs, st] - rw28
        q_iqr = q80_28[o_abs, st] - q20_28[o_abs, st]
        pl_s = plife[np.clip(t_abs, 0, plife.shape[0] - 1), st]
        sierra_b = np.broadcast_to(hol_np[targ, st, 12][:, None], m.shape)
        xs.extend([tx_sh, ebv, q_med, q_iqr, pl_s[:, :, 0], pl_s[:, :, 1], pl_s[:, :, 2], sierra_b])

        # Last 7 slots MUST stay identical to AdaptiveLevelNet's [-7:-5] expectation!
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
    for k in (1, 2):
        w_b += 0.5 * np.exp(-0.5 * ((nt - 1 - d160 - 365.0 * k) / 18.0) ** 2)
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
                swa_state, swa_cnt = _swa_update(swa_state, lvl_net, swa_cnt)
        _swa_apply(swa_state, lvl_net, swa_cnt)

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


def run_adaptive_cal_v13(panel, cal_v12, hol_v12, oil_f, seeds: tuple[int, ...], device: torch.device) -> dict:
    t0 = time.time()
    print(f"\n================ [nn_adaptive_cal_v13] seeds={seeds} SWA=final20% ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        ff = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        p = _train_adaptive_cal_v13_fold(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, ff, device, seeds=seeds)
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
    m = evaluate_oof_v11(oof, panel, label="nn_adaptive_cal_v13")
    save_model_preds("nn_adaptive_cal_v13", oof, test, {"family": "adaptive_cal_v13", "seeds": list(seeds), "swa": True, "metrics": m}, out_dir=V13_DIR)
    print(f"  Saved nn_adaptive_cal_v13.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


# ---------------------------------------------------------------------------
# 4. Upgraded FamilyGraph v13 (cross-store attention + cal_v12/hol_v12/oil/eb/q50/tx_sh + SWA)
# ---------------------------------------------------------------------------

class FamilyGraphHistoryV13:
    def __init__(self, panel, cutoff: int, promos_repaired: np.ndarray, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray, feats_f: dict[str, np.ndarray]):
        self.cutoff = int(cutoff)
        self.h = HORIZON
        self.ns, self.nf = N_STORES, N_FAMILIES

        sales = panel.raw_sales[:cutoff]
        opened = panel.opened[:cutoff]
        self.valid = (np.isfinite(sales) & opened[:, :, None]).transpose(0, 2, 1)  # (T, F, S)
        self.unit = np.where(self.valid, np.log1p(np.clip(sales.transpose(0, 2, 1), 0.0, None)), 0.0).astype(np.float32)
        self.promo = np.log1p(np.clip(promos_repaired[: cutoff + self.h], 0.0, None)).transpose(0, 2, 1).astype(np.float32)
        self.chain = self.promo.mean(axis=-1)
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

        # Strictly causal tx prefix sums (< cutoff)
        raw_tx = panel.raw_tx[:cutoff]
        tx_v = opened & panel.tx_present[:cutoff] & (raw_tx > 0.0)
        log_tx = np.where(tx_v, np.log1p(np.clip(raw_tx, 0.0, None)), 0.0).astype(np.float32)
        self.tx_sum7 = cumulative(log_tx, 7)
        self.tx_cnt7 = cumulative(tx_v.astype(np.float32), 7)

        # Precomputed v13 arrays transposed to (T, F, S) where helpful
        self.pred_3b = feats_f["pred_log_tx_3b"].astype(np.float32)
        self.eb_vel = feats_f["eb_vel"].astype(np.float32).transpose(0, 2, 1)
        self.q50_28 = feats_f["q50_28"].astype(np.float32).transpose(0, 2, 1)

        dt = panel.dates[: cutoff + self.h]
        self.dow = dt.dayofweek.to_numpy(dtype=np.int64)
        cyc = (dt.dayofyear.to_numpy()[:, None] - np.arange(0, 365, 10) + 182) % 365 - 182
        self.cal = np.column_stack(
            [cal_v12[: cutoff + self.h], oil_f[: cutoff + self.h], np.exp(-0.5 * (cyc / 10.0) ** 2), np.eye(7)[self.dow], np.eye(31)[dt.day.to_numpy() - 1]]
        ).astype(np.float32)
        self.holiday = hol_v12[: cutoff + self.h]  # (T, S, 13)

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
        # Preserve EXACT indices 0, 1, 4, 5, 8, 9, 16..23 expected by FamilyGraph.forward!
        x = [mu, pos]
        for n in (3, 7, 14, 56, 91, 182, 365):
            x.extend([average("unit", origin, n) - mu, average("pos", origin, n) - pos])
        for n in (2, 4, 8, 13, 26):
            x.extend([average("unit", week, n, 7) - mu, average("pos", week, n, 7) - pos])
        for n in (28, 91):
            pcount = total("promoted", origin, n)
            var = np.maximum(0.0, average("square", origin, n) - average("unit", origin, n) ** 2)
            x.extend([
                np.sqrt(var),
                (total("onpromo", origin, n) + 4.0 * mu) / (pcount + 4.0) - mu,
                pcount / np.maximum(total("observed", origin, n), 1.0),
            ])
        for lag in (364, 728):
            previous = average("unit", origin - lag, 28)
            for width in (7, 21, 49):
                prev = average("unit", target - lag + width // 2 + 1, width)
                x.extend([prev - mu, prev - previous])
        p = self.promo[target, fam]
        b = self.promo[target[:, None], self.basket].transpose(0, 2, 1)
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

        # Append v13 causal signals AFTER original indices (safe for FamilyGraph selector!)
        o_e = np.clip(origin, 0, self.eb_vel.shape[0] - 1)
        ebv = self.eb_vel[o_e, fam]
        q_rel = self.q50_28[o_e, fam] - mu
        al_c = np.clip(week, 0, self.tx_sum7.shape[0] - 1)
        lo_tx = np.maximum(al_c - 28, al_c % 7)
        tx_d4 = (self.tx_sum7[al_c] - self.tx_sum7[lo_tx]) / np.maximum(self.tx_cnt7[al_c] - self.tx_cnt7[lo_tx], 1.0)
        h_v = target - origin + 1
        ch = np.where(h_v <= 4, 0, np.where(h_v <= 10, 1, 2))
        t_clip = np.clip(target, 0, self.pred_3b.shape[0] - 1)
        pl_tx = self.pred_3b[t_clip, :, ch]
        tx_sh = np.where(tx_d4 > 0.5, np.clip(pl_tx - tx_d4, -0.5, 0.5), 0.0).astype(np.float32)
        x.extend([ebv, q_rel, tx_sh])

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


def _train_family_graph_v13_fold(
    panel,
    cutoff: int,
    promos_repaired: np.ndarray,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    feats_f: dict[str, np.ndarray],
    device: torch.device,
    seeds: tuple[int, ...] = (721, 821),
    steps: int = 3800,
    samples: int = 46000,
    batch_size: int = 44,
) -> np.ndarray:
    hist = FamilyGraphHistoryV13(panel, cutoff, promos_repaired, cal_v12, hol_v12, oil_f, feats_f)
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
        xg, cg, fg, yg, vg = xb.to(device), cb.to(device), fb.to(device), yb.to(device), vb.to(device)
        del xb, cb, fb, yb, vb

        model = FamilyGraph(xg.shape[-1], cg.shape[-1], hist.meta, N_FAMILIES).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=8e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)
        swa_start, swa_every = int(steps * 0.80), 20
        swa_state, swa_cnt = None, 0
        n_rows = fg.shape[0]
        model.train()
        for step in range(steps):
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
            if step >= swa_start and (step - swa_start) % swa_every == 0:
                swa_state, swa_cnt = _swa_update(swa_state, model, swa_cnt)
        _swa_apply(swa_state, model, swa_cnt)

        model.eval()
        out_l = []
        with torch.inference_mode():
            for l in range(0, len(day_ev), 64):
                out_l.append(model(ev_xt[l : l + 64], ev_ct[l : l + 64], ev_ft[l : l + 64])[0].clamp(0.0, 18.0))
        pr_np = torch.cat(out_l, dim=0).cpu().numpy().reshape(HORIZON, N_FAMILIES, N_STORES).transpose(0, 2, 1).astype(np.float32)
        preds.append(pr_np)
        del model, swa_state, xg, cg, fg, yg, vg
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del ev_xt, ev_ct, ev_ft, hist
    gc.collect()
    return np.mean(preds, axis=0).astype(np.float32)


def run_family_graph_v13(panel, cal_v12, hol_v12, oil_f, seeds: tuple[int, ...], device: torch.device) -> dict:
    t0 = time.time()
    print(f"\n================ [nn_family_graph_v13] seeds={seeds} SWA=final20% ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        ff = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
        p = _train_family_graph_v13_fold(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, ff, device, seeds=seeds)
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
    m = evaluate_oof_v11(oof, panel, label="nn_family_graph_v13")
    save_model_preds("nn_family_graph_v13", oof, test, {"family": "family_graph_v13", "seeds": list(seeds), "swa": True, "metrics": m}, out_dir=V13_DIR)
    print(f"  Saved nn_family_graph_v13.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="hurdle_matched,hurdle,adaptive,graph")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=95000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    sel = {m.strip() for m in args.models.split(",") if m.strip()}
    print(f"[train_panel_nn_v13] device={device} models={args.models} seeds={args.seeds} samples={args.samples}", flush=True)

    if "hurdle_matched" in sel:
        seeds = tuple(892 + 100 * k for k in range(args.seeds))
        run_hurdle_v13("nn_hurdle_matched_v13", panel, cal_v12, hol_v12, oil_f, matched=True, seeds=seeds, steps=4400, n_samples=args.samples, device=device)
    if "hurdle" in sel:
        seeds = tuple(411 + 100 * k for k in range(args.seeds))
        run_hurdle_v13("nn_hurdle_store_v13", panel, cal_v12, hol_v12, oil_f, matched=False, seeds=seeds, steps=4400, n_samples=args.samples, device=device)
    if "adaptive" in sel:
        n_a = max(2, min(args.seeds, 3))
        seeds = tuple(919 + 100 * k for k in range(n_a))
        run_adaptive_cal_v13(panel, cal_v12, hol_v12, oil_f, seeds=seeds, device=device)
    if "graph" in sel:
        n_g = max(2, min(args.seeds, 2))
        seeds = tuple(721 + 100 * k for k in range(n_g))
        run_family_graph_v13(panel, cal_v12, hol_v12, oil_f, seeds=seeds, device=device)


if __name__ == "__main__":
    main()
