"""Step 3 (v13): Port orthogonal v10 architectures & SCHOOL specialist into strict 6-fold v13.

Split CLI so each mode runs in its native Conda environment:
  - `--mode nn`     (`bupt_dl` env)     : `nn_dlinear_v13` + `nn_spline_v13`
  - `--mode school` (`store-sales` env) : `school_spec_v13` (4 specialist sub-models: LGB/XGB x Dir/ResHurdle)

Strict leak-free guarantees:
  - Zero outer-fold early-stopping leakage (fixed schedules + SWA for NNs; inner 16d holdout ES -> 1.05x refit for SCHOOL).
  - Per-fold causally repaired `promos_v12.npz`.
  - Exact per-year Sierra school start dates, drops raw `time_idx`.
  - All saved under `data/processed/v13/` in `log1p(sales)` space.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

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

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"


# ===========================================================================
# Mode 1: Orthogonal v10 Neural Models (`nn_dlinear_v13`, `nn_spline_v13`)
# ===========================================================================

def _run_nn_mode() -> None:
    import torch
    import torch.nn.functional as F
    from src.train_neural_v10 import DampedLinearCalendarSpline, MultiHorizonDLinearMixer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_v10_ported_v13 --mode nn] device={device}", flush=True)
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    ex_all = np.concatenate([cal_v12, oil_f], axis=1).astype(np.float32)  # (1704, 26)
    store_meta = np.stack(
        [
            pd.Categorical(panel.store_meta["type"]).codes,
            pd.Categorical(panel.store_meta["state"]).codes,
            pd.Categorical(panel.store_meta["city"]).codes,
            pd.Categorical(panel.store_meta["cluster"]).codes,
        ],
        axis=1,
    ).astype(np.int64)
    n_meta = [int(store_meta[:, j].max() + 1) for j in range(4)]

    # --- 1. nn_dlinear_v13 (fixed epochs=16, CosineAnnealingLR + final-25% SWA, 3 seeds) ---
    t0 = time.time()
    print("\n================ [nn_dlinear_v13] 3 seeds, epochs=16, SWA=final25% ================", flush=True)
    oof_dl = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test_dl = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    hist_len = 56
    seeds_dl = (42, 2024, 2026)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        tr_end = fs.train_end
        promos_f = load_promos_v12(panel, fs.name)
        plog = np.log1p(np.clip(promos_f, 0.0, None)).astype(np.float32)
        p_df = pd.DataFrame(plog.reshape(len(plog), -1))
        pma7 = p_df.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(plog.shape)
        pma28 = p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(plog.shape)
        pd1 = np.zeros_like(plog)
        pd1[1:] = plog[1:] - plog[:-1]
        psum = plog.sum(axis=2) / 50.0
        pfam = plog.mean(axis=1)

        raw_sales = panel.raw_sales.copy()
        vs = panel.opened.copy()
        raw_tx = panel.raw_tx.copy()
        tx_pres = panel.tx_present.copy()
        raw_sales[tr_end + 1 :] = 0.0
        vs[tr_end + 1 :] = False
        raw_tx[tr_end + 1 :] = 0.0
        tx_pres[tr_end + 1 :] = False

        z_all = np.where(vs[:, :, None], np.log1p(np.clip(raw_sales, 0.0, None)), 0.0).astype(np.float32)
        pos_all = ((raw_sales > 0.0) & vs[:, :, None]).astype(np.float32)
        tx_v = (vs & tx_pres & (raw_tx > 0.0)).astype(np.float32)
        tx_l = np.where(tx_v > 0.0, np.log1p(np.clip(raw_tx, 0.0, None)), 0.0).astype(np.float32)
        tx_obs = tx_l[: tr_end + 1][tx_v[: tr_end + 1] > 0.0]
        tx_mu = float(tx_obs.mean()) if len(tx_obs) else 0.0
        tx_sd = max(float(tx_obs.std()) if len(tx_obs) else 1.0, 1e-3)
        tx_l = np.where(tx_v > 0.0, (tx_l - tx_mu) / tx_sd, 0.0).astype(np.float32)

        # Causal standardization of exog
        ex_tr = ex_all[: tr_end + 1]
        ex_mu = ex_tr.mean(axis=0)
        ex_sd = np.maximum(ex_tr.std(axis=0), 1e-4)
        ex_s = np.clip((ex_all - ex_mu) / ex_sd, -8.0, 8.0).astype(np.float32)

        # Safe origin list (strictly o + 16 <= tr_end)
        last_tr_o = tr_end - HORIZON
        lo_min = hist_len + 10
        parts = [
            np.arange(max(lo_min, tr_end - 755), max(lo_min, tr_end - 705), 3, dtype=np.int32),
            np.arange(max(lo_min, tr_end - 390), max(lo_min, tr_end - 340), 2, dtype=np.int32),
            np.arange(max(lo_min, tr_end - 730), max(lo_min, tr_end - 120), 10, dtype=np.int32),
            np.arange(max(lo_min, tr_end - 120), last_tr_o + 1, 2, dtype=np.int32),
        ]
        tr_origins = np.unique(np.concatenate([p for p in parts if len(p) > 0]))
        tr_origins = tr_origins[(tr_origins >= lo_min) & (tr_origins <= last_tr_o) & (~panel.is_quake_acute[tr_origins])]

        o_l, s_l, f_l = [], [], []
        for o in tr_origins:
            if panel.is_quake_acute[o + 1 : o + 1 + HORIZON].any():
                continue
            ok_s = np.where((o >= panel.first_open_idx) & vs[o + 1 : o + 1 + HORIZON].any(axis=0))[0]
            if len(ok_s) == 0:
                continue
            o_l.append(np.full(len(ok_s) * N_FAMILIES, o, dtype=np.int32))
            s_l.append(np.repeat(ok_s.astype(np.int32), N_FAMILIES))
            f_l.append(np.tile(np.arange(N_FAMILIES, dtype=np.int32), len(ok_s)))
        all_o = torch.tensor(np.concatenate(o_l), device=device, dtype=torch.long)
        all_s = torch.tensor(np.concatenate(s_l), device=device, dtype=torch.long)
        all_f = torch.tensor(np.concatenate(f_l), device=device, dtype=torch.long)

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
        ex_g = torch.tensor(ex_s, device=device)
        hol_g = torch.tensor(hol_v12, device=device)
        sierra_g = torch.tensor(panel.is_sierra, device=device)
        meta_g = torch.tensor(store_meta, device=device, dtype=torch.long)

        h_offs = torch.arange(-hist_len + 1, 1, device=device, dtype=torch.long)
        f_offs = torch.arange(1, HORIZON + 1, device=device, dtype=torch.long)
        h_frac = torch.arange(1, HORIZON + 1, device=device, dtype=torch.float32) / float(HORIZON)

        def gather(bo, bs, bf):
            ht = bo[:, None] + h_offs[None, :]
            ft = bo[:, None] + f_offs[None, :]
            bs_h = bs[:, None].expand(-1, hist_len)
            bf_h = bf[:, None].expand(-1, hist_len)
            bs_f = bs[:, None].expand(-1, HORIZON)
            bf_f = bf[:, None].expand(-1, HORIZON)
            xh = torch.stack([z_g[ht, bs_h, bf_h], plog_g[ht, bs_h, bf_h], tx_g[ht, bs_h], vs_g[ht, bs_h]], dim=-1)
            hf_b = h_frac[None, :, None].expand(len(bo), -1, 1)
            sb_f = sierra_g[bs_f].unsqueeze(-1)
            xf = torch.cat(
                [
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
                ],
                dim=-1,
            )
            return xh, xf, ft, bs_f, bf_f

        bs_ev = torch.repeat_interleave(torch.arange(N_STORES, device=device), N_FAMILIES)
        bf_ev = torch.tile(torch.arange(N_FAMILIES, device=device), (N_STORES,))
        bo_ev = torch.full((N_STORES * N_FAMILIES,), tr_end, device=device, dtype=torch.long)
        with torch.no_grad():
            xh_ev, xf_ev, _, _, _ = gather(bo_ev, bs_ev, bf_ev)

        n_tr = len(all_o)
        bsz = 4096
        epochs = 16
        swa_ep_start = 12  # final 25% of epochs
        seed_preds = []
        for seed in seeds_dl:
            torch.manual_seed(seed + tr_end)
            torch.cuda.manual_seed_all(seed + tr_end)
            m = MultiHorizonDLinearMixer(hist_len, xh_ev.shape[-1], xf_ev.shape[-1], N_STORES, N_FAMILIES, n_meta).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=2.5e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            swa_state, swa_cnt = None, 0
            for ep in range(epochs):
                m.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, bsz):
                    idx = perm[i : i + bsz]
                    bo, bs, bf = all_o[idx], all_s[idx], all_f[idx]
                    xh, xf, ft, bsf, bff = gather(bo, bs, bf)
                    yt = z_g[ft, bsf, bff]
                    yp = pos_g[ft, bsf, bff]
                    vm = vs_g[ft, bsf]
                    age = (tr_end - bo).float().clamp(min=0.0)
                    ann = torch.pow(0.5, age / 260.0)
                    for k in (1, 2):
                        ann = ann + 0.6 * torch.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)
                    bw = ann.unsqueeze(1) * vm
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
                if ep >= swa_ep_start:
                    if swa_state is None:
                        swa_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    else:
                        for k, v in m.state_dict().items():
                            if v.is_floating_point():
                                swa_state[k].add_(v.detach())
                    swa_cnt += 1
            if swa_state is not None and swa_cnt > 1:
                for k, v in swa_state.items():
                    if v.is_floating_point():
                        v.div_(float(swa_cnt))
                m.load_state_dict(swa_state)
            m.eval()
            with torch.inference_mode():
                zd_e, lp_e, zm_e = m(xh_ev, xf_ev, bs_ev, bf_ev, meta_g[bs_ev])
                ze = (0.60 * zd_e.clamp(min=0.0) + 0.40 * (torch.sigmoid(lp_e) * zm_e.clamp(min=0.0))).clamp(0.0, 18.0)
                seed_preds.append(ze.view(N_STORES, N_FAMILIES, HORIZON).permute(2, 0, 1).cpu().numpy().astype(np.float32))
            del m, opt, sched, swa_state
        p_avg = np.mean(seed_preds, axis=0).astype(np.float32)
        del z_g, pos_g, vs_g, tx_g, plog_g, pma7_g, pma28_g, pd1_g, psum_g, pfam_g, ex_g, hol_g, all_o, all_s, all_f
        torch.cuda.empty_cache()
        gc.collect()

        if fs.index >= 0:
            oof_dl[fs.index] = p_avg
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean((p_avg[op]-yt[op])**2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test_dl = p_avg
            print(f"  TEST logmean={p_avg.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)

    m_dl = evaluate_oof_v11(oof_dl, panel, label="nn_dlinear_v13")
    save_model_preds("nn_dlinear_v13", oof_dl, test_dl, {"family": "dlinear_v13", "seeds": list(seeds_dl), "epochs": 16, "swa": True, "metrics": m_dl}, out_dir=V13_DIR)
    print(f"  Saved nn_dlinear_v13.npz in {(time.time()-t0)/60:.2f} min.", flush=True)

    # --- 2. nn_spline_v13 (4 seeds, epochs=22 + final-20% SWA, anniversary weights) ---
    t0 = time.time()
    print("\n================ [nn_spline_v13] 4 seeds, epochs=22, SWA=final20% ================", flush=True)
    oof_sp = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test_sp = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    seeds_sp = (42, 2024, 2026, 777)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        tr_end = fs.train_end
        promos_f = load_promos_v12(panel, fs.name)
        plog = np.log1p(np.clip(promos_f, 0.0, None)).astype(np.float32)
        p_df = pd.DataFrame(plog.reshape(len(plog), -1))
        pma7 = p_df.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(plog.shape)
        pma28 = p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(plog.shape)
        pd1 = np.zeros_like(plog)
        pd1[1:] = plog[1:] - plog[:-1]
        psum = plog.sum(axis=2) / 50.0
        pfam = plog.mean(axis=1)
        bts_day = cal_v12[:, 15]  # sierra_bts

        ex_tr = ex_all[: tr_end + 1]
        ex_mu = ex_tr.mean(axis=0)
        ex_sd = np.maximum(ex_tr.std(axis=0), 1e-4)
        ex_s = np.clip((ex_all - ex_mu) / ex_sd, -8.0, 8.0).astype(np.float32)

        start_t = max(0, tr_end - 820)
        span = max(float(tr_end - start_t), 21.0)
        n_knots = max(3, int(round(span / 21.0)) + 1)

        t_range = np.arange(start_t, tr_end + 1, dtype=np.int32)
        mask_ts = panel.opened[t_range] & (~panel.is_quake_acute[t_range][:, None]) & (t_range[:, None] >= panel.first_open_idx[None, :])
        tp, sp = np.where(mask_ts)
        t_abs = t_range[tp]
        tr_t = np.repeat(t_abs, N_FAMILIES)
        tr_s = np.repeat(sp.astype(np.int64), N_FAMILIES)
        tr_f = np.tile(np.arange(N_FAMILIES, dtype=np.int64), len(t_abs))
        tr_y = np.log1p(panel.raw_sales[tr_t, tr_s, tr_f])
        age = np.maximum(tr_end - tr_t, 0).astype(np.float32)
        tr_w = np.power(0.5, age / 280.0)
        for k in (1, 2):
            tr_w += 0.6 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)

        ex_g = torch.tensor(ex_s, device=device)
        hol_g = torch.tensor(hol_v12, device=device)
        plog_g = torch.tensor(plog, device=device)
        phas_g = torch.tensor((promos_f > 0).astype(np.float32), device=device)
        pma7_g = torch.tensor(pma7, device=device)
        pma28_g = torch.tensor(pma28, device=device)
        pd1_g = torch.tensor(pd1, device=device)
        psum_g = torch.tensor(psum, device=device)
        pfam_g = torch.tensor(pfam, device=device)
        fopen_g = torch.tensor(panel.first_open_idx, device=device, dtype=torch.float32)
        sierra_g = torch.tensor(panel.is_sierra, device=device)
        bts_g = torch.tensor(bts_day, device=device)

        tr_t_g = torch.tensor(tr_t, device=device, dtype=torch.long)
        tr_s_g = torch.tensor(tr_s, device=device, dtype=torch.long)
        tr_f_g = torch.tensor(tr_f, device=device, dtype=torch.long)
        tr_y_g = torch.tensor(tr_y, device=device)
        tr_w_g = torch.tensor(tr_w, device=device)

        ev_t = np.arange(fs.val_start, fs.val_end + 1, dtype=np.int64)
        bs_ev = torch.repeat_interleave(torch.arange(N_STORES, device=device), N_FAMILIES)
        bf_ev = torch.tile(torch.arange(N_FAMILIES, device=device), (N_STORES,))

        def _pf(bt, bs, bf):
            dopen = (bt.float() - fopen_g[bs]).clamp(min=0.0) / 365.0
            sb = sierra_g[bs]
            sbp = sb * bts_g[bt] * plog_g[bt, bs, bf]
            return torch.stack(
                [
                    plog_g[bt, bs, bf], phas_g[bt, bs, bf], pma7_g[bt, bs, bf],
                    pma28_g[bt, bs, bf], pd1_g[bt, bs, bf], psum_g[bt, bs], pfam_g[bt, bf],
                    dopen, sb, sbp,
                ],
                dim=-1,
            )

        n_tr = len(tr_t)
        epochs = 22
        swa_ep_start = 17  # final ~20%+
        bsz = 32768
        seed_preds = []
        for seed in seeds_sp:
            torch.manual_seed(seed + tr_end)
            torch.cuda.manual_seed_all(seed + tr_end)
            m = DampedLinearCalendarSpline(
                N_STORES * N_FAMILIES, N_STORES, N_FAMILIES, ex_s.shape[1], hol_v12.shape[2],
                float(start_t), float(tr_end), n_knots, 10,
            ).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
            swa_state, swa_cnt = None, 0
            for ep in range(epochs):
                m.train()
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
                if ep >= swa_ep_start:
                    if swa_state is None:
                        swa_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
                    else:
                        for k, v in m.state_dict().items():
                            if v.is_floating_point():
                                swa_state[k].add_(v.detach())
                    swa_cnt += 1
            if swa_state is not None and swa_cnt > 1:
                for k, v in swa_state.items():
                    if v.is_floating_point():
                        v.div_(float(swa_cnt))
                m.load_state_dict(swa_state)
            m.eval()
            out = np.zeros((len(ev_t), N_STORES, N_FAMILIES), dtype=np.float32)
            with torch.inference_mode():
                for k, tv in enumerate(ev_t):
                    bt = torch.full_like(bs_ev, int(tv))
                    out[k] = m(bt, bs_ev, bf_ev, bt % 7, ex_g[bt], hol_g[bt, bs_ev], _pf(bt, bs_ev, bf_ev)).clamp(0.0, 18.0).view(N_STORES, N_FAMILIES).cpu().numpy()
            seed_preds.append(out)
            del m, opt, sched, swa_state
        p_avg = np.mean(seed_preds, axis=0).astype(np.float32)
        del ex_g, hol_g, plog_g, phas_g, pma7_g, pma28_g, pd1_g, psum_g, pfam_g, tr_t_g, tr_s_g, tr_f_g, tr_y_g, tr_w_g
        torch.cuda.empty_cache()
        gc.collect()

        if fs.index >= 0:
            oof_sp[fs.index] = p_avg
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"  {fs.name:4s} open_RMSLE={float(np.sqrt(np.mean((p_avg[op]-yt[op])**2))):.5f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test_sp = p_avg
            print(f"  TEST logmean={p_avg.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)

    m_sp = evaluate_oof_v11(oof_sp, panel, label="nn_spline_v13")
    save_model_preds("nn_spline_v13", oof_sp, test_sp, {"family": "spline_v13", "seeds": list(seeds_sp), "epochs": 22, "swa": True, "metrics": m_sp}, out_dir=V13_DIR)
    print(f"  Saved nn_spline_v13.npz in {(time.time()-t0)/60:.2f} min.", flush=True)


# ===========================================================================
# Mode 2: Dedicated 6-Fold SCHOOL AND OFFICE SUPPLIES Specialist (`school_spec_v13`)
# ===========================================================================

def _run_school_mode() -> None:
    import lightgbm as lgb
    import xgboost as xgb
    from src.data_utils import load_raw_tables
    from src.panel_features_v3 import CausalPanelEngineV3
    from src.train_gbdt_v11 import (
        apply_promos_to_engine,
        compute_v11_intermittent_arrays,
        patch_exact_sierra_dates,
    )

    t0 = time.time()
    V13_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)

    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    orig_num, orig_cat = eng.get_feature_names()
    time_idx_pos = orig_num.index("time_idx")
    tx_dow4_col = orig_num.index("tx_dow4")
    # Adjust tx_dow4 index after removing time_idx
    tx_dow4_after_drop = tx_dow4_col - (1 if time_idx_pos < tx_dow4_col else 0)
    fam_idx = panel.school_idx
    sierra_mask = panel.is_sierra > 0.5

    def _school_origins(cutoff_idx: int) -> np.ndarray:
        lo_min = 90
        parts = [
            np.arange(max(lo_min, cutoff_idx - 760), max(lo_min, cutoff_idx - 700), 1, dtype=np.int32),
            np.arange(max(lo_min, cutoff_idx - 395), max(lo_min, cutoff_idx - 335), 1, dtype=np.int32),
            np.arange(max(lo_min, cutoff_idx - 730), max(lo_min, cutoff_idx - 120), 8, dtype=np.int32),
            np.arange(max(lo_min, cutoff_idx - 120), cutoff_idx, 1, dtype=np.int32),
        ]
        orig = np.unique(np.concatenate([p for p in parts if len(p) > 0]))
        return orig[(orig >= lo_min) & (orig < cutoff_idx)]

    def _extract_sch(pref, origins, adi91, ds_nz, last_nz, ff, ref_idx, cutoff_incl, is_training=True):
        pred_3b = ff["pred_log_tx_3b"]
        eb_vel = ff["eb_vel"]
        ets_lvl = ff["ets_level"]
        q50_14 = ff["q50_14"]
        q50_28 = ff["q50_28"]
        q80_28 = ff["q80_28"]
        max_28 = ff["max_28"]
        plife = ff["promo_life"]
        Xp, cp, yp, bpp, tp, hp, sp = [], [], [], [], [], [], []
        for i in range(0, len(origins), 16):
            Xb, cb, yb, mb = eng.extract_origin_horizon_batch(
                pref, origins[i : i + 16], is_training=is_training, cutoff_idx=cutoff_incl if is_training else None
            )
            if len(yb) == 0:
                continue
            mf = mb["family_idx"] == fam_idx
            if not mf.any():
                continue
            Xb = np.delete(Xb[mf], time_idx_pos, axis=1)
            o_i = mb["origin_idx"][mf]
            t_i = mb["t_idx"][mf]
            s_i = mb["store_idx"][mf]
            f_i = mb["family_idx"][mf]
            h_i = mb["horizon"][mf]
            o_e = np.clip(o_i + 1, 0, eb_vel.shape[0] - 1)
            t_tx = np.clip(t_i, 0, pred_3b.shape[0] - 1)
            t_pl = np.clip(t_i, 0, plife.shape[0] - 1)
            ch = np.where(h_i <= 4, 0, np.where(h_i <= 10, 1, 2))
            td4 = Xb[:, tx_dow4_after_drop]
            pl_tx = pred_3b[t_tx, s_i, ch]
            tx_sh = np.where(td4 > 0.5, np.clip(pl_tx - td4, -0.5, 0.5), 0.0)

            extra = np.column_stack(
                [
                    q50_14[o_e, s_i, f_i].astype(np.float32),
                    q50_28[o_e, s_i, f_i].astype(np.float32),
                    q80_28[o_e, s_i, f_i].astype(np.float32),
                    max_28[o_e, s_i, f_i].astype(np.float32),
                    eb_vel[o_e, s_i, f_i].astype(np.float32),
                    ets_lvl[o_e, s_i, f_i].astype(np.float32),
                    tx_sh.astype(np.float32),
                    np.log1p(adi91[o_e, s_i, f_i]),
                    np.log1p(ds_nz[o_e, s_i, f_i]),
                    last_nz[o_e, s_i, f_i],
                ]
            ).astype(np.float32)
            Xp.append(np.concatenate([Xb, extra, plife[t_pl, s_i, f_i].astype(np.float32), cal_v12[t_i, 18:22], hol_v12[t_i, s_i, 5:11]], axis=1))
            cp.append(cb[mf].astype(np.float32))
            yp.append(yb[mf])
            bpp.append(mb["base_pos_z"][mf])
            tp.append(t_i)
            hp.append(h_i)
            sp.append(s_i)

        X_num = np.concatenate(Xp, axis=0)
        X_cat = np.concatenate(cp, axis=0)
        X_mat = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)
        y = np.concatenate(yp, axis=0).astype(np.float32)
        bpos = np.concatenate(bpp, axis=0).astype(np.float32)
        t_idx = np.concatenate(tp, axis=0)
        age = np.maximum(ref_idx - t_idx, 0).astype(np.float32)
        w = np.power(0.5, age / 240.0)
        for k in (1, 2, 3):
            w += 1.0 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)
        return X_mat, y, w.astype(np.float32), bpos, np.concatenate(hp, axis=0), np.concatenate(sp, axis=0), t_idx, X_num.shape[1]

    sch_names = ["sch_lgb_dir", "sch_lgb_res_hur", "sch_xgb_dir", "sch_xgb_res_hur"]
    oof_sch = np.zeros((len(sch_names), len(FOLDS_V11), HORIZON, N_STORES), dtype=np.float32)
    test_sch = np.zeros((len(sch_names), HORIZON, N_STORES), dtype=np.float32)
    seeds = (42, 2024, 2026)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = load_promos_v12(panel, fs.name)
        apply_promos_to_engine(eng, promos_f)
        pref = eng.build_causal_prefix_tables(mask_after_date=panel.dates[fs.train_end].date())
        adi91, ds_nz, last_nz = compute_v11_intermittent_arrays(eng.raw_sales, pref["valid_store"], fs.cutoff)
        ff = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))

        tr_end = fs.train_end
        inner_origin = tr_end - HORIZON
        o_in_tr = _school_origins(inner_origin)
        X_itr, y_itr, w_itr, bp_itr, _, _, t_itr, n_num = _extract_sch(pref, o_in_tr, adi91, ds_nz, last_nz, ff, inner_origin, inner_origin, True)
        X_ies, y_ies, _, bp_ies, _, _, t_ies, _ = _extract_sch(pref, np.array([inner_origin], dtype=np.int32), adi91, ds_nz, last_nz, ff, tr_end, tr_end, True)
        assert int(t_itr.max()) <= inner_origin and int(t_ies.max()) <= tr_end

        cat_idx = list(range(n_num, X_itr.shape[1]))
        ft = ["q"] * n_num + ["c"] * (X_itr.shape[1] - n_num)
        z_itr = np.log1p(np.clip(y_itr, 0.0, None)).astype(np.float32)
        z_ies = np.log1p(np.clip(y_ies, 0.0, None)).astype(np.float32)
        p_itr = (y_itr > 0.0).astype(np.float32)
        p_ies = (y_ies > 0.0).astype(np.float32)
        mp_itr = y_itr > 0.0
        mp_ies = y_ies > 0.0
        r_itr = (z_itr[mp_itr] - bp_itr[mp_itr]).astype(np.float32)
        r_ies = (z_ies[mp_ies] - bp_ies[mp_ies]).astype(np.float32)

        import lightgbm as lgb
        import xgboost as xgb

        # Inner leak-free ES
        lgb_reg_p = dict(objective="regression", metric="rmse", learning_rate=0.03, num_leaves=31, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0, n_jobs=-1, verbose=-1)
        lgb_clf_p = dict(objective="binary", metric="binary_logloss", learning_rate=0.03, num_leaves=31, min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=8.0, n_jobs=-1, verbose=-1)

        dtr = lgb.Dataset(X_itr, label=z_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
        des = lgb.Dataset(X_ies, label=z_ies, reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
        n_ld = int(np.clip(round((lgb.train(dict(lgb_reg_p, seed=42), dtr, 900, valid_sets=[des], callbacks=[lgb.early_stopping(45, verbose=False)]).best_iteration or 220) * 1.05), 100, 900))
        dtr = lgb.Dataset(X_itr, label=p_itr, weight=w_itr, categorical_feature=cat_idx, free_raw_data=True)
        des = lgb.Dataset(X_ies, label=p_ies, reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
        n_lc = int(np.clip(round((lgb.train(dict(lgb_clf_p, seed=42), dtr, 700, valid_sets=[des], callbacks=[lgb.early_stopping(45, verbose=False)]).best_iteration or 180) * 1.05), 80, 700))
        dtr = lgb.Dataset(X_itr[mp_itr], label=r_itr, weight=w_itr[mp_itr], categorical_feature=cat_idx, free_raw_data=True)
        des = lgb.Dataset(X_ies[mp_ies], label=r_ies, reference=dtr, categorical_feature=cat_idx, free_raw_data=True)
        n_lp = int(np.clip(round((lgb.train(dict(lgb_reg_p, seed=42), dtr, 900, valid_sets=[des], callbacks=[lgb.early_stopping(45, verbose=False)]).best_iteration or 220) * 1.05), 100, 900))

        xgb_reg_p = {"tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "eval_metric": "rmse", "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 2.0, "reg_lambda": 12.0}
        xgb_clf_p = {"tree_method": "hist", "device": "cuda", "objective": "binary:logistic", "eval_metric": "logloss", "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 25, "subsample": 0.8, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 8.0}
        xdtr = xgb.QuantileDMatrix(X_itr, label=z_itr, weight=w_itr, enable_categorical=True, feature_types=ft, max_bin=256)
        xdes = xgb.QuantileDMatrix(X_ies, label=z_ies, ref=xdtr, enable_categorical=True, feature_types=ft)
        n_xd = int(np.clip(round((xgb.train(dict(xgb_reg_p, seed=42), xdtr, 900, evals=[(xdes, "v")], early_stopping_rounds=45, verbose_eval=False).best_iteration + 1) * 1.05), 100, 900))
        xdtr = xgb.QuantileDMatrix(X_itr, label=p_itr, weight=w_itr, enable_categorical=True, feature_types=ft, max_bin=256)
        xdes = xgb.QuantileDMatrix(X_ies, label=p_ies, ref=xdtr, enable_categorical=True, feature_types=ft)
        n_xc = int(np.clip(round((xgb.train(dict(xgb_clf_p, seed=42), xdtr, 700, evals=[(xdes, "v")], early_stopping_rounds=45, verbose_eval=False).best_iteration + 1) * 1.05), 80, 700))
        xdtr = xgb.QuantileDMatrix(X_itr[mp_itr], label=r_itr, weight=w_itr[mp_itr], enable_categorical=True, feature_types=ft, max_bin=256)
        xdes = xgb.QuantileDMatrix(X_ies[mp_ies], label=r_ies, ref=xdtr, enable_categorical=True, feature_types=ft)
        n_xp = int(np.clip(round((xgb.train(dict(xgb_reg_p, seed=42), xdtr, 900, evals=[(xdes, "v")], early_stopping_rounds=45, verbose_eval=False).best_iteration + 1) * 1.05), 100, 900))
        del xdtr, xdes, dtr, des, X_itr, X_ies
        gc.collect()

        # Full refit on 100% <= tr_end (including dense YoY + ALL 15 partial-horizon origins!)
        o_full = _school_origins(tr_end)
        X_tr, y_tr, w_tr, bp_tr, _, _, t_tr, _ = _extract_sch(pref, o_full, adi91, ds_nz, last_nz, ff, tr_end, tr_end, True)
        X_ev, _, _, bp_ev, h_ev, s_ev, t_ev, _ = _extract_sch(pref, np.array([tr_end], dtype=np.int32), adi91, ds_nz, last_nz, ff, tr_end, tr_end, False)
        assert int(t_tr.max()) <= tr_end and int(t_ev.min()) == fs.val_start and int(t_ev.max()) == fs.val_end

        z_tr = np.log1p(np.clip(y_tr, 0.0, None)).astype(np.float32)
        p_tr = (y_tr > 0.0).astype(np.float32)
        mp_tr = y_tr > 0.0
        r_tr = (z_tr[mp_tr] - bp_tr[mp_tr]).astype(np.float32)

        dl_z = lgb.Dataset(X_tr, label=z_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        p_ld = np.mean([np.clip(lgb.train(dict(lgb_reg_p, seed=s), dl_z, n_ld).predict(X_ev), 0.0, 18.0) for s in seeds], axis=0)
        dl_c = lgb.Dataset(X_tr, label=p_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=True)
        p_lc = np.mean([lgb.train(dict(lgb_clf_p, seed=s + 1), dl_c, n_lc).predict(X_ev) for s in seeds], axis=0)
        dl_p = lgb.Dataset(X_tr[mp_tr], label=r_tr, weight=w_tr[mp_tr], categorical_feature=cat_idx, free_raw_data=True)
        p_lp = np.mean([np.clip(bp_ev + lgb.train(dict(lgb_reg_p, seed=s + 2), dl_p, n_lp).predict(X_ev), 0.0, 18.0) for s in seeds], axis=0)
        p_lh = np.clip(p_lc * p_lp, 0.0, 18.0)
        del dl_z, dl_c, dl_p

        dev = xgb.DMatrix(X_ev, enable_categorical=True, feature_types=ft)
        xd_z = xgb.QuantileDMatrix(X_tr, label=z_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
        p_xd = np.mean([np.clip(xgb.train(dict(xgb_reg_p, seed=s), xd_z, n_xd, verbose_eval=False).predict(dev), 0.0, 18.0) for s in seeds], axis=0)
        xd_c = xgb.QuantileDMatrix(X_tr, label=p_tr, weight=w_tr, enable_categorical=True, feature_types=ft, max_bin=256)
        p_xc = np.mean([xgb.train(dict(xgb_clf_p, seed=s + 10), xd_c, n_xc, verbose_eval=False).predict(dev) for s in seeds], axis=0)
        xd_p = xgb.QuantileDMatrix(X_tr[mp_tr], label=r_tr, weight=w_tr[mp_tr], enable_categorical=True, feature_types=ft, max_bin=256)
        p_xp = np.mean([np.clip(bp_ev + xgb.train(dict(xgb_reg_p, seed=s + 20), xd_p, n_xp, verbose_eval=False).predict(dev), 0.0, 18.0) for s in seeds], axis=0)
        p_xh = np.clip(p_xc * p_xp, 0.0, 18.0)
        del dev, xd_z, xd_c, xd_p, X_tr, X_ev, ff
        gc.collect()

        hh = h_ev - 1
        for mi, arr in enumerate((p_ld, p_lh, p_xd, p_xh)):
            grid = np.zeros((HORIZON, N_STORES), dtype=np.float32)
            grid[hh, s_ev] = arr.astype(np.float32)
            if fs.index >= 0:
                oof_sch[mi, fs.index] = grid
            else:
                test_sch[mi] = grid
        print(f"  {fs.name:4s} done ({time.time()-ft0:.1f}s) | rows={len(z_tr):,} | it=({n_ld},{n_lc}/{n_lp},{n_xd},{n_xc}/{n_xp})", flush=True)

    # Diagnostics
    print("\n================ SCHOOL SPECIALIST v13 (STRICT 6-FOLD) ================")
    y_sch = np.stack([panel.log_sales[f.val_start : f.val_end + 1, :, fam_idx] for f in FOLDS_V11], axis=0)
    op_sch = np.stack([panel.opened[f.val_start : f.val_end + 1] & panel.opened[: f.cutoff].any(axis=0)[None, :] for f in FOLDS_V11], axis=0)
    hist_sch = panel.raw_sales[1673:1688, :, fam_idx].mean(axis=0)
    top7 = np.argsort(hist_sch)[-7:]

    summary = {}
    for mi, nm in enumerate(sch_names):
        p = oof_sch[mi]
        r_f4 = float(np.sqrt(np.mean((p[:4] - y_sch[:4]) ** 2)))
        r_s15 = float(np.sqrt(np.mean(((p[4] - y_sch[4])[op_sch[4]]) ** 2)))
        r_s16 = float(np.sqrt(np.mean(((p[5] - y_sch[5])[op_sch[5]]) ** 2)))
        r_seas = float(np.sqrt(np.mean(((p[4:] - y_sch[4:])[op_sch[4:]]) ** 2)))
        b_sierra = float(np.mean(((p[4:] - y_sch[4:])[:, :, sierra_mask])[op_sch[4:][:, :, sierra_mask]]))
        sch7_t = float(np.expm1(test_sch[mi, :, top7]).mean())
        summary[nm] = {"F4_SCH": round(r_f4, 5), "S15": round(r_s15, 5), "S16": round(r_s16, 5), "Seas": round(r_seas, 5), "Seas_Sierra_bias": round(b_sierra, 4), "TEST_SCH7": round(sch7_t, 1)}
        print(f"  {nm:18s}: F4={r_f4:.5f} | S15={r_s15:.5f} S16={r_s16:.5f} Seas={r_seas:.5f} | Seas_Sierra_bias={b_sierra:+.4f} | TEST_SCH7={sch7_t:.1f}")

    out_p = V13_DIR / "school_spec_v13.npz"
    np.savez_compressed(
        out_p,
        oof_models=oof_sch,
        test_models=test_sch,
        model_names=np.array(sch_names),
        meta_json=np.array(json.dumps(summary, indent=2)),
    )
    print(f"Saved {out_p} in {(time.time()-t0)/60:.2f} min.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nn", "school"], required=True)
    args = parser.parse_args()
    V13_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "nn":
        _run_nn_mode()
    else:
        _run_school_mode()


if __name__ == "__main__":
    main()
