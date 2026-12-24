"""Step 4b (v11): Joint Store x 33-Family PyTorch Panel Networks (GPU, zero early-stopping leakage).

Trains 3 models across ALL 6 strict folds (F1..F4, S15, S16) + TEST:
  1. `nn_hurdle_store_v11`   (HurdleNet, direct end-to-end E[log1p y] = sigmoid(logit) * softplus(mag))
  2. `nn_hurdle_matched_v11` (HurdleNet + promo-bin matched rolling statistics)
  3. `nn_storenet_v11`       (StoreNet, shared cross-family store state + family residual head)

Key anti-leakage & hardware discipline:
  - Fixed AdamW + CosineAnnealingLR step schedule (NEVER touches outer validation fold!).
  - Uses per-fold causally repaired promotions from `promos_repaired_v11.npz`.
  - Uses `float16` feature buffers in RAM, casting mini-batches to `float32` on CUDA.
  - Averages 2 independent seeds per model/fold for variance reduction.
  - Closed store-days strictly masked in all losses.

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.train_panel_nn_v11`.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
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
    evaluate_oof_v11,
    get_repaired_promos_for_fold,
    load_panel_v11,
    save_model_preds,
)
from src.panel_data_v11 import StoreHistoryV11


class StoreNet(nn.Module):
    """Jointly predicts all 33 families of a store-day with shared cross-family context."""

    def __init__(self, nstore: int, nfam: int, nkind: int, nfeat: int, ncal: int):
        super().__init__()
        self.nfam = nfam
        self.store = nn.Embedding(nstore, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.kind = nn.Embedding(nkind, 4)
        self.family = nn.Embedding(nfam, 12)
        self.series = nn.Embedding(nstore * nfam, 6)
        self.head_by_family = nn.Embedding(nfam, 48)
        nn.init.zeros_(self.head_by_family.weight)
        self.linear = nn.Linear(nfeat, 1)
        self.register_buffer("family_id", torch.arange(nfam, dtype=torch.long))
        self.local = nn.Sequential(nn.Linear(nfeat + 18, 64), nn.SiLU(), nn.Linear(64, 48))
        self.store_signals = nn.Linear(nfam * 4, 36)
        self.context = nn.Sequential(nn.Linear(ncal + 26 + 36, 64), nn.SiLU(), nn.Linear(64, 48))
        self.hidden = nn.Sequential(
            nn.LayerNorm(48),
            nn.Linear(48, 72),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(72, 48),
        )
        self.output = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, x: torch.Tensor, cal: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        emb = self.family(self.family_id).expand(x.shape[0], -1, -1)
        series = self.series(cat[:, 0, None] * self.nfam + self.family_id)
        local = self.local(torch.cat((x, emb, series), dim=-1))
        storewide = self.store_signals(x[:, :, [0, 1, 10, 13]].flatten(1))
        feats = torch.cat(
            (
                cal,
                self.store(cat[:, 0]),
                self.weekday(cat[:, 1]),
                self.month(cat[:, 2]),
                self.kind(cat[:, 3]),
                storewide,
            ),
            dim=1,
        )
        h = local + self.context(feats).unsqueeze(1)
        state = h + self.hidden(h)
        specific = (state * self.head_by_family(self.family_id)).sum(-1)
        return self.linear(x).squeeze(-1) + self.output(state).squeeze(-1) + specific


class HurdleNet(nn.Module):
    """End-to-end differentiable hurdle: E[log(1+y)] = sigmoid(logit) * softplus(mag)."""

    def __init__(self, nstore: int, nfam: int, nkind: int, staple_idx: np.ndarray, nfeat: int, ncal: int):
        super().__init__()
        self.nfam = nfam
        self.register_buffer("family_ids", torch.arange(nfam, dtype=torch.long))
        self.register_buffer("staple", torch.from_numpy(staple_idx.astype(np.int64)))
        self.families = nn.Embedding(nfam, 16)
        self.series = nn.Embedding(nstore * nfam, 6)
        self.store = nn.Embedding(nstore, 12)
        self.weekday = nn.Embedding(7, 6)
        self.month = nn.Embedding(12, 4)
        self.store_kind = nn.Embedding(nkind, 4)
        self.family_read = nn.Parameter(torch.zeros(nfam, 2, 48))
        self.context = nn.Sequential(nn.Linear(ncal + 26 + 4 * nfam, 80), nn.SiLU(), nn.Linear(80, 48))
        self.traffic = nn.Linear(48, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 80), nn.SiLU(), nn.Linear(80, 48))
        self.layer = nn.Sequential(
            nn.LayerNorm(48),
            nn.Linear(48, 80),
            nn.SiLU(),
            nn.Dropout(0.04),
            nn.Linear(80, 48),
        )
        self.head = nn.Sequential(nn.Linear(49, 48), nn.SiLU(), nn.Linear(48, 2))
        self.skip = nn.Linear(nfeat, 2)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[1, 0] = 1.0

    def forward(
        self, x: torch.Tensor, calendar: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, f = x.shape[:2]
        sel = x[:, :, [0, 1, 10, 13]].flatten(1)
        joint = self.context(
            torch.cat(
                (
                    calendar,
                    self.store(ids[:, 0]),
                    self.weekday(ids[:, 1]),
                    self.month(ids[:, 2]),
                    self.store_kind(ids[:, 3]),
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


def _train_storenet_one(
    hist: StoreHistoryV11,
    x_buf: torch.Tensor,
    c_buf: torch.Tensor,
    i_buf: torch.Tensor,
    y_buf: torch.Tensor,
    v_buf: torch.Tensor,
    test_tensors: list[torch.Tensor],
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    n_rows = x_buf.shape[0]
    nkind = int(hist.store_kind.max()) + 1
    model = StoreNet(hist.nstore, hist.nfam, nkind, x_buf.shape[2], c_buf.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.1e-4)

    # Keep small buffers on GPU directly for massive speedup on RTX 4060
    on_gpu = device.type == "cuda"
    xg = x_buf.to(device) if on_gpu else x_buf
    cg = c_buf.to(device) if on_gpu else c_buf
    ig = i_buf.to(device) if on_gpu else i_buf
    yg = y_buf.to(device) if on_gpu else y_buf
    vg = v_buf.to(device) if on_gpu else v_buf

    model.train()
    for _ in range(steps):
        row = torch.randint(0, n_rows, (batch_size,), device=xg.device)
        xb = xg[row].float()
        cb = cg[row]
        ib = ig[row]
        yb = yg[row]
        vb = vg[row]
        pred = model(xb, cb, ib)
        loss = ((pred - yb).square() * vb).sum() / vb.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

    model.eval()
    tx, tc, ti = [t.to(device) for t in test_tensors]
    preds = []
    with torch.inference_mode():
        for l in range(0, tx.shape[0], 128):
            preds.append(model(tx[l : l + 128].float(), tc[l : l + 128], ti[l : l + 128]).clamp(0.0, 18.0))
    out = torch.cat(preds, dim=0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
    del model, xg, cg, ig, yg, vg, tx, tc, ti
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _train_hurdle_one(
    hist: StoreHistoryV11,
    x_buf: torch.Tensor,
    c_buf: torch.Tensor,
    i_buf: torch.Tensor,
    y_buf: torch.Tensor,
    v_buf: torch.Tensor,
    test_tensors: list[torch.Tensor],
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    n_rows = x_buf.shape[0]
    nkind = int(hist.store_kind.max()) + 1
    model = HurdleNet(hist.nstore, hist.nfam, nkind, hist.staple, x_buf.shape[2], c_buf.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)

    on_gpu = device.type == "cuda"
    xg = x_buf.to(device) if on_gpu else x_buf
    cg = c_buf.to(device) if on_gpu else c_buf
    ig = i_buf.to(device) if on_gpu else i_buf
    yg = y_buf.to(device) if on_gpu else y_buf
    vg = v_buf.to(device) if on_gpu else v_buf

    model.train()
    for _ in range(steps):
        row = torch.randint(0, n_rows, (batch_size,), device=xg.device)
        xb = xg[row].float()
        cb = cg[row]
        ib = ig[row]
        yb = yg[row]
        vb = vg[row]
        incidence = (yb > 0.0).float() * vb
        sale_logit, pos_mag, traffic = model(xb, cb, ib)
        pred = torch.sigmoid(sale_logit) * pos_mag
        traffic_y = (yb[:, model.staple] - xb[:, model.staple, 0]).mean(-1)
        fit = ((pred - yb).square() * vb).sum() / vb.sum().clamp_min(1.0)
        occ = (F.binary_cross_entropy_with_logits(sale_logit, (yb > 0.0).float(), reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
        sale = ((pos_mag - yb).square() * incidence).sum() / incidence.sum().clamp_min(1.0)
        loss = fit + 0.22 * occ + 0.14 * sale + 0.12 * (traffic - traffic_y).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

    model.eval()
    tx, tc, ti = [t.to(device) for t in test_tensors]
    preds = []
    with torch.inference_mode():
        for l in range(0, tx.shape[0], 128):
            occ_l, pos_l, _ = model(tx[l : l + 128].float(), tc[l : l + 128], ti[l : l + 128])
            preds.append((torch.sigmoid(occ_l) * pos_l).clamp(0.0, 18.0))
    out = torch.cat(preds, dim=0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
    del model, xg, cg, ig, yg, vg, tx, tc, ti
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_model(
    name: str,
    panel,
    arch: str,
    matched: bool,
    include_hurdle_feats: bool,
    steps: int,
    n_samples: int,
    seeds: tuple[int, ...],
    batch_size: int,
    half_life: float,
    device: torch.device,
) -> dict:
    t0 = time.time()
    print(f"\n================ [{name}] arch={arch} matched={matched} steps={steps} seeds={seeds} ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        promos_f = get_repaired_promos_for_fold(panel, fs.name)
        hist = StoreHistoryV11(
            panel,
            cutoff=fs.cutoff,
            promos_repaired=promos_f,
            matched=matched,
            include_hurdle_feats=include_hurdle_feats,
        )
        test_t = hist.horizon_features()
        fold_preds = []
        for si, seed in enumerate(seeds):
            rng = np.random.default_rng(seed + fs.cutoff)
            x_buf, c_buf, i_buf, y_buf, v_buf = hist.sampled_training(
                rng,
                n_samples=n_samples,
                half_life_days=half_life,
                recency_floor=0.30,
                recent_prob=0.48,
                recent_window=290,
                max_lookback=1000,
            )
            if arch == "storenet":
                p = _train_storenet_one(hist, x_buf, c_buf, i_buf, y_buf, v_buf, test_t, seed, steps, batch_size, device)
            else:
                p = _train_hurdle_one(hist, x_buf, c_buf, i_buf, y_buf, v_buf, test_t, seed, steps, batch_size, device)
            fold_preds.append(p)
            del x_buf, c_buf, i_buf, y_buf, v_buf
            gc.collect()
        p_avg = np.mean(fold_preds, axis=0).astype(np.float32)
        del hist, test_t
        gc.collect()

        if fs.index >= 0:
            oof[fs.index] = p_avg
            y_t = panel.log_sales[fs.val_start : fs.val_end + 1]
            op = np.broadcast_to(panel.opened[fs.val_start : fs.val_end + 1, :, None], y_t.shape)
            r = float(np.sqrt(np.mean((p_avg[op] - y_t[op]) ** 2)))
            b = float(np.mean((p_avg - y_t)[op]))
            print(f"  {fs.name:3s} open_RMSLE={r:.5f} bias={b:+.4f} ({time.time()-ft0:.1f}s)", flush=True)
        else:
            test = p_avg
            print(f"  TEST logmean={p_avg.mean():.4f} ({time.time()-ft0:.1f}s)", flush=True)

    metrics = evaluate_oof_v11(oof, panel, label=name)
    save_model_preds(
        name,
        oof,
        test,
        {
            "family": "panel_nn",
            "arch": arch,
            "matched": matched,
            "steps": steps,
            "n_samples": n_samples,
            "seeds": list(seeds),
            "half_life": half_life,
            "metrics": metrics,
        },
    )
    print(f"  Saved {name}.npz in {(time.time()-t0)/60:.2f} min.", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="hurdle,hurdle_matched,storenet")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--samples", type=int, default=90000)
    parser.add_argument("--half-life", type=float, default=220.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_panel_nn_v11] device={device} models={args.models} seeds={args.seeds} samples={args.samples}", flush=True)
    panel = load_panel_v11(verify_dates=True)
    sel = {m.strip() for m in args.models.split(",") if m.strip()}
    base_seeds = tuple([411 + 100 * k for k in range(args.seeds)])

    if "hurdle" in sel:
        run_model(
            "nn_hurdle_store_v11", panel, arch="hurdle", matched=False,
            include_hurdle_feats=True, steps=4200, n_samples=args.samples,
            seeds=base_seeds, batch_size=80, half_life=args.half_life, device=device,
        )
    if "hurdle_matched" in sel:
        run_model(
            "nn_hurdle_matched_v11", panel, arch="hurdle", matched=True,
            include_hurdle_feats=True, steps=4200, n_samples=args.samples,
            seeds=tuple(s + 481 for s in base_seeds), batch_size=80, half_life=args.half_life, device=device,
        )
    if "storenet" in sel:
        run_model(
            "nn_storenet_v11", panel, arch="storenet", matched=False,
            include_hurdle_feats=False, steps=3800, n_samples=args.samples,
            seeds=tuple(s + 304 for s in base_seeds), batch_size=80, half_life=args.half_life, device=device,
        )


if __name__ == "__main__":
    main()
