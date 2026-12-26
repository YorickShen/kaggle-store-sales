"""Step 2b (v15): Upgraded Core Panel HurdleNets + Discrete-Count Distributional HurdleNet.

Models (all trained on `StoreHistoryV15` with 15 new strictly-causal v14 features, 4 seeds,
final-25% SWA, zero val-fold ES leakage, per-fold `.npy` checkpoints):
  1. `nn_hurdle_matched_v15`: `HurdleNetV13` architecture on `StoreHistoryV15(matched=True)`
  2. `nn_hurdle_store_v15`: `HurdleNetV13` architecture on `StoreHistoryV15(matched=False)`
  3. `nn_count_hurdle_v15`: Discrete-Count + Continuous-Tail Distributional Head (`K=6` buckets):
       - b=0: y == 0 (z = 0)
       - b=1: 0 < y <= 1.5 (z_1 = log1p(1.0) + 0.30 * tanh(d1))
       - b=2: 1.5 < y <= 2.5 (z_2 = log1p(2.0))
       - b=3: 2.5 < y <= 3.5 (z_3 = log1p(3.0))
       - b=4: 3.5 < y <= 4.5 (z_4 = log1p(4.0))
       - b=5: y > 4.5 (z_5 = log1p(4.5) + softplus(tail_raw))
       z_hat = sum_{k=1..5} p_k * z_k
     Loss = MSE(z_hat, z_true) + 0.06 * CE(logits, b_true) + 0.14 * tx_aux_loss.
     Directly targets the 11 low-count discrete families (69% MSE) & promo==0 (76% MSE)!

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_panel_nn_v15 --models matched,store,count
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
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
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.features_v12 import load_promos_v12
from src.panel_data_v15 import StoreHistoryV15
from src.train_panel_nn_v13 import HurdleNetV13, _swa_apply, _swa_update

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V15_DIR = DATA_PROCESSED_DIR / "v15"

# Fixed bucket anchors in log1p space for b=1..4; b=5 uses log1p(4.5) + softplus(tail)
LOG_B2 = float(np.log1p(2.0))
LOG_B3 = float(np.log1p(3.0))
LOG_B4 = float(np.log1p(4.0))
LOG_B1_HI = float(np.log1p(1.5))
LOG_B5_BASE = float(np.log1p(4.5))


class CountHurdleNetV15(nn.Module):
    """Joint-panel discrete-count (0,1,2,3,4,>=5) + continuous tail distributional network."""

    def __init__(self, hist: StoreHistoryV15, nfeat: int, ncal: int):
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
        self.context = nn.Sequential(nn.Linear(ctx_in, 104), nn.LayerNorm(104), nn.SiLU(), nn.Linear(104, 64))
        self.traffic = nn.Linear(64, 1)
        self.local = nn.Sequential(nn.Linear(nfeat + 22, 104), nn.LayerNorm(104), nn.SiLU(), nn.Linear(104, 64))
        self.layer = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 104),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(104, 64),
        )
        # Output 8 dims: 6 bucket logits (0..5) + fine offset for b=1 + tail raw for b=5
        self.family_read = nn.Parameter(torch.zeros(f, 8, 64))
        self.head = nn.Sequential(nn.Linear(65, 64), nn.SiLU(), nn.Linear(64, 8))
        self.skip = nn.Linear(nfeat, 8)
        with torch.no_grad():
            self.skip.weight.zero_()
            self.skip.bias.zero_()
            self.skip.weight[7, 0] = 1.0  # anchor tail on mu

    def forward(
        self, x: torch.Tensor, cal: torch.Tensor, ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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

        logits = z[:, :, :6]
        probs = torch.softmax(logits, dim=-1)
        z1 = LOG_B1_HI * torch.sigmoid(z[:, :, 6])
        z5 = LOG_B5_BASE + F.softplus(z[:, :, 7] - LOG_B5_BASE)
        pred = (
            probs[:, :, 1] * z1
            + probs[:, :, 2] * LOG_B2
            + probs[:, :, 3] * LOG_B3
            + probs[:, :, 4] * LOG_B4
            + probs[:, :, 5] * z5
        )
        return pred, logits, z5, traffic


def _train_one_seed(
    kind: str,
    hist: StoreHistoryV15,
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
    if kind == "count":
        model: nn.Module = CountHurdleNetV15(hist, xg.shape[2], cg.shape[1]).to(device)
    else:
        model = HurdleNetV13(hist, xg.shape[2], cg.shape[1]).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1.7e-3, weight_decay=5.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.0e-4)

    swa_start = int(steps * 0.75)
    swa_every = 20
    swa_state, swa_cnt = None, 0

    # Precompute log thresholds for discrete buckets on raw sales
    t_b1 = float(np.log1p(1.5))
    t_b2 = float(np.log1p(2.5))
    t_b3 = float(np.log1p(3.5))
    t_b4 = float(np.log1p(4.5))

    model.train()
    for step in range(steps):
        row = torch.randint(0, n_rows, (batch_size,), device=device)
        xb = xg[row].float()
        yb = yg[row]
        vb = vg[row]
        opt.zero_grad(set_to_none=True)

        if kind == "count":
            pred, logits, z5, traffic = model(xb, cg[row], ig[row])
            fit = ((pred - yb).square() * vb).sum() / vb.sum().clamp_min(1.0)
            # Discrete bucket target in {0,1,2,3,4,5}
            bt = (
                (yb > 0.0).long()
                + (yb > t_b1).long()
                + (yb > t_b2).long()
                + (yb > t_b3).long()
                + (yb > t_b4).long()
            )
            ce = (F.cross_entropy(logits.reshape(-1, 6), bt.reshape(-1), reduction="none").reshape_as(vb) * vb).sum() / vb.sum().clamp_min(1.0)
            tail_m = (bt == 5).float() * vb
            tail_l = ((z5 - yb).square() * tail_m).sum() / tail_m.sum().clamp_min(1.0)
            tx_l = ((traffic - txy[row]).square() * txv[row]).sum() / txv[row].sum().clamp_min(1.0)
            loss = fit + 0.06 * ce + 0.10 * tail_l + 0.15 * tx_l
        else:
            inc = (yb > 0.0).float() * vb
            sale_logit, pos_mag, traffic = model(xb, cg[row], ig[row])
            pred = torch.sigmoid(sale_logit) * pos_mag
            fit = ((pred - yb).square() * vb).sum() / vb.sum().clamp_min(1.0)
            occ = (F.binary_cross_entropy_with_logits(sale_logit, (yb > 0.0).float(), reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
            sale = ((pos_mag - yb).square() * inc).sum() / inc.sum().clamp_min(1.0)
            tx_l = ((traffic - txy[row]).square() * txv[row]).sum() / txv[row].sum().clamp_min(1.0)
            loss = fit + 0.22 * occ + 0.14 * sale + 0.15 * tx_l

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
            if kind == "count":
                p, _, _, _ = model(tx[l : l + 128].float(), tc[l : l + 128], ti[l : l + 128])
                preds.append(p.clamp(0.0, 18.0))
            else:
                occ_l, pos_l, _ = model(tx[l : l + 128].float(), tc[l : l + 128], ti[l : l + 128])
                preds.append((torch.sigmoid(occ_l) * pos_l).clamp(0.0, 18.0))
    out = torch.cat(preds, dim=0).cpu().numpy().reshape(HORIZON, N_STORES, N_FAMILIES).astype(np.float32)
    del model, swa_state, xg, cg, ig, yg, vg, txy, txv, tx, tc, ti
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_model_v15(
    key: str,
    name: str,
    matched: bool,
    panel,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    seeds: tuple[int, ...],
    steps: int,
    n_samples: int,
    device: torch.device,
) -> None:
    t0 = time.time()
    print(f"\n================ [{name}] kind={key} matched={matched} seeds={seeds} steps={steps} ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        ckpt = V15_DIR / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            p_avg = np.load(ckpt)
            print(f"  {fs.name:4s} loaded ckpt", flush=True)
        else:
            promos_f = load_promos_v12(panel, fs.name)
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
            hist = StoreHistoryV15(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, f13, f14, matched=matched)
            test_t = hist.horizon_features()
            fpreds = []
            for sd in seeds:
                rng = np.random.default_rng(sd + fs.cutoff)
                tensors = hist.sampled_training_v13(rng, n_samples=n_samples, half_life_days=220.0)
                fpreds.append(_train_one_seed(key, hist, tensors, test_t, sd, steps, batch_size=80, device=device))
                del tensors
                gc.collect()
            p_avg = np.mean(fpreds, axis=0).astype(np.float32)
            np.save(ckpt, p_avg)
            del hist, test_t, f13, f14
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
    y_log, _, _ = get_fold_ground_truth(panel)
    e_new = (oof[:4] - y_log[:4]).ravel()
    e_ref = (np.load(V13_DIR / "nn_hurdle_matched_v13.npz")["oof"][:4] - y_log[:4]).ravel()
    print(f"  corr({name}, nn_hurdle_matched_v13) = {np.corrcoef(e_new, e_ref)[0, 1]:.4f}")
    save_model_preds(name, oof, test, {"family": f"panel_nn_v15_{key}", "matched": matched, "seeds": list(seeds), "metrics": m}, out_dir=V15_DIR)
    for p in V15_DIR.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"  Saved {name}.npz in {(time.time()-t0)/60:.2f} min.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="matched,store,count")
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--n-samples", type=int, default=95000)
    args = parser.parse_args()

    V15_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]

    sel = {x.strip() for x in args.models.split(",") if x.strip()}
    specs = (
        ("matched", "nn_hurdle_matched_v15", True, (42, 137, 271, 509)),
        ("store", "nn_hurdle_store_v15", False, (42, 137, 271, 509)),
        ("count", "nn_count_hurdle_v15", True, (42, 137, 271, 509)),
    )
    for key, name, matched, seeds in specs:
        if key in sel:
            run_model_v15(key, name, matched, panel, cal_v12, hol_v12, oil_f, seeds, args.steps, args.n_samples, device)


if __name__ == "__main__":
    main()
