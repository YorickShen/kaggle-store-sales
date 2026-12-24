"""Step 2 (v11): Causal PyTorch Neural Promotion Schedule Imputer.

For each fold cutoff (F1..F4, S15, S16, TEST):
  1. Detects chain-wide anomalous promotion schedules (`unusual_schedule`: inflated total
     AND abnormally collapsed cross-store variance relative to trailing 8 same-weekdays)
     and isolated single-store missing blanks (`isolated_blanks`).
  2. Trains a compact `SchedulePredictor` strictly on days `< cutoff` (no validation sales used!).
  3. Reconstructs only the flagged `(day, store)` slices in the target horizon `[cutoff, cutoff+15]`.
     Also scans historical days `[56, cutoff-1]` strictly using info `< cutoff` for clean history.

Caches per-fold repaired promotions to `data/processed/v11/promos_repaired_v11.npz`.
Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.promo_imputer_v11`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    HORIZON,
    V11_DIR,
    PanelV11,
    load_panel_v11,
)


def unusual_schedule(counts: np.ndarray, day: int) -> bool:
    """Detect chain-wide corrupted promo day: unusually huge sum AND collapsed cross-store std."""
    if day < 56:
        return False
    ref_idx = day - 7 * np.arange(1, 9)
    reference = counts[ref_idx]  # (8, S, F)
    typical_size = float(np.median(reference.sum(axis=(1, 2))))
    typical_spread = float(np.median(np.log1p(reference).std(axis=1).mean(axis=1)))
    observed = counts[day]
    obs_sum = float(observed.sum())
    obs_spread = float(np.log1p(observed).std(axis=0).mean())
    return bool(typical_size > 0.0 and obs_sum > 1.45 * typical_size and obs_spread < 0.65 * typical_spread)


def isolated_blanks(raw: np.ndarray, day: int, end: int) -> np.ndarray:
    """Detect isolated missing store schedules flanked by active neighboring days."""
    if day < 1 or day + 1 >= end:
        return np.array([], dtype=np.int64)
    active = raw[day - 1 : day + 2].sum(axis=2) > 0.0
    if int((~active[1]).sum()) > 4:
        return np.array([], dtype=np.int64)
    return np.flatnonzero(active[0] & ~active[1] & active[2]).astype(np.int64)


class SchedulePredictor(nn.Module):
    def __init__(self, nfeatures: int, n_stores: int, n_families: int):
        super().__init__()
        self.store = nn.Embedding(n_stores, 6)
        self.family = nn.Embedding(n_families, 8)
        self.weekday = nn.Embedding(7, 4)
        self.net = nn.Sequential(
            nn.Linear(nfeatures + 18, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        store: torch.Tensor,
        family: torch.Tensor,
        weekday: torch.Tensor,
    ) -> torch.Tensor:
        h = torch.cat((x, self.store(store), self.family(family), self.weekday(weekday)), dim=1)
        return self.net(h).squeeze(-1)


class HistoricalSchedules:
    """Strictly uses promotions up to `cutoff + horizon` (no sales labels ever read!)."""

    def __init__(self, promos: np.ndarray, dates: pd.DatetimeIndex, store_meta: pd.DataFrame, cutoff: int, horizon: int = HORIZON):
        self.cutoff = int(cutoff)
        self.h = int(horizon)
        raw = promos[: self.cutoff + self.h].astype(np.float32)
        self.raw = raw
        self.ns, self.nf = raw.shape[1], raw.shape[2]
        self.log = np.log1p(np.clip(raw, 0.0, None)).astype(np.float32)
        self.kind = pd.Categorical(store_meta["type"]).codes.astype(np.int64)
        self.dow = dates[: self.cutoff + self.h].dayofweek.to_numpy(dtype=np.int64)
        uniq_kinds = np.unique(self.kind)
        self.peers = np.stack([self.log[:, self.kind == g].sum(axis=1) for g in uniq_kinds], axis=1)
        self.kind_count = np.bincount(self.kind, minlength=len(uniq_kinds)).astype(np.float32)
        self.chain = self.log.sum(axis=1)
        self.active = raw.sum(axis=2) > 0.0

    def features(
        self,
        t: np.ndarray,
        s: np.ndarray,
        f: np.ndarray,
        end: np.ndarray,
        whole: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lag_cols: list[np.ndarray] = []
        max_len = len(self.log)
        for offset in (-28, -21, -14, -7, 7, 14, -2, -1, 1, 2):
            d = t + offset
            known = (d < end) & (d >= 0)
            dc = np.clip(d, 0, max_len - 1)
            val = np.where(known, self.log[dc, s, f], 0.0).astype(np.float32)
            lag_cols.extend([val, known.astype(np.float32)])
        local = self.log[t, s, f]
        k_s = self.kind[s]
        near = (self.peers[t, k_s, f] - local) / np.maximum(1.0, self.kind_count[k_s] - 1.0)
        chain = (self.chain[t, f] - local) / max(1.0, float(self.ns - 1))
        whole_f = whole.astype(np.float32)
        x = np.column_stack(
            [
                *lag_cols,
                whole_f,
                np.where(whole, 0.0, near).astype(np.float32),
                np.where(whole, 0.0, chain).astype(np.float32),
                ((end - 1 - t) / float(self.h)).astype(np.float32),
                np.sin(2.0 * np.pi * t / 365.25).astype(np.float32),
                np.cos(2.0 * np.pi * t / 365.25).astype(np.float32),
            ]
        ).astype(np.float32)
        return (
            torch.from_numpy(x).to(device),
            torch.as_tensor(s, dtype=torch.long, device=device),
            torch.as_tensor(f, dtype=torch.long, device=device),
            torch.as_tensor(self.dow[t], dtype=torch.long, device=device),
        )

    def train(self, seed: int = 923, steps: int = 1200, device: torch.device | None = None) -> SchedulePredictor:
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        n = 320_000
        lo = max(56, self.cutoff - 600)
        t = rng.integers(lo, self.cutoff, size=n)
        s = rng.integers(0, self.ns, size=n)
        f = rng.integers(0, self.nf, size=n)
        end = np.minimum(self.cutoff, t + self.h - rng.integers(0, self.h, size=n))
        keep = self.active[t, s]
        # Also drop anomalous historical days from targets so imputer learns clean schedules
        bad_days = np.array([unusual_schedule(self.raw, d) for d in range(lo, self.cutoff)], dtype=bool)
        keep &= ~bad_days[t - lo]
        t, s, f, end = t[keep], s[keep], f[keep], end[keep]
        whole = rng.random(len(t)) < 0.5

        x, st, fm, dw = self.features(t, s, f, end, whole, dev)
        y = torch.from_numpy(self.log[t, s, f]).to(dev)

        model = SchedulePredictor(x.shape[1], self.ns, self.nf).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=9e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.5e-4)

        n_rows = y.shape[0]
        model.train()
        for _ in range(steps):
            inds = torch.randint(0, n_rows, (1024,), device=dev)
            pred = model(x[inds], st[inds], fm[inds], dw[inds])
            loss = (pred - y[inds]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        return model.eval()

    def reconstruct(
        self,
        model: SchedulePredictor,
        day: int,
        stores: np.ndarray,
        whole: bool,
        end: int,
        device: torch.device,
    ) -> np.ndarray:
        store = np.repeat(stores, self.nf)
        family = np.tile(np.arange(self.nf), len(stores))
        t = np.full_like(store, day)
        x, st, fm, dw = self.features(
            t, store, family, np.full_like(t, end), np.full(len(t), whole, dtype=bool), device
        )
        with torch.inference_mode():
            log_counts = model(x, st, fm, dw).clamp(0.0, 9.0).cpu().numpy().reshape(len(stores), self.nf)
        return np.rint(np.expm1(log_counts)).astype(np.float32)


def repair_fold_promos(
    panel: PanelV11,
    cutoff: int,
    horizon: int = HORIZON,
    seed: int = 923,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Repair historical (< cutoff) and horizon ([cutoff, cutoff+h)) promos causally.

    Returns (repaired_hist (cutoff, S, F), repaired_horizon (h, S, F), records).
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = panel.promos[: cutoff + horizon].copy()
    hist_jobs: list[tuple[int, np.ndarray, bool]] = []
    horizon_jobs: list[tuple[int, np.ndarray, bool]] = []

    for day in range(56, cutoff + horizon):
        whole = unusual_schedule(raw, day)
        stores = np.arange(raw.shape[1], dtype=np.int64) if whole else isolated_blanks(raw, day, cutoff + horizon)
        if len(stores) > 0:
            if day < cutoff:
                hist_jobs.append((day, stores, whole))
            else:
                horizon_jobs.append((day, stores, whole))

    repaired = raw.copy()
    records: list[dict] = []
    if hist_jobs or horizon_jobs:
        hs = HistoricalSchedules(raw, panel.dates, panel.store_meta, cutoff=cutoff, horizon=horizon)
        model = hs.train(seed=seed, steps=1200, device=dev)
        # Reconstruct historical anomalies using only information up to cutoff
        for day, stores, whole in hist_jobs:
            before_mean = float(repaired[day, stores].mean())
            repaired[day, stores] = hs.reconstruct(model, day, stores, whole, end=cutoff, device=dev)
            after_mean = float(repaired[day, stores].mean())
            records.append(
                {
                    "split": "hist",
                    "date": panel.dates[day].strftime("%Y-%m-%d"),
                    "whole_day": bool(whole),
                    "n_stores": int(len(stores)),
                    "mean_before": round(before_mean, 3),
                    "mean_after": round(after_mean, 3),
                }
            )
        # Reconstruct horizon anomalies using full known promo schedule up to cutoff+horizon
        for day, stores, whole in horizon_jobs:
            before_mean = float(repaired[day, stores].mean())
            repaired[day, stores] = hs.reconstruct(model, day, stores, whole, end=cutoff + horizon, device=dev)
            after_mean = float(repaired[day, stores].mean())
            records.append(
                {
                    "split": "horizon",
                    "date": panel.dates[day].strftime("%Y-%m-%d"),
                    "whole_day": bool(whole),
                    "n_stores": int(len(stores)),
                    "mean_before": round(before_mean, 3),
                    "mean_after": round(after_mean, 3),
                }
            )
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return repaired[:cutoff].astype(np.float32), repaired[cutoff : cutoff + horizon].astype(np.float32), records


def main() -> None:
    t0 = time.time()
    V11_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[promo_imputer_v11] device={dev}")

    out_arrays: dict[str, np.ndarray] = {}
    all_records: dict[str, list[dict]] = {}

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        hist_rep, hor_rep, recs = repair_fold_promos(panel, cutoff=fs.cutoff, horizon=HORIZON, seed=923, device=dev)
        out_arrays[fs.name] = hor_rep
        out_arrays[f"{fs.name}_hist"] = hist_rep
        all_records[fs.name] = recs
        h_recs = [r for r in recs if r["split"] == "horizon"]
        print(
            f"  {fs.name:4s} (cutoff={fs.cutoff}): {len(recs)} total jobs ({len(h_recs)} horizon) in {time.time()-ft0:.1f}s"
        )
        for r in h_recs:
            print(
                f"      HORIZON {r['date']} whole={r['whole_day']} n_stores={r['n_stores']} "
                f"mean: {r['mean_before']:.2f} -> {r['mean_after']:.2f}"
            )

    # Verification: TEST Aug 16..31 check
    raw_test = panel.promos[1688:1704]
    rep_test = out_arrays["TEST"]
    print("\n[TEST Promo Repair Check Aug 16..31]")
    for k in range(16):
        d = panel.dates[1688 + k].strftime("%Y-%m-%d")
        rm = float(raw_test[k].mean())
        pm = float(rep_test[k].mean())
        if abs(rm - pm) > 1e-4 or k in (0, 14, 15):
            print(f"  {d}: raw={rm:.3f} -> repaired={pm:.3f}")

    # Counterfactual zero-leakage check: mutating raw_sales[cutoff:] MUST NOT change promos at all
    raw_sales_backup = panel.raw_sales.copy()
    panel.raw_sales[1688:] = 1e6
    _, hor_check, _ = repair_fold_promos(panel, cutoff=1688, horizon=HORIZON, seed=923, device=dev)
    panel.raw_sales[:] = raw_sales_backup
    max_diff = float(np.max(np.abs(hor_check - rep_test)))
    print(f"\n[Leakage Check] mutating raw_sales[1688:]=1e6 -> max_diff={max_diff:.6f}")
    assert max_diff == 0.0, f"Leakage detected: max_diff={max_diff}"

    out_path = V11_DIR / "promos_repaired_v11.npz"
    np.savez_compressed(out_path, **out_arrays)
    rec_path = V11_DIR / "promos_repaired_v11_records.json"
    rec_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"Saved {out_path} and {rec_path} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
