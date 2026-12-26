"""Step 2a (v13): Origin-exact strictly-causal Store x 33-Family PyTorch panel data builder.

Fixes every issue found in v12's `StoreHistoryV12`:
  1. Computes `tx_dow4` dynamically from `self.tx_sum[7]` at `origin + (target - origin) % 7`
     (eliminates intra-training leakage vs 1-D precomputed `tx_dow4[t]`).
  2. Selects horizon-matched channel `b in {0, 1, 2}` from `pred_log_tx_3b` (`h<=4`, `5..10`, `11..16`).
  3. Looks up origin-exact `local_13w_dw` / `local_39w_dw` via
     `dw = where(target >= cutoff, 0, clip((target // 7) - (origin // 7), 0, 3))`.
  4. Removes the 5 uncentered `log_tx` (~7.5) columns from `x`! Moves centered store-level
     traffic features `[(tx_m28-7.5)/1.5, tx_m7-tx_m28, tx_m14-tx_m28, tx_d4-tx_m28, tx_sh]`
     + `oil_f` into `ctx` (which feeds `self.context` -> `self.traffic`).
  5. Appends ONLY centered/bounded per-family features into `x`:
     - `tx_sh_b`, `conv_c = (mu - tx_m28_b) + 4.0`, `l13`, `l39`, `beta_promo`, `eb_vel`, `ets - mu`
     - 7 centered causal rolling quantiles: `q50_14, q50_28, q20_28, q80_28, q50_91, q80_91, max_28` (all `- mu`)
     - Explicit per-family Sierra BTS signals: `sierra_bts_b`, `sierra_days_b` (so `self.local`
       directly learns the `Sierra x SCHOOL` ramp!)
     - `promo_life` (5 channels).

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.panel_data_v13` for double zero-leakage test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import DATA_PROCESSED_DIR, HORIZON, PanelV11, load_panel_v11
from src.panel_data_v11 import StoreHistoryV11, cumulative

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"


class StoreHistoryV13(StoreHistoryV11):
    """Origin-exact Store x 33-Family panel history with centered tx/oil/meta/quantiles/Sierra."""

    def __init__(
        self,
        panel: PanelV11,
        cutoff: int,
        promos_repaired: np.ndarray,
        cal_v12: np.ndarray,
        hol_v12: np.ndarray,
        oil_f: np.ndarray,
        feats_f: dict[str, np.ndarray],
        matched: bool = False,
        include_hurdle_feats: bool = True,
        horizon: int = HORIZON,
    ) -> None:
        super().__init__(
            panel,
            cutoff=cutoff,
            promos_repaired=promos_repaired,
            matched=matched,
            include_hurdle_feats=include_hurdle_feats,
            horizon=horizon,
        )
        self.calendar = cal_v12.astype(np.float32)
        self.holiday = hol_v12.astype(np.float32)
        self.oil_f = oil_f.astype(np.float32)

        self.store_cluster = pd.Categorical(panel.store_meta["cluster"]).codes.copy().astype(np.int64)
        self.store_city = pd.Categorical(panel.store_meta["city"]).codes.copy().astype(np.int64)
        self.store_state = pd.Categorical(panel.store_meta["state"]).codes.copy().astype(np.int64)
        self.n_cluster = int(self.store_cluster.max()) + 1
        self.n_city = int(self.store_city.max()) + 1
        self.n_state = int(self.store_state.max()) + 1

        # Strictly truncated causal transactions arrays (< cutoff)
        raw_tx = panel.raw_tx[: self.cutoff]
        self.tx_valid_arr = panel.opened[: self.cutoff] & panel.tx_present[: self.cutoff] & (raw_tx > 0.0)
        self.log_tx = np.where(self.tx_valid_arr, np.log1p(np.clip(raw_tx, 0.0, None)), 0.0).astype(np.float32)
        self.tx_sum = {d: cumulative(self.log_tx, d) for d in (1, 7)}
        self.tx_cnt = {d: cumulative(self.tx_valid_arr.astype(np.float32), d) for d in (1, 7)}

        # Shared v13 precomputed causal arrays
        self.pred_log_tx_3b = feats_f["pred_log_tx_3b"].astype(np.float32)
        self.eb_vel = feats_f["eb_vel"].astype(np.float32)
        self.ets_level = feats_f["ets_level"].astype(np.float32)
        self.local_13w_dw = feats_f["local_13w_dw"].astype(np.float32)
        self.local_39w_dw = feats_f["local_39w_dw"].astype(np.float32)
        self.beta_promo = feats_f["beta_promo"].astype(np.float32)
        self.promo_life = feats_f["promo_life"].astype(np.float32)
        self.q50_14 = feats_f["q50_14"].astype(np.float32)
        self.q50_28 = feats_f["q50_28"].astype(np.float32)
        self.q20_28 = feats_f["q20_28"].astype(np.float32)
        self.q80_28 = feats_f["q80_28"].astype(np.float32)
        self.q50_91 = feats_f["q50_91"].astype(np.float32)
        self.q80_91 = feats_f["q80_91"].astype(np.float32)
        self.max_28 = feats_f["max_28"].astype(np.float32)

    def features(
        self,
        origin: np.ndarray,
        target: np.ndarray,
        store: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_base, ctx_base, ids_base = super().features(origin, target, store)
        mu = x_base[:, :, 0]
        weekday_end = origin + (target - origin) % 7
        nf = self.nfam
        bs = len(store)

        def _tx_m(end_arr: np.ndarray, w: int, stride: int = 1) -> np.ndarray:
            ec = np.clip(end_arr, 0, self.tx_sum[stride].shape[0] - 1)
            lo = np.maximum(ec - w * stride, ec % stride)
            return (self.tx_sum[stride][ec, store] - self.tx_sum[stride][lo, store]) / np.maximum(
                self.tx_cnt[stride][ec, store] - self.tx_cnt[stride][lo, store], 1.0
            )

        tx_m7 = _tx_m(origin, 7, 1)
        tx_m14 = _tx_m(origin, 14, 1)
        tx_m28 = _tx_m(origin, 28, 1)
        tx_d4 = _tx_m(weekday_end, 4, 7)

        # Horizon-matched channel from pred_log_tx_3b
        h = target - origin + 1
        ch = np.where(h <= 4, 0, np.where(h <= 10, 1, 2))
        t_clip = np.clip(target, 0, self.pred_log_tx_3b.shape[0] - 1)
        pl_tx = self.pred_log_tx_3b[t_clip, store, ch]
        tx_sh = np.where(tx_d4 > 0.5, np.clip(pl_tx - tx_d4, -0.5, 0.5), 0.0).astype(np.float32)

        # Origin-exact local_13w_dw / local_39w_dw
        dw = np.where(target >= self.cutoff, 0, np.clip((target // 7) - (origin // 7), 0, 3))
        l13 = self.local_13w_dw[t_clip, store, :, dw] - mu
        l39 = self.local_39w_dw[t_clip, store, :, dw] - mu

        o_e = np.clip(origin, 0, self.eb_vel.shape[0] - 1)
        bp = self.beta_promo[o_e, store]
        ebv = self.eb_vel[o_e, store]
        ets_rel = self.ets_level[o_e, store] - mu

        # Centered causal quantiles
        q50_14 = self.q50_14[o_e, store] - mu
        q50_28 = self.q50_28[o_e, store] - mu
        q20_28 = self.q20_28[o_e, store] - mu
        q80_28 = self.q80_28[o_e, store] - mu
        q50_91 = self.q50_91[o_e, store] - mu
        q80_91 = self.q80_91[o_e, store] - mu
        max_28 = self.max_28[o_e, store] - mu

        tx_sh_b = np.broadcast_to(tx_sh[:, None], (bs, nf))
        conv_c = np.clip((mu - tx_m28[:, None]) + 4.0, -8.0, 8.0)

        # Explicit per-family Sierra BTS signals (allows self.local + family_emb to learn Sierra x SCHOOL!)
        sierra_bts_b = np.broadcast_to(self.holiday[target, store, 12][:, None], (bs, nf))
        sierra_days_b = np.broadcast_to((self.calendar[target, 14] * self.holiday[target, store, 11])[:, None], (bs, nf))

        pl5 = self.promo_life[np.clip(target, 0, self.promo_life.shape[0] - 1), store]

        extra_sf = np.stack(
            [
                tx_sh_b, conv_c,
                l13, l39, bp, ebv, ets_rel,
                q50_14, q50_28, q20_28, q80_28, q50_91, q80_91, max_28,
                sierra_bts_b, sierra_days_b,
            ],
            axis=-1,
        ).astype(np.float32)

        x = np.concatenate([x_base, extra_sf, pl5], axis=-1).astype(np.float32)

        # Centered store-level traffic features go into ctx (feeding self.context -> self.traffic!)
        tx_ctx = np.column_stack(
            [
                (tx_m28 - 7.5) / 1.5,
                tx_m7 - tx_m28,
                tx_m14 - tx_m28,
                tx_d4 - tx_m28,
                tx_sh,
            ]
        ).astype(np.float32)
        ctx = np.concatenate([ctx_base, tx_ctx, self.oil_f[target]], axis=1).astype(np.float32)
        ids = np.column_stack(
            [
                ids_base,
                self.store_cluster[store],
                self.store_city[store],
                self.store_state[store],
            ]
        ).astype(np.int64)
        return x, ctx, ids

    def sampled_training_v13(
        self,
        rng: np.random.Generator,
        n_samples: int = 95_000,
        half_life_days: float = 220.0,
        recency_floor: float = 0.25,
        recent_prob: float = 0.45,
        recent_window: int = 290,
        max_lookback: int = 1030,
    ) -> list[torch.Tensor]:
        """Anniversary-aware recency sampling returning `[x, cal, ids, y_log, valid, tx_y, tx_v]`."""
        lo_all = max(120, self.cutoff - max_lookback)
        lo_rec = max(lo_all, self.cutoff - recent_window)
        days_grid = np.arange(lo_all, self.cutoff, dtype=np.int64)
        age = (self.cutoff - 1 - days_grid).astype(np.float64)
        w = recency_floor + (1.0 - recency_floor) * np.exp2(-age / half_life_days)
        for k in (1, 2):
            w += 0.5 * np.exp(-0.5 * ((age - 365.0 * k) / 18.0) ** 2)
        p_base = w / w.sum()
        w_rec = np.where(days_grid >= lo_rec, 1.0, 0.0)
        p_rec = w_rec / max(w_rec.sum(), 1.0)
        p_mix = (1.0 - recent_prob) * p_base + recent_prob * p_rec
        p_mix /= p_mix.sum()

        target = rng.choice(days_grid, size=n_samples, replace=True, p=p_mix)
        origin = np.maximum(target - rng.integers(0, self.horizon, size=n_samples), 56)
        store = rng.integers(0, self.nstore, size=n_samples)
        keep = self.opened[target, store]
        target, origin, store = target[keep], origin[keep], store[keep]

        # True transaction shock target: log1p(tx[target, store]) - causal tx_m28[origin, store]
        lo28 = np.maximum(origin - 28, 0)
        tx_m28 = (self.tx_sum[1][origin, store] - self.tx_sum[1][lo28, store]) / np.maximum(
            self.tx_cnt[1][origin, store] - self.tx_cnt[1][lo28, store], 1.0
        )
        tx_y = (self.log_tx[target, store] - tx_m28).astype(np.float32)
        tx_v = self.tx_valid_arr[target, store].astype(np.float32)

        first = self.features(origin[:1], target[:1], store[:1])
        x_buf = np.empty((len(store), *first[0].shape[1:]), dtype=np.float16)
        c_buf = np.empty((len(store), *first[1].shape[1:]), dtype=np.float32)
        i_buf = np.empty((len(store), *first[2].shape[1:]), dtype=np.int64)
        for left in range(0, len(store), 512):
            sl = slice(left, left + 512)
            xb, cb, ib = self.features(origin[sl], target[sl], store[sl])
            x_buf[sl] = np.clip(xb, -6e4, 6e4).astype(np.float16)
            c_buf[sl] = cb
            i_buf[sl] = ib

        return [
            torch.from_numpy(x_buf),
            torch.from_numpy(c_buf),
            torch.from_numpy(i_buf),
            torch.from_numpy(self.log[target, store]),
            torch.from_numpy(self.valid[target, store].astype(np.float32)),
            torch.from_numpy(tx_y),
            torch.from_numpy(tx_v),
        ]


def _self_test() -> None:
    from src.features_v12 import load_promos_v12

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal, hol, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    ff = dict(np.load(V13_DIR / "feats_TEST.npz"))
    pr = load_promos_v12(panel, "TEST")

    # Test A: cutoff counterfactual (cutoff=1688)
    h1 = StoreHistoryV13(panel, 1688, pr, cal, hol, oil_f, ff, matched=True)
    t1 = h1.horizon_features()
    bs, bt = panel.raw_sales.copy(), panel.raw_tx.copy()
    panel.raw_sales[1688:] = 1e6
    panel.log_sales[1688:] = np.log1p(1e6)
    panel.raw_tx[1688:] = 1e6
    h2 = StoreHistoryV13(panel, 1688, pr, cal, hol, oil_f, ff, matched=True)
    t2 = h2.horizon_features()
    panel.raw_sales[:], panel.log_sales[:], panel.raw_tx[:] = bs, np.log1p(bs), bt
    diffs_a = [float((a - b).abs().max()) for a, b in zip(t1, t2)]
    print(f"[panel_data_v13 Test A cutoff=1688] x={tuple(t1[0].shape)} cal={tuple(t1[1].shape)} ids={tuple(t1[2].shape)} diffs={diffs_a}")
    assert all(d == 0.0 for d in diffs_a), f"Leakage Test A: {diffs_a}"

    # Test B: interior origin causality (origin=1658, target=1672)
    orig = np.full(54, 1658, dtype=np.int64)
    targ = np.full(54, 1672, dtype=np.int64)
    st = np.arange(54, dtype=np.int64)
    f1 = h1.features(orig, targ, st)
    panel.raw_sales[1658:] = 1e6
    panel.log_sales[1658:] = np.log1p(1e6)
    panel.raw_tx[1658:] = 1e6
    h3 = StoreHistoryV13(panel, 1688, pr, cal, hol, oil_f, ff, matched=True)
    f2 = h3.features(orig, targ, st)
    panel.raw_sales[:], panel.log_sales[:], panel.raw_tx[:] = bs, np.log1p(bs), bt
    diffs_b = [float(np.max(np.abs(a - b))) for a, b in zip(f1, f2)]
    print(f"[panel_data_v13 Test B interior origin=1658 target=1672] diffs={diffs_b}")
    assert all(d == 0.0 for d in diffs_b), f"Leakage Test B: {diffs_b}"
    assert torch.isfinite(t1[0]).all() and torch.isfinite(t1[1]).all()
    print("panel_data_v13 self-test PASSED.")


if __name__ == "__main__":
    _self_test()
