"""Step 4a (v12): Upgraded strictly causal Store x 33-Family PyTorch panel data builder.

Extends `StoreHistoryV11` with every missing official signal identified in v11 audit:
  1. Causal `transactions.csv` rolling lags (`tx_m7, tx_m14, tx_m28, tx_dow4, tx_mom`),
     historical conversion ratio (`mu28 - tx_m28`), and Stage-1 out-of-sample `pred_log_tx`
     & `pred_tx_shock`.
  2. Causal `oil.csv` (`ma7, ma30, pct14, ratio_ma30`).
  3. Store metadata codes (`store_kind`, `cluster`, `city`, `state`).
  4. Causal `local_13w`, `local_39w`, EB-shrunk `beta_promo`, `eb_vel_7_28`, `ets_level - mu28`.
  5. Promo lifecycle (`run_length`, `just_started`, `post_promo_dip`, `post_promo_dip2`, `rel7`).
  6. Enhanced `cal_v12` (effective shifted payday, Earthquake acute) and `hol_v12` (`Event`,
     local/regional +-1/+-2d spillover, Sierra x BTS).
  7. True `traffic_target = log1p(transactions[target, store]) - tx_m28` (+ `tx_valid` mask)
     for direct multi-task supervision in `HurdleNetV12`.
  8. Anniversary-aware recency sampling (`0.3 + 0.7 * 2^(-age/220) + 0.5 * gauss(365k, 18d)`).

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.panel_data_v12` for zero-leakage self-test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import DATA_PROCESSED_DIR, HORIZON, N_STORES, PanelV11, load_panel_v11
from src.panel_data_v11 import StoreHistoryV11, cumulative

V12_DIR = DATA_PROCESSED_DIR / "v12"


class StoreHistoryV12(StoreHistoryV11):
    """Strictly causal Store x 33-Family panel history with tx, oil, meta, local/EB, & promo_life."""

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
        # Override calendar & holiday with enhanced v12 versions
        self.calendar = cal_v12.astype(np.float32)
        self.holiday = hol_v12.astype(np.float32)
        self.oil_f = oil_f.astype(np.float32)

        # Store metadata codes for richer embeddings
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

        # Shared v12 precomputed causal arrays
        self.pred_log_tx = feats_f["pred_log_tx"].astype(np.float32)
        self.tx_dow4_arr = feats_f["tx_dow4"].astype(np.float32)
        self.eb_vel = feats_f["eb_vel"].astype(np.float32)
        self.ets_level = feats_f["ets_level"].astype(np.float32)
        self.local_13w = feats_f["local_13w"].astype(np.float32)
        self.local_39w = feats_f["local_39w"].astype(np.float32)
        self.beta_promo = feats_f["beta_promo"].astype(np.float32)
        self.promo_life = feats_f["promo_life"].astype(np.float32)

    def features(
        self,
        origin: np.ndarray,
        target: np.ndarray,
        store: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_base, ctx_base, ids_base = super().features(origin, target, store)
        # x_base has shape (B, 33, F0); mu = x_base[:,:,0]
        mu = x_base[:, :, 0]
        weekday_end = origin + (target - origin) % 7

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
        tx_mom = tx_m7 - tx_m28

        t_clip = np.clip(target, 0, self.pred_log_tx.shape[0] - 1)
        o_e = np.clip(origin, 0, self.eb_vel.shape[0] - 1)
        pl_tx = self.pred_log_tx[t_clip, store]
        td4 = self.tx_dow4_arr[t_clip, store]
        tx_sh = np.where(td4 > 0.5, np.clip(pl_tx - td4, -0.5, 0.5), 0.0)

        # Broadcast store-level tx features to (B, 33)
        nf = self.nfam
        tx_m7_b = np.broadcast_to(tx_m7[:, None], (len(store), nf))
        tx_m14_b = np.broadcast_to(tx_m14[:, None], (len(store), nf))
        tx_m28_b = np.broadcast_to(tx_m28[:, None], (len(store), nf))
        tx_d4_b = np.broadcast_to(tx_d4[:, None], (len(store), nf))
        tx_mom_b = np.broadcast_to(tx_mom[:, None], (len(store), nf))
        pl_tx_b = np.broadcast_to(pl_tx[:, None], (len(store), nf))
        tx_sh_b = np.broadcast_to(tx_sh[:, None], (len(store), nf))
        conv = mu - tx_m28_b

        l13 = self.local_13w[t_clip, store] - mu
        l39 = self.local_39w[t_clip, store] - mu
        bp = self.beta_promo[o_e, store]
        ebv = self.eb_vel[o_e, store]
        ets = self.ets_level[o_e, store] - mu
        pl5 = self.promo_life[np.clip(target, 0, self.promo_life.shape[0] - 1), store]  # (B, 33, 5)

        extra_sf = np.stack(
            [
                tx_m7_b, tx_m14_b, tx_m28_b, tx_d4_b, tx_mom_b,
                pl_tx_b, tx_sh_b, conv,
                l13, l39, bp, ebv, ets,
            ],
            axis=-1,
        ).astype(np.float32)

        x = np.concatenate([x_base, extra_sf, pl5], axis=-1).astype(np.float32)
        ctx = np.concatenate([ctx_base, self.oil_f[target]], axis=1).astype(np.float32)
        ids = np.column_stack(
            [
                ids_base,
                self.store_cluster[store],
                self.store_city[store],
                self.store_state[store],
            ]
        ).astype(np.int64)
        return x, ctx, ids

    def sampled_training_v12(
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
    ff = dict(np.load(V12_DIR / "feats_TEST.npz"))
    pr = load_promos_v12(panel, "TEST")

    h1 = StoreHistoryV12(panel, 1688, pr, cal, hol, oil_f, ff, matched=True)
    t1 = h1.horizon_features()
    bs, bt = panel.raw_sales.copy(), panel.raw_tx.copy()
    panel.raw_sales[1688:] = 1e6
    panel.log_sales[1688:] = np.log1p(1e6)
    panel.raw_tx[1688:] = 1e6
    h2 = StoreHistoryV12(panel, 1688, pr, cal, hol, oil_f, ff, matched=True)
    t2 = h2.horizon_features()
    panel.raw_sales[:], panel.log_sales[:], panel.raw_tx[:] = bs, np.log1p(bs), bt
    diffs = [float((a - b).abs().max()) for a, b in zip(t1, t2)]
    print(f"[panel_data_v12 Leakage Check] x={tuple(t1[0].shape)} cal={tuple(t1[1].shape)} ids={tuple(t1[2].shape)} diffs={diffs}")
    assert all(d == 0.0 for d in diffs), f"Leakage: {diffs}"
    assert torch.isfinite(t1[0]).all() and torch.isfinite(t1[1]).all()
    print("panel_data_v12 self-test PASSED.")


if __name__ == "__main__":
    _self_test()
