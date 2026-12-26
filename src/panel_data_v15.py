"""Step 2a (v15): Origin-exact `StoreHistoryV15` extending V13 with all 15 v14 causal features.

Adds:
  - Per-series `x`:
      * `cond_promo_v14` (4): `[mp_180 - mu, mnp_180 - mu, pfrac_180, plift_eb]` strictly at `origin`
      * `promo_back_v14` (2): `[prev3 / 3.0, days_since_last / 60.0]` (backward-looking, zero right-boundary shift)
      * `dow_ewma` (2): `[ew70 - mu, ew88 - mu]` origin-exact strictly `< origin`
  - Store-level `ctx`:
      * `payday_clock_tx_te` (1): strictly causal store x payday-clock x weekend tx residual

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.panel_data_v15` for zero-leakage self-test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import DATA_PROCESSED_DIR, HORIZON, PanelV11, load_panel_v11
from src.features_v12 import load_promos_v12
from src.panel_data_v13 import StoreHistoryV13

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"


class StoreHistoryV15(StoreHistoryV13):
    """StoreHistoryV13 + 15 strictly causal v14 features (`cond_promo`, `promo_lead`, `dow_ewma`, `payday_clock_tx_te`)."""

    def __init__(
        self,
        panel: PanelV11,
        cutoff: int,
        promos_repaired: np.ndarray,
        cal_v12: np.ndarray,
        hol_v12: np.ndarray,
        oil_f: np.ndarray,
        feats_13: dict[str, np.ndarray],
        feats_14: dict[str, np.ndarray],
        matched: bool = False,
        include_hurdle_feats: bool = True,
        horizon: int = HORIZON,
    ) -> None:
        super().__init__(
            panel, cutoff, promos_repaired, cal_v12, hol_v12, oil_f, feats_13,
            matched=matched, include_hurdle_feats=include_hurdle_feats, horizon=horizon,
        )
        self.payday_clock_tx_te = feats_14["payday_clock_tx_te"].astype(np.float32)
        self.promo_lead_v14 = feats_14["promo_lead_v14"].astype(np.float32)
        self.cond_promo_v14 = feats_14["cond_promo_v14"].astype(np.float32)
        self.dow_ewma = feats_14["dow_ewma"].astype(np.float32)

    def features(
        self,
        origin: np.ndarray,
        target: np.ndarray,
        store: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x13, ctx13, ids = super().features(origin, target, store)
        mu = x13[:, :, 0]
        t_p = np.clip(target, 0, self.promo_lead_v14.shape[0] - 1)
        o_e = np.clip(origin, 0, self.cond_promo_v14.shape[0] - 1)
        t_obs = np.clip(target - 7 * (1 + np.maximum(target - origin, 0) // 7), 0, self.dow_ewma.shape[0] - 1)

        cp = self.cond_promo_v14[o_e, store].copy()
        cp[:, :, 0] -= mu
        cp[:, :, 1] -= mu

        pl_prev3 = (self.promo_lead_v14[t_p, store, :, 5] / 3.0)[..., None]
        pl_dsl = (self.promo_lead_v14[t_p, store, :, 7] / 60.0)[..., None]
        pl = np.concatenate([pl_prev3, pl_dsl], axis=-1)

        de = self.dow_ewma[t_obs, store].copy()
        de[:, :, 0] -= mu
        de[:, :, 1] -= mu

        x = np.concatenate([x13, cp, pl, de], axis=-1).astype(np.float32)
        pte = self.payday_clock_tx_te[t_p, store][:, None].astype(np.float32)
        ctx = np.concatenate([ctx13, pte], axis=1).astype(np.float32)
        return x, ctx, ids


def _self_test() -> None:
    import copy

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]
    f13 = dict(np.load(V13_DIR / "feats_TEST.npz"))
    f14 = dict(np.load(V14_DIR / "feats_TEST.npz"))
    promos = load_promos_v12(panel, "TEST")

    cut = 1688
    h_clean = StoreHistoryV15(panel, cut, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
    o = np.array([cut, cut - 30], dtype=np.int64)
    t = np.array([cut + 15, cut - 16], dtype=np.int64)
    s = np.array([0, 12], dtype=np.int64)
    xc, cc, ic = h_clean.features(o, t, s)

    mut = copy.copy(panel)
    mut.raw_sales = panel.raw_sales.copy()
    mut.log_sales = panel.log_sales.copy()
    mut.raw_tx = panel.raw_tx.copy()
    mut.raw_sales[cut:] = 1e6
    mut.log_sales[cut:] = np.log1p(1e6)
    mut.raw_tx[cut:] = 1e6
    h_mut = StoreHistoryV15(mut, cut, promos, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
    xm, cm, im = h_mut.features(o, t, s)

    dx = float(np.max(np.abs(xc - xm)))
    dc = float(np.max(np.abs(cc - cm)))
    assert dx == 0.0 and dc == 0.0, f"LEAKAGE: dx={dx}, dc={dc}"
    assert np.isfinite(xc).all() and np.isfinite(cc).all()
    print(f"[panel_data_v15] Zero-leakage self-test PASSED: x={xc.shape}, ctx={cc.shape}, ids={ic.shape}, dx={dx}, dc={dc}")


if __name__ == "__main__":
    _self_test()
