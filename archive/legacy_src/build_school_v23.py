"""Build saturated two-regime SCHOOL specialist pack (`data/processed/v23/school_spec_v23.npz`).

Postmortem fix for `v22` Public LB regression (`0.36769` vs `v20 0.36679`):
  - `v22`'s `PromoLaw` fit unbounded linear `p + p*scale + p*sierra`, causing exponential
    blowups on `2017-08-16` when all Sierra Megamaxis hit `p=14` (`St47=1218..1800`).
  - Empirical 2017-08-01..15 data shows `log1p(sales)` saturates strictly at `p >= 12`
    (`p=12: 6.042`, `p=13: 6.019`).
  - Here we keep `v22`'s verified isolated `p == 0` checkpoints (`cat`, `lgb`, `tabm`)
    unchanged, and replace ONLY `p > 0` with a strictly causal `< cutoff` concave
    saturated `PromoLaw` (`p_cap = min(p, 12.0)`, `log1p(p_cap)`, NO unbounded `p*sc`
    or `p*sie` linear interactions, `reg_l = 20.0`).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.build_school_v23 --self-test --build
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_STORES,
    PanelV11,
    get_fold_ground_truth,
    load_panel_v11,
)
from src.features_v12 import load_promos_v12
from src.open_prob_v19 import predict_open_probability
from src.train_school_v22 import (
    _causal_prefix_context,
    _encode_store_meta,
    _eval_school,
    _peer_agg,
)

V13_DIR = DATA_PROCESSED_DIR / "v13"
V22_DIR = DATA_PROCESSED_DIR / "v22"
V23_DIR = DATA_PROCESSED_DIR / "v23"


def predict_saturated_promo_law(
    ctx: dict[str, np.ndarray],
    sm: dict[str, np.ndarray],
    p_cap: float = 12.0,
    hl_fit: float = 55.0,
    hl_eb: float = 21.0,
    eb_k: float = 4.0,
    reg_l: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal `< cutoff` saturated `PromoLaw` predictor for `(16, 54)`.

    Eliminates unbounded `p * scale` / `p * sierra` extrapolation above `p_cap=12.0`.
    Returns `(pred_p (16, 54), pred_0 (16, 54))`.
    """
    o = int(ctx["cutoff"])
    fa = int(ctx["first_active_day"])
    pr = ctx["pr"]
    yh = ctx["y_hist"]
    oh = ctx["op_clean"]

    # Store scale across all 33 families strictly `< o`
    lo90 = max(0, o - 90)
    st_sc = (ctx["cs_tot"][o] - ctx["cs_tot"][lo90]) / np.maximum(ctx["cs_op"][o] - ctx["cs_op"][lo90], 1.0)
    sc_sd = float(np.std(st_sc))
    st_sc_z = ((st_sc - float(np.mean(st_sc))) / (sc_sd if sc_sd > 1e-3 else 1.0)).astype(np.float32)

    # p == 0 cascading EB baseline (for ridge anchor only)
    def _p0(w: int) -> tuple[np.ndarray, np.ndarray]:
        lo = min(max(fa, o - w), o)
        den = ctx["cs_op0"][o] - ctx["cs_op0"][lo]
        num = ctx["cs_yp0"][o] - ctx["cs_yp0"][lo]
        return (num / np.maximum(den, 1.0)).astype(np.float32), den.astype(np.float32)

    m14, c14 = _p0(14)
    m28, c28 = _p0(28)
    m56, c56 = _p0(56)
    m120, c120 = _p0(120)
    peer_p0 = _peer_agg(m120[None, :], (c120 >= 3.0).astype(np.float32)[None, :], sm)[0]
    b120 = (c120 * m120 + 3.0 * peer_p0) / (c120 + 3.0)
    b56 = (c56 * m56 + 4.0 * b120) / (c56 + 4.0)
    b28 = (c28 * m28 + 4.0 * b56) / (c28 + 4.0)
    b14 = (c14 * m14 + 4.0 * b28) / (c14 + 4.0)
    b0 = 0.65 * b14 + 0.35 * b28

    lo56 = min(max(fa, o - 56), o)
    doff = np.zeros((7, N_STORES), dtype=np.float32)
    for d in range(7):
        cd = (ctx["cs_dow_op0"][d, o] - ctx["cs_dow_op0"][d, lo56]).astype(np.float32)
        yd = (ctx["cs_dow_yp0"][d, o] - ctx["cs_dow_yp0"][d, lo56]).astype(np.float32)
        doff[d] = (yd - cd * b0) / (cd + 5.0)
    doff -= doff.mean(axis=0, keepdims=True)
    t_ev = np.arange(o, o + HORIZON, dtype=np.int32)
    pred_0 = np.clip(b0[None, :] + doff[ctx["cal"]["dow"][t_ev]], 0.0, 18.0).astype(np.float32)

    # Strictly saturated p > 0 design matrix (capped at p_cap; only log-scaled interactions!)
    t0 = max(fa, o - 400)
    if o - t0 < 14:
        t0 = max(0, o - 60)
    ts = np.arange(t0, o, dtype=np.int32)

    def _mkX(t_arr: np.ndarray) -> np.ndarray:
        p = pr[t_arr]
        pc = np.minimum(p, p_cap)
        lpc = np.log1p(np.clip(pc, 0.0, None))
        sc = np.broadcast_to(st_sc_z[None, :], p.shape)
        sie = np.broadcast_to(sm["sierra"][None, :], p.shape)
        dw = ctx["cal"]["dow"][t_arr]
        sat = np.broadcast_to((dw == 5).astype(np.float32)[:, None], p.shape)
        sun = np.broadcast_to((dw == 6).astype(np.float32)[:, None], p.shape)
        return np.stack([np.ones_like(p), pc, lpc, lpc * sc, lpc * sie, sc, sie, sat, sun], axis=-1)

    mp = oh[ts] & (pr[ts] > 0.0)
    if int(mp.sum()) < 15:
        return pred_0.copy(), pred_0

    Xp = _mkX(ts)
    yp = yh[ts]
    age = (o - 1 - ts).astype(np.float64)[:, None]
    wp = np.exp(-age / hl_fit) * np.ones((1, N_STORES), dtype=np.float64)
    Xf = Xp[mp].astype(np.float64)
    yf = yp[mp].astype(np.float64)
    wf = wp[mp].astype(np.float64)
    sw = np.sqrt(wf)[:, None]
    reg = reg_l * np.eye(Xf.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve((Xf * sw).T @ (Xf * sw) + reg, (Xf * sw).T @ (yf * sw[:, 0]))

    p_hat = np.clip(Xp @ beta, 0.0, 18.0)
    w_eb = np.exp(-age / hl_eb) * mp.astype(np.float64)
    st_eb_off = (((yp - p_hat) * w_eb).sum(axis=0) / (w_eb.sum(axis=0) + eb_k)).astype(np.float32)

    pred_p = np.clip(_mkX(t_ev) @ beta + st_eb_off[None, :], 0.0, 18.0).astype(np.float32)
    return pred_p, pred_0


def _self_test(panel: PanelV11) -> None:
    """Dual counterfactual zero-leakage test: corrupt sales/opened at t >= cutoff."""
    sm = _encode_store_meta(panel)
    for fs in (FOLDS_V11[3], FOLDS_V11[5]):  # F4 and S16
        pr_f = load_promos_v12(panel, fs.name)
        ctx1 = _causal_prefix_context(panel, pr_f, fs.cutoff)
        pp1, p01 = predict_saturated_promo_law(ctx1, sm, p_cap=12.0, hl_fit=50.0, reg_l=20.0)

        # Counterfactual panel with extreme corruption for all t >= cutoff
        raw_cf = panel.raw_sales.copy()
        log_cf = panel.log_sales.copy()
        op_cf = panel.opened.copy()
        raw_cf[fs.cutoff :] = 99999.0
        log_cf[fs.cutoff :] = 11.5
        op_cf[fs.cutoff :] = False
        panel_cf = replace(panel, raw_sales=raw_cf, log_sales=log_cf, opened=op_cf)

        ctx2 = _causal_prefix_context(panel_cf, pr_f, fs.cutoff)
        pp2, p02 = predict_saturated_promo_law(ctx2, sm, p_cap=12.0, hl_fit=50.0, reg_l=20.0)
        d = max(float(np.max(np.abs(pp1 - pp2))), float(np.max(np.abs(p01 - p02))))
        assert d == 0.0, f"LEAKAGE DETECTED on {fs.name}: max_abs_diff={d}"
        print(f"[self-test] build_school_v23 {fs.name:4s} (cut={fs.cutoff}): max_abs_diff={d:.1f} OK")
    print("[build_school_v23] Dual counterfactual zero-leakage self-test PASSED.")


def _build(panel: PanelV11) -> None:
    V23_DIR.mkdir(parents=True, exist_ok=True)
    sm = _encode_store_meta(panel)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        opened[f.index] = opened[f.index] & panel.opened[: f.cutoff].any(axis=0)[None, :]

    z13 = np.load(V13_DIR / "school_spec_v13.npz", allow_pickle=True)
    names13 = [str(x) for x in z13["model_names"]]
    idx_dir = names13.index("sch_lgb_dir")

    oof_list = [np.asarray(z13["oof_models"][idx_dir], dtype=np.float32)]
    test_list = [np.asarray(z13["test_models"][idx_dir], dtype=np.float32)]
    name_list = ["sch_lgb_dir"]
    meta_stats = {"sch_lgb_dir": _eval_school("sch_lgb_dir", oof_list[0], test_list[0], panel, y_log, opened)}

    # Pre-build causal contexts once across all 6 folds + TEST
    ctxs, p_evs, open_evs = {}, {}, {}
    for fs in ALL_FOLDS_AND_TEST:
        pr_f = load_promos_v12(panel, fs.name)
        ctxs[fs.name] = _causal_prefix_context(panel, pr_f, fs.cutoff)
        t_ev = np.arange(fs.cutoff, fs.cutoff + HORIZON, dtype=np.int32)
        p_evs[fs.name] = ctxs[fs.name]["pr"][t_ev]
        open_evs[fs.name] = predict_open_probability(panel, cutoff=fs.cutoff, run_lengths=True, horizon=HORIZON)

    specs = [
        ("cat", "sch_sat_cat_v23", 12.0, 45.0, 20.0),
        ("lgb", "sch_sat_lgb_v23", 12.0, 60.0, 20.0),
        ("tabm", "sch_sat_tabm_v23", 12.0, 50.0, 20.0),
        ("ridge", "sch_sat_ridge_v23", 12.0, 45.0, 20.0),
    ]
    print("\n=== Building data/processed/v23/school_spec_v23.npz (Saturated p_cap=12.0) ===")
    for key, nm, p_cap, hl, reg in specs:
        om = np.zeros((len(FOLDS_V11), HORIZON, N_STORES), dtype=np.float32)
        tm = np.zeros((HORIZON, N_STORES), dtype=np.float32)
        if key != "ridge":
            zc = np.load(V22_DIR / f"_ckpt_sch_{key}.npz", allow_pickle=True)
            base_oof = np.asarray(zc["oof"], dtype=np.float32)
            base_test = np.asarray(zc["test"], dtype=np.float32)
        else:
            base_oof, base_test = None, None

        for fs in ALL_FOLDS_AND_TEST:
            pp, p0 = predict_saturated_promo_law(ctxs[fs.name], sm, p_cap=p_cap, hl_fit=hl, reg_l=reg)
            pe = p_evs[fs.name]
            oe = open_evs[fs.name]
            p_pos = np.clip(pp * oe, 0.0, 18.0).astype(np.float32)
            if key == "ridge":
                p_zero = np.clip(p0 * oe, 0.0, 18.0).astype(np.float32)
            else:
                p_zero = base_oof[fs.index] if fs.index >= 0 else base_test
            comb = np.where(pe > 0.0, p_pos, p_zero).astype(np.float32)
            if fs.index >= 0:
                om[fs.index] = comb
            else:
                tm = comb

        assert np.isfinite(om).all() and np.isfinite(tm).all()
        t_max = float(np.expm1(tm).max())
        st47_d1 = float(np.expm1(tm[0, 46]))
        st = _eval_school(nm, om, tm, panel, y_log, opened)
        print(f"    -> Sanity: T_max={t_max:.1f} (<=700), St47_d1={st47_d1:.1f}, T_SCH7={st['T_SCH7']:.1f}")
        assert t_max <= 700.0, f"Saturation sanity failed for {nm}: T_max={t_max:.1f} > 700!"
        assert 300.0 <= st["T_SCH7"] <= 480.0, f"T_SCH7 out of safe band: {st['T_SCH7']:.1f}"
        oof_list.append(om)
        test_list.append(tm)
        name_list.append(nm)
        meta_stats[nm] = st

    oof_arr = np.stack(oof_list, axis=0).astype(np.float32)
    test_arr = np.stack(test_list, axis=0).astype(np.float32)
    names_arr = np.array(name_list)
    out_path = V23_DIR / "school_spec_v23.npz"
    meta_json = json.dumps({"version": "v23", "p_cap": 12.0, "model_names": name_list, "stats": meta_stats}, indent=2)
    np.savez_compressed(out_path, oof_models=oof_arr, test_models=test_arr, model_names=names_arr, meta_json=np.array(meta_json))
    print(f"\nSaved {out_path}: oof_models={oof_arr.shape}, test_models={test_arr.shape}, models={name_list}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _self_test(panel)
    if args.build:
        _build(panel)


if __name__ == "__main__":
    main()
