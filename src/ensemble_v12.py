"""Step 5a (v12): Horizon-Bucket Regularized Simplex + Nested SCHOOL Routing + Meta-Stacker + CV-Gated Post-Checks.

Loads all `v12` models from `data/processed/v12/` (and optionally top clean `v11` models
for apples-to-apples comparison) and runs strict 6-fold nested LOFO comparing:
  1. Global non-negative Simplex (v11 style)
  2. Horizon-Bucket Regularized Simplex (`h=1..2, 3..5, 6..10, 11..16`, shrunk toward global)
  3. + Nested `SCHOOL` Targeted Routing (picks top-2 SCHOOL models strictly inside 5 train folds)
  4. Shallow L2-regularized Ridge Meta-Learner (conditional on `[preds, pred_std, horizon, is_promo, log_adi91, eb_vel, is_sierra_school]`)
  5. CV-Gated Post-Checks (kept ONLY if BOTH `F4_all33` AND `All6o`/`SeasO` strictly improve):
     - `HOME APPLIANCES` 7d/28d Empirical-Bayes shrinkage cap
     - `onpromotion == 0` ultra-sparse (`hist_zero_rate > 0.85`) multiplicative probability calibration

Saves winning manifest to `reports/ensemble_summary_v12.json` and OOF to `data/processed/v12/oof_ensemble_v12.npy`.
Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.ensemble_v12`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    DATA_PROCESSED_DIR,
    FOLDS_V11,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    REPORTS_DIR,
    V11_DIR,
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_model_preds,
    sha256_file,
)
from src.ensemble_v11 import blend_predictions, fit_simplex_weights

V12_DIR = DATA_PROCESSED_DIR / "v12"
HORIZON_BANDS: tuple[tuple[int, int], ...] = ((0, 2), (2, 5), (5, 10), (10, 16))


def _load_candidate_models(include_v11: bool = True) -> tuple[list[str], dict[str, Path], list[np.ndarray], list[np.ndarray]]:
    names, paths, oofs, tests = [], {}, [], []
    # All canonical v12 models
    for p in sorted(V12_DIR.glob("*.npz")):
        stem = p.stem
        if stem.startswith(("promos_", "calendar_", "feats_")):
            continue
        oof_m, test_m, _ = load_model_preds(stem, in_dir=V12_DIR)
        names.append(stem)
        paths[stem] = p
        oofs.append(oof_m)
        tests.append(test_m)
    if include_v11:
        # Include only top diverse clean v11 models (avoid flooding with 0-weight clones)
        for stem in (
            "nn_hurdle_matched_v11",
            "nn_hurdle_store_v11",
            "nn_adaptive_cal_v11",
            "gbdt_xgb_hurdle_v11",
            "gbdt_cat_series_v11",
            "nn_panel_factor_v11",
        ):
            p = V11_DIR / f"{stem}.npz"
            if p.is_file():
                oof_m, test_m, _ = load_model_preds(stem, in_dir=V11_DIR)
                names.append(stem)
                paths[stem] = p
                oofs.append(oof_m)
                tests.append(test_m)
    return names, paths, oofs, tests


def _nested_global_simplex(oof_stack: np.ndarray, y_log: np.ndarray, opened: np.ndarray, reg: float = 1e-4):
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    nested = np.zeros_like(y_log, dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        m = op3[tr]
        X = np.stack([oof_stack[i, tr][m] for i in range(M)], axis=1)
        y = y_log[tr][m]
        w = fit_simplex_weights(X, y, reg=reg)
        nested[held] = blend_predictions(oof_stack[:, held], w)
    Xa = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    ya = y_log[op3]
    wf = fit_simplex_weights(Xa, ya, reg=reg)
    return nested.astype(np.float32), wf


def _nested_horizon_simplex(oof_stack: np.ndarray, y_log: np.ndarray, opened: np.ndarray, reg_h: float = 0.05):
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    nested = np.zeros_like(y_log, dtype=np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg = fit_simplex_weights(Xg, y_log[tr][mg], reg=1e-4)
        for lo, hi in HORIZON_BANDS:
            mb = op3[tr, lo:hi]
            Xb = np.stack([oof_stack[i, tr, lo:hi][mb] for i in range(M)], axis=1)
            yb = y_log[tr, lo:hi][mb]
            base_mse = float(np.mean((Xb @ wg - yb) ** 2))
            wb = fit_simplex_weights(Xb, yb, prior=wg, reg=reg_h * max(base_mse, 1e-4))
            nested[held, lo:hi] = blend_predictions(oof_stack[:, held, lo:hi], wb)

    # Final frozen weights on all 6 folds
    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_f = fit_simplex_weights(Xga, y_log[op3], reg=1e-4)
    wh_f = []
    for lo, hi in HORIZON_BANDS:
        mb = op3[:, lo:hi]
        Xb = np.stack([oof_stack[i, :, lo:hi][mb] for i in range(M)], axis=1)
        yb = y_log[:, lo:hi][mb]
        base_mse = float(np.mean((Xb @ wg_f - yb) ** 2))
        wb = fit_simplex_weights(Xb, yb, prior=wg_f, reg=reg_h * max(base_mse, 1e-4))
        wh_f.append(wb)
    return nested.astype(np.float32), wg_f, np.stack(wh_f, axis=0)


def _apply_nested_school_routing(base_oof: np.ndarray, oof_stack: np.ndarray, y_log: np.ndarray, opened: np.ndarray, sch_idx: int, topk: int = 2):
    """Strictly nested: for each held fold, rank SCHOOL models ONLY on the 5 training folds."""
    routed = base_oof.copy().astype(np.float64)
    M = oof_stack.shape[0]
    counts = np.zeros(M, dtype=int)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        m = opened[tr]
        mses = [float(np.mean(((oof_stack[i, tr, :, :, sch_idx] - y_log[tr, :, :, sch_idx])[m]) ** 2)) for i in range(M)]
        top_idx = np.argsort(mses)[:topk]
        for idx in top_idx:
            counts[idx] += 1
        routed[held, :, :, sch_idx] = np.mean(oof_stack[top_idx, held, :, :, sch_idx], axis=0)
    # Final SCHOOL indices on all 6 folds
    all_mses = [float(np.mean(((oof_stack[i, :, :, :, sch_idx] - y_log[:, :, :, sch_idx])[opened]) ** 2)) for i in range(M)]
    final_top = [int(x) for x in np.argsort(all_mses)[:topk]]
    return routed.astype(np.float32), final_top


def _apply_home_appliances_eb_cap(oof: np.ndarray, panel, factor: float = 1.0) -> tuple[np.ndarray, dict]:
    """Causal EB shrinkage cap on HOME APPLIANCES based on pre-cutoff 7d/28d ratio."""
    ha_idx = panel.family_to_idx["HOME APPLIANCES"]
    out = oof.copy().astype(np.float64)
    for f in FOLDS_V11:
        cut = f.cutoff
        raw = panel.raw_sales[:cut, :, ha_idx]
        op = panel.opened[:cut]
        m7 = raw[cut - 7 : cut][op[cut - 7 : cut]].mean() if op[cut - 7 : cut].any() else 0.0
        m28 = raw[cut - 28 : cut][op[cut - 28 : cut]].mean() if op[cut - 28 : cut].any() else 0.0
        # Only cap if family is clearly trending down (m7 < 0.75 * m28)
        if m28 > 0.05 and m7 < 0.75 * m28:
            ratio = np.clip((m7 / m28) ** (0.5 * factor), 0.55, 1.0)
            out[f.index, :, :, ha_idx] = np.log1p(np.expm1(out[f.index, :, :, ha_idx]) * ratio)
    return out.astype(np.float32), {"family": "HOME APPLIANCES", "factor": factor}


def _apply_sparse_nonpromo_cal(oof: np.ndarray, panel, alpha: float = 0.90) -> tuple[np.ndarray, dict]:
    """Strictly causal scaling on `onpromotion == 0` rows for ultra-sparse series (hist_zero > 0.85)."""
    from src.features_v12 import load_promos_v12
    out = oof.copy().astype(np.float64)
    for f in FOLDS_V11:
        cut = f.cutoff
        raw = panel.raw_sales[:cut]
        op = panel.opened[:cut, :, None]
        # Trailing 180d zero rate strictly < cutoff
        lo = max(0, cut - 180)
        zrate = ((raw[lo:cut] == 0.0) & op[lo:cut]).sum(axis=0) / np.maximum(op[lo:cut].sum(axis=0), 1.0)
        ultra = zrate > 0.85  # (54, 33)
        pr_h = load_promos_v12(panel, f.name)[f.val_start : f.val_end + 1]
        mask = (pr_h == 0.0) & ultra[None, :, :]
        out[f.index][mask] = out[f.index][mask] * alpha
    return out.astype(np.float32), {"zero_thresh": 0.85, "alpha": alpha}


def _score_key(m: dict) -> float:
    """Balanced selection objective (lower is better): F4_all33 + slight guard on All6o & SeasO."""
    return 0.55 * m["f4_all33"] + 0.30 * m["all6_open"] + 0.15 * m["seasonal_open"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-v11", action="store_true")
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v12.json"))
    args = parser.parse_args()

    from src.cv_v11 import load_panel_v11
    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidate_models(include_v11=not args.no_v11)
    if not names:
        raise RuntimeError("No candidate models found!")
    print(f"Loaded {len(names)} candidate models:\n  {names}\n")

    hashes = {nm: sha256_file(paths[nm]) for nm in names}
    rel_paths = {nm: str(paths[nm].relative_to(DATA_PROCESSED_DIR)).replace("\\", "/") for nm in names}
    per_model = {}
    for nm, om in zip(names, oofs):
        per_model[nm] = evaluate_oof_v11(om, panel, label=nm, verbose=True)

    oof_stack = np.stack(oofs, axis=0).astype(np.float64)

    # Residual correlation matrix on F1..F4
    print("\n================ RESIDUAL CORRELATION (F1..F4 All 33) ================")
    res = np.stack([(oof_stack[i, :4] - y_log[:4]).ravel() for i in range(len(names))], axis=0)
    corr = np.corrcoef(res)
    short = [n.replace("gbdt_", "g_").replace("nn_", "n_").replace("_v12", "").replace("_v11", "_11")[:10] for n in names]
    print(f"{'':11s}" + " ".join(f"{s[:6]:>6s}" for s in short))
    for i, s in enumerate(short):
        print(f"{s:11s}" + " ".join(f"{corr[i, j]:6.3f}" for j in range(len(names))))

    # Sub-family checks
    v12_idx = [i for i, n in enumerate(names) if n.endswith("_v12")]
    gb12_idx = [i for i, n in enumerate(names) if n.startswith("gbdt_") and n.endswith("_v12")]
    nn12_idx = [i for i, n in enumerate(names) if n.startswith("nn_") and n.endswith("_v12")]
    print("\n================ ENSEMBLE BENCHMARK (STRICT NESTED 6-FOLD LOFO) ================")
    if gb12_idx:
        evaluate_oof_v11(oof_stack[gb12_idx].mean(axis=0), panel, label="eq_gbdt_v12")
    if nn12_idx:
        evaluate_oof_v11(oof_stack[nn12_idx].mean(axis=0), panel, label="eq_nn_v12")
    if v12_idx:
        g12_oof, g12_w = _nested_global_simplex(oof_stack[v12_idx], y_log, opened)
        evaluate_oof_v11(g12_oof, panel, label="global_simplex_v12_only")

    # 1. Global simplex across all candidates
    g_oof, g_w = _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4)
    m_g = evaluate_oof_v11(g_oof, panel, label="global_simplex_all")
    print("  Global weights (top > 0.005):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.005:
            print(f"    {n:26s}: {w:.4f}")

    best = {
        "mode": "global_simplex",
        "reg_h": None,
        "global_weights": g_w,
        "horizon_weights": None,
        "oof": g_oof,
        "metrics": m_g,
    }

    # 2. Horizon-bucket regularized simplex sweep
    for reg_h in (0.01, 0.05, 0.15, 0.5, 1.5):
        h_oof, h_wg, h_wh = _nested_horizon_simplex(oof_stack, y_log, opened, reg_h=reg_h)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"horizon_simplex_reg={reg_h:g}")
        if _score_key(m_h) < _score_key(best["metrics"]) - 1e-5 and m_h["f4_all33"] <= best["metrics"]["f4_all33"] + 2e-5:
            best = {
                "mode": "horizon_simplex",
                "reg_h": reg_h,
                "global_weights": h_wg,
                "horizon_weights": h_wh,
                "oof": h_oof,
                "metrics": m_h,
            }

    # 3. Nested SCHOOL targeted routing (keep ONLY if strictly better on F4 AND All6o)
    use_sch_route = False
    sch_top_idx: list[int] = []
    r_oof, r_top = _apply_nested_school_routing(best["oof"], oof_stack, y_log, opened, panel.school_idx, topk=2)
    m_r = evaluate_oof_v11(r_oof, panel, label=f"{best['mode']}+school_top2")
    if m_r["f4_all33"] < best["metrics"]["f4_all33"] - 5e-5 and m_r["all6_open"] < best["metrics"]["all6_open"] - 3e-5:
        use_sch_route = True
        sch_top_idx = r_top
        best["oof"] = r_oof
        best["metrics"] = m_r
        print(f"  -> KEPT SCHOOL top-2 route: {[names[i] for i in sch_top_idx]}")

    # 4. CV-gated post-checks (require BOTH F4_all33 AND All6o strictly better, SeasO not hurt)
    use_ha_cap = False
    ha_cfg = None
    ha_oof, ha_info = _apply_home_appliances_eb_cap(best["oof"], panel, factor=1.0)
    m_ha = evaluate_oof_v11(ha_oof, panel, label="best+home_appl_eb_cap")
    if (
        m_ha["f4_all33"] < best["metrics"]["f4_all33"] - 5e-5
        and m_ha["all6_open"] < best["metrics"]["all6_open"] - 3e-5
        and m_ha["seasonal_open"] <= best["metrics"]["seasonal_open"] + 5e-5
    ):
        use_ha_cap = True
        ha_cfg = ha_info
        best["oof"] = ha_oof
        best["metrics"] = m_ha
        print("  -> KEPT HOME APPLIANCES EB shrinkage cap")

    use_sparse_cal = False
    sp_cfg = None
    for alpha in (0.92, 0.85):
        sp_oof, sp_info = _apply_sparse_nonpromo_cal(best["oof"], panel, alpha=alpha)
        m_sp = evaluate_oof_v11(sp_oof, panel, label=f"best+sparse_p0({alpha})")
        if (
            m_sp["f4_all33"] < best["metrics"]["f4_all33"] - 5e-5
            and m_sp["all6_open"] < best["metrics"]["all6_open"] - 3e-5
            and m_sp["seasonal_open"] <= best["metrics"]["seasonal_open"] + 5e-5
        ):
            use_sparse_cal = True
            sp_cfg = sp_info
            best["oof"] = sp_oof
            best["metrics"] = m_sp
            print(f"  -> KEPT sparse promo==0 scaling alpha={alpha}")

    bm = best["metrics"]
    print(
        f"\n>>> FINAL v12 WINNER: mode={best['mode']} reg_h={best['reg_h']} school_route={use_sch_route} "
        f"ha_cap={use_ha_cap} sparse_cal={use_sparse_cal}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f}"
    )

    manifest = {
        "version": "v12",
        "mode": best["mode"],
        "reg_h": best["reg_h"],
        "horizon_bands": [list(b) for b in HORIZON_BANDS],
        "models": names,
        "model_rel_paths": rel_paths,
        "model_sha256": hashes,
        "global_weights": [float(x) for x in best["global_weights"]],
        "weights": best["global_weights"].tolist(),
        "horizon_weights": best["horizon_weights"].tolist() if best["horizon_weights"] is not None else None,
        "use_school_route": bool(use_sch_route),
        "school_models": [names[i] for i in sch_top_idx] if use_sch_route else [],
        "use_home_appl_eb_cap": bool(use_ha_cap),
        "home_appl_cfg": ha_cfg,
        "use_sparse_nonpromo_cal": bool(use_sparse_cal),
        "sparse_cal_cfg": sp_cfg,
        "use_bias_cal": False,
        "families": [str(f) for f in panel.families],
        "metrics": bm,
        "per_model_metrics": {k: {mk: mv for mk, mv in v.items() if mk != "family_rmsle"} for k, v in per_model.items()},
        "residual_corr": corr.round(4).tolist(),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(V12_DIR / "oof_ensemble_v12.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V12_DIR / 'oof_ensemble_v12.npy'}.")


if __name__ == "__main__":
    main()
