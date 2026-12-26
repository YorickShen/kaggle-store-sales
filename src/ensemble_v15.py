"""Step 4 (v15): Promo-Regime Decoupled + Per-Family Shrunk Multi-Paradigm Stacking.

Candidate pool:
  - All `v15` models (dual-axis Chronos, v15 HurdleNets, Count-HurdleNet, TabM-big)
  - All `v14` models (Chronos-3-base, Chronos-2, TabM direct/hurdle, WaveNet, Recursive XGB/LGB)
  - Strongest `v11/v12/v13` anchors + `nn_spline_v13` (GROCERY II = 0.5745!)

Strictly nested 6-fold LOFO stages (zero early-stopping leakage, zero LB-tuned shifts):
  1. `global_simplex_32f` vs `horizon_simplex_32f` vs `promo_simplex_32f` vs `family_horizon_simplex_32f`
  2. Global `cond_ridge_32f` vs Promo-Split `cond_ridge_32f` (`promo==0` vs `promo>0`)
  3. Per-family shrunk residual bias correction (strictly CV-gated on F4, Seas, AND All6!)
  4. Joint `SCHOOL` routing (`mean_rank top-2..5`, `school_spec`, `school_top6_simplex`) x `sierra_sch_cal`
  5. CV-gated `HOME APPLIANCES` log1p EB demand cap

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v15`.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    ALL_FOLDS_AND_TEST,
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
    load_panel_v11,
    sha256_file,
)
from src.ensemble_v11 import blend_predictions, fit_simplex_weights
from src.ensemble_v13 import (
    HORIZON_BANDS,
    V12_DIR,
    V13_DIR,
    _cross_seasonal_sierra_school_cal,
    _eval_32f,
    _fit_school_mean_rank_route,
    _fit_school_specialist_blend,
    _nested_family_horizon_simplex,
    _nested_global_simplex,
    _nested_horizon_simplex,
    _run_conditional_ridge_lofo,
    _score_key,
    apply_eb_cap_log1p,
    build_meta_context_v13,
    build_meta_matrix,
)
from src.features_v12 import load_promos_v12

V14_DIR = DATA_PROCESSED_DIR / "v14"
V15_DIR = DATA_PROCESSED_DIR / "v15"


def _score_key_v15(m: dict) -> float:
    return 0.40 * m["f4_all33"] + 0.35 * m["all6_open"] + 0.25 * m["seasonal_open"]


def _eval_32f_v15(oof: np.ndarray, y_log: np.ndarray, opened: np.ndarray, sch_idx: int) -> dict:
    d = _eval_32f(oof, y_log, opened, sch_idx)
    d["score_32f"] = 0.40 * d["f4_32f"] + 0.35 * d["all6_32f"] + 0.25 * d["seas_32f"]
    return d


def _load_candidates_v15():
    names, paths, oofs, tests = [], {}, [], []

    skip_v14 = set()
    if (V15_DIR / "tsfm_chronos3_base_clean_v15.npz").is_file():
        skip_v14.add("tsfm_chronos3_base_v14")
    if (V15_DIR / "tsfm_chronos2_fam1k_clean_v15.npz").is_file():
        skip_v14.add("tsfm_chronos2_zs_v14")
    if (V15_DIR / "tsfm_chronos3_small_clean_v15.npz").is_file():
        skip_v14.add("tsfm_chronos3_small_fam1k_v15")

    for d in (V15_DIR, V14_DIR):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("feats_", "macro_preds_")):
                continue
            if d == V14_DIR and stem in skip_v14:
                continue
            if stem in paths:
                continue
            oof_m, test_m, _ = load_model_preds(stem, in_dir=d)
            names.append(stem)
            paths[stem] = p
            oofs.append(oof_m)
            tests.append(test_m)

    anchors = (
        (V13_DIR, "nn_hurdle_matched_v13"),
        (V13_DIR, "nn_hurdle_store_v13"),
        (V13_DIR, "nn_adaptive_cal_v13"),
        (V13_DIR, "nn_family_graph_v13"),
        (V13_DIR, "nn_spline_v13"),
        (V13_DIR, "gbdt_xgb_hurdle_8b_v13"),
        (V13_DIR, "gbdt_lgb_dir_8b_v13"),
        (V13_DIR, "gbdt_cat_dir_8b_v13"),
        (V12_DIR, "nn_adaptive_cal_v12"),
        (V12_DIR, "nn_hurdle_store_v12"),
        (V11_DIR, "nn_hurdle_matched_v11"),
        (V11_DIR, "nn_hurdle_store_v11"),
        (V11_DIR, "nn_panel_factor_v11"),
        (V11_DIR, "gbdt_xgb_hurdle_v11"),
    )
    for d, stem in anchors:
        p = d / f"{stem}.npz"
        if p.is_file() and stem not in paths:
            oof_m, test_m, _ = load_model_preds(stem, in_dir=d)
            names.append(stem)
            paths[stem] = p
            oofs.append(oof_m)
            tests.append(test_m)
    return names, paths, oofs, tests


def _nested_promo_simplex(oof_stack, y_log, opened, promo_oof, reg_p=0.05, fam_mask=None):
    """Decoupled promo==0 vs promo>0 simplex regularized toward global 32f prior."""
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    if fam_mask is not None:
        op3 = op3 & fam_mask[None, None, None, :]
    nested = np.zeros_like(y_log, dtype=np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg = fit_simplex_weights(Xg, y_log[tr][mg], reg=1e-4)
        for pv in (False, True):
            pm_tr = mg & ((promo_oof[tr] > 0.0) == pv)
            Xp = np.stack([oof_stack[i, tr][pm_tr] for i in range(M)], axis=1)
            yp = y_log[tr][pm_tr]
            bm = float(np.mean((Xp @ wg - yp) ** 2))
            wp = fit_simplex_weights(Xp, yp, prior=wg, reg=reg_p * max(bm, 1e-4))
            pm_h = (promo_oof[held] > 0.0) == pv
            ph = blend_predictions(oof_stack[:, held], wp)
            nested[held][pm_h] = ph[pm_h]

    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_f = fit_simplex_weights(Xga, y_log[op3], reg=1e-4)
    w_promo = []
    for pv in (False, True):
        pm = op3 & ((promo_oof > 0.0) == pv)
        Xp = np.stack([oof_stack[i][pm] for i in range(M)], axis=1)
        yp = y_log[pm]
        bm = float(np.mean((Xp @ wg_f - yp) ** 2))
        w_promo.append(fit_simplex_weights(Xp, yp, prior=wg_f, reg=reg_p * max(bm, 1e-4)))
    return nested.astype(np.float32), wg_f, np.stack(w_promo, axis=0)


def _run_promo_split_ridge_lofo(oof_stack, p0_oof, y_log, opened, meta_ctx, promo_oof, alpha, fam_mask):
    """Separate Ridge meta-learners for promo==0 (76% MSE!) vs promo>0 (24% MSE!)."""
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    X_folds, r_folds, m_folds, p_folds = [], [], [], []
    for f in FOLDS_V11:
        X_folds.append(build_meta_matrix(oof_stack[:, f.index], p0_oof[f.index], meta_ctx[f.name]))
        r_folds.append((y_log[f.index] - p0_oof[f.index]).ravel())
        m_folds.append(op3[f.index].ravel())
        p_folds.append((promo_oof[f.index] > 0.0).ravel())

    D = X_folds[0].shape[1]
    eye = np.eye(D, dtype=np.float64)
    out = p0_oof.copy().astype(np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        pred_h = p0_oof[held].ravel().copy()
        for pv in (False, True):
            Xtr = np.concatenate([X_folds[k][m_folds[k] & (p_folds[k] == pv)] for k in tr], axis=0)
            rtr = np.concatenate([r_folds[k][m_folds[k] & (p_folds[k] == pv)] for k in tr], axis=0)
            mu = Xtr.mean(axis=0)
            sd = np.maximum(Xtr.std(axis=0), 1e-6)
            Xs = (Xtr - mu) / sd
            beta = np.linalg.solve(Xs.T @ Xs + alpha * eye, Xs.T @ rtr)
            mh = p_folds[held] == pv
            Xev = (X_folds[held][mh] - mu) / sd
            pred_h[mh] = np.clip(pred_h[mh] + (Xev @ beta), 0.0, 18.0)
        pred_h = pred_h.reshape(HORIZON, N_STORES, N_FAMILIES)
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = pred_h[:, :, fi]

    cfgs = {}
    for pv, tag in ((False, "nopromo"), (True, "promo")):
        Xall = np.concatenate([X_folds[k][m_folds[k] & (p_folds[k] == pv)] for k in range(len(FOLDS_V11))], axis=0)
        rall = np.concatenate([r_folds[k][m_folds[k] & (p_folds[k] == pv)] for k in range(len(FOLDS_V11))], axis=0)
        mu_a = Xall.mean(axis=0)
        sd_a = np.maximum(Xall.std(axis=0), 1e-6)
        Xsa = (Xall - mu_a) / sd_a
        beta_a = np.linalg.solve(Xsa.T @ Xsa + alpha * eye, Xsa.T @ rall)
        cfgs[tag] = {"mu": mu_a.tolist(), "sd": sd_a.tolist(), "beta": beta_a.tolist()}
    return out.astype(np.float32), {"alpha": float(alpha), "exclude_school": True, "branches": cfgs}


def _nested_family_bias_cal(oof, y_log, opened, fam_mask, gamma: float):
    """Per-family shrunk residual bias correction strictly nested over 5 training folds."""
    out = oof.copy().astype(np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        for fi in range(N_FAMILIES):
            if not fam_mask[fi]:
                continue
            mtr = opened[tr]
            b = float(np.mean((oof[tr, :, :, fi] - y_log[tr, :, :, fi])[mtr]))
            out[held, :, :, fi] = np.clip(out[held, :, :, fi] - gamma * b, 0.0, 18.0)

    shifts = np.zeros(N_FAMILIES, dtype=np.float64)
    for fi in range(N_FAMILIES):
        if fam_mask[fi]:
            shifts[fi] = float(gamma * np.mean((oof[:, :, :, fi] - y_log[:, :, :, fi])[opened]))
    return out.astype(np.float32), shifts


def _fit_school_top6_simplex(oof_stack, names, sch_oof_models, sch_names, y_log, opened, sch_idx, reg=0.05):
    """Nested regularized simplex over the top-6 SCHOOL models selected strictly on training folds."""
    cand = np.concatenate([oof_stack[:, :, :, :, sch_idx], sch_oof_models], axis=0).astype(np.float64)
    cand_names = list(names) + list(sch_names)
    K = cand.shape[0]
    ys = y_log[:, :, :, sch_idx].astype(np.float64)
    fold_rmsle = np.array(
        [[float(np.sqrt(np.mean((cand[i, k][opened[k]] - ys[k][opened[k]]) ** 2))) for k in range(len(FOLDS_V11))] for i in range(K)],
        dtype=np.float64,
    )
    fw = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float64)
    out = np.zeros((len(FOLDS_V11), HORIZON, N_STORES), dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        ranks = np.argsort(np.argsort(fold_rmsle[:, tr], axis=0), axis=0).astype(np.float64)
        idx6 = np.argsort(ranks.mean(axis=1))[:6]
        Xs, ys_l, ws_l = [], [], []
        for k in tr:
            mk = opened[k]
            Xs.append(np.stack([cand[j, k][mk] for j in idx6], axis=1))
            ys_l.append(ys[k][mk])
            ws_l.append(np.full(int(mk.sum()), np.sqrt(fw[k]), dtype=np.float64))
        Xtr = np.concatenate(Xs, 0)
        ytr = np.concatenate(ys_l, 0)
        sw = np.concatenate(ws_l, 0)
        prior = np.full(6, 1.0 / 6.0)
        bm = float(np.mean((Xtr @ prior - ytr) ** 2))
        w = fit_simplex_weights(Xtr * sw[:, None], ytr * sw, prior=prior, reg=reg * max(bm, 1e-4))
        out[held] = np.tensordot(w, cand[idx6, held], axes=(0, 0))

    ranks_all = np.argsort(np.argsort(fold_rmsle, axis=0), axis=0).astype(np.float64)
    idx6_a = np.argsort(ranks_all.mean(axis=1))[:6]
    Xs, ys_l, ws_l = [], [], []
    for k in range(len(FOLDS_V11)):
        mk = opened[k]
        Xs.append(np.stack([cand[j, k][mk] for j in idx6_a], axis=1))
        ys_l.append(ys[k][mk])
        ws_l.append(np.full(int(mk.sum()), np.sqrt(fw[k]), dtype=np.float64))
    Xall = np.concatenate(Xs, 0)
    yall = np.concatenate(ys_l, 0)
    sw = np.concatenate(ws_l, 0)
    prior = np.full(6, 1.0 / 6.0)
    bm = float(np.mean((Xall @ prior - yall) ** 2))
    wa = fit_simplex_weights(Xall * sw[:, None], yall * sw, prior=prior, reg=reg * max(bm, 1e-4))
    return out.astype(np.float32), [cand_names[j] for j in idx6_a], wa


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v15.json"))
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    promo_oof = np.zeros_like(y_log, dtype=np.float32)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]
        promo_oof[f.index] = load_promos_v12(panel, f.name)[f.val_start : f.val_end + 1]

    names, paths, oofs, tests = _load_candidates_v15()
    print(f"Loaded {len(names)} candidate models:\n  {names}\n", flush=True)
    hashes = {nm: sha256_file(paths[nm]) for nm in names}
    rel_paths = {nm: str(paths[nm].relative_to(DATA_PROCESSED_DIR)).replace("\\", "/") for nm in names}

    per_model = {}
    for nm, om in zip(names, oofs):
        per_model[nm] = evaluate_oof_v11(om, panel, label=nm, verbose=True)

    oof_stack = np.stack(oofs, axis=0).astype(np.float64)
    test_stack = np.stack(tests, axis=0).astype(np.float64)
    res = np.stack([(oof_stack[i, :4] - y_log[:4]).ravel() for i in range(len(names))], axis=0)
    corr = np.corrcoef(res)

    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False

    print("\n================ v15 ENSEMBLE BENCHMARK (STRICT NESTED 6-FOLD LOFO) ================")
    g_oof, g_w = _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="global_simplex_32f")
    best_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            print(f"    {n:30s}: {w:.4f}")

    best = {
        "mode": "global_simplex",
        "reg_h": None,
        "reg_f": None,
        "reg_p": None,
        "global_weights": g_w,
        "horizon_weights": None,
        "promo_weights": None,
        "family_horizon_weights": None,
        "oof": g_oof,
        "metrics": m_g,
    }

    # 1b. Horizon-bucket simplex
    for reg_h in (0.01, 0.05, 0.15, 0.5):
        h_oof, h_wg, h_wh = _nested_horizon_simplex(oof_stack, y_log, opened, reg_h=reg_h, fam_mask=m32)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"horizon_simplex_32f_reg={reg_h:g}")
        s32 = _eval_32f_v15(h_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if s32["score_32f"] < best_32["score_32f"] - 1e-5 and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5 and s32["seas_32f"] <= best_32["seas_32f"] + 5e-5:
            best_32 = s32
            best = {"mode": "horizon_simplex", "reg_h": reg_h, "reg_f": None, "reg_p": None, "global_weights": h_wg, "horizon_weights": h_wh, "promo_weights": None, "family_horizon_weights": None, "oof": h_oof, "metrics": m_h}

    # 1c. Promo-Regime Decoupled simplex (promo==0 vs promo>0)
    for reg_p in (0.02, 0.05, 0.15, 0.5):
        p_oof, p_wg, p_wp = _nested_promo_simplex(oof_stack, y_log, opened, promo_oof, reg_p=reg_p, fam_mask=m32)
        m_p = evaluate_oof_v11(p_oof, panel, label=f"promo_simplex_32f_reg={reg_p:g}")
        s32 = _eval_32f_v15(p_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if s32["score_32f"] < best_32["score_32f"] - 1e-5 and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5 and s32["seas_32f"] <= best_32["seas_32f"] + 5e-5:
            best_32 = s32
            best = {"mode": "promo_simplex", "reg_h": None, "reg_f": None, "reg_p": reg_p, "global_weights": p_wg, "horizon_weights": None, "promo_weights": p_wp, "family_horizon_weights": None, "oof": p_oof, "metrics": m_p}

    # 1d. Family x Horizon simplex
    base_reg_h = best["reg_h"] if best["reg_h"] is not None else 0.15
    for reg_f in (0.3, 1.0, 2.5, 5.0):
        fh_oof, fh_wg, fh_wh, fh_wf = _nested_family_horizon_simplex(oof_stack, y_log, opened, reg_h=base_reg_h, reg_f=reg_f, fam_mask=m32)
        m_fh = evaluate_oof_v11(fh_oof, panel, label=f"fam_h_simplex_32f_reg=({base_reg_h:g},{reg_f:g})")
        s32 = _eval_32f_v15(fh_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if s32["score_32f"] < best_32["score_32f"] - 1e-5 and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5 and s32["seas_32f"] <= best_32["seas_32f"] + 5e-5:
            best_32 = s32
            best = {"mode": "family_horizon_simplex", "reg_h": base_reg_h, "reg_f": reg_f, "reg_p": None, "global_weights": fh_wg, "horizon_weights": fh_wh, "promo_weights": None, "family_horizon_weights": fh_wf, "oof": fh_oof, "metrics": m_fh}

    # 2. Conditional Ridge Meta-Stacker: Global vs Promo-Split
    use_meta_ridge = False
    meta_ridge_cfg = None
    use_promo_split_ridge = False
    promo_split_ridge_cfg = None
    p0_oof = best["oof"]
    meta_ctx = build_meta_context_v13(panel)
    pre_mr_32 = _eval_32f_v15(p0_oof, y_log, opened, panel.school_idx)
    best_mr_32 = pre_mr_32

    for alpha in (8000.0, 12000.0, 18000.0, 25000.0, 40000.0):
        mr_oof, mr_cfg = _run_conditional_ridge_lofo(oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx, alpha=alpha, fam_mask=m32)
        m_mr = evaluate_oof_v11(mr_oof, panel, label=f"cond_ridge_32f_alpha={alpha:g}")
        s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] and s32["score_32f"] < best_mr_32["score_32f"]:
            use_meta_ridge, meta_ridge_cfg = True, mr_cfg
            use_promo_split_ridge, promo_split_ridge_cfg = False, None
            best_mr_32 = s32
            best["oof"], best["metrics"] = mr_oof, m_mr
            print(f"  -> KEPT global cond_ridge alpha={alpha:g}")

    for alpha in (8000.0, 15000.0, 25000.0, 40000.0):
        pr_oof, pr_cfg = _run_promo_split_ridge_lofo(oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx, promo_oof, alpha=alpha, fam_mask=m32)
        m_pr = evaluate_oof_v11(pr_oof, panel, label=f"promo_split_ridge_32f_alpha={alpha:g}")
        s32 = _eval_32f_v15(pr_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] and s32["score_32f"] < best_mr_32["score_32f"]:
            use_meta_ridge, meta_ridge_cfg = False, None
            use_promo_split_ridge, promo_split_ridge_cfg = True, pr_cfg
            best_mr_32 = s32
            best["oof"], best["metrics"] = pr_oof, m_pr
            print(f"  -> KEPT promo_split_ridge alpha={alpha:g}")

    # 3. Nested per-family shrunk residual bias correction (strictly CV-gated!)
    use_fam_bias_cal = False
    fam_bias_cfg = None
    pre_fb_oof = best["oof"]
    pre_fb_32 = _eval_32f_v15(pre_fb_oof, y_log, opened, panel.school_idx)
    best_fb_32 = pre_fb_32
    for gamma in (0.2, 0.4, 0.6):
        fb_oof, fb_shifts = _nested_family_bias_cal(pre_fb_oof, y_log, opened, m32, gamma=gamma)
        m_fb = evaluate_oof_v11(fb_oof, panel, label=f"best+fam_bias_cal({gamma:g})")
        s32 = _eval_32f_v15(fb_oof, y_log, opened, panel.school_idx)
        print(f"  [fam_bias_32f] gamma={gamma:g} F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} GII={m_fb['family_rmsle']['GROCERY II']:.4f} LAD={m_fb['family_rmsle']['LADIESWEAR']:.4f}")
        if s32["f4_32f"] < pre_fb_32["f4_32f"] - 2e-5 and s32["seas_32f"] < pre_fb_32["seas_32f"] - 2e-5 and s32["all6_32f"] < pre_fb_32["all6_32f"] - 2e-5 and s32["score_32f"] < best_fb_32["score_32f"]:
            use_fam_bias_cal = True
            fam_bias_cfg = {"gamma": float(gamma), "shifts": fb_shifts.tolist()}
            best_fb_32 = s32
            best["oof"], best["metrics"] = fb_oof, m_fb
            print(f"  -> KEPT fam_bias_cal gamma={gamma:g}")

    # 4. Joint SCHOOL routing x Cross-seasonal Sierra calibration
    use_school_spec = False
    school_spec_cfg = None
    use_school_rank_route = False
    school_rank_cfg = None
    use_school_top6_simplex = False
    school_top6_cfg = None
    use_sierra_sch_cal = False
    sierra_sch_cfg = None
    pre_sch_oof = best["oof"]
    pre_sch_m = evaluate_oof_v11(pre_sch_oof, panel, verbose=False)
    best_joint_m, best_joint_key, best_joint_oof = pre_sch_m, _score_key_v15(pre_sch_m), pre_sch_oof

    sch_cands = [("no_route", pre_sch_oof, None, None, None, "panel_base")]
    sch_path = V13_DIR / "school_spec_v13.npz"
    if sch_path.is_file():
        sz = np.load(sch_path, allow_pickle=True)
        sch_oof_m = np.asarray(sz["oof_models"], dtype=np.float64)
        sch_test_m = np.asarray(sz["test_models"], dtype=np.float64)
        sch_names = [str(x) for x in sz["model_names"]]
        sch_rel = str(sch_path.relative_to(DATA_PROCESSED_DIR)).replace("\\", "/")
        sch_sha = sha256_file(sch_path)
        t_lookup = {nm: test_stack[i, :, :, panel.school_idx] for i, nm in enumerate(names)}
        for j, snm in enumerate(sch_names):
            t_lookup[snm] = sch_test_m[j]
        sierra_top7 = np.argsort(panel.raw_sales[1672:1688, :, panel.school_idx].mean(axis=0))[-7:]

        sb_oof, sb_w = _fit_school_specialist_blend(pre_sch_oof, sch_oof_m, y_log, opened, panel.school_idx, seasonal_weight=3.0, reg=0.05)
        sch_cands.append(("school_spec", sb_oof, {"rel_path": sch_rel, "sha256": sch_sha, "model_names": sch_names, "weights": sb_w.tolist()}, None, None, f"w={np.round(sb_w,3).tolist()}"))

        for tk in (2, 3, 4, 5):
            rr_oof, rr_sel = _fit_school_mean_rank_route(pre_sch_oof, oof_stack, names, sch_oof_m, sch_names, y_log, opened, panel.school_idx, topk=tk)
            sch7 = float(np.mean([np.expm1(t_lookup[nm][:, sierra_top7]).mean() for nm in rr_sel]))
            sch_cands.append((f"mean_rank_top{tk}", rr_oof, None, {"criterion": "mean_rank", "topk": int(tk), "selected_models": rr_sel, "school_spec_rel_path": sch_rel, "school_spec_sha256": sch_sha}, None, f"sel={rr_sel} SCH7={sch7:.1f}"))

        for reg_s in (0.05, 0.2, 0.5):
            t6_sch, t6_sel, t6_w = _fit_school_top6_simplex(oof_stack, names, sch_oof_m, sch_names, y_log, opened, panel.school_idx, reg=reg_s)
            t6_oof = pre_sch_oof.copy()
            t6_oof[:, :, :, panel.school_idx] = t6_sch
            sch7_6 = float(np.expm1(np.tensordot(t6_w, np.stack([t_lookup[nm][:, sierra_top7] for nm in t6_sel], 0), axes=(0, 0))).mean())
            sch_cands.append((f"school_top6_simplex({reg_s:g})", t6_oof, None, None, {"selected_models": t6_sel, "weights": t6_w.tolist(), "reg": float(reg_s), "school_spec_rel_path": sch_rel, "school_spec_sha256": sch_sha}, f"sel={t6_sel} w={np.round(t6_w,3).tolist()} SCH7={sch7_6:.1f}"))

    print("\n--- Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration Audit ---")
    for cname, coof, sspec_c, srank_c, st6_c, note in sch_cands:
        mr_raw = evaluate_oof_v11(coof, panel, verbose=False)
        for shrink in (0.0, 0.4, 0.6):
            if shrink == 0.0:
                joof, jsc = coof, None
            else:
                joof, jsc = _cross_seasonal_sierra_school_cal(coof, y_log, opened, panel, shrink=shrink)
                mr_cal = evaluate_oof_v11(joof, panel, verbose=False)
                if not (mr_cal["s15_open"] < mr_raw["s15_open"] and mr_cal["s16_open"] < mr_raw["s16_open"]):
                    continue
            mj = evaluate_oof_v11(joof, panel, verbose=False)
            jk = _score_key_v15(mj)
            tag = f"{cname}+sierra({shrink:g})" if shrink > 0 else cname
            print(f"  {tag:32s}: F4={mj['f4_all33']:.5f} (SCH={mj['f4_school']:.5f}) S15o={mj['s15_open']:.5f} S16o={mj['s16_open']:.5f} SeasO={mj['seasonal_open']:.5f} All6o={mj['all6_open']:.5f} | {note}")
            if jk < best_joint_key - 1e-5 and mj["f4_all33"] <= pre_sch_m["f4_all33"] + 1e-5 and mj["all6_open"] <= pre_sch_m["all6_open"] + 1e-5 and mj["seasonal_open"] <= pre_sch_m["seasonal_open"] + 5e-5:
                best_joint_key, best_joint_m, best_joint_oof = jk, mj, joof
                use_school_spec, school_spec_cfg = sspec_c is not None, sspec_c
                use_school_rank_route, school_rank_cfg = srank_c is not None, srank_c
                use_school_top6_simplex, school_top6_cfg = st6_c is not None, st6_c
                use_sierra_sch_cal, sierra_sch_cfg = jsc is not None, jsc

    if best_joint_oof is not pre_sch_oof:
        best["oof"], best["metrics"] = best_joint_oof, best_joint_m
        print(f"  -> KEPT JOINT SCHOOL: spec={use_school_spec} rank={use_school_rank_route} top6={use_school_top6_simplex} sierra_cal={use_sierra_sch_cal}")

    # 5. CV-gated HOME APPLIANCES log1p EB demand cap
    use_eb_cap = False
    eb_cap_cfg = None
    pre_cap_oof, pre_cap_m = best["oof"], best["metrics"]
    kw = {"ha_only": True, "thresh": 1.0, "min_h28": 0.0, "alpha": 5.0}
    cap_oof = apply_eb_cap_log1p(pre_cap_oof, panel, **kw)
    m_cap = evaluate_oof_v11(cap_oof, panel, label="best+eb_cap_ha_log1p")
    if m_cap["f4_all33"] < pre_cap_m["f4_all33"] - 3e-5 and m_cap["all6_open"] < pre_cap_m["all6_open"] - 2e-5 and m_cap["seasonal_open"] <= pre_cap_m["seasonal_open"] + 5e-5:
        use_eb_cap, eb_cap_cfg = True, kw
        best["oof"], best["metrics"] = cap_oof, m_cap
        print("  -> KEPT eb_cap_ha_log1p")

    bm = best["metrics"]
    print(
        f"\n>>> FINAL v15 WINNER: mode={best['mode']} meta_ridge={use_meta_ridge} promo_ridge={use_promo_split_ridge} "
        f"fam_bias={use_fam_bias_cal} school_rank={use_school_rank_route} school_top6={use_school_top6_simplex} "
        f"sierra_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f}\n"
        f"    vs v14 (F4=0.37272, SeasO=0.38287, All6o=0.37601): "
        f"dF4={bm['f4_all33']-0.37272:+.5f} dSeas={bm['seasonal_open']-0.38287:+.5f} dAll6={bm['all6_open']-0.37601:+.5f}"
    )

    manifest = {
        "version": "v15",
        "mode": best["mode"],
        "decoupled_32f": True,
        "reg_h": best["reg_h"],
        "reg_f": best["reg_f"],
        "reg_p": best["reg_p"],
        "horizon_bands": [list(b) for b in HORIZON_BANDS],
        "models": names,
        "model_rel_paths": rel_paths,
        "model_sha256": hashes,
        "global_weights": [float(x) for x in best["global_weights"]],
        "weights": best["global_weights"].tolist(),
        "horizon_weights": best["horizon_weights"].tolist() if best["horizon_weights"] is not None else None,
        "promo_weights": best["promo_weights"].tolist() if best["promo_weights"] is not None else None,
        "family_horizon_weights": best["family_horizon_weights"].tolist() if best["family_horizon_weights"] is not None else None,
        "use_meta_ridge": bool(use_meta_ridge),
        "meta_ridge_cfg": meta_ridge_cfg,
        "use_promo_split_ridge": bool(use_promo_split_ridge),
        "promo_split_ridge_cfg": promo_split_ridge_cfg,
        "use_fam_bias_cal": bool(use_fam_bias_cal),
        "fam_bias_cfg": fam_bias_cfg,
        "use_school_spec": bool(use_school_spec),
        "school_spec_cfg": school_spec_cfg,
        "use_school_rank_route": bool(use_school_rank_route),
        "school_rank_cfg": school_rank_cfg,
        "use_school_top6_simplex": bool(use_school_top6_simplex),
        "school_top6_cfg": school_top6_cfg,
        "use_sierra_sch_cal": bool(use_sierra_sch_cal),
        "sierra_sch_cfg": sierra_sch_cfg,
        "use_eb_cap_log1p": bool(use_eb_cap),
        "eb_cap_log1p_cfg": eb_cap_cfg,
        "use_school_route": False,
        "use_home_appl_eb_cap": False,
        "use_sparse_nonpromo_cal": False,
        "use_bias_cal": False,
        "families": [str(f) for f in panel.families],
        "metrics": bm,
        "per_model_metrics": {k: {mk: mv for mk, mv in v.items() if mk != "family_rmsle"} for k, v in per_model.items()},
        "residual_corr": corr.round(4).tolist(),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(V15_DIR / "oof_ensemble_v15.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V15_DIR / 'oof_ensemble_v15.npy'}.")


if __name__ == "__main__":
    main()
