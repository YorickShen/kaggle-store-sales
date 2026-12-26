"""Step 5a (v13): Second-Order Conditional Stacking + SCHOOL Specialist + Log1p EB Demand Cap.

Loads all `v13` full-panel models + clean `v11`/`v12` anchors + `school_spec_v13.npz` and runs
strict 6-fold nested LOFO in order:
  1. `global_simplex`
  2. `horizon_simplex` (`(0,2), (2,5), (5,10), (10,16)`)
  3. `family_horizon_simplex` (per-family x horizon_band shrunk toward horizon_simplex prior)
  4. `conditional_ridge_meta` (closed-form Gram Ridge predicting residual `y - p0` from strictly
     causal interactions: horizon, promo, sparsity, pred_std, eb_vel, p0 - q50_28, ultra-sparse p0)
  5. Dedicated `SCHOOL` specialist nested Simplex (3x weight on seasonal folds S15/S16) +
     cross-seasonal Sierra `SCHOOL` bias calibration (CV-gated on S15 & S16 individually!)
  6. Per-store `log1p`-space Empirical-Bayes demand cap (HA-only vs all-declining families)

All post-simplex stages are STRICTLY CV-gated (zero LB-tuned parameters).
Saves `reports/ensemble_summary_v13.json` and `data/processed/v13/oof_ensemble_v13.npy`.

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.ensemble_v13`.
"""

from __future__ import annotations

import argparse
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
from src.features_v12 import load_promos_v12

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
HORIZON_BANDS: tuple[tuple[int, int], ...] = ((0, 2), (2, 5), (5, 10), (10, 16))


def _score_key(m: dict) -> float:
    return 0.55 * m["f4_all33"] + 0.30 * m["all6_open"] + 0.15 * m["seasonal_open"]


def _eval_32f(oof: np.ndarray, y_log: np.ndarray, opened: np.ndarray, sch_idx: int) -> dict:
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[sch_idx] = False
    op32 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & m32[None, None, None, :]
    f4_32f = float(np.sqrt(np.mean((oof[:4][op32[:4]] - y_log[:4][op32[:4]]) ** 2)))
    s15_32f = float(np.sqrt(np.mean((oof[4][op32[4]] - y_log[4][op32[4]]) ** 2)))
    s16_32f = float(np.sqrt(np.mean((oof[5][op32[5]] - y_log[5][op32[5]]) ** 2)))
    seas_32f = float(np.sqrt(np.mean((oof[4:][op32[4:]] - y_log[4:][op32[4:]]) ** 2)))
    all6_32f = float(np.sqrt(np.mean((oof[op32] - y_log[op32]) ** 2)))
    return {
        "f4_32f": f4_32f,
        "s15_32f": s15_32f,
        "s16_32f": s16_32f,
        "seas_32f": seas_32f,
        "all6_32f": all6_32f,
        "score_32f": 0.55 * f4_32f + 0.30 * all6_32f + 0.15 * seas_32f,
    }


def _load_candidates(include_anchors: bool = True):
    names, paths, oofs, tests = [], {}, [], []
    # 1. All canonical v13 full-panel models
    for p in sorted(V13_DIR.glob("*.npz")):
        stem = p.stem
        if stem.startswith(("feats_", "school_spec_")):
            continue
        oof_m, test_m, _ = load_model_preds(stem, in_dir=V13_DIR)
        names.append(stem)
        paths[stem] = p
        oofs.append(oof_m)
        tests.append(test_m)

    # 2. Selected clean v11/v12 anchor models
    if include_anchors:
        anchors = (
            (V11_DIR, "nn_hurdle_matched_v11"),
            (V11_DIR, "nn_hurdle_store_v11"),
            (V11_DIR, "nn_panel_factor_v11"),
            (V11_DIR, "gbdt_xgb_hurdle_v11"),
            (V12_DIR, "nn_hurdle_store_v12"),
            (V12_DIR, "nn_adaptive_cal_v12"),
        )
        for d, stem in anchors:
            p = d / f"{stem}.npz"
            if p.is_file():
                oof_m, test_m, _ = load_model_preds(stem, in_dir=d)
                names.append(stem)
                paths[stem] = p
                oofs.append(oof_m)
                tests.append(test_m)
    return names, paths, oofs, tests


def _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4, fam_mask: np.ndarray | None = None):
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    if fam_mask is not None:
        op3 = op3 & fam_mask[None, None, None, :]
    nested = np.zeros_like(y_log, dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        m = op3[tr]
        X = np.stack([oof_stack[i, tr][m] for i in range(M)], axis=1)
        w = fit_simplex_weights(X, y_log[tr][m], reg=reg)
        nested[held] = blend_predictions(oof_stack[:, held], w)
    Xa = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wf = fit_simplex_weights(Xa, y_log[op3], reg=reg)
    return nested.astype(np.float32), wf


def _nested_horizon_simplex(oof_stack, y_log, opened, reg_h=0.05, fam_mask: np.ndarray | None = None):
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
        for lo, hi in HORIZON_BANDS:
            mb = op3[tr, lo:hi]
            Xb = np.stack([oof_stack[i, tr, lo:hi][mb] for i in range(M)], axis=1)
            yb = y_log[tr, lo:hi][mb]
            base_mse = float(np.mean((Xb @ wg - yb) ** 2))
            wb = fit_simplex_weights(Xb, yb, prior=wg, reg=reg_h * max(base_mse, 1e-4))
            nested[held, lo:hi] = blend_predictions(oof_stack[:, held, lo:hi], wb)

    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_f = fit_simplex_weights(Xga, y_log[op3], reg=1e-4)
    wh_f = []
    for lo, hi in HORIZON_BANDS:
        mb = op3[:, lo:hi]
        Xb = np.stack([oof_stack[i, :, lo:hi][mb] for i in range(M)], axis=1)
        yb = y_log[:, lo:hi][mb]
        base_mse = float(np.mean((Xb @ wg_f - yb) ** 2))
        wh_f.append(fit_simplex_weights(Xb, yb, prior=wg_f, reg=reg_h * max(base_mse, 1e-4)))
    return nested.astype(np.float32), wg_f, np.stack(wh_f, axis=0)


def _nested_family_horizon_simplex(oof_stack, y_log, opened, reg_h=0.05, reg_f=0.5, fam_mask: np.ndarray | None = None):
    """Per-(horizon_band, family) simplex shrunk toward that band's global horizon weight."""
    M = oof_stack.shape[0]
    B = len(HORIZON_BANDS)
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    if fam_mask is not None:
        op3 = op3 & fam_mask[None, None, None, :]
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
            for fi in range(N_FAMILIES):
                if fam_mask is not None and not fam_mask[fi]:
                    wbf = wb
                else:
                    mf = op3[tr, lo:hi, :, fi]
                    Xf = np.stack([oof_stack[i, tr, lo:hi, :, fi][mf] for i in range(M)], axis=1)
                    yf = y_log[tr, lo:hi, :, fi][mf]
                    bm_f = float(np.mean((Xf @ wb - yf) ** 2))
                    wbf = fit_simplex_weights(Xf, yf, prior=wb, reg=reg_f * max(bm_f, 1e-4))
                nested[held, lo:hi, :, fi] = np.tensordot(wbf, oof_stack[:, held, lo:hi, :, fi], axes=(0, 0))

    # Final frozen (B, 33, M) weights on all 6 folds
    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_f = fit_simplex_weights(Xga, y_log[op3], reg=1e-4)
    wh_f = np.zeros((B, M), dtype=np.float64)
    wfh_f = np.zeros((B, N_FAMILIES, M), dtype=np.float64)
    for bi, (lo, hi) in enumerate(HORIZON_BANDS):
        mb = op3[:, lo:hi]
        Xb = np.stack([oof_stack[i, :, lo:hi][mb] for i in range(M)], axis=1)
        yb = y_log[:, lo:hi][mb]
        wb = fit_simplex_weights(Xb, yb, prior=wg_f, reg=reg_h * max(float(np.mean((Xb @ wg_f - yb) ** 2)), 1e-4))
        wh_f[bi] = wb
        for fi in range(N_FAMILIES):
            if fam_mask is not None and not fam_mask[fi]:
                wfh_f[bi, fi] = wb
            else:
                mf = op3[:, lo:hi, :, fi]
                Xf = np.stack([oof_stack[i, :, lo:hi, :, fi][mf] for i in range(M)], axis=1)
                yf = y_log[:, lo:hi, :, fi][mf]
                bm_f = float(np.mean((Xf @ wb - yf) ** 2))
                wfh_f[bi, fi] = fit_simplex_weights(Xf, yf, prior=wb, reg=reg_f * max(bm_f, 1e-4))
    return nested.astype(np.float32), wg_f, wh_f, wfh_f


def build_meta_context_v13(panel) -> dict[str, dict[str, np.ndarray]]:
    """Strictly causal per-fold & TEST context arrays for conditional Ridge meta-learner."""
    ctx = {}
    for fs in ALL_FOLDS_AND_TEST:
        cut = fs.cutoff
        ff = np.load(V13_DIR / f"feats_{fs.name}.npz")
        ebv = ff["eb_vel"][cut].astype(np.float64)  # (54, 33)
        q50 = ff["q50_28"][cut].astype(np.float64)  # (54, 33)
        promos_h = load_promos_v12(panel, fs.name)[fs.val_start : fs.val_end + 1]
        is_promo = (promos_h > 0.0).astype(np.float64)

        # Causal ADI_91 & trailing 180d zero rate strictly < cutoff
        op91 = panel.opened[max(0, cut - 91) : cut, :, None]
        pos91 = ((panel.raw_sales[max(0, cut - 91) : cut] > 0.0) & op91).sum(axis=0)
        adi91 = np.clip(op91.sum(axis=0) / np.maximum(pos91, 0.5), 1.0, 91.0)
        is_sparse = (adi91 > 2.5).astype(np.float64)

        lo180 = max(0, cut - 180)
        op180 = panel.opened[lo180:cut, :, None]
        zrate180 = ((panel.raw_sales[lo180:cut] == 0.0) & op180).sum(axis=0) / np.maximum(op180.sum(axis=0), 1.0)
        is_np_ultra = ((promos_h == 0.0) & (zrate180[None, :, :] > 0.85)).astype(np.float64)

        ctx[fs.name] = {
            "is_promo": is_promo,
            "is_sparse": is_sparse,
            "eb_vel": ebv,
            "q50_28": q50,
            "is_np_ultra": is_np_ultra,
        }
    return ctx


def build_meta_matrix(preds_fold: np.ndarray, p0_fold: np.ndarray, c_fold: dict[str, np.ndarray]) -> np.ndarray:
    """preds_fold: (M, 16, 54, 33), p0_fold: (16, 54, 33) -> X: (16*54*33, 4*M + 4)."""
    M = preds_fold.shape[0]
    diff = preds_fold - p0_fold[None]  # (M, 16, 54, 33)
    h_norm = ((np.arange(HORIZON, dtype=np.float64) + 1.0) / float(HORIZON) - 0.5)[:, None, None]
    is_p = c_fold["is_promo"]
    is_sp = c_fold["is_sparse"][None, :, :]
    p_std = np.std(preds_fold, axis=0)
    ebv = np.broadcast_to(c_fold["eb_vel"][None, :, :], p0_fold.shape)
    p0_q = p0_fold - c_fold["q50_28"][None, :, :]
    np_u = c_fold["is_np_ultra"]

    blocks = [
        diff.reshape(M, -1).T,
        (diff * h_norm[None]).reshape(M, -1).T,
        (diff * is_p[None]).reshape(M, -1).T,
        (diff * is_sp[None]).reshape(M, -1).T,
        np.column_stack([p_std.ravel(), ebv.ravel(), p0_q.ravel(), np_u.ravel()]),
    ]
    return np.concatenate(blocks, axis=1).astype(np.float64)


def _run_conditional_ridge_lofo(
    oof_stack: np.ndarray,
    p0_oof: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    meta_ctx: dict[str, dict[str, np.ndarray]],
    alpha: float,
    fam_mask: np.ndarray | None = None,
):
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    if fam_mask is not None:
        op3 = op3 & fam_mask[None, None, None, :]
    X_folds = []
    r_folds = []
    m_folds = []
    for f in FOLDS_V11:
        X_folds.append(build_meta_matrix(oof_stack[:, f.index], p0_oof[f.index], meta_ctx[f.name]))
        r_folds.append((y_log[f.index] - p0_oof[f.index]).ravel())
        m_folds.append(op3[f.index].ravel())

    D = X_folds[0].shape[1]
    eye = np.eye(D, dtype=np.float64)
    out = p0_oof.copy().astype(np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        Xtr = np.concatenate([X_folds[k][m_folds[k]] for k in tr], axis=0)
        rtr = np.concatenate([r_folds[k][m_folds[k]] for k in tr], axis=0)
        mu = Xtr.mean(axis=0)
        sd = np.maximum(Xtr.std(axis=0), 1e-6)
        Xs = (Xtr - mu) / sd
        beta = np.linalg.solve(Xs.T @ Xs + alpha * eye, Xs.T @ rtr)
        Xev = (X_folds[held] - mu) / sd
        pred_h = np.clip(p0_oof[held].ravel() + (Xev @ beta), 0.0, 18.0).reshape(HORIZON, N_STORES, N_FAMILIES)
        if fam_mask is not None:
            for fi in range(N_FAMILIES):
                if fam_mask[fi]:
                    out[held, :, :, fi] = pred_h[:, :, fi]
        else:
            out[held] = pred_h

    # Final frozen Ridge fit on all 6 folds
    Xall = np.concatenate([X_folds[k][m_folds[k]] for k in range(len(FOLDS_V11))], axis=0)
    rall = np.concatenate([r_folds[k][m_folds[k]] for k in range(len(FOLDS_V11))], axis=0)
    mu_a = Xall.mean(axis=0)
    sd_a = np.maximum(Xall.std(axis=0), 1e-6)
    Xsa = (Xall - mu_a) / sd_a
    beta_a = np.linalg.solve(Xsa.T @ Xsa + alpha * eye, Xsa.T @ rall)
    cfg = {
        "alpha": float(alpha),
        "exclude_school": bool(fam_mask is not None),
        "mu": mu_a.tolist(),
        "sd": sd_a.tolist(),
        "beta": beta_a.tolist(),
    }
    return out.astype(np.float32), cfg


def _fit_school_specialist_blend(
    base_oof: np.ndarray,
    sch_oof_models: np.ndarray,  # (4, 6, 16, 54)
    y_log: np.ndarray,
    opened: np.ndarray,
    sch_idx: int,
    seasonal_weight: float = 3.0,
    reg: float = 0.05,
):
    """Nested regularized Simplex combining `[base_panel_SCH, 4 SCHOOL specialist models]`."""
    K = sch_oof_models.shape[0] + 1
    prior = np.array([0.60] + [0.40 / sch_oof_models.shape[0]] * sch_oof_models.shape[0], dtype=np.float64)
    cand = np.concatenate([base_oof[:, :, :, sch_idx][None], sch_oof_models], axis=0).astype(np.float64)  # (K, 6, 16, 54)
    ys = y_log[:, :, :, sch_idx].astype(np.float64)
    fold_w = np.array([1.0, 1.0, 1.0, 1.0, seasonal_weight, seasonal_weight], dtype=np.float64)

    out = base_oof.copy().astype(np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        Xs, ys_l, ws_l = [], [], []
        for k in tr:
            mk = opened[k]
            Xs.append(np.stack([cand[i, k][mk] for i in range(K)], axis=1))
            ys_l.append(ys[k][mk])
            ws_l.append(np.full(int(mk.sum()), np.sqrt(fold_w[k]), dtype=np.float64))
        Xtr = np.concatenate(Xs, axis=0)
        ytr = np.concatenate(ys_l, axis=0)
        sw = np.concatenate(ws_l, axis=0)
        bm = float(np.mean((Xtr @ prior - ytr) ** 2))
        w = fit_simplex_weights(Xtr * sw[:, None], ytr * sw, prior=prior, reg=reg * max(bm, 1e-4))
        out[held, :, :, sch_idx] = np.tensordot(w, cand[:, held], axes=(0, 0))

    # Final frozen weights on all 6 folds
    Xs, ys_l, ws_l = [], [], []
    for k in range(len(FOLDS_V11)):
        mk = opened[k]
        Xs.append(np.stack([cand[i, k][mk] for i in range(K)], axis=1))
        ys_l.append(ys[k][mk])
        ws_l.append(np.full(int(mk.sum()), np.sqrt(fold_w[k]), dtype=np.float64))
    Xall = np.concatenate(Xs, axis=0)
    yall = np.concatenate(ys_l, axis=0)
    sw = np.concatenate(ws_l, axis=0)
    bm = float(np.mean((Xall @ prior - yall) ** 2))
    wf = fit_simplex_weights(Xall * sw[:, None], yall * sw, prior=prior, reg=reg * max(bm, 1e-4))
    return out.astype(np.float32), wf


def _fit_school_mean_rank_route(
    base_oof: np.ndarray,
    oof_stack: np.ndarray,
    names: list[str],
    sch_oof_models: np.ndarray,
    sch_names: list[str],
    y_log: np.ndarray,
    opened: np.ndarray,
    sch_idx: int,
    topk: int = 4,
):
    """Strictly nested Friedman mean-rank top-K routing over panel + SCHOOL specialist models."""
    cand = np.concatenate([oof_stack[:, :, :, :, sch_idx], sch_oof_models], axis=0).astype(np.float64)
    cand_names = list(names) + list(sch_names)
    K = cand.shape[0]
    ys = y_log[:, :, :, sch_idx].astype(np.float64)
    fold_rmsle = np.array(
        [[float(np.sqrt(np.mean((cand[i, k][opened[k]] - ys[k][opened[k]]) ** 2))) for k in range(len(FOLDS_V11))] for i in range(K)],
        dtype=np.float64,
    )
    out = base_oof.copy().astype(np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        ranks = np.argsort(np.argsort(fold_rmsle[:, tr], axis=0), axis=0).astype(np.float64)
        idx = np.argsort(ranks.mean(axis=1))[:topk]
        out[held, :, :, sch_idx] = cand[idx, held].mean(axis=0)
    ranks_all = np.argsort(np.argsort(fold_rmsle, axis=0), axis=0).astype(np.float64)
    selected_models = [cand_names[j] for j in np.argsort(ranks_all.mean(axis=1))[:topk]]
    return out.astype(np.float32), selected_models


def _cross_seasonal_sierra_school_cal(
    oof: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    panel,
    shrink: float = 0.5,
):
    """Cross-seasonal Sierra SCHOOL bias fix (only modifies S15, S16, TEST — never F1..F4!)."""
    sch = panel.school_idx
    sierra = panel.is_sierra > 0.5
    out = oof.copy().astype(np.float64)
    # Held S15 (4) uses ONLY S16 (5); held S16 (5) uses ONLY S15 (4)
    for held, src in ((4, 5), (5, 4)):
        mk = opened[src] & sierra[None, :]
        bias_src = float(np.mean((oof[src, :, :, sch] - y_log[src, :, :, sch])[mk]))
        out[held, :, sierra, sch] = np.clip(out[held, :, sierra, sch] - shrink * bias_src, 0.0, 18.0)

    # For TEST, average S15 & S16 residuals
    b15 = float(np.mean((oof[4, :, :, sch] - y_log[4, :, :, sch])[opened[4] & sierra[None, :]]))
    b16 = float(np.mean((oof[5, :, :, sch] - y_log[5, :, :, sch])[opened[5] & sierra[None, :]]))
    shift_test = float(shrink * 0.5 * (b15 + b16))
    return out.astype(np.float32), {"shrink": float(shrink), "b15": b15, "b16": b16, "shift_test": shift_test}


def apply_eb_cap_log1p(
    oof: np.ndarray,
    panel,
    ha_only: bool = True,
    thresh: float = 1.0,
    min_h28: float = 0.0,
    alpha: float = 5.0,
):
    """Per-store `log1p`-space Empirical-Bayes demand cap strictly using pre-cutoff data."""
    out = oof.copy().astype(np.float64)
    fam_indices = [panel.family_to_idx["HOME APPLIANCES"]] if ha_only else list(range(N_FAMILIES))
    for f in FOLDS_V11:
        cut = f.cutoff
        op7 = panel.opened[cut - 7 : cut]
        op28 = panel.opened[cut - 28 : cut]
        if not op7.any() or not op28.any():
            continue
        for fi in fam_indices:
            wk = panel.log_sales[cut - 7 : cut, :, fi]
            h28 = panel.log_sales[cut - 28 : cut, :, fi]
            wk_m = float(wk[op7].mean())
            h28_m = float(h28[op28].mean())
            if h28_m > min_h28 and wk_m < thresh * h28_m:
                wk_sum = (wk * op7).sum(axis=0)
                wk_cnt = op7.sum(axis=0).astype(np.float64)
                level = (wk_sum + alpha * wk_m) / (wk_cnt + alpha)
                factor = float(np.sqrt(wk_m / max(h28_m, 1e-8)))
                out[f.index, :, :, fi] = np.minimum(out[f.index, :, :, fi], level[None, :] * factor)
    return out.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-anchors", action="store_true")
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v13.json"))
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates(include_anchors=not args.no_anchors)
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
    short = [n.replace("gbdt_", "g_").replace("nn_", "n_").replace("_v13", "").replace("_v12", "_2").replace("_v11", "_1")[:10] for n in names]
    print(f"{'':11s}" + " ".join(f"{s[:6]:>6s}" for s in short))
    for i, s in enumerate(short):
        print(f"{s:11s}" + " ".join(f"{corr[i, j]:6.3f}" for j in range(len(names))))

    # Sub-family checks
    v13_idx = [i for i, n in enumerate(names) if n.endswith("_v13")]
    gb13_idx = [i for i, n in enumerate(names) if n.startswith("gbdt_") and n.endswith("_v13")]
    nn13_idx = [i for i, n in enumerate(names) if n.startswith("nn_") and n.endswith("_v13")]
    print("\n================ ENSEMBLE BENCHMARK (STRICT NESTED 6-FOLD LOFO) ================")
    if gb13_idx:
        evaluate_oof_v11(oof_stack[gb13_idx].mean(axis=0), panel, label="eq_gbdt_v13")
    if nn13_idx:
        evaluate_oof_v11(oof_stack[nn13_idx].mean(axis=0), panel, label="eq_nn_v13")
    if v13_idx:
        g13_oof, _ = _nested_global_simplex(oof_stack[v13_idx], y_log, opened)
        evaluate_oof_v11(g13_oof, panel, label="global_simplex_v13_only")

    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False

    # 1. Global simplex (decoupled 32f)
    g_oof, g_w = _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="global_simplex_32f")
    best_32 = _eval_32f(g_oof, y_log, opened, panel.school_idx)
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f}")
    print("  Global 32f weights (> 0.005):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.005:
            print(f"    {n:26s}: {w:.4f}")

    best = {
        "mode": "global_simplex",
        "reg_h": None,
        "reg_f": None,
        "global_weights": g_w,
        "horizon_weights": None,
        "family_horizon_weights": None,
        "oof": g_oof,
        "metrics": m_g,
    }

    # 2. Horizon-bucket regularized simplex (decoupled 32f)
    for reg_h in (0.01, 0.05, 0.15, 0.5):
        h_oof, h_wg, h_wh = _nested_horizon_simplex(oof_stack, y_log, opened, reg_h=reg_h, fam_mask=m32)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"horizon_simplex_32f_reg={reg_h:g}")
        s32 = _eval_32f(h_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if (
            s32["score_32f"] < best_32["score_32f"] - 1e-5
            and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5
            and s32["seas_32f"] <= best_32["seas_32f"] + 5e-5
        ):
            best_32 = s32
            best = {
                "mode": "horizon_simplex",
                "reg_h": reg_h,
                "reg_f": None,
                "global_weights": h_wg,
                "horizon_weights": h_wh,
                "family_horizon_weights": None,
                "oof": h_oof,
                "metrics": m_h,
            }

    # 3. Family x Horizon regularized simplex (decoupled 32f)
    base_reg_h = best["reg_h"] if best["reg_h"] is not None else 0.05
    for reg_f in (0.05, 0.2, 0.5, 1.5):
        fh_oof, fh_wg, fh_wh, fh_wf = _nested_family_horizon_simplex(oof_stack, y_log, opened, reg_h=base_reg_h, reg_f=reg_f, fam_mask=m32)
        m_fh = evaluate_oof_v11(fh_oof, panel, label=f"fam_h_simplex_32f_reg=({base_reg_h:g},{reg_f:g})")
        s32 = _eval_32f(fh_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if (
            s32["score_32f"] < best_32["score_32f"] - 1e-5
            and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5
            and s32["seas_32f"] <= best_32["seas_32f"] + 5e-5
        ):
            best_32 = s32
            best = {
                "mode": "family_horizon_simplex",
                "reg_h": base_reg_h,
                "reg_f": reg_f,
                "global_weights": fh_wg,
                "horizon_weights": fh_wh,
                "family_horizon_weights": fh_wf,
                "oof": fh_oof,
                "metrics": m_fh,
            }

    # 4. Second-Order Conditional Ridge Meta-Stacker (strictly 32f, CV-gated!)
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    if (V13_DIR / "feats_F1.npz").is_file():
        meta_ctx = build_meta_context_v13(panel)
        pre_mr_32 = _eval_32f(p0_oof, y_log, opened, panel.school_idx)
        best_mr_32 = pre_mr_32
        for alpha in (2000.0, 3000.0, 5000.0, 10000.0):
            mr_oof, mr_cfg = _run_conditional_ridge_lofo(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx, alpha=alpha, fam_mask=m32
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"cond_ridge_32f_alpha={alpha:g}")
            s32 = _eval_32f(mr_oof, y_log, opened, panel.school_idx)
            print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
            if (
                s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5
                and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5
                and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 2e-5
                and s32["score_32f"] < best_mr_32["score_32f"]
            ):
                use_meta_ridge = True
                meta_ridge_cfg = mr_cfg
                best_mr_32 = s32
                best["oof"] = mr_oof
                best["metrics"] = m_mr
                print(f"  -> KEPT 32f conditional Ridge meta-stacker alpha={alpha:g}")

    # 5a. Dedicated SCHOOL routing: compare specialist simplex vs Friedman mean-rank top-K
    use_school_spec = False
    school_spec_cfg = None
    use_school_rank_route = False
    school_rank_cfg = None
    sch_path = V13_DIR / "school_spec_v13.npz"
    if sch_path.is_file():
        sz = np.load(sch_path, allow_pickle=True)
        sch_oof_m = np.asarray(sz["oof_models"], dtype=np.float64)
        sch_names = [str(x) for x in sz["model_names"]]
        sch_rel = str(sch_path.relative_to(DATA_PROCESSED_DIR)).replace("\\", "/")
        sch_sha = sha256_file(sch_path)
        pre_sch_oof = best["oof"]
        pre_sch_m = evaluate_oof_v11(pre_sch_oof, panel, label="pre_school_route", verbose=False)

        sb_oof, sb_w = _fit_school_specialist_blend(pre_sch_oof, sch_oof_m, y_log, opened, panel.school_idx, seasonal_weight=3.0, reg=0.05)
        m_sb = evaluate_oof_v11(sb_oof, panel, label="best+school_spec_v13")
        print(f"  SCHOOL specialist weights ([base, {', '.join(sch_names)}]): {np.round(sb_w, 4).tolist()}")
        if (
            m_sb["f4_all33"] < pre_sch_m["f4_all33"] - 1e-5
            and m_sb["all6_open"] < pre_sch_m["all6_open"] - 1e-5
            and m_sb["seasonal_open"] <= pre_sch_m["seasonal_open"] + 5e-5
            and _score_key(m_sb) < _score_key(best["metrics"])
        ):
            use_school_spec = True
            use_school_rank_route = False
            school_spec_cfg = {
                "rel_path": sch_rel,
                "sha256": sch_sha,
                "model_names": sch_names,
                "weights": sb_w.tolist(),
            }
            school_rank_cfg = None
            best["oof"] = sb_oof
            best["metrics"] = m_sb
            print("  -> KEPT SCHOOL specialist blend!")

        for tk in (2, 3, 4):
            rr_oof, rr_sel = _fit_school_mean_rank_route(
                pre_sch_oof, oof_stack, names, sch_oof_m, sch_names, y_log, opened, panel.school_idx, topk=tk
            )
            m_rr = evaluate_oof_v11(rr_oof, panel, label=f"best+school_mean_rank_top{tk}")
            print(f"  SCHOOL mean-rank top-{tk} selected: {rr_sel}")
            if (
                m_rr["f4_all33"] < pre_sch_m["f4_all33"] - 1e-5
                and m_rr["all6_open"] < pre_sch_m["all6_open"] - 1e-5
                and m_rr["seasonal_open"] <= pre_sch_m["seasonal_open"] + 5e-5
                and _score_key(m_rr) < _score_key(best["metrics"])
            ):
                use_school_spec = False
                school_spec_cfg = None
                use_school_rank_route = True
                school_rank_cfg = {
                    "criterion": "mean_rank",
                    "topk": int(tk),
                    "selected_models": rr_sel,
                    "school_spec_rel_path": sch_rel,
                    "school_spec_sha256": sch_sha,
                }
                best["oof"] = rr_oof
                best["metrics"] = m_rr
                print(f"  -> KEPT SCHOOL mean-rank top-{tk} routing!")

    # 5b. Cross-seasonal Sierra SCHOOL bias calibration (only touches S15, S16, TEST!)
    use_sierra_sch_cal = False
    sierra_sch_cfg = None
    pre_sc_oof = best["oof"]
    pre_sc_m = best["metrics"]
    for shrink in (0.4, 0.6):
        sc_oof, sc_info = _cross_seasonal_sierra_school_cal(pre_sc_oof, y_log, opened, panel, shrink=shrink)
        m_sc = evaluate_oof_v11(sc_oof, panel, label=f"best+sierra_sch_cal({shrink})")
        if (
            m_sc["seasonal_open"] <= pre_sc_m["seasonal_open"] - 3e-4
            and m_sc["s15_open"] < pre_sc_m["s15_open"]
            and m_sc["s16_open"] < pre_sc_m["s16_open"]
            and m_sc["seasonal_open"] < best["metrics"]["seasonal_open"]
        ):
            use_sierra_sch_cal = True
            sierra_sch_cfg = sc_info
            best["oof"] = sc_oof
            best["metrics"] = m_sc
            print(f"  -> KEPT cross-seasonal Sierra SCHOOL cal shrink={shrink} (test shift={sc_info['shift_test']:+.4f})")

    # 6. Per-store log1p-space Empirical-Bayes demand cap (HA-only vs all-declining families)
    use_eb_cap = False
    eb_cap_cfg = None
    pre_cap_oof = best["oof"]
    pre_cap_m = best["metrics"]
    for label, kw in (
        ("eb_cap_ha_log1p", {"ha_only": True, "thresh": 1.0, "min_h28": 0.0, "alpha": 5.0}),
        ("eb_cap_all_log1p", {"ha_only": False, "thresh": 0.72, "min_h28": 0.05, "alpha": 5.0}),
    ):
        cap_oof = apply_eb_cap_log1p(pre_cap_oof, panel, **kw)
        m_cap = evaluate_oof_v11(cap_oof, panel, label=f"best+{label}")
        if (
            m_cap["f4_all33"] < pre_cap_m["f4_all33"] - 3e-5
            and m_cap["all6_open"] < pre_cap_m["all6_open"] - 2e-5
            and m_cap["seasonal_open"] <= pre_cap_m["seasonal_open"] + 5e-5
            and _score_key(m_cap) < _score_key(best["metrics"])
        ):
            use_eb_cap = True
            eb_cap_cfg = kw
            best["oof"] = cap_oof
            best["metrics"] = m_cap
            print(f"  -> KEPT {label}")

    bm = best["metrics"]
    print(
        f"\n>>> FINAL v13 WINNER: mode={best['mode']} reg_h={best['reg_h']} reg_f={best['reg_f']} "
        f"decoupled_32f=True meta_ridge={use_meta_ridge} school_spec={use_school_spec} "
        f"school_rank_route={use_school_rank_route} sierra_sch_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f}\n"
        f"    vs v12 (F4=0.37382, SeasO=0.38474, All6o=0.37737): "
        f"dF4={bm['f4_all33']-0.37382:+.5f} dSeas={bm['seasonal_open']-0.38474:+.5f} dAll6={bm['all6_open']-0.37737:+.5f}"
    )

    manifest = {
        "version": "v13",
        "mode": best["mode"],
        "decoupled_32f": True,
        "reg_h": best["reg_h"],
        "reg_f": best["reg_f"],
        "horizon_bands": [list(b) for b in HORIZON_BANDS],
        "models": names,
        "model_rel_paths": rel_paths,
        "model_sha256": hashes,
        "global_weights": [float(x) for x in best["global_weights"]],
        "weights": best["global_weights"].tolist(),
        "horizon_weights": best["horizon_weights"].tolist() if best["horizon_weights"] is not None else None,
        "family_horizon_weights": best["family_horizon_weights"].tolist() if best["family_horizon_weights"] is not None else None,
        "use_meta_ridge": bool(use_meta_ridge),
        "meta_ridge_cfg": meta_ridge_cfg,
        "use_school_spec": bool(use_school_spec),
        "school_spec_cfg": school_spec_cfg,
        "use_school_rank_route": bool(use_school_rank_route),
        "school_rank_cfg": school_rank_cfg,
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
    np.save(V13_DIR / "oof_ensemble_v13.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V13_DIR / 'oof_ensemble_v13.npy'}.")


if __name__ == "__main__":
    main()
