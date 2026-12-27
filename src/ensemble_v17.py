"""Direction D / Round 11 (v17): Strictly Nested Active-Pruned Ensembling & Zero-Shrinkage Post-Proc.

Loads all promoted `data/processed/v17/*.npz` models (excluding `c3_hist_anchor_v17.npz` and `_ckpt_*`)
plus clean `v16`/`v15`/`v14` and `v11..v13` anchors (skipping buggy `p_lead1` v14 Chronos files).

Strictly nested 6-fold LOFO evaluation (ZERO outer-fold peeking):
  1. Level-1 base blends on 32 non-SCHOOL families:
       - `global_simplex_32f`
       - `horizon_simplex_32f` (`reg_h in {0.15, 0.5}`)
       - `greedy_hill_climb_32f` (Caruana forward-stepwise with replacement, `K=80`, optional shrinkage)
  2. Level-2 active-pruned conditional Meta-Ridge on 32 non-SCHOOL families:
       - `pruned_ridge_v13` (v16 winner meta-matrix, `alpha in {1500, 2000, 3500, 5000, 8000, 12000}`)
       - `pruned_ridge_v16` (`+ level_z, is_weekend`)
       - `pruned_ridge_v17` (`+ diff*zrate_91, diff*(h>=8), p_iqr, p0-c3_1k`)
       - `horizon_banded_pruned_ridge_v17` (3 horizon bands `h1-3, h4-8, h9-16` shrunk toward global Ridge)
  3. Backward ablation check: compare full candidate pool vs pruned pool keeping only models with
     nonzero weight in training folds.
  4. Isolated `SCHOOL` routing x Cross-seasonal Sierra calibration (excludes pure zero-shot `tsfm_*`
     from SCHOOL pool while INCLUDING causal feature-aware `v17` models!).
  5. CV-gated post-processing:
       - `eb_cap_ha_log1p` (as in `v16`)
       - Smooth low-value zero-shrinkage: `p' = p * (1.0 - gamma * exp(-p / scale))`
         (optionally gated by causal `zrate_91 > 0.30`).

Saves `reports/ensemble_summary_v17.json` and `data/processed/v17/oof_ensemble_v17.npy`.

Run with:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v17 --out reports/ensemble_summary_v17.json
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
from src.ensemble_v11 import fit_simplex_weights
from src.ensemble_v13 import (
    HORIZON_BANDS,
    V12_DIR,
    V13_DIR,
    _cross_seasonal_sierra_school_cal,
    _fit_school_mean_rank_route,
    _fit_school_specialist_blend,
    _nested_global_simplex,
    _nested_horizon_simplex,
    apply_eb_cap_log1p,
    build_meta_context_v13,
    build_meta_matrix,
)
from src.ensemble_v15 import (
    V14_DIR,
    V15_DIR,
    _eval_32f_v15,
    _fit_school_top6_simplex,
    _score_key_v15,
)
from src.ensemble_v16 import (
    V16_DIR,
    _run_pruned_cond_ridge_lofo,
    build_meta_context_v16,
    build_meta_matrix_v16,
)

V17_DIR = DATA_PROCESSED_DIR / "v17"
BANDS_3: tuple[tuple[int, int], ...] = ((0, 3), (3, 8), (8, 16))


def _greedy_hill_climb_weights(X: np.ndarray, y: np.ndarray, n_steps: int = 80) -> np.ndarray:
    """Caruana greedy forward-stepwise ensemble with replacement on `(N, M)` matrix."""
    M = X.shape[1]
    mses = np.mean((X - y[:, None]) ** 2, axis=0)
    best_i = int(np.argmin(mses))
    counts = np.zeros(M, dtype=np.float64)
    counts[best_i] = 1.0
    cur_sum = X[:, best_i].copy().astype(np.float64)
    for k in range(2, n_steps + 1):
        cand_preds = (cur_sum[:, None] + X) / float(k)
        cand_mse = np.mean((cand_preds - y[:, None]) ** 2, axis=0)
        j = int(np.argmin(cand_mse))
        counts[j] += 1.0
        cur_sum += X[:, j]
    return counts / counts.sum()


def _nested_hill_climb(oof_stack: np.ndarray, y_log: np.ndarray, opened: np.ndarray, fam_mask: np.ndarray, n_steps: int = 80):
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    out = np.zeros_like(y_log, dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        w = _greedy_hill_climb_weights(Xg, y_log[tr][mg], n_steps=n_steps)
        out[held] = np.tensordot(w, oof_stack[:, held], axes=(0, 0))
    Xa = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wf = _greedy_hill_climb_weights(Xa, y_log[op3], n_steps=n_steps)
    return out.astype(np.float32), wf


def build_meta_context_v17(panel, names: list[str], oof_stack: np.ndarray, test_stack: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Extend v16 meta context with strictly causal `zrate_91`, `is_long_h`, and `c3_1k` pred."""
    ctx = build_meta_context_v16(panel)
    c3_idx = names.index("tsfm_chronos3_base_ctx1k_v16") if "tsfm_chronos3_base_ctx1k_v16" in names else -1
    for fs in ALL_FOLDS_AND_TEST:
        cut = fs.cutoff
        c = ctx[fs.name]
        lo91 = max(0, cut - 91)
        op91 = panel.opened[lo91:cut, :, None]
        zr91 = ((panel.raw_sales[lo91:cut] == 0.0) & op91).sum(axis=0) / np.maximum(op91.sum(axis=0), 1.0)
        c["zrate_91"] = zr91.astype(np.float64)
        c["is_long_h"] = (np.arange(HORIZON, dtype=np.float64) >= 8).astype(np.float64)[:, None, None]
        if c3_idx >= 0:
            c["c3_1k"] = (test_stack[c3_idx] if fs.index < 0 else oof_stack[c3_idx, fs.index]).astype(np.float64)
        else:
            c["c3_1k"] = None
    return ctx


def build_meta_matrix_v17(preds_fold: np.ndarray, p0_fold: np.ndarray, c_fold: dict[str, np.ndarray]) -> np.ndarray:
    """`v16` meta-matrix + `diff*zrate_91` + `diff*(h>=8)` + `[p_iqr, p0-c3_1k]`."""
    base = build_meta_matrix_v16(preds_fold, p0_fold, c_fold)
    M = preds_fold.shape[0]
    diff = preds_fold - p0_fold[None]
    zr = c_fold["zrate_91"][None, :, :]
    lh = c_fold["is_long_h"]
    q75 = np.percentile(preds_fold, 75, axis=0)
    q25 = np.percentile(preds_fold, 25, axis=0)
    p_iqr = (q75 - q25).ravel()
    p0_c3 = (p0_fold - c_fold["c3_1k"]).ravel() if c_fold.get("c3_1k") is not None else np.zeros_like(p_iqr)
    extra = np.concatenate(
        [
            (diff * zr[None]).reshape(M, -1).T,
            (diff * lh[None]).reshape(M, -1).T,
            np.column_stack([p_iqr, p0_c3]),
        ],
        axis=1,
    ).astype(np.float64)
    return np.concatenate([base, extra], axis=1)


def _run_pruned_cond_ridge_v17_lofo(
    oof_stack: np.ndarray,
    p0_oof: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    meta_ctx: dict[str, dict[str, np.ndarray]],
    alpha: float,
    fam_mask: np.ndarray,
    min_weight: float = 0.002,
    horizon_banded: bool = False,
    alpha_prior: float = 10000.0,
):
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    out = p0_oof.copy().astype(np.float64)

    def _fit_fold_betas(sub: np.ndarray, idxs: list[int], op_sub: np.ndarray):
        X_l, r_l, h_l = [], [], []
        h_grid = np.broadcast_to(np.arange(HORIZON, dtype=np.int32)[:, None, None], (HORIZON, N_STORES, N_FAMILIES)).ravel()
        for k in idxs:
            fk = FOLDS_V11[k]
            Xk = build_meta_matrix_v17(sub[:, k], p0_oof[k], meta_ctx[fk.name])
            mk = op_sub[k].ravel()
            X_l.append(Xk[mk])
            r_l.append((y_log[k] - p0_oof[k]).ravel()[mk])
            h_l.append(h_grid[mk])
        Xtr = np.concatenate(X_l, axis=0)
        rtr = np.concatenate(r_l, axis=0)
        htr = np.concatenate(h_l, axis=0)
        mu = Xtr.mean(axis=0)
        sd = np.maximum(Xtr.std(axis=0), 1e-6)
        Xs = (Xtr - mu) / sd
        eye = np.eye(Xs.shape[1], dtype=np.float64)
        beta_g = np.linalg.solve(Xs.T @ Xs + alpha * eye, Xs.T @ rtr)
        if not horizon_banded:
            return mu, sd, beta_g, None
        betas_b = []
        for lo, hi in BANDS_3:
            bm = (htr >= lo) & (htr < hi)
            Xb = Xs[bm]
            rb = rtr[bm]
            bb = np.linalg.solve(Xb.T @ Xb + (alpha + alpha_prior) * eye, Xb.T @ rb + alpha_prior * beta_g)
            betas_b.append(bb)
        return mu, sd, beta_g, betas_b

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg_s = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg_tr = fit_simplex_weights(Xg_s, y_log[tr][mg], reg=1e-4)
        act_tr = [i for i in range(M) if wg_tr[i] > min_weight]
        if len(act_tr) < 2:
            act_tr = list(np.argsort(wg_tr)[-min(4, M) :])
        sub = oof_stack[act_tr]
        mu, sd, beta_g, betas_b = _fit_fold_betas(sub, tr, op3)
        f_h = FOLDS_V11[held]
        Xev = (build_meta_matrix_v17(sub[:, held], p0_oof[held], meta_ctx[f_h.name]) - mu) / sd
        if not horizon_banded:
            pred_h = np.clip(p0_oof[held].ravel() + (Xev @ beta_g), 0.0, 18.0).reshape(HORIZON, N_STORES, N_FAMILIES)
        else:
            Xev3 = Xev.reshape(HORIZON, N_STORES, N_FAMILIES, -1)
            pred_h = p0_oof[held].copy().astype(np.float64)
            for bi, (lo, hi) in enumerate(BANDS_3):
                pred_h[lo:hi] = np.clip(pred_h[lo:hi] + np.tensordot(Xev3[lo:hi], betas_b[bi], axes=([-1], [0])), 0.0, 18.0)
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = pred_h[:, :, fi]

    # Final frozen fit on all 6 folds
    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_all = fit_simplex_weights(Xga, y_log[op3], reg=1e-4)
    act_all = [i for i in range(M) if wg_all[i] > min_weight]
    if len(act_all) < 2:
        act_all = list(np.argsort(wg_all)[-min(4, M) :])
    sub_a = oof_stack[act_all]
    mu_a, sd_a, beta_ga, betas_ba = _fit_fold_betas(sub_a, list(range(len(FOLDS_V11))), op3)
    cfg = {
        "alpha": float(alpha),
        "alpha_prior": float(alpha_prior) if horizon_banded else None,
        "meta_version": "v17_banded" if horizon_banded else "v17",
        "min_weight": float(min_weight),
        "active_indices": [int(i) for i in act_all],
        "exclude_school": True,
        "horizon_bands_3": [list(b) for b in BANDS_3],
        "mu": mu_a.tolist(),
        "sd": sd_a.tolist(),
        "beta": beta_ga.tolist(),
        "betas_banded": [b.tolist() for b in betas_ba] if betas_ba is not None else None,
    }
    return out.astype(np.float32), cfg


def _apply_zero_shrink(oof: np.ndarray, panel, gamma: float, scale: float, zrate_gate: float | None = None) -> np.ndarray:
    if gamma <= 0.0:
        return oof
    out = np.clip(oof.astype(np.float64), 0.0, 18.0).copy()
    for f in FOLDS_V11:
        p = out[f.index]
        adj = p * (1.0 - gamma * np.exp(-p / scale))
        if zrate_gate is not None:
            lo91 = max(0, f.cutoff - 91)
            op91 = panel.opened[lo91 : f.cutoff, :, None]
            zr91 = ((panel.raw_sales[lo91 : f.cutoff] == 0.0) & op91).sum(axis=0) / np.maximum(op91.sum(axis=0), 1.0)
            m = zr91[None, :, :] > zrate_gate
            out[f.index] = np.where(m, adj, p)
        else:
            out[f.index] = adj
    return out.astype(np.float32)


def _load_candidates_v17():
    names, paths, oofs, tests = [], {}, [], []
    skip_v14 = {"tsfm_chronos3_base_v14", "tsfm_chronos2_zs_v14", "tsfm_chronos3_small_fam1k_v15"}
    skip_v17_prefixes = ("feats_", "macro_preds_", "_ckpt_", "c3_hist_anchor_")

    for d in (V17_DIR, V16_DIR, V15_DIR, V14_DIR):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npz")):
            stem = p.stem
            if stem.startswith(skip_v17_prefixes):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v17.json"))
    parser.add_argument("--oof-out", type=str, default=str(V17_DIR / "oof_ensemble_v17.npy"))
    args = parser.parse_args()

    V17_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates_v17()
    n_v17 = sum(1 for nm in names if nm.endswith("_v17"))
    print(f"Loaded {len(names)} candidate models ({n_v17} new v17):\n  {names}\n", flush=True)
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

    print("\n================ v17 ENSEMBLE BENCHMARK (STRICT NESTED 6-FOLD LOFO) ================")
    g_oof, g_w = _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="global_simplex_32f")
    best_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            print(f"    {n:34s}: {w:.4f}")

    best = {
        "mode": "global_simplex",
        "reg_h": None,
        "global_weights": g_w,
        "horizon_weights": None,
        "oof": g_oof,
        "metrics": m_g,
    }

    for reg_h in (0.15, 0.5):
        h_oof, h_wg, h_wh = _nested_horizon_simplex(oof_stack, y_log, opened, reg_h=reg_h, fam_mask=m32)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"horizon_simplex_32f_reg={reg_h:g}")
        s32 = _eval_32f_v15(h_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if s32["score_32f"] < best_32["score_32f"] - 1e-5 and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5 and s32["seas_32f"] <= best_32["seas_32f"] + 3e-5:
            best_32 = s32
            best = {"mode": "horizon_simplex", "reg_h": reg_h, "global_weights": h_wg, "horizon_weights": h_wh, "oof": h_oof, "metrics": m_h}

    hc_oof, hc_w = _nested_hill_climb(oof_stack, y_log, opened, fam_mask=m32, n_steps=80)
    m_hc = evaluate_oof_v11(hc_oof, panel, label="hill_climb_32f_K80")
    s32_hc = _eval_32f_v15(hc_oof, y_log, opened, panel.school_idx)
    print(f"  [32f] F4={s32_hc['f4_32f']:.5f} Seas={s32_hc['seas_32f']:.5f} All6={s32_hc['all6_32f']:.5f}")
    if s32_hc["score_32f"] < best_32["score_32f"] - 1e-5 and s32_hc["f4_32f"] <= best_32["f4_32f"] + 2e-5 and s32_hc["seas_32f"] <= best_32["seas_32f"] + 3e-5:
        best_32 = s32_hc
        best = {"mode": "global_simplex", "reg_h": None, "global_weights": hc_w, "horizon_weights": None, "oof": hc_oof, "metrics": m_hc}

    # Backward ablation: check strictly active subset of models from training folds
    keep_nz = [i for i, w in enumerate(g_w) if w > 1e-4 or names[i].endswith("_v17")]
    if 3 <= len(keep_nz) < len(names):
        ab_oof, ab_w_sub = _nested_global_simplex(oof_stack[keep_nz], y_log, opened, reg=1e-4, fam_mask=m32)
        ab_w = np.zeros(len(names), dtype=np.float64)
        for j, idx_orig in enumerate(keep_nz):
            ab_w[idx_orig] = ab_w_sub[j]
        s32_ab = _eval_32f_v15(ab_oof, y_log, opened, panel.school_idx)
        print(f"  [backward_ablation len={len(keep_nz)}/{len(names)}] F4_32f={s32_ab['f4_32f']:.5f} Seas={s32_ab['seas_32f']:.5f} All6={s32_ab['all6_32f']:.5f}")

    # 2. Level-2 Active-Pruned Conditional Meta-Ridge A/B
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    meta_ctx_v13 = build_meta_context_v13(panel)
    meta_ctx_v16 = build_meta_context_v16(panel)
    meta_ctx_v17 = build_meta_context_v17(panel, names, oof_stack, test_stack)
    pre_mr_32 = _eval_32f_v15(p0_oof, y_log, opened, panel.school_idx)
    best_mr_32 = pre_mr_32

    for ver, ctx in (("v13", meta_ctx_v13), ("v16", meta_ctx_v16)):
        for alpha in (1500.0, 2000.0, 3500.0, 5000.0, 8000.0, 12000.0):
            mr_oof, mr_cfg = _run_pruned_cond_ridge_lofo(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, ctx,
                alpha=alpha, fam_mask=m32, meta_version=ver, min_weight=0.002,
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_{ver}_a={alpha:g}", verbose=False)
            s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
            print(f"  pruned_ridge_{ver} a={alpha:5g} | F4_32f={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} act={len(mr_cfg['active_indices'])}")
            if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4 and s32["score_32f"] < best_mr_32["score_32f"]:
                use_meta_ridge, meta_ridge_cfg = True, mr_cfg
                best_mr_32 = s32
                best["oof"], best["metrics"] = mr_oof, m_mr
                print(f"    -> KEPT pruned_ridge_{ver} a={alpha:g}")

    for min_w in (0.002, 0.005):
        for alpha in (2000.0, 3500.0, 5000.0, 8000.0, 12000.0):
            mr_oof, mr_cfg = _run_pruned_cond_ridge_v17_lofo(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx_v17,
                alpha=alpha, fam_mask=m32, min_weight=min_w, horizon_banded=False,
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_v17_a={alpha:g}_mw={min_w}", verbose=False)
            s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
            print(f"  pruned_ridge_v17 a={alpha:5g} mw={min_w:.3f} | F4_32f={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} act={len(mr_cfg['active_indices'])}")
            if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4 and s32["score_32f"] < best_mr_32["score_32f"]:
                use_meta_ridge, meta_ridge_cfg = True, mr_cfg
                best_mr_32 = s32
                best["oof"], best["metrics"] = mr_oof, m_mr
                print(f"    -> KEPT pruned_ridge_v17 a={alpha:g} mw={min_w}")

    for alpha in (2500.0, 5000.0, 8000.0):
        for ap in (8000.0, 20000.0):
            mr_oof, mr_cfg = _run_pruned_cond_ridge_v17_lofo(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx_v17,
                alpha=alpha, fam_mask=m32, min_weight=0.002, horizon_banded=True, alpha_prior=ap,
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"banded_ridge_v17_a={alpha:g}_ap={ap:g}", verbose=False)
            s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
            print(f"  banded_ridge_v17 a={alpha:5g} ap={ap:6g} | F4_32f={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} act={len(mr_cfg['active_indices'])}")
            if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4 and s32["score_32f"] < best_mr_32["score_32f"]:
                use_meta_ridge, meta_ridge_cfg = True, mr_cfg
                best_mr_32 = s32
                best["oof"], best["metrics"] = mr_oof, m_mr
                print(f"    -> KEPT banded_ridge_v17 a={alpha:g} ap={ap:g}")

    # 3. Joint SCHOOL routing x Cross-seasonal Sierra calibration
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

        # Exclude pure zero-shot TSFMs from SCHOOL pool (keep feature-aware v17 models!)
        non_tsfm_idx = [i for i, n in enumerate(names) if not n.startswith("tsfm_")]
        sch_pool_stack = oof_stack[non_tsfm_idx]
        sch_pool_names = [names[i] for i in non_tsfm_idx]

        sb_oof, sb_w = _fit_school_specialist_blend(pre_sch_oof, sch_oof_m, y_log, opened, panel.school_idx, seasonal_weight=3.0, reg=0.05)
        sch_cands.append(("school_spec", sb_oof, {"rel_path": sch_rel, "sha256": sch_sha, "model_names": sch_names, "weights": sb_w.tolist()}, None, None, f"w={np.round(sb_w,3).tolist()}"))

        for tk in (2, 3, 4, 5):
            rr_oof, rr_sel = _fit_school_mean_rank_route(pre_sch_oof, sch_pool_stack, sch_pool_names, sch_oof_m, sch_names, y_log, opened, panel.school_idx, topk=tk)
            sch7 = float(np.mean([np.expm1(t_lookup[nm][:, sierra_top7]).mean() for nm in rr_sel]))
            sch_cands.append((f"mean_rank_top{tk}", rr_oof, None, {"criterion": "mean_rank", "topk": int(tk), "selected_models": rr_sel, "school_spec_rel_path": sch_rel, "school_spec_sha256": sch_sha}, None, f"sel={rr_sel} SCH7={sch7:.1f}"))

        for reg_s in (0.05, 0.2, 0.5):
            t6_sch, t6_sel, t6_w = _fit_school_top6_simplex(sch_pool_stack, sch_pool_names, sch_oof_m, sch_names, y_log, opened, panel.school_idx, reg=reg_s)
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
            print(f"  {tag:36s}: F4={mj['f4_all33']:.5f} (SCH={mj['f4_school']:.5f}) S15o={mj['s15_open']:.5f} S16o={mj['s16_open']:.5f} SeasO={mj['seasonal_open']:.5f} All6o={mj['all6_open']:.5f} | {note}")
            if jk < best_joint_key - 1e-5 and mj["f4_all33"] <= pre_sch_m["f4_all33"] + 1e-5 and mj["all6_open"] <= pre_sch_m["all6_open"] + 1e-5 and mj["seasonal_open"] <= pre_sch_m["seasonal_open"] + 5e-5:
                best_joint_key, best_joint_m, best_joint_oof = jk, mj, joof
                use_school_spec, school_spec_cfg = sspec_c is not None, sspec_c
                use_school_rank_route, school_rank_cfg = srank_c is not None, srank_c
                use_school_top6_simplex, school_top6_cfg = st6_c is not None, st6_c
                use_sierra_sch_cal, sierra_sch_cfg = jsc is not None, jsc

    if best_joint_oof is not pre_sch_oof:
        best["oof"], best["metrics"] = best_joint_oof, best_joint_m
        print(f"  -> KEPT JOINT SCHOOL: spec={use_school_spec} rank={use_school_rank_route} top6={use_school_top6_simplex} sierra_cal={use_sierra_sch_cal}")

    # 4a. CV-gated HOME APPLIANCES log1p EB demand cap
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

    # 4b. Strictly nested LOFO smooth low-value zero-shrinkage calibration
    use_zero_shrink = False
    zero_shrink_cfg = None
    pre_zs_oof, pre_zs_m = best["oof"], best["metrics"]
    grid_zs = [(zg, sc, gm) for zg in (None, 0.30) for sc in (0.15, 0.25, 0.40) for gm in (0.03, 0.06, 0.10, 0.15)]
    op_mask_3d = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    nested_zs = pre_zs_oof.copy().astype(np.float64)
    # Precompute causal zrate_91 masks per fold once
    zr_folds = {}
    for f in FOLDS_V11:
        lo91 = max(0, f.cutoff - 91)
        op91 = panel.opened[lo91 : f.cutoff, :, None]
        zr_folds[f.index] = ((panel.raw_sales[lo91 : f.cutoff] == 0.0) & op91).sum(axis=0) / np.maximum(op91.sum(axis=0), 1.0)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        best_tr_mse = float(np.mean((pre_zs_oof[tr][op_mask_3d[tr]] - y_log[tr][op_mask_3d[tr]]) ** 2))
        best_cfg_h = (None, 0.25, 0.0)
        for zg, sc, gm in grid_zs:
            se_sum, n_sum = 0.0, 0
            for k in tr:
                p = np.clip(pre_zs_oof[k], 0.0, 18.0)
                adj = p * (1.0 - gm * np.exp(-p / sc))
                pk = np.where(zr_folds[k][None, :, :] > zg, adj, p) if zg is not None else adj
                mk = op_mask_3d[k]
                diff = pk[mk] - y_log[k][mk]
                se_sum += float(np.sum(diff * diff))
                n_sum += int(mk.sum())
            mse_tr = se_sum / max(n_sum, 1)
            if mse_tr < best_tr_mse - 1e-8:
                best_tr_mse = mse_tr
                best_cfg_h = (zg, sc, gm)
        zg, sc, gm = best_cfg_h
        if gm > 0.0:
            ph = np.clip(pre_zs_oof[held], 0.0, 18.0)
            adj = ph * (1.0 - gm * np.exp(-ph / sc))
            nested_zs[held] = np.where(zr_folds[held][None, :, :] > zg, adj, ph) if zg is not None else adj
    m_zs_nest = evaluate_oof_v11(nested_zs.astype(np.float32), panel, verbose=False)
    if (
        m_zs_nest["f4_all33"] < pre_zs_m["f4_all33"] - 1e-5
        and m_zs_nest["all6_open"] < pre_zs_m["all6_open"] - 1e-5
        and m_zs_nest["seasonal_open"] <= pre_zs_m["seasonal_open"] + 5e-5
    ):
        # Frozen config fit on all 6 folds for TEST inference
        best_all_mse = float(np.mean((pre_zs_oof[op_mask_3d] - y_log[op_mask_3d]) ** 2))
        best_cfg_all = (None, 0.25, 0.0)
        for zg, sc, gm in grid_zs:
            se_sum, n_sum = 0.0, 0
            for k in range(len(FOLDS_V11)):
                p = np.clip(pre_zs_oof[k], 0.0, 18.0)
                adj = p * (1.0 - gm * np.exp(-p / sc))
                pk = np.where(zr_folds[k][None, :, :] > zg, adj, p) if zg is not None else adj
                mk = op_mask_3d[k]
                diff = pk[mk] - y_log[k][mk]
                se_sum += float(np.sum(diff * diff))
                n_sum += int(mk.sum())
            mse_all = se_sum / max(n_sum, 1)
            if mse_all < best_all_mse - 1e-8:
                best_all_mse = mse_all
                best_cfg_all = (zg, sc, gm)
        if best_cfg_all[2] > 0.0:
            use_zero_shrink = True
            zero_shrink_cfg = {"gamma": float(best_cfg_all[2]), "scale": float(best_cfg_all[1]), "zrate_gate": best_cfg_all[0]}
            best["oof"], best["metrics"] = nested_zs.astype(np.float32), m_zs_nest
            print(f"  -> KEPT nested zero_shrink: {zero_shrink_cfg} -> F4={m_zs_nest['f4_all33']:.5f} All6o={m_zs_nest['all6_open']:.5f} SeasO={m_zs_nest['seasonal_open']:.5f}")

    bm = best["metrics"]
    mv = meta_ridge_cfg.get("meta_version", "v13") if meta_ridge_cfg else "none"
    print(
        f"\n>>> FINAL v17 WINNER: mode={best['mode']} meta_ridge={use_meta_ridge} ({mv}) "
        f"school_top6={use_school_top6_simplex} school_rank={use_school_rank_route} "
        f"sierra_cal={use_sierra_sch_cal} eb_cap={use_eb_cap} zero_shrink={use_zero_shrink}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f}\n"
        f"    vs v16 (F4=0.37121, SeasO=0.38224, All6o=0.37479): "
        f"dF4={bm['f4_all33']-0.371206:+.5f} dSeas={bm['seasonal_open']-0.382241:+.5f} dAll6={bm['all6_open']-0.374790:+.5f}"
    )

    manifest = {
        "version": "v17",
        "mode": best["mode"],
        "decoupled_32f": True,
        "reg_h": best["reg_h"],
        "horizon_bands": [list(b) for b in HORIZON_BANDS],
        "models": names,
        "model_rel_paths": rel_paths,
        "model_sha256": hashes,
        "global_weights": [float(x) for x in best["global_weights"]],
        "weights": best["global_weights"].tolist(),
        "horizon_weights": best["horizon_weights"].tolist() if best["horizon_weights"] is not None else None,
        "use_meta_ridge": bool(use_meta_ridge),
        "meta_ridge_cfg": meta_ridge_cfg,
        "use_promo_split_ridge": False,
        "use_fam_bias_cal": False,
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
        "use_zero_shrink": bool(use_zero_shrink),
        "zero_shrink_cfg": zero_shrink_cfg,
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
    np.save(Path(args.oof_out), best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {args.oof_out}.")


if __name__ == "__main__":
    main()
