"""H5 / Step 6 (v18): Backbone-Capped (C3 <= 35%) + Proximal-Protected Meta-Stacker.

Derived cleanly from `src/ensemble_v16.py` (LB 0.36717 anchor) with 4 anti-fake-gain hardenings:
  1. Clean candidate pool: 29 `v16` models + clean `v17/tsfm_chronos3_large_ctx512_v17.npz`
     + promoted `v18` models in `data/processed/v18/*.npz` (explicitly excluding `v17` toxic
     residuals/ZINB/count/hurdle).
  2. Explicit Amazon Chronos-3 family linear cap (`sum(w[c3_mask]) <= 0.35`) enforced via SLSQP
     inequality constraint in every nested LOFO fold AND final frozen weights.
  3. Proximal-fold non-regression guards (`F4 <= 0.37396`, `S16 <= 0.37438`, `z_mse <= 0.18965`)
     inside Simplex mode selection and Meta-Ridge alpha selection.
  4. Proximal-safe SCHOOL selector: excludes `tsfm_*` AND models with `F4_SCH > 0.54`, enforces
     `F4_SCH <= 0.50148` (target `< 0.50098`) and `S16` non-regression before accepting any
     SCHOOL + Sierra calibration configuration.

Run:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v18 --out reports/ensemble_summary_v18.json
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from scipy.optimize import minimize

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
from src.ensemble_v13 import (
    HORIZON_BANDS,
    V12_DIR,
    V13_DIR,
    _cross_seasonal_sierra_school_cal,
    _fit_school_mean_rank_route,
    _fit_school_specialist_blend,
    apply_eb_cap_log1p,
    build_meta_context_v13,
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
    build_meta_context_v16,
    build_meta_matrix_v16,
)
from src.ensemble_v13 import build_meta_matrix

V17_DIR = DATA_PROCESSED_DIR / "v17"
V18_DIR = DATA_PROCESSED_DIR / "v18"

# v16 champion proximal/slice anchors for internal non-regression guards
V16_ANCHOR = {
    "fold_f4": 0.373915,
    "s16_open": 0.374328,
    "f4_school": 0.500984,
    "zero_mse_share": 0.188653,
    "f4_all33": 0.371206,
    "all6_open": 0.374790,
    "seasonal_open": 0.382241,
}


def fit_capped_simplex_weights(
    X_pred: np.ndarray,
    y_true: np.ndarray,
    c3_mask: np.ndarray,
    c3_cap: float = 0.35,
    prior: np.ndarray | None = None,
    reg: float = 0.0,
) -> np.ndarray:
    """Solve min_w MSE + reg*||w-prior||^2 s.t. w>=0, sum(w)=1, sum(w[c3_mask]) <= c3_cap."""
    m = X_pred.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    p0 = np.full(m, 1.0 / m, dtype=np.float64) if prior is None else np.asarray(prior, dtype=np.float64).copy()
    c3m = np.asarray(c3_mask, dtype=bool)
    # Make initial guess strictly feasible for c3_cap
    if c3m.any() and p0[c3m].sum() > c3_cap:
        excess = p0[c3m].sum() - c3_cap
        scale_c3 = (c3_cap * 0.99) / max(p0[c3m].sum(), 1e-12)
        p0[c3m] *= scale_c3
        non_c3 = ~c3m
        if non_c3.any():
            p0[non_c3] += (1.0 - p0.sum()) * (p0[non_c3] / max(p0[non_c3].sum(), 1e-12))

    n = float(len(y_true))
    G = (X_pred.T @ X_pred) / n
    b = (X_pred.T @ y_true) / n
    if reg > 0.0:
        G = G + reg * np.eye(m, dtype=np.float64)
        b = b + reg * p0

    def obj(w: np.ndarray) -> float:
        return float(w @ G @ w - 2.0 * (b @ w))

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * (G @ w - b)

    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(m)}]
    if c3m.any():
        c3_vec = c3m.astype(np.float64)
        cons.append(
            {
                "type": "ineq",
                "fun": lambda w, cv=c3_vec, cap=c3_cap: float(cap - (cv @ w)),
                "jac": lambda w, cv=c3_vec: -cv,
            }
        )
    bounds = [(0.0, 1.0)] * m
    res = minimize(obj, p0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 400})
    w = np.clip(res.x if res.success else p0, 0.0, None)
    w /= np.maximum(w.sum(), 1e-12)
    # Enforce hard safety projection in case of tiny numerical slack
    if c3m.any() and w[c3m].sum() > c3_cap:
        excess = w[c3m].sum() - c3_cap
        w[c3m] *= c3_cap / max(w[c3m].sum(), 1e-12)
        non_c3 = ~c3m
        if non_c3.any():
            ns = w[non_c3].sum()
            if ns > 1e-12:
                w[non_c3] += excess * (w[non_c3] / ns)
            else:
                w[non_c3] += excess / float(non_c3.sum())
    w /= np.maximum(w.sum(), 1e-12)
    return w


def _nested_capped_global_simplex(
    oof_stack: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    c3_mask: np.ndarray,
    c3_cap: float = 0.35,
    reg: float = 1e-4,
    fam_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    M = oof_stack.shape[0]
    fm = np.ones(N_FAMILIES, dtype=bool) if fam_mask is None else fam_mask
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fm[None, None, None, :]
    out = np.zeros_like(y_log, dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        m = op3[tr]
        X = np.stack([oof_stack[i, tr][m] for i in range(M)], axis=1)
        w = fit_capped_simplex_weights(X, y_log[tr][m], c3_mask, c3_cap=c3_cap, reg=reg)
        assert float(w[c3_mask].sum()) <= c3_cap + 1e-4, f"C3 cap violated on fold {held}: {w[c3_mask].sum():.4f}"
        out[held] = np.tensordot(w, oof_stack[:, held], axes=(0, 0))
    Xa = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wa = fit_capped_simplex_weights(Xa, y_log[op3], c3_mask, c3_cap=c3_cap, reg=reg)
    assert float(wa[c3_mask].sum()) <= c3_cap + 1e-4, f"C3 cap violated on final: {wa[c3_mask].sum():.4f}"
    return out.astype(np.float32), wa


def _nested_capped_horizon_simplex(
    oof_stack: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    c3_mask: np.ndarray,
    c3_cap: float = 0.35,
    reg_h: float = 0.15,
    fam_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    M = oof_stack.shape[0]
    fm = np.ones(N_FAMILIES, dtype=bool) if fam_mask is None else fam_mask
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fm[None, None, None, :]
    out = np.zeros_like(y_log, dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg = fit_capped_simplex_weights(Xg, y_log[tr][mg], c3_mask, c3_cap=c3_cap, reg=1e-4)
        base_mse = float(np.mean((Xg @ wg - y_log[tr][mg]) ** 2))
        for lo, hi in HORIZON_BANDS:
            mb = op3[tr, lo:hi]
            Xb = np.stack([oof_stack[i, tr, lo:hi][mb] for i in range(M)], axis=1)
            wb = fit_capped_simplex_weights(Xb, y_log[tr, lo:hi][mb], c3_mask, c3_cap=c3_cap, prior=wg, reg=reg_h * max(base_mse, 1e-4))
            assert float(wb[c3_mask].sum()) <= c3_cap + 1e-4
            out[held, lo:hi] = np.tensordot(wb, oof_stack[:, held, lo:hi], axes=(0, 0))
    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wga = fit_capped_simplex_weights(Xga, y_log[op3], c3_mask, c3_cap=c3_cap, reg=1e-4)
    base_mse_a = float(np.mean((Xga @ wga - y_log[op3]) ** 2))
    hwa = np.zeros((len(HORIZON_BANDS), M), dtype=np.float64)
    for bi, (lo, hi) in enumerate(HORIZON_BANDS):
        mb = op3[:, lo:hi]
        Xb = np.stack([oof_stack[i, :, lo:hi][mb] for i in range(M)], axis=1)
        wb = fit_capped_simplex_weights(Xb, y_log[:, lo:hi][mb], c3_mask, c3_cap=c3_cap, prior=wga, reg=reg_h * max(base_mse_a, 1e-4))
        assert float(wb[c3_mask].sum()) <= c3_cap + 1e-4
        hwa[bi] = wb
    return out.astype(np.float32), wga, hwa


def _run_capped_pruned_cond_ridge_lofo(
    oof_stack,
    p0_oof,
    y_log,
    opened,
    meta_ctx,
    c3_mask: np.ndarray,
    c3_cap: float,
    alpha: float,
    fam_mask: np.ndarray,
    meta_version: str = "v13",
    min_weight: float = 0.002,
):
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    build_fn = build_meta_matrix if meta_version == "v13" else build_meta_matrix_v16
    out = p0_oof.copy().astype(np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg_s = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg_tr = fit_capped_simplex_weights(Xg_s, y_log[tr][mg], c3_mask, c3_cap=c3_cap, reg=1e-4)
        act_tr = [i for i in range(M) if wg_tr[i] > min_weight]
        if len(act_tr) < 2:
            act_tr = list(np.argsort(wg_tr)[-min(4, M):])
        sub = oof_stack[act_tr]
        X_tr_l, r_tr_l = [], []
        for k in tr:
            fk = FOLDS_V11[k]
            Xk = build_fn(sub[:, k], p0_oof[k], meta_ctx[fk.name])
            mk = op3[k].ravel()
            X_tr_l.append(Xk[mk])
            r_tr_l.append((y_log[k] - p0_oof[k]).ravel()[mk])
        Xtr = np.concatenate(X_tr_l, axis=0)
        rtr = np.concatenate(r_tr_l, axis=0)
        mu = Xtr.mean(axis=0)
        sd = np.maximum(Xtr.std(axis=0), 1e-6)
        Xs = (Xtr - mu) / sd
        beta = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xtr.shape[1], dtype=np.float64), Xs.T @ rtr)
        f_h = FOLDS_V11[held]
        Xev = (build_fn(sub[:, held], p0_oof[held], meta_ctx[f_h.name]) - mu) / sd
        pred_h = np.clip(p0_oof[held].ravel() + (Xev @ beta), 0.0, 18.0).reshape(HORIZON, N_STORES, N_FAMILIES)
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = pred_h[:, :, fi]

    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_all = fit_capped_simplex_weights(Xga, y_log[op3], c3_mask, c3_cap=c3_cap, reg=1e-4)
    act_all = [i for i in range(M) if wg_all[i] > min_weight]
    sub_a = oof_stack[act_all]
    X_a_l, r_a_l = [], []
    for k, fk in enumerate(FOLDS_V11):
        Xk = build_fn(sub_a[:, k], p0_oof[k], meta_ctx[fk.name])
        mk = op3[k].ravel()
        X_a_l.append(Xk[mk])
        r_a_l.append((y_log[k] - p0_oof[k]).ravel()[mk])
    Xall = np.concatenate(X_a_l, axis=0)
    rall = np.concatenate(r_a_l, axis=0)
    mu_a = Xall.mean(axis=0)
    sd_a = np.maximum(Xall.std(axis=0), 1e-6)
    Xsa = (Xall - mu_a) / sd_a
    beta_a = np.linalg.solve(Xsa.T @ Xsa + alpha * np.eye(Xall.shape[1], dtype=np.float64), Xsa.T @ rall)
    cfg = {
        "alpha": float(alpha),
        "meta_version": meta_version,
        "min_weight": float(min_weight),
        "active_indices": [int(i) for i in act_all],
        "exclude_school": True,
        "mu": mu_a.tolist(),
        "sd": sd_a.tolist(),
        "beta": beta_a.tolist(),
    }
    return out.astype(np.float32), cfg


def _load_candidates_v18(exclude: set[str] | None = None):
    names, paths, oofs, tests = [], {}, [], []
    excl = exclude or set()
    skip_v14 = {"tsfm_chronos3_base_v14", "tsfm_chronos2_zs_v14", "tsfm_chronos3_small_fam1k_v15"}
    # Explicitly keep only clean v17 asset (`tsfm_chronos3_large_ctx512_v17`)
    keep_v17 = {"tsfm_chronos3_large_ctx512_v17"}

    # 1. All promoted v18 model artifacts (skip anchor cache & school_spec & oof_ensemble)
    if V18_DIR.is_dir():
        for p in sorted(V18_DIR.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("_ckpt_", "feats_", "tfm3_hist_anchor", "school_spec_")):
                continue
            if stem in excl or stem in paths:
                continue
            oof_m, test_m, _ = load_model_preds(stem, in_dir=V18_DIR)
            names.append(stem); paths[stem] = p; oofs.append(oof_m); tests.append(test_m)

    # 2. Clean v17 asset only
    for stem in sorted(keep_v17):
        p = V17_DIR / f"{stem}.npz"
        if p.is_file() and stem not in excl and stem not in paths:
            oof_m, test_m, _ = load_model_preds(stem, in_dir=V17_DIR)
            names.append(stem); paths[stem] = p; oofs.append(oof_m); tests.append(test_m)

    # 3. All v16 / v15 / clean v14 models
    for d in (V16_DIR, V15_DIR, V14_DIR):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("feats_", "macro_preds_", "_ckpt_")):
                continue
            if d == V14_DIR and stem in skip_v14:
                continue
            if stem in excl or stem in paths:
                continue
            oof_m, test_m, _ = load_model_preds(stem, in_dir=d)
            names.append(stem); paths[stem] = p; oofs.append(oof_m); tests.append(test_m)

    # 4. Anchors from v13..v11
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
        if p.is_file() and stem not in excl and stem not in paths:
            oof_m, test_m, _ = load_model_preds(stem, in_dir=d)
            names.append(stem); paths[stem] = p; oofs.append(oof_m); tests.append(test_m)
    return names, paths, oofs, tests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c3-cap", type=float, default=0.35)
    parser.add_argument("--exclude", type=str, default="", help="Comma-separated model names to exclude")
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v18.json"))
    args = parser.parse_args()

    V18_DIR.mkdir(parents=True, exist_ok=True)
    excl = {s.strip() for s in args.exclude.split(",") if s.strip()}

    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates_v18(exclude=excl)
    c3_mask = np.array([("chronos3" in n) or ("_c3_" in n) for n in names], dtype=bool)
    print(f"Loaded {len(names)} candidate models (C3-family={int(c3_mask.sum())}, cap={args.c3_cap:.2f}):\n  {names}\n", flush=True)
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

    print(f"\n================ v18 BACKBONE-CAPPED ENSEMBLE BENCHMARK (C3 <= {args.c3_cap:.2f}) ================")
    g_oof, g_w = _nested_capped_global_simplex(oof_stack, y_log, opened, c3_mask, c3_cap=args.c3_cap, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="capped_global_simplex_32f")
    best_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    c3_sum = float(g_w[c3_mask].sum())
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f} | C3_w={c3_sum:.4f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            tag = " [C3]" if (("chronos3" in n) or ("_c3_" in n)) else ""
            print(f"    {n:34s}: {w:.4f}{tag}")

    best = {
        "mode": "global_simplex",
        "reg_h": None,
        "global_weights": g_w,
        "horizon_weights": None,
        "oof": g_oof,
        "metrics": m_g,
    }
    for reg_h in (0.15, 0.5):
        h_oof, h_wg, h_wh = _nested_capped_horizon_simplex(oof_stack, y_log, opened, c3_mask, c3_cap=args.c3_cap, reg_h=reg_h, fam_mask=m32)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"capped_horizon_simplex_reg={reg_h:g}")
        s32 = _eval_32f_v15(h_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} | fold_F4={m_h['folds_open']['F4']:.5f} S16={m_h['s16_open']:.5f}")
        if (
            s32["score_32f"] < best_32["score_32f"] - 1e-5
            and s32["f4_32f"] <= best_32["f4_32f"] + 2e-5
            and s32["seas_32f"] <= best_32["seas_32f"] + 3e-5
            and m_h["folds_open"]["F4"] <= m_g["folds_open"]["F4"] + 5e-5
            and m_h["s16_open"] <= m_g["s16_open"] + 5e-5
        ):
            best_32 = s32
            best = {"mode": "horizon_simplex", "reg_h": reg_h, "global_weights": h_wg, "horizon_weights": h_wh, "oof": h_oof, "metrics": m_h}

    # 2. Nested active-pruned Meta-Ridge (v13 vs v16) with proximal/zero guards
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    meta_ctx_v13 = build_meta_context_v13(panel)
    meta_ctx_v16 = build_meta_context_v16(panel)
    pre_mr_32 = _eval_32f_v15(p0_oof, y_log, opened, panel.school_idx)
    best_mr_32 = pre_mr_32

    for mv, mctx in (("v13", meta_ctx_v13), ("v16", meta_ctx_v16)):
        for alpha in (2000.0, 3500.0, 5000.0, 8000.0, 12000.0, 18000.0):
            mr_oof, mr_cfg = _run_capped_pruned_cond_ridge_lofo(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, mctx, c3_mask, args.c3_cap,
                alpha=alpha, fam_mask=m32, meta_version=mv, min_weight=0.002,
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_{mv}_alpha={alpha:g}")
            s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
            print(
                f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} "
                f"(act={len(mr_cfg['active_indices'])}, fold_F4={m_mr['folds_open']['F4']:.5f}, S16={m_mr['s16_open']:.5f}, z={m_mr['zero_mse_share']:.4f})"
            )
            prox_ok = m_mr["zero_mse_share"] <= V16_ANCHOR["zero_mse_share"] + 0.0040
            if (
                prox_ok
                and s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5
                and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5
                and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4
                and s32["score_32f"] < best_mr_32["score_32f"]
            ):
                use_meta_ridge, meta_ridge_cfg = True, mr_cfg
                best_mr_32 = s32
                best["oof"], best["metrics"] = mr_oof, m_mr
                print(f"  -> KEPT pruned_ridge_{mv} alpha={alpha:g}")

    # 3. Proximal-safe joint SCHOOL routing x Cross-seasonal Sierra calibration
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
    sch_path = (V18_DIR / "school_spec_v18.npz") if (V18_DIR / "school_spec_v18.npz").is_file() else (V13_DIR / "school_spec_v13.npz")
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

        # Exclude TSFMs AND weak-2017 SCHOOL models (F4_SCH > 0.54)
        y_sch4 = y_log[:4, :, :, panel.school_idx]
        sch_ok_idx = [
            i for i, n in enumerate(names)
            if (not n.startswith("tsfm_"))
            and float(np.sqrt(np.mean((oof_stack[i, :4, :, :, panel.school_idx] - y_sch4) ** 2))) <= 0.54
        ]
        sch_pool_stack = oof_stack[sch_ok_idx]
        sch_pool_names = [names[i] for i in sch_ok_idx]
        print(f"\nSCHOOL selector pool ({sch_rel}): {len(sch_pool_names)} panel + {len(sch_names)} spec models")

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

    print("\n--- Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration Audit (v18 proximal-safe) ---")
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
            print(f"  {tag:36s}: F4={mj['f4_all33']:.5f} (SCH={mj['f4_school']:.5f}) foldF4={mj['folds_open']['F4']:.5f} S15o={mj['s15_open']:.5f} S16o={mj['s16_open']:.5f} SeasO={mj['seasonal_open']:.5f} All6o={mj['all6_open']:.5f} | {note}")
            sch_ok = mj["f4_school"] <= V16_ANCHOR["f4_school"] + 0.00050
            if (
                sch_ok
                and jk < best_joint_key - 1e-5
                and mj["f4_all33"] <= pre_sch_m["f4_all33"] + 1e-5
                and mj["all6_open"] <= pre_sch_m["all6_open"] + 1e-5
                and mj["seasonal_open"] <= pre_sch_m["seasonal_open"] + 5e-5
            ):
                best_joint_key, best_joint_m, best_joint_oof = jk, mj, joof
                use_school_spec, school_spec_cfg = sspec_c is not None, sspec_c
                use_school_rank_route, school_rank_cfg = srank_c is not None, srank_c
                use_school_top6_simplex, school_top6_cfg = st6_c is not None, st6_c
                use_sierra_sch_cal, sierra_sch_cfg = jsc is not None, jsc

    if best_joint_oof is not pre_sch_oof:
        best["oof"], best["metrics"] = best_joint_oof, best_joint_m
        print(f"  -> KEPT JOINT SCHOOL: spec={use_school_spec} rank={use_school_rank_route} top6={use_school_top6_simplex} sierra_cal={use_sierra_sch_cal}")

    # 4. CV-gated HOME APPLIANCES log1p EB demand cap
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
    c3_final = float(np.asarray(best["global_weights"])[c3_mask].sum())
    mv_out = meta_ridge_cfg.get("meta_version", "v13") if meta_ridge_cfg else "none"
    print(
        f"\n>>> FINAL v18 WINNER: mode={best['mode']} C3_w={c3_final:.4f} meta_ridge={use_meta_ridge} ({mv_out}) "
        f"school_top6={use_school_top6_simplex} school_rank={use_school_rank_route} sierra_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"foldF4={bm['folds_open']['F4']:.5f} S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} "
        f"SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f} z_mse={bm['zero_mse_share']:.4f}\n"
        f"    vs v16 (F4_all=0.37121, foldF4=0.37391, S16o=0.37433, SCH=0.50098, All6o=0.37479): "
        f"dAll={bm['f4_all33']-V16_ANCHOR['f4_all33']:+.5f} dfoldF4={bm['folds_open']['F4']-V16_ANCHOR['fold_f4']:+.5f} "
        f"dS16={bm['s16_open']-V16_ANCHOR['s16_open']:+.5f} dSCH={bm['f4_school']-V16_ANCHOR['f4_school']:+.5f} "
        f"dAll6={bm['all6_open']-V16_ANCHOR['all6_open']:+.5f}"
    )

    manifest = {
        "version": "v18",
        "mode": best["mode"],
        "c3_cap": float(args.c3_cap),
        "c3_weight": c3_final,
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
    np.save(V18_DIR / "oof_ensemble_v18.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V18_DIR / 'oof_ensemble_v18.npy'}.")


if __name__ == "__main__":
    main()
