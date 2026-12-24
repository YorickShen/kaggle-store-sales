"""Step 6a (v11): Strict Nested-LOFO Ensemble + Residual Correlation + CV-Gated Calibration.

Loads all canonical `data/processed/v11/*.npz` model artifacts, prints:
  1. Individual 6-fold summary (`F4_all33`, `F4_32f`, `F4_SCH`, `S15o`, `S16o`, `SeasO`, `All6o`, `zero_bias`).
  2. Full residual correlation matrix on F1..F4 (quantifying genuine diversity).
  3. Strict nested LOFO comparison:
     - Equal-weight baselines (NN-only, GBDT-only, All)
     - Global non-negative Simplex (regularized toward uniform)
     - Per-family regularized Simplex: min MSE_f(w_f) + reg * ||w_f - w_global||^2
     - Shrunk (family x horizon_band) bias calibration (STRICTLY CV-gated: kept ONLY if
       BOTH `F4_all33` nested LOFO AND `seasonal_open` strictly improve!)
  4. Saves the winning reproducible manifest (model names, SHA256 hashes, frozen weights,
     optional CV-gated calibration, complete metrics) to `reports/ensemble_summary_v11.json`.

Run with `D:\\miniconda3\\envs\\bupt_dl\\python.exe -m src.ensemble_v11`
(or `store-sales` env — pure NumPy/Pandas/SciPy!).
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


def fit_simplex_weights(
    X_pred: np.ndarray,
    y_true: np.ndarray,
    prior: np.ndarray | None = None,
    reg: float = 0.0,
) -> np.ndarray:
    """Solve min_w mean((X @ w - y)^2) + reg * ||w - prior||^2 s.t. w >= 0, sum(w) = 1."""
    m = X_pred.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    p0 = np.full(m, 1.0 / m, dtype=np.float64) if prior is None else np.asarray(prior, dtype=np.float64)
    # Precompute Gram matrix for ultra-fast optimization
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

    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(m)},)
    bounds = [(0.0, 1.0)] * m
    res = minimize(obj, p0.copy(), jac=jac, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 300})
    w = np.clip(res.x if res.success else p0, 0.0, None)
    w /= np.maximum(w.sum(), 1e-12)
    return w


def blend_predictions(preds_stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """preds_stack: (M, ..., 33). weights: (M,) or (33, M)."""
    if weights.ndim == 1:
        return np.tensordot(weights, preds_stack, axes=(0, 0))
    # (M, ..., F) with weights (F, M)
    out = np.zeros(preds_stack.shape[1:], dtype=np.float64)
    for fi in range(weights.shape[0]):
        out[..., fi] = np.tensordot(weights[fi], preds_stack[..., fi], axes=(0, 0))
    return out


def _flatten_masked(stack: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """stack: (M, ...), y: (...), mask: (... bool) -> (N, M), (N,)."""
    m = mask.astype(bool)
    X = np.stack([stack[i][m] for i in range(stack.shape[0])], axis=1).astype(np.float64)
    return X, y[m].astype(np.float64)


def run_nested_lofo_simplex(
    oof_stack: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    per_family: bool = False,
    reg_global: float = 1e-4,
    reg_family: float = 2e-3,
    fit_on_all6: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (nested_oof (6,16,54,33), final_weights, global_weights)."""
    n_models = oof_stack.shape[0]
    opened_3d = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    nested_oof = np.zeros_like(y_log, dtype=np.float64)

    for held in range(len(FOLDS_V11)):
        if fit_on_all6:
            tr_folds = [k for k in range(len(FOLDS_V11)) if k != held]
        else:
            if held < 4:
                tr_folds = [k for k in range(4) if k != held]
            else:
                tr_folds = [k for k in range(len(FOLDS_V11)) if k != held]
        tr_mask = np.zeros_like(opened_3d, dtype=bool)
        for k in tr_folds:
            tr_mask[k] = opened_3d[k]

        Xg, yg = _flatten_masked(oof_stack, y_log, tr_mask)
        wg = fit_simplex_weights(Xg, yg, reg=reg_global)
        if not per_family:
            nested_oof[held] = blend_predictions(oof_stack[:, held], wg)
        else:
            wf = np.zeros((N_FAMILIES, n_models), dtype=np.float64)
            for fi in range(N_FAMILIES):
                fm = tr_mask[:, :, :, fi]
                Xf = np.stack([oof_stack[m, :, :, :, fi][fm] for m in range(n_models)], axis=1).astype(np.float64)
                yf = y_log[:, :, :, fi][fm].astype(np.float64)
                base_pred = Xf @ wg
                base_mse_f = float(np.mean((base_pred - yf) ** 2))
                wf[fi] = fit_simplex_weights(Xf, yf, prior=wg, reg=reg_family * max(base_mse_f, 1e-4))
            nested_oof[held] = blend_predictions(oof_stack[:, held], wf)

    # Final frozen weights fitted on all 6 open-store folds
    all_mask = opened_3d.copy()
    Xg_all, yg_all = _flatten_masked(oof_stack, y_log, all_mask)
    wg_final = fit_simplex_weights(Xg_all, yg_all, reg=reg_global)
    if not per_family:
        return nested_oof.astype(np.float32), wg_final, wg_final

    wf_final = np.zeros((N_FAMILIES, n_models), dtype=np.float64)
    for fi in range(N_FAMILIES):
        fm = all_mask[:, :, :, fi]
        Xf = np.stack([oof_stack[m, :, :, :, fi][fm] for m in range(n_models)], axis=1).astype(np.float64)
        yf = y_log[:, :, :, fi][fm].astype(np.float64)
        base_mse_f = float(np.mean((Xf @ wg_final - yf) ** 2))
        wf_final[fi] = fit_simplex_weights(Xf, yf, prior=wg_final, reg=reg_family * max(base_mse_f, 1e-4))
    return nested_oof.astype(np.float32), wf_final, wg_final


def fit_apply_shrunk_bias_cv(
    nested_oof: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    shrink: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit shrunk (family x horizon_band) bias strictly inside LOFO (bands: 0..2, 3..7, 8..15)."""
    bands = ((0, 3), (3, 8), (8, 16))
    opened_3d = np.broadcast_to(opened[:, :, :, None], y_log.shape)
    cal_oof = np.zeros_like(nested_oof, dtype=np.float64)
    for held in range(len(FOLDS_V11)):
        tr_idx = [k for k in range(len(FOLDS_V11)) if k != held]
        p_fold = nested_oof[held].astype(np.float64).copy()
        for lo, hi in bands:
            for fi in range(N_FAMILIES):
                m = opened_3d[tr_idx, lo:hi, :, fi]
                err = (nested_oof[tr_idx, lo:hi, :, fi] - y_log[tr_idx, lo:hi, :, fi])[m]
                bias = float(np.mean(err)) * shrink
                p_fold[lo:hi, :, fi] = np.clip(p_fold[lo:hi, :, fi] - bias, 0.0, 18.0)
        cal_oof[held] = p_fold

    # Final bias table on all 6 folds (for test inference if CV-gated)
    bias_table = np.zeros((3, N_FAMILIES), dtype=np.float64)
    for bi, (lo, hi) in enumerate(bands):
        for fi in range(N_FAMILIES):
            m = opened_3d[:, lo:hi, :, fi]
            err = (nested_oof[:, lo:hi, :, fi] - y_log[:, lo:hi, :, fi])[m]
            bias_table[bi, fi] = float(np.mean(err)) * shrink
    return cal_oof.astype(np.float32), bias_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v11.json"))
    parser.add_argument("--models", type=str, default="")
    args = parser.parse_args()

    from src.cv_v11 import load_panel_v11

    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    # Exclude cold-start stores with zero pre-cutoff sales (e.g., Store 42 in S15) from weight fitting
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    if args.models.strip():
        names = [x.strip() for x in args.models.split(",") if x.strip()]
    else:
        names = sorted(
            p.stem for p in V11_DIR.glob("*.npz") if not p.stem.startswith("promos_repaired")
        )
    if not names:
        raise RuntimeError(f"No v11 model artifacts found in {V11_DIR}")

    print(f"Loaded {len(names)} v11 models: {names}\n")
    oofs, tests, hashes = [], [], {}
    per_model_metrics = {}
    for nm in names:
        oof_m, test_m, _ = load_model_preds(nm)
        oofs.append(oof_m)
        tests.append(test_m)
        hashes[nm] = sha256_file(V11_DIR / f"{nm}.npz")
        per_model_metrics[nm] = evaluate_oof_v11(oof_m, panel, label=nm, verbose=True)

    oof_stack = np.stack(oofs, axis=0).astype(np.float64)
    test_stack = np.stack(tests, axis=0).astype(np.float64)

    # Residual correlation matrix on F1..F4
    print("\n================ RESIDUAL CORRELATION MATRIX (F1..F4 All 33 Families) ================")
    res_mat = np.stack([(oof_stack[i, :4] - y_log[:4]).ravel() for i in range(len(names))], axis=0)
    corr = np.corrcoef(res_mat)
    short = [n.replace("_v11", "")[:14] for n in names]
    header = f"{'':15s}" + " ".join(f"{s[:7]:>7s}" for s in short)
    print(header)
    for i, s in enumerate(short):
        print(f"{s:15s}" + " ".join(f"{corr[i, j]:7.3f}" for j in range(len(names))))

    # Sub-family baselines
    gbdt_idx = [i for i, n in enumerate(names) if n.startswith("gbdt_")]
    nn_idx = [i for i, n in enumerate(names) if n.startswith("nn_") or n.startswith("local_")]
    print("\n================ ENSEMBLE BENCHMARK (STRICT NESTED LOFO) ================")
    if gbdt_idx:
        evaluate_oof_v11(oof_stack[gbdt_idx].mean(axis=0), panel, label="eq_gbdt_only")
    if nn_idx:
        evaluate_oof_v11(oof_stack[nn_idx].mean(axis=0), panel, label="eq_nn_local_only")
    evaluate_oof_v11(oof_stack.mean(axis=0), panel, label="eq_all_models")

    # Global Simplex vs Per-Family Regularized Simplex sweep
    g_oof, g_w, _ = run_nested_lofo_simplex(oof_stack, y_log, opened, per_family=False, reg_global=1e-4, fit_on_all6=True)
    m_glob = evaluate_oof_v11(g_oof, panel, label="global_simplex_lofo")
    print("  Global weights:")
    for n, w in zip(names, g_w):
        print(f"    {n:26s}: {w:.4f}")

    best_cfg = {"mode": "global_simplex", "reg_family": None, "metrics": m_glob, "weights": g_w, "global_weights": g_w, "oof": g_oof}
    for reg_f in (0.01, 0.03, 0.08, 0.2, 0.5, 1.0):
        pf_oof, pf_w, pf_wg = run_nested_lofo_simplex(
            oof_stack, y_log, opened, per_family=True, reg_global=1e-4, reg_family=reg_f, fit_on_all6=True
        )
        m_pf = evaluate_oof_v11(pf_oof, panel, label=f"fam_simplex_reg={reg_f:g}")
        # Select strictly by combined F4_all33 and seasonal_open improvement
        if m_pf["f4_all33"] < best_cfg["metrics"]["f4_all33"] - 1e-5 and m_pf["seasonal_open"] <= m_glob["seasonal_open"] + 5e-5:
            best_cfg = {
                "mode": "per_family_simplex",
                "reg_family": reg_f,
                "metrics": m_pf,
                "weights": pf_w,
                "global_weights": pf_wg,
                "oof": pf_oof,
            }

    # CV-gated shrunk (family x horizon_band) bias calibration
    use_bias_cal = False
    bias_table = None
    best_oof = best_cfg["oof"]
    best_metrics = best_cfg["metrics"]
    for shrink in (0.3, 0.5):
        cal_oof, bt = fit_apply_shrunk_bias_cv(best_cfg["oof"], y_log, opened, shrink=shrink)
        m_cal = evaluate_oof_v11(cal_oof, panel, label=f"best+shrunk_bias({shrink})")
        if m_cal["f4_all33"] < best_metrics["f4_all33"] - 1e-4 and m_cal["seasonal_open"] < best_metrics["seasonal_open"] - 5e-5:
            use_bias_cal = True
            bias_table = bt
            best_oof = cal_oof
            best_metrics = m_cal
            best_cfg["bias_shrink"] = shrink

    print(
        f"\n>>> SELECTED WINNER: {best_cfg['mode']} (reg={best_cfg['reg_family']}, bias_cal={use_bias_cal}) | "
        f"F4_all33={best_metrics['f4_all33']:.5f} | SeasO={best_metrics['seasonal_open']:.5f} | All6o={best_metrics['all6_open']:.5f}"
    )

    # Save manifest
    manifest = {
        "version": "v11",
        "mode": best_cfg["mode"],
        "reg_family": best_cfg["reg_family"],
        "models": names,
        "model_sha256": hashes,
        "global_weights": [float(x) for x in best_cfg["global_weights"]],
        "weights": best_cfg["weights"].tolist(),
        "families": [str(f) for f in panel.families],
        "use_bias_cal": bool(use_bias_cal),
        "bias_shrink": float(best_cfg.get("bias_shrink", 0.0)),
        "bias_bands": [[0, 3], [3, 8], [8, 16]],
        "bias_table": bias_table.tolist() if bias_table is not None else None,
        "metrics": best_metrics,
        "per_model_metrics": {
            k: {mk: mv for mk, mv in v.items() if mk != "family_rmsle"} for k, v in per_model_metrics.items()
        },
        "residual_corr": corr.round(4).tolist(),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(V11_DIR / "oof_ensemble_v11.npy", best_oof.astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V11_DIR / 'oof_ensemble_v11.npy'}.")


if __name__ == "__main__":
    main()
