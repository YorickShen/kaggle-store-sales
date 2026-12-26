"""Step 5 (v14): Multi-Paradigm Nested 6-Fold LOFO Stacking + Zero-Jensen Macro Reconciliation.

Combines genuinely diverse modeling paradigms:
  - Pretrained TSFM (`tsfm_chronos2_zs_v14`, `tsfm_chronos3_base_v14`)
  - Raw-sequence Deep Learning (`nn_wavenet_seq2seq_v14`, `nn_gru_seq2seq_v14`)
  - ICLR 2025 Tabular DL (`nn_tabm_v14`)
  - Joint-panel PyTorch Hurdle/Factor/Adaptive (`v11/v12/v13` strongest anchors)
  - Autoregressive Recursive GBDT (`gbdt_lgb_recursive_v14`, `gbdt_xgb_recursive_v14`)
  - Enriched 8-bucket Direct GBDT (`v13/v14` XGB/LGB/CatBoost)
  - SCHOOL specialist (`school_spec_v13`)

Runs strictly nested 6-fold LOFO comparing:
  1. `global_simplex` (decoupled 32f)
  2. `horizon_simplex` (`reg_h` grid)
  3. `conditional_ridge_meta` (`alpha` grid, decoupled 32f)
  4. `meta_lgb` (shallow depth-2 regularized LightGBM residual learner, decoupled 32f)
  5. Zero-Jensen Two-Way Mean-Log Macro Reconciliation (strictly CV-gated on BOTH F4 & All6o)
  6. Seasonally-audited `SCHOOL` routing + cross-seasonal Sierra calibration
  7. CV-gated `HOME APPLIANCES` log1p EB demand cap

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v14`.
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

V14_DIR = DATA_PROCESSED_DIR / "v14"


def _load_candidates_v14():
    names, paths, oofs, tests = [], {}, [], []

    # 1. All canonical v14 full-panel models
    for p in sorted(V14_DIR.glob("*.npz")):
        stem = p.stem
        if stem.startswith(("feats_", "macro_preds_")):
            continue
        oof_m, test_m, _ = load_model_preds(stem, in_dir=V14_DIR)
        names.append(stem)
        paths[stem] = p
        oofs.append(oof_m)
        tests.append(test_m)

    # 2. Strongest diverse v11/v12/v13 anchors (exclude weaker near-duplicates)
    anchors = (
        (V13_DIR, "nn_hurdle_matched_v13"),
        (V13_DIR, "nn_hurdle_store_v13"),
        (V13_DIR, "nn_adaptive_cal_v13"),
        (V13_DIR, "nn_family_graph_v13"),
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


def _run_meta_lgb_lofo(
    oof_stack: np.ndarray,
    p0_oof: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    meta_ctx: dict[str, dict[str, np.ndarray]],
    fam_mask: np.ndarray,
):
    """Shallow heavily-regularized depth-2 LightGBM residual meta-learner (strictly nested LOFO)."""
    import lightgbm as lgb

    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    M = oof_stack.shape[0]
    X_folds, r_folds, m_folds = [], [], []
    for f in FOLDS_V11:
        # Compact meta matrix: model diffs + p0 + pred_std + h_norm + is_promo + is_sparse + eb_vel + p0_q + np_ultra
        pf = oof_stack[:, f.index]
        p0 = p0_oof[f.index]
        cf = meta_ctx[f.name]
        h_norm = np.broadcast_to(((np.arange(HORIZON, dtype=np.float32) + 1.0) / float(HORIZON))[:, None, None], p0.shape)
        is_p = cf["is_promo"].astype(np.float32)
        is_sp = np.broadcast_to(cf["is_sparse"][None, :, :].astype(np.float32), p0.shape)
        p_std = np.std(pf, axis=0).astype(np.float32)
        ebv = np.broadcast_to(cf["eb_vel"][None, :, :].astype(np.float32), p0.shape)
        p0_q = (p0 - cf["q50_28"][None, :, :]).astype(np.float32)
        np_u = cf["is_np_ultra"].astype(np.float32)
        diff = (pf - p0[None]).reshape(M, -1).T.astype(np.float32)
        ctx_mat = np.column_stack([
            p0.ravel(), p_std.ravel(), h_norm.ravel(), is_p.ravel(),
            is_sp.ravel(), ebv.ravel(), p0_q.ravel(), np_u.ravel(),
        ]).astype(np.float32)
        X_folds.append(np.concatenate([diff, ctx_mat], axis=1))
        r_folds.append((y_log[f.index] - p0).ravel().astype(np.float32))
        m_folds.append(op3[f.index].ravel())

    params = {
        "objective": "regression",
        "learning_rate": 0.03,
        "max_depth": 2,
        "num_leaves": 4,
        "min_child_samples": 500,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 5.0,
        "reg_lambda": 50.0,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42,
    }
    out = p0_oof.copy().astype(np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        Xtr = np.concatenate([X_folds[k][m_folds[k]] for k in tr], axis=0)
        rtr = np.concatenate([r_folds[k][m_folds[k]] for k in tr], axis=0)
        m = lgb.LGBMRegressor(n_estimators=120, **params)
        m.fit(Xtr, rtr)
        adj = m.predict(X_folds[held]).reshape(HORIZON, N_STORES, N_FAMILIES)
        pred_h = np.clip(p0_oof[held] + adj, 0.0, 18.0)
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = pred_h[:, :, fi]
    return out.astype(np.float32)


def _apply_macro_reconcile(
    pred_oof: np.ndarray,
    fam_macro: np.ndarray,
    store_macro: np.ndarray,
    opened: np.ndarray,
    lam_f: float,
    lam_s: float,
) -> np.ndarray:
    """Zero-Jensen two-way mean-log soft reconciliation with (1 - exp(-z)) damping."""
    out = pred_oof.copy().astype(np.float64)
    for k in range(out.shape[0]):
        pk = out[k]
        opk = opened[k]  # (16, 54)
        # Bottom-up mean-log (masked to warm open stores)
        den_f = np.maximum(opk.sum(axis=1, keepdims=True), 1.0)
        bu_fam = np.where(opk[:, :, None], pk, 0.0).sum(axis=1) / den_f  # (16, 33)
        bu_sto = pk.mean(axis=2)  # (16, 54)
        df = fam_macro[k] - bu_fam  # (16, 33)
        ds = store_macro[k] - bu_sto  # (16, 54)
        damp = 1.0 - np.exp(-np.clip(pk, 0.0, 18.0))
        out[k] = np.clip(pk + damp * (lam_f * df[:, None, :] + lam_s * ds[:, :, None]), 0.0, 18.0)
    return out.astype(np.float32)


def _nested_macro_reconcile_lofo(
    base_oof: np.ndarray,
    fam_macro: np.ndarray,
    store_macro: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    fam_mask: np.ndarray,
):
    grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    out = base_oof.copy().astype(np.float64)

    def _best_pair(fold_ids: list[int]) -> tuple[float, float]:
        best_l = (0.0, 0.0)
        best_mse = float("inf")
        for lf in grid:
            for ls in grid:
                rec = _apply_macro_reconcile(base_oof[fold_ids], fam_macro[fold_ids], store_macro[fold_ids], opened[fold_ids], lf, ls)
                mk = op3[fold_ids]
                mse = float(np.mean((rec[mk] - y_log[fold_ids][mk]) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_l = (lf, ls)
        return best_l

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        lf, ls = _best_pair(tr)
        rec_h = _apply_macro_reconcile(base_oof[held : held + 1], fam_macro[held : held + 1], store_macro[held : held + 1], opened[held : held + 1], lf, ls)[0]
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = rec_h[:, :, fi]

    lf_all, ls_all = _best_pair(list(range(len(FOLDS_V11))))
    return out.astype(np.float32), {"lam_f": float(lf_all), "lam_s": float(ls_all)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v14.json"))
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates_v14()
    print(f"Loaded {len(names)} candidate models:\n  {names}\n", flush=True)
    hashes = {nm: sha256_file(paths[nm]) for nm in names}
    rel_paths = {nm: str(paths[nm].relative_to(DATA_PROCESSED_DIR)).replace("\\", "/") for nm in names}

    per_model = {}
    for nm, om in zip(names, oofs):
        per_model[nm] = evaluate_oof_v11(om, panel, label=nm, verbose=True)

    oof_stack = np.stack(oofs, axis=0).astype(np.float64)
    test_stack = np.stack(tests, axis=0).astype(np.float64)

    # Residual correlation matrix on F1..F4
    print("\n================ CROSS-PARADIGM RESIDUAL CORRELATION (F1..F4) ================")
    res = np.stack([(oof_stack[i, :4] - y_log[:4]).ravel() for i in range(len(names))], axis=0)
    corr = np.corrcoef(res)
    short = [n.replace("gbdt_", "g_").replace("nn_", "n_").replace("tsfm_", "t_")[:10] for n in names]
    print(f"{'':11s}" + " ".join(f"{s[:6]:>6s}" for s in short))
    for i, s in enumerate(short):
        print(f"{s:11s}" + " ".join(f"{corr[i, j]:6.3f}" for j in range(len(names))))

    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False

    print("\n================ ENSEMBLE BENCHMARK (STRICT NESTED 6-FOLD LOFO) ================")
    # 1. Global simplex (decoupled 32f)
    g_oof, g_w = _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="global_simplex_32f")
    best_32 = _eval_32f(g_oof, y_log, opened, panel.school_idx)
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            print(f"    {n:28s}: {w:.4f}")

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

    # 2b. Family x Horizon regularized simplex (decoupled 32f)
    base_reg_h = best["reg_h"] if best["reg_h"] is not None else 0.05
    for reg_f in (0.5, 1.5, 3.0, 6.0):
        fh_oof, fh_wg, fh_wh, fh_wf = _nested_family_horizon_simplex(
            oof_stack, y_log, opened, reg_h=base_reg_h, reg_f=reg_f, fam_mask=m32
        )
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

    # 3. Second-order conditional Ridge meta-stacker (decoupled 32f)
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    meta_ctx = build_meta_context_v13(panel)
    pre_mr_32 = _eval_32f(p0_oof, y_log, opened, panel.school_idx)
    best_mr_32 = pre_mr_32
    for alpha in (2000.0, 5000.0, 8000.0, 12000.0, 20000.0, 35000.0):
        mr_oof, mr_cfg = _run_conditional_ridge_lofo(
            oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx, alpha=alpha, fam_mask=m32
        )
        m_mr = evaluate_oof_v11(mr_oof, panel, label=f"cond_ridge_32f_alpha={alpha:g}")
        s32 = _eval_32f(mr_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f}")
        if (
            s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5
            and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5
            and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 3e-4
            and s32["score_32f"] < best_mr_32["score_32f"]
        ):
            use_meta_ridge = True
            meta_ridge_cfg = mr_cfg
            best_mr_32 = s32
            best["oof"] = mr_oof
            best["metrics"] = m_mr
            print(f"  -> KEPT 32f conditional Ridge meta-stacker alpha={alpha:g}")

    # 3b. Diagnostic: shallow depth-2 Meta-LightGBM (logged; only report if clearly beats Ridge)
    try:
        mlgb_oof = _run_meta_lgb_lofo(oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx, fam_mask=m32)
        m_mlgb = evaluate_oof_v11(mlgb_oof, panel, label="meta_lgb_d2_32f_diag")
        s32_ml = _eval_32f(mlgb_oof, y_log, opened, panel.school_idx)
        print(f"  [meta_lgb_diag 32f] F4={s32_ml['f4_32f']:.5f} Seas={s32_ml['seas_32f']:.5f} All6={s32_ml['all6_32f']:.5f}")
    except Exception as exc:
        print(f"  [meta_lgb_diag] skipped: {exc}")

    # 4. Zero-Jensen Two-Way Mean-Log Macro Reconciliation (strictly CV-gated!)
    use_macro_reconcile = False
    macro_reconcile_cfg = None
    macro_path = V14_DIR / "macro_preds_v14.npz"
    if macro_path.is_file():
        mz = np.load(macro_path)
        fam_m = mz["fam_oof"].astype(np.float64)
        sto_m = mz["store_oof"].astype(np.float64)
        pre_rec_oof = best["oof"]
        pre_rec_32 = _eval_32f(pre_rec_oof, y_log, opened, panel.school_idx)
        rec_oof, rec_cfg = _nested_macro_reconcile_lofo(pre_rec_oof, fam_m, sto_m, y_log, opened, fam_mask=m32)
        m_rec = evaluate_oof_v11(rec_oof, panel, label="best+macro_reconcile_nested")
        s32_r = _eval_32f(rec_oof, y_log, opened, panel.school_idx)
        print(f"  [macro_rec 32f] cfg={rec_cfg} F4={s32_r['f4_32f']:.5f} Seas={s32_r['seas_32f']:.5f} All6={s32_r['all6_32f']:.5f}")
        if (
            s32_r["f4_32f"] < pre_rec_32["f4_32f"] - 3e-5
            and s32_r["all6_32f"] < pre_rec_32["all6_32f"] - 3e-5
            and s32_r["seas_32f"] <= pre_rec_32["seas_32f"] + 2e-5
            and (rec_cfg["lam_f"] > 0.0 or rec_cfg["lam_s"] > 0.0)
        ):
            use_macro_reconcile = True
            macro_reconcile_cfg = {
                "rel_path": str(macro_path.relative_to(DATA_PROCESSED_DIR)).replace("\\", "/"),
                "sha256": sha256_file(macro_path),
                "lam_f": rec_cfg["lam_f"],
                "lam_s": rec_cfg["lam_s"],
                "exclude_school": True,
            }
            best["oof"] = rec_oof
            best["metrics"] = m_rec
            print(f"  -> KEPT macro reconciliation lam_f={rec_cfg['lam_f']}, lam_s={rec_cfg['lam_s']}")
        else:
            print("  -> REJECTED macro reconciliation (did not strictly improve BOTH F4 & All6o)")

    # 5. Joint SCHOOL routing + cross-seasonal Sierra calibration (strictly CV-gated!)
    use_school_spec = False
    school_spec_cfg = None
    use_school_rank_route = False
    school_rank_cfg = None
    use_sierra_sch_cal = False
    sierra_sch_cfg = None
    pre_sch_oof = best["oof"]
    pre_sch_m = evaluate_oof_v11(pre_sch_oof, panel, label="pre_school_route", verbose=False)
    best_joint_m = pre_sch_m
    best_joint_key = _score_key(pre_sch_m)
    best_joint_oof = pre_sch_oof

    sch_cands: list[tuple[str, np.ndarray, dict | None, dict | None, str]] = [
        ("no_route", pre_sch_oof, None, None, "panel_base"),
    ]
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

        sb_oof, sb_w = _fit_school_specialist_blend(
            pre_sch_oof, sch_oof_m, y_log, opened, panel.school_idx, seasonal_weight=3.0, reg=0.05
        )
        sch_cands.append((
            "school_spec",
            sb_oof,
            {"rel_path": sch_rel, "sha256": sch_sha, "model_names": sch_names, "weights": sb_w.tolist()},
            None,
            f"weights={np.round(sb_w, 3).tolist()}",
        ))
        for tk in (2, 3, 4, 5):
            rr_oof, rr_sel = _fit_school_mean_rank_route(
                pre_sch_oof, oof_stack, names, sch_oof_m, sch_names, y_log, opened, panel.school_idx, topk=tk
            )
            sch7_raw = float(np.mean([np.expm1(t_lookup[nm][:, sierra_top7]).mean() for nm in rr_sel]))
            sch_cands.append((
                f"mean_rank_top{tk}",
                rr_oof,
                None,
                {
                    "criterion": "mean_rank",
                    "topk": int(tk),
                    "selected_models": rr_sel,
                    "school_spec_rel_path": sch_rel,
                    "school_spec_sha256": sch_sha,
                },
                f"sel={rr_sel} TEST_SCH7={sch7_raw:.1f}",
            ))

    print("\n--- Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration Audit ---")
    for cname, coof, sspec_c, srank_c, note in sch_cands:
        for shrink in (0.0, 0.4, 0.6):
            if shrink == 0.0:
                joof, jsc = coof, None
            else:
                joof, jsc = _cross_seasonal_sierra_school_cal(coof, y_log, opened, panel, shrink=shrink)
                # Only allow Sierra cal if it helps BOTH S15 and S16 strictly!
                mr_raw = evaluate_oof_v11(coof, panel, verbose=False)
                mr_cal = evaluate_oof_v11(joof, panel, verbose=False)
                if not (mr_cal["s15_open"] < mr_raw["s15_open"] and mr_cal["s16_open"] < mr_raw["s16_open"]):
                    continue
            mj = evaluate_oof_v11(joof, panel, verbose=False)
            jk = _score_key(mj)
            tag = f"{cname}+sierra({shrink:g})" if shrink > 0 else cname
            print(
                f"  {tag:32s}: F4={mj['f4_all33']:.5f} (SCH={mj['f4_school']:.5f}) "
                f"S15o={mj['s15_open']:.5f} S16o={mj['s16_open']:.5f} SeasO={mj['seasonal_open']:.5f} All6o={mj['all6_open']:.5f} | {note}"
            )
            if (
                jk < best_joint_key - 1e-5
                and mj["f4_all33"] <= pre_sch_m["f4_all33"] + 1e-5
                and mj["all6_open"] <= pre_sch_m["all6_open"] + 1e-5
                and mj["seasonal_open"] <= pre_sch_m["seasonal_open"] + 5e-5
            ):
                best_joint_key = jk
                best_joint_m = mj
                best_joint_oof = joof
                use_school_spec = sspec_c is not None
                school_spec_cfg = sspec_c
                use_school_rank_route = srank_c is not None
                school_rank_cfg = srank_c
                use_sierra_sch_cal = jsc is not None
                sierra_sch_cfg = jsc

    if best_joint_oof is not pre_sch_oof:
        best["oof"] = best_joint_oof
        best["metrics"] = best_joint_m
        print(
            f"  -> KEPT JOINT SCHOOL: spec={use_school_spec} rank={use_school_rank_route} "
            f"({school_rank_cfg['selected_models'] if school_rank_cfg else 'n/a'}) sierra_cal={use_sierra_sch_cal} "
            f"(shift={sierra_sch_cfg['shift_test']:+.4f})" if sierra_sch_cfg else
            f"  -> KEPT JOINT SCHOOL: spec={use_school_spec} rank={use_school_rank_route} sierra_cal=False"
        )

    # 6. Per-store log1p-space Empirical-Bayes demand cap (HA-only)
    use_eb_cap = False
    eb_cap_cfg = None
    pre_cap_oof = best["oof"]
    pre_cap_m = best["metrics"]
    kw = {"ha_only": True, "thresh": 1.0, "min_h28": 0.0, "alpha": 5.0}
    cap_oof = apply_eb_cap_log1p(pre_cap_oof, panel, **kw)
    m_cap = evaluate_oof_v11(cap_oof, panel, label="best+eb_cap_ha_log1p")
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
        print("  -> KEPT eb_cap_ha_log1p")

    bm = best["metrics"]
    print(
        f"\n>>> FINAL v14 WINNER: mode={best['mode']} reg_h={best['reg_h']} meta_ridge={use_meta_ridge} "
        f"macro_rec={use_macro_reconcile} school_spec={use_school_spec} school_rank={use_school_rank_route} "
        f"sierra_sch_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f}\n"
        f"    vs v13 (F4=0.37298, SeasO=0.38348, All6o=0.37639): "
        f"dF4={bm['f4_all33']-0.372976:+.5f} dSeas={bm['seasonal_open']-0.383478:+.5f} dAll6={bm['all6_open']-0.376385:+.5f}"
    )

    manifest = {
        "version": "v14",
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
        "use_macro_reconcile": bool(use_macro_reconcile),
        "macro_reconcile_cfg": macro_reconcile_cfg,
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
    np.save(V14_DIR / "oof_ensemble_v14.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V14_DIR / 'oof_ensemble_v14.npy'}.")


if __name__ == "__main__":
    main()
