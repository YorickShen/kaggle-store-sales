"""Step 3 (v16): Multi-Foundation + Axial-Transformer + Volume-Regime Conditional Meta-Stacker.

Loads all `v16/` + `v15/` + clean `v14/` + strongest `v11..v13` anchors (explicitly skipping buggy
`p_lead1` v14 Chronos duplicates).

Key v16 addition:
  `build_meta_matrix_v16` extends `v13` `build_meta_matrix` with two strictly-causal regime interactions:
    - `diff * level_z` (`level_z = clip((q50_28 - 3.5) / 2.5, -2.0, 2.5)`): routes continuous high-volume
      families toward TSFMs (`Chronos-3 / TimesFM / TiRex`) and low-volume intermittent families toward
      `TabM-big / CountHurdleNet / AxialPanelNet`.
    - `diff * is_weekend`: routes weekend-peaking families (`LIQUOR,WINE,BEER`, `PRODUCE`, etc.).
  Compares `v13` meta-matrix vs `v16` meta-matrix head-to-head on strict 6-fold nested LOFO and only
  keeps `v16` if it strictly improves CV without degrading `Seas_32f`.

Run with `D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v16 --out reports/ensemble_summary_v16.json`.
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
    _run_conditional_ridge_lofo,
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

V16_DIR = DATA_PROCESSED_DIR / "v16"


def build_meta_context_v16(panel) -> dict[str, dict[str, np.ndarray]]:
    """Extend v13 meta context with strictly causal `level_z` and deterministic `is_weekend`."""
    ctx = build_meta_context_v13(panel)
    for fs in ALL_FOLDS_AND_TEST:
        c = ctx[fs.name]
        c["level_z"] = np.clip((c["q50_28"] - 3.5) / 2.5, -2.0, 2.5).astype(np.float64)
        wknd = (panel.dates[fs.val_start : fs.val_end + 1].dayofweek.to_numpy() >= 5).astype(np.float64)
        c["is_weekend"] = wknd[:, None, None]  # (16, 1, 1)
    return ctx


def build_meta_matrix_v16(preds_fold: np.ndarray, p0_fold: np.ndarray, c_fold: dict[str, np.ndarray]) -> np.ndarray:
    """`v13` meta-matrix + `diff * level_z` + `diff * is_weekend` -> `(16*54*33, 6*M + 4)`."""
    base = build_meta_matrix(preds_fold, p0_fold, c_fold)
    M = preds_fold.shape[0]
    diff = preds_fold - p0_fold[None]
    lz = c_fold["level_z"][None, :, :]
    wk = c_fold["is_weekend"]
    extra = np.concatenate([
        (diff * lz[None]).reshape(M, -1).T,
        (diff * wk[None]).reshape(M, -1).T,
    ], axis=1).astype(np.float64)
    return np.concatenate([base, extra], axis=1)


def _run_cond_ridge_v16_lofo(oof_stack, p0_oof, y_log, opened, meta_ctx, alpha: float, fam_mask: np.ndarray):
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    X_folds, r_folds, m_folds = [], [], []
    for f in FOLDS_V11:
        X_folds.append(build_meta_matrix_v16(oof_stack[:, f.index], p0_oof[f.index], meta_ctx[f.name]))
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
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = pred_h[:, :, fi]

    Xall = np.concatenate([X_folds[k][m_folds[k]] for k in range(len(FOLDS_V11))], axis=0)
    rall = np.concatenate([r_folds[k][m_folds[k]] for k in range(len(FOLDS_V11))], axis=0)
    mu_a = Xall.mean(axis=0)
    sd_a = np.maximum(Xall.std(axis=0), 1e-6)
    Xsa = (Xall - mu_a) / sd_a
    beta_a = np.linalg.solve(Xsa.T @ Xsa + alpha * eye, Xsa.T @ rall)
    cfg = {
        "alpha": float(alpha),
        "meta_version": "v16",
        "exclude_school": True,
        "mu": mu_a.tolist(),
        "sd": sd_a.tolist(),
        "beta": beta_a.tolist(),
    }
    return out.astype(np.float32), cfg


def _run_pruned_cond_ridge_lofo(
    oof_stack,
    p0_oof,
    y_log,
    opened,
    meta_ctx,
    alpha: float,
    fam_mask: np.ndarray,
    meta_version: str = "v13",
    min_weight: float = 0.002,
):
    """Strictly nested active-pruned conditional Ridge meta-stacker (zero held-out peeking)."""
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    build_fn = build_meta_matrix if meta_version == "v13" else build_meta_matrix_v16
    out = p0_oof.copy().astype(np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg_s = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg_tr = fit_simplex_weights(Xg_s, y_log[tr][mg], reg=1e-4)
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

    # Final frozen TEST fit on all 6 folds
    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wg_all = fit_simplex_weights(Xga, y_log[op3], reg=1e-4)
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


def _load_candidates_v16():
    names, paths, oofs, tests = [], {}, [], []
    skip_v14 = {"tsfm_chronos3_base_v14", "tsfm_chronos2_zs_v14", "tsfm_chronos3_small_fam1k_v15"}

    for d in (V16_DIR, V15_DIR, V14_DIR):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("feats_", "macro_preds_", "_ckpt_")):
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
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v16.json"))
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    y_log, _, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates_v16()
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

    print("\n================ v16 ENSEMBLE BENCHMARK (STRICT NESTED 6-FOLD LOFO) ================")
    g_oof, g_w = _nested_global_simplex(oof_stack, y_log, opened, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="global_simplex_32f")
    best_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            print(f"    {n:32s}: {w:.4f}")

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

    # 2. Meta-stacker A/B: v13 build_meta_matrix vs v16 Volume-Regime build_meta_matrix_v16
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    meta_ctx_v13 = build_meta_context_v13(panel)
    meta_ctx_v16 = build_meta_context_v16(panel)
    pre_mr_32 = _eval_32f_v15(p0_oof, y_log, opened, panel.school_idx)
    best_mr_32 = pre_mr_32

    for alpha in (2000.0, 3500.0, 5000.0, 8000.0, 12000.0, 18000.0):
        mr_oof, mr_cfg = _run_pruned_cond_ridge_lofo(oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx_v13, alpha=alpha, fam_mask=m32, meta_version="v13", min_weight=0.002)
        m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_v13_alpha={alpha:g}")
        s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} (act={len(mr_cfg['active_indices'])})")
        if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4 and s32["score_32f"] < best_mr_32["score_32f"]:
            use_meta_ridge, meta_ridge_cfg = True, mr_cfg
            best_mr_32 = s32
            best["oof"], best["metrics"] = mr_oof, m_mr
            print(f"  -> KEPT pruned_ridge_v13 alpha={alpha:g}")

    for alpha in (2000.0, 3500.0, 5000.0, 8000.0, 12000.0, 18000.0):
        mr_oof, mr_cfg = _run_pruned_cond_ridge_lofo(oof_stack, p0_oof.astype(np.float64), y_log, opened, meta_ctx_v16, alpha=alpha, fam_mask=m32, meta_version="v16", min_weight=0.002)
        m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_v16_alpha={alpha:g}")
        s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} (act={len(mr_cfg['active_indices'])})")
        if s32["f4_32f"] < pre_mr_32["f4_32f"] - 5e-5 and s32["all6_32f"] < pre_mr_32["all6_32f"] - 5e-5 and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4 and s32["score_32f"] < best_mr_32["score_32f"]:
            use_meta_ridge, meta_ridge_cfg = True, mr_cfg
            best_mr_32 = s32
            best["oof"], best["metrics"] = mr_oof, m_mr
            print(f"  -> KEPT pruned_ridge_v16 alpha={alpha:g}")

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

        # Exclude pure zero-shot TSFMs from SCHOOL selector (they lack Sierra Sept 4 ramp -> SCH 0.60-0.87)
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
    mv = meta_ridge_cfg.get("meta_version", "v13") if meta_ridge_cfg else "none"
    print(
        f"\n>>> FINAL v16 WINNER: mode={best['mode']} meta_ridge={use_meta_ridge} ({mv}) "
        f"school_top6={use_school_top6_simplex} school_rank={use_school_rank_route} sierra_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f}\n"
        f"    vs v15b (F4=0.37191, SeasO=0.38266, All6o=0.37540): "
        f"dF4={bm['f4_all33']-0.37191:+.5f} dSeas={bm['seasonal_open']-0.38266:+.5f} dAll6={bm['all6_open']-0.37540:+.5f}"
    )

    manifest = {
        "version": "v16",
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
    np.save(V16_DIR / "oof_ensemble_v16.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V16_DIR / 'oof_ensemble_v16.npy'}.")


if __name__ == "__main__":
    main()
