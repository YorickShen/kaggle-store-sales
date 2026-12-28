"""H4 (v19): Orthogonal Multi-Paradigm Backbone-Capped (C3 <= 35%) Meta-Stacker.

Extends `src/ensemble_v18.py` cleanly without modifying v11..v18 artifacts:
  1. Loads clean 32-model `v18` pool + all promoted `v19` `.npz` artifacts in `data/processed/v19/`
     (skipping `_ckpt_*`, `oof_*`, anchor caches).
  2. Enforces Amazon Chronos-3 family linear cap (`sum(w[c3_mask]) <= c3_cap`, default `0.35`).
  3. Stage 1: Compares Global Simplex vs Horizon-Band Simplex vs **3 Economic Regime Clusters
     Strongly-Shrunk Simplex** (High-Volume Staples / Medium-Count & Bursty / Ultra-Sparse,
     clusters computed strictly from training folds `tr`; NEVER 32-family unclustered!).
  4. Stage 2: Nested active-pruned Meta-Ridge (`v13` & `v16` meta contexts).
  5. Stage 3: Strictly nested CV-gated micro-calibrations:
     - Payday-clock traffic OLS calibration (`gamma in {0.0, 0.2, 0.3}`)
     - Causal `predict_open_probability` (`src/open_prob_v19.py`)
  6. Stage 4: Proximal-safe Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration
     (protecting `F4_SCH <= 0.5010`) + CV-gated HOME APPLIANCES log1p EB cap.

Run:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v19 --out reports/ensemble_summary_v19.json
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
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_model_preds,
    load_panel_v11,
    sha256_file,
)
from src.ensemble_v13 import (
    HORIZON_BANDS,
    V13_DIR,
    _cross_seasonal_sierra_school_cal,
    _fit_school_mean_rank_route,
    _fit_school_specialist_blend,
    apply_eb_cap_log1p,
    build_meta_context_v13,
)
from src.ensemble_v15 import (
    _eval_32f_v15,
    _fit_school_top6_simplex,
    _score_key_v15,
)
from src.ensemble_v16 import build_meta_context_v16
from src.ensemble_v18 import (
    V16_ANCHOR,
    _load_candidates_v18,
    _nested_capped_global_simplex,
    _nested_capped_horizon_simplex,
    _run_capped_pruned_cond_ridge_lofo,
    fit_capped_simplex_weights,
)
from src.features_v14 import compute_payday_clock_tx_te
from src.open_prob_v19 import predict_open_probability

V19_DIR = DATA_PROCESSED_DIR / "v19"

# v18 9/9-gate champion anchor for strict promotion target
V18_ANCHOR = {
    "f4_all33": 0.371053,
    "all6_open": 0.374621,
    "fold_f4": 0.373720,
    "s16_open": 0.374360,
    "f4_school": 0.500990,
    "zero_mse_share": 0.188800,
    "seasonal_open": 0.382040,
}


def _assign_3_regime_clusters(
    y_log_tr: np.ndarray,
    y_raw_tr: np.ndarray,
    op_tr: np.ndarray,
    school_idx: int,
) -> np.ndarray:
    """Assign each family to 1 of 3 economic regime clusters strictly from `tr` folds.

    Returns int32 array `(33,)` with values in `{0, 1, 2}` (`-1` for SCHOOL).
    """
    clusters = np.full(N_FAMILIES, 1, dtype=np.int32)
    for fi in range(N_FAMILIES):
        if fi == school_idx:
            clusters[fi] = -1
            continue
        yl = y_log_tr[:, :, :, fi][op_tr]
        yr = y_raw_tr[:, :, :, fi][op_tr]
        ml = float(yl.mean())
        zr = float((yr == 0.0).mean())
        if ml >= 4.2 and zr < 0.08:
            clusters[fi] = 0  # High-Volume Staples
        elif zr >= 0.35 or ml < 1.5:
            clusters[fi] = 2  # Ultra-Sparse / Intermittent
        else:
            clusters[fi] = 1  # Medium-Count & Bursty
    return clusters


def _nested_capped_cluster_simplex(
    oof_stack: np.ndarray,
    y_log: np.ndarray,
    y_raw: np.ndarray,
    opened: np.ndarray,
    c3_mask: np.ndarray,
    school_idx: int,
    c3_cap: float = 0.35,
    reg_c: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nested 3-cluster strongly-shrunk Simplex (strictly inside LOFO folds)."""
    M = oof_stack.shape[0]
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[school_idx] = False
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & m32[None, None, None, :]
    out = np.zeros_like(y_log, dtype=np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg = fit_capped_simplex_weights(Xg, y_log[tr][mg], c3_mask, c3_cap=c3_cap, reg=1e-4)
        base_mse = float(np.mean((Xg @ wg - y_log[tr][mg]) ** 2))

        cl = _assign_3_regime_clusters(y_log[tr], y_raw[tr], opened[tr], school_idx)
        # Preserve global-simplex prediction on SCHOOL for clean diagnostic printing (Stage 4 overwrites it)
        out[held][:, :, school_idx] = np.tensordot(wg, oof_stack[:, held][:, :, :, school_idx], axes=(0, 0))
        for cid in (0, 1, 2):
            f_mask = cl == cid
            if not f_mask.any():
                continue
            mc = np.broadcast_to(opened[tr, :, :, None], y_log[tr].shape) & f_mask[None, None, None, :]
            Xc = np.stack([oof_stack[i, tr][mc] for i in range(M)], axis=1)
            wc = fit_capped_simplex_weights(
                Xc, y_log[tr][mc], c3_mask, c3_cap=c3_cap, prior=wg, reg=reg_c * max(base_mse, 1e-4)
            )
            assert float(wc[c3_mask].sum()) <= c3_cap + 1e-4
            out[held][:, :, f_mask] = np.tensordot(wc, oof_stack[:, held][:, :, :, f_mask], axes=(0, 0))

    # Full-CV fit for TEST inference
    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wga = fit_capped_simplex_weights(Xga, y_log[op3], c3_mask, c3_cap=c3_cap, reg=1e-4)
    base_mse_a = float(np.mean((Xga @ wga - y_log[op3]) ** 2))
    cl_all = _assign_3_regime_clusters(y_log, y_raw, opened, school_idx)
    cw_all = np.zeros((3, M), dtype=np.float64)
    for cid in (0, 1, 2):
        f_mask = cl_all == cid
        if not f_mask.any():
            cw_all[cid] = wga
            continue
        mc = np.broadcast_to(opened[:, :, :, None], y_log.shape) & f_mask[None, None, None, :]
        Xc = np.stack([oof_stack[i][mc] for i in range(M)], axis=1)
        wc = fit_capped_simplex_weights(
            Xc, y_log[mc], c3_mask, c3_cap=c3_cap, prior=wga, reg=reg_c * max(base_mse_a, 1e-4)
        )
        assert float(wc[c3_mask].sum()) <= c3_cap + 1e-4
        cw_all[cid] = wc
    return out.astype(np.float32), wga, cw_all, cl_all


def _nested_payday_tx_cal(
    pred_oof: np.ndarray,
    y_log: np.ndarray,
    opened: np.ndarray,
    pte_by_fold: dict[str, np.ndarray],
    school_idx: int,
    gamma: float,
) -> tuple[np.ndarray, float]:
    """Strictly nested OLS slope on causal payday_clock_tx_te (excluding SCHOOL)."""
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[school_idx] = False
    out = pred_oof.copy().astype(np.float64)

    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        xs, rs = [], []
        for k in tr:
            fk = FOLDS_V11[k]
            xk = np.broadcast_to(pte_by_fold[fk.name][:, :, None], y_log[k].shape)
            mk = np.broadcast_to(opened[k][:, :, None], y_log[k].shape) & m32[None, None, :]
            xs.append(xk[mk])
            rs.append((y_log[k] - pred_oof[k])[mk])
        xtr = np.concatenate(xs)
        rtr = np.concatenate(rs)
        denom = float(np.dot(xtr, xtr)) + 1e-8
        beta = float(np.clip(np.dot(xtr, rtr) / denom, -2.0, 2.0))
        fh = FOLDS_V11[held]
        xh = pte_by_fold[fh.name][:, :, None]
        adj = np.clip(pred_oof[held] + gamma * beta * xh, 0.0, 18.0)
        out[held][:, :, m32] = adj[:, :, m32]

    # Full fit beta for TEST
    xs_a, rs_a = [], []
    for k, fk in enumerate(FOLDS_V11):
        xk = np.broadcast_to(pte_by_fold[fk.name][:, :, None], y_log[k].shape)
        mk = np.broadcast_to(opened[k][:, :, None], y_log[k].shape) & m32[None, None, :]
        xs_a.append(xk[mk])
        rs_a.append((y_log[k] - pred_oof[k])[mk])
    xa = np.concatenate(xs_a)
    ra = np.concatenate(rs_a)
    beta_all = float(np.clip(np.dot(xa, ra) / (float(np.dot(xa, xa)) + 1e-8), -2.0, 2.0))
    return out.astype(np.float32), beta_all


def _load_candidates_v19(exclude: set[str] | None = None):
    excl = exclude or set()
    names, paths, oofs, tests = [], {}, [], []

    # 1. All promoted v19 artifacts first
    if V19_DIR.is_dir():
        for p in sorted(V19_DIR.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("_ckpt_", "oof_", "feats_", "tfm", "school_spec_")):
                continue
            if stem in excl or stem in paths:
                continue
            oof_m, test_m, _ = load_model_preds(stem, in_dir=V19_DIR)
            names.append(stem)
            paths[stem] = p
            oofs.append(oof_m)
            tests.append(test_m)

    # 2. Clean 32-model v18 pool
    n18, p18, o18, t18 = _load_candidates_v18(exclude=excl)
    for nm, p, o, t in zip(n18, [p18[k] for k in n18], o18, t18):
        if nm in paths:
            continue
        names.append(nm)
        paths[nm] = p
        oofs.append(o)
        tests.append(t)
    return names, paths, oofs, tests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c3-cap", type=float, default=0.35)
    parser.add_argument("--exclude", type=str, default="")
    parser.add_argument("--meta-version", choices=["auto", "v13", "v16"], default="auto")
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v19.json"))
    args = parser.parse_args()

    V19_DIR.mkdir(parents=True, exist_ok=True)
    excl = {s.strip() for s in args.exclude.split(",") if s.strip()}

    panel = load_panel_v11(verify_dates=True)
    y_log, y_raw, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates_v19(exclude=excl)
    c3_mask = np.array([("chronos3" in n) or ("_c3_" in n) for n in names], dtype=bool)
    n_v19 = sum(1 for n in names if n.endswith("_v19"))
    print(f"Loaded {len(names)} candidates ({n_v19} new v19, C3-family={int(c3_mask.sum())}, cap={args.c3_cap:.2f}):", flush=True)
    print(f"  v19: {[n for n in names if n.endswith('_v19')]}\n", flush=True)

    hashes = {nm: sha256_file(paths[nm]) for nm in names}
    rel_paths = {nm: str(paths[nm].relative_to(DATA_PROCESSED_DIR)).replace("\\", "/") for nm in names}

    per_model = {}
    for nm, om in zip(names, oofs):
        per_model[nm] = evaluate_oof_v11(om, panel, label=nm, verbose=nm.endswith("_v19"))

    oof_stack = np.stack(oofs, axis=0).astype(np.float64)
    test_stack = np.stack(tests, axis=0).astype(np.float64)
    res = np.stack([(oof_stack[i, :4] - y_log[:4]).ravel() for i in range(len(names))], axis=0)
    corr = np.corrcoef(res)

    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False

    print(f"\n================ v19 STAGE 1: SIMPLEX COMPARISON (C3 <= {args.c3_cap:.2f}) ================")
    g_oof, g_w = _nested_capped_global_simplex(oof_stack, y_log, opened, c3_mask, c3_cap=args.c3_cap, reg=1e-4, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="v19_global_simplex_32f")
    best_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    c3_sum = float(g_w[c3_mask].sum())
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f} | C3_w={c3_sum:.4f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            tag = " [C3]" if (("chronos3" in n) or ("_c3_" in n)) else (" [NEW]" if n.endswith("_v19") else "")
            print(f"    {n:34s}: {w:.4f}{tag}")

    best = {
        "mode": "global_simplex",
        "reg_h": None,
        "reg_c": None,
        "global_weights": g_w,
        "horizon_weights": None,
        "cluster_weights": None,
        "cluster_ids": None,
        "oof": g_oof,
        "metrics": m_g,
    }

    # Horizon-band simplex
    for reg_h in (0.15, 0.5):
        h_oof, h_wg, h_wh = _nested_capped_horizon_simplex(oof_stack, y_log, opened, c3_mask, c3_cap=args.c3_cap, reg_h=reg_h, fam_mask=m32)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"v19_horizon_simplex_reg={reg_h:g}")
        s32 = _eval_32f_v15(h_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} | foldF4={m_h['folds_open']['F4']:.5f} S16={m_h['s16_open']:.5f}")
        if (
            s32["score_32f"] < best_32["score_32f"] - 1e-5
            and s32["f4_32f"] <= best_32["f4_32f"] + 1e-5
            and s32["all6_32f"] <= best_32["all6_32f"] + 1e-5
            and m_h["folds_open"]["F4"] <= m_g["folds_open"]["F4"] + 5e-5
            and m_h["s16_open"] <= m_g["s16_open"] + 5e-5
        ):
            best_32 = s32
            best = {
                "mode": "horizon_simplex",
                "reg_h": reg_h,
                "reg_c": None,
                "global_weights": h_wg,
                "horizon_weights": h_wh,
                "cluster_weights": None,
                "cluster_ids": None,
                "oof": h_oof,
                "metrics": m_h,
            }

    # 3 Economic Regime Clusters Strongly-Shrunk Simplex
    for reg_c in (0.5, 1.0, 2.0, 4.0):
        c_oof, c_wg, c_cw, c_ids = _nested_capped_cluster_simplex(
            oof_stack, y_log, y_raw, opened, c3_mask, panel.school_idx, c3_cap=args.c3_cap, reg_c=reg_c
        )
        m_c = evaluate_oof_v11(c_oof, panel, label=f"v19_cluster3_simplex_reg={reg_c:g}")
        s32 = _eval_32f_v15(c_oof, y_log, opened, panel.school_idx)
        counts = {cid: int((c_ids == cid).sum()) for cid in (0, 1, 2)}
        print(
            f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} "
            f"| foldF4={m_c['folds_open']['F4']:.5f} S16={m_c['s16_open']:.5f} | counts={counts}"
        )
        g_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
        if (
            s32["f4_32f"] < g_32["f4_32f"] - 1e-5
            and s32["all6_32f"] < g_32["all6_32f"] - 1e-5
            and s32["score_32f"] < best_32["score_32f"] - 1e-5
            and m_c["folds_open"]["F4"] <= m_g["folds_open"]["F4"] + 5e-5
            and m_c["s16_open"] <= m_g["s16_open"] + 5e-5
        ):
            best_32 = s32
            best = {
                "mode": "cluster_simplex",
                "reg_h": None,
                "reg_c": reg_c,
                "global_weights": c_wg,
                "horizon_weights": None,
                "cluster_weights": c_cw,
                "cluster_ids": c_ids,
                "oof": c_oof,
                "metrics": m_c,
            }
            print(f"  -> KEPT cluster_simplex reg_c={reg_c:g}")

    # Stage 2: Nested active-pruned Meta-Ridge (v13 vs v16)
    print(f"\n================ v19 STAGE 2: NESTED ACTIVE-PRUNED META-RIDGE ================")
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    meta_ctx_v13 = build_meta_context_v13(panel)
    meta_ctx_v16 = build_meta_context_v16(panel)
    pre_mr_32 = _eval_32f_v15(p0_oof, y_log, opened, panel.school_idx)
    best_mr_score = 0.60 * pre_mr_32["f4_32f"] + 0.40 * pre_mr_32["all6_32f"]
    mv_list = (("v13", meta_ctx_v13), ("v16", meta_ctx_v16)) if args.meta_version == "auto" else (((args.meta_version, meta_ctx_v13 if args.meta_version == "v13" else meta_ctx_v16),))

    for mv, mctx in mv_list:
        for alpha in (2000.0, 3500.0, 5000.0, 8000.0, 12000.0, 18000.0):
            mr_oof, mr_cfg = _run_capped_pruned_cond_ridge_lofo(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, mctx, c3_mask, args.c3_cap,
                alpha=alpha, fam_mask=m32, meta_version=mv, min_weight=0.002,
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_{mv}_alpha={alpha:g}")
            s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
            score_mr = 0.60 * s32["f4_32f"] + 0.40 * s32["all6_32f"]
            print(
                f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} score={score_mr:.5f} "
                f"(act={len(mr_cfg['active_indices'])}, foldF4={m_mr['folds_open']['F4']:.5f}, S16={m_mr['s16_open']:.5f}, z={m_mr['zero_mse_share']:.4f})"
            )
            prox_ok = m_mr["zero_mse_share"] <= V16_ANCHOR["zero_mse_share"] + 0.0040
            if (
                prox_ok
                and s32["f4_32f"] < pre_mr_32["f4_32f"] - 3e-5
                and s32["all6_32f"] < pre_mr_32["all6_32f"] - 3e-5
                and s32["seas_32f"] <= pre_mr_32["seas_32f"] + 1e-4
                and score_mr < best_mr_score
            ):
                use_meta_ridge, meta_ridge_cfg = True, mr_cfg
                best_mr_score = score_mr
                best["oof"], best["metrics"] = mr_oof, m_mr
                print(f"  -> KEPT pruned_ridge_{mv} alpha={alpha:g}")

    # Stage 3a: Nested payday-clock traffic micro-calibration (gamma in {0.0, 0.2, 0.3})
    print(f"\n================ v19 STAGE 3: NESTED MICRO-CALIBRATIONS ================")
    pte_by_fold = {
        f.name: compute_payday_clock_tx_te(panel, cutoff=f.cutoff)[f.val_start : f.val_end + 1]
        for f in FOLDS_V11
    }
    use_payday_tx_cal = False
    payday_tx_cfg = None
    pre_tx_oof = best["oof"]
    pre_tx_m = evaluate_oof_v11(pre_tx_oof, panel, verbose=False)
    pre_tx_32 = _eval_32f_v15(pre_tx_oof, y_log, opened, panel.school_idx)
    best_tx_32 = pre_tx_32
    for gamma in (0.2, 0.3):
        tx_oof, beta_all = _nested_payday_tx_cal(pre_tx_oof, y_log, opened, pte_by_fold, panel.school_idx, gamma=gamma)
        m_tx = evaluate_oof_v11(tx_oof, panel, label=f"payday_tx_cal_gamma={gamma:g}")
        s32 = _eval_32f_v15(tx_oof, y_log, opened, panel.school_idx)
        print(f"  [tx_cal] gamma={gamma:g} beta={beta_all:+.4f} dF4_32f={s32['f4_32f']-pre_tx_32['f4_32f']:+.5f} dAll6_32f={s32['all6_32f']-pre_tx_32['all6_32f']:+.5f} dfoldF4={m_tx['folds_open']['F4']-pre_tx_m['folds_open']['F4']:+.5f} dS16={m_tx['s16_open']-pre_tx_m['s16_open']:+.5f}")
        if (
            s32["f4_32f"] < best_tx_32["f4_32f"] - 1e-6
            and s32["all6_32f"] < best_tx_32["all6_32f"] - 1e-6
            and m_tx["folds_open"]["F4"] < pre_tx_m["folds_open"]["F4"] - 1e-6
            and m_tx["s16_open"] <= pre_tx_m["s16_open"] + 1e-6
        ):
            use_payday_tx_cal = True
            payday_tx_cfg = {"gamma": float(gamma), "beta": float(beta_all), "exclude_school": True}
            best_tx_32 = s32
            best["oof"], best["metrics"] = tx_oof, m_tx
            print(f"  -> KEPT payday_tx_cal gamma={gamma:g}")

    # Stage 4: Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration (F4_SCH <= 0.5010!)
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

    print("\n--- Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration Audit (v19) ---")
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
            sch_ok = mj["f4_school"] <= 0.50105
            s16_ok = mj["s16_open"] <= V16_ANCHOR["s16_open"] + 0.00005
            if (
                sch_ok
                and s16_ok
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

    # Stage 4b: CV-gated causal predict_open_probability
    use_open_prob = False
    pre_op_oof, pre_op_m = best["oof"], best["metrics"]
    op_oof = pre_op_oof.copy()
    for f in FOLDS_V11:
        p = predict_open_probability(panel, f.cutoff, run_lengths=True)
        op_oof[f.index] = pre_op_oof[f.index] * p[:, :, None]
    m_op = evaluate_oof_v11(op_oof, panel, label="best_x_open_prob")
    if (
        m_op["all6_open"] < pre_op_m["all6_open"] - 1e-6
        and m_op["f4_all33"] <= pre_op_m["f4_all33"] + 1e-6
        and m_op["s16_open"] <= pre_op_m["s16_open"] + 1e-6
    ):
        use_open_prob = True
        best["oof"], best["metrics"] = op_oof, m_op
        print("  -> KEPT causal predict_open_probability")

    # Stage 4c: CV-gated HOME APPLIANCES log1p EB demand cap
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
        f"\n>>> FINAL v19 WINNER: mode={best['mode']} C3_w={c3_final:.4f} meta_ridge={use_meta_ridge} ({mv_out}) "
        f"payday_tx_cal={use_payday_tx_cal} open_prob={use_open_prob} school_top6={use_school_top6_simplex} "
        f"sierra_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"foldF4={bm['folds_open']['F4']:.5f} S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} "
        f"SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f} z_mse={bm['zero_mse_share']:.4f}\n"
        f"    vs v18 (F4_all=0.37105, All6o=0.37462): "
        f"dAll={bm['f4_all33']-V18_ANCHOR['f4_all33']:+.5f} dAll6={bm['all6_open']-V18_ANCHOR['all6_open']:+.5f} "
        f"dfoldF4={bm['folds_open']['F4']-V18_ANCHOR['fold_f4']:+.5f} dS16={bm['s16_open']-V18_ANCHOR['s16_open']:+.5f}\n"
        f"    vs v16 (F4_all=0.37121, All6o=0.37479): "
        f"dAll={bm['f4_all33']-V16_ANCHOR['f4_all33']:+.5f} dAll6={bm['all6_open']-V16_ANCHOR['all6_open']:+.5f} "
        f"dSCH={bm['f4_school']-V16_ANCHOR['f4_school']:+.5f}"
    )

    manifest = {
        "version": "v19",
        "mode": best["mode"],
        "c3_cap": float(args.c3_cap),
        "c3_weight": c3_final,
        "decoupled_32f": True,
        "reg_h": best["reg_h"],
        "reg_c": best["reg_c"],
        "horizon_bands": [list(b) for b in HORIZON_BANDS],
        "models": names,
        "model_rel_paths": rel_paths,
        "model_sha256": hashes,
        "global_weights": [float(x) for x in best["global_weights"]],
        "weights": best["global_weights"].tolist(),
        "horizon_weights": best["horizon_weights"].tolist() if best["horizon_weights"] is not None else None,
        "cluster_weights": best["cluster_weights"].tolist() if best["cluster_weights"] is not None else None,
        "cluster_ids": best["cluster_ids"].tolist() if best["cluster_ids"] is not None else None,
        "use_meta_ridge": bool(use_meta_ridge),
        "meta_ridge_cfg": meta_ridge_cfg,
        "use_payday_tx_cal": bool(use_payday_tx_cal),
        "payday_tx_cfg": payday_tx_cfg,
        "use_open_prob": bool(use_open_prob),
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
    np.save(V19_DIR / "oof_ensemble_v19.npy", best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {V19_DIR / 'oof_ensemble_v19.npy'}.")


if __name__ == "__main__":
    main()
