"""多范式主干限额（C3 <= 35%）与各向异性精确 L2 条件 Stacking 集成主引擎（`v20–v24` 统一入口）。

本脚本支撑了历史最优 Public LB 冠军方案 `v24_l2_aniso`（Public LB `0.36656`，排名 `#347 / 1,370`）：
  1. 候选模型池加载：自动聚合 `v11..v20` 干净基模型与 `--extra-dirs`（如 `v21,v22,v24`）中的新晋 `.npz` 预测，
     并通过 `--exclude` / `--stage1-exclude` 隔离共线双胞胎与落后模型。
  2. Stage 1（全局限额 Simplex）：在 32 个非开学品类上严格嵌套求解非负凸组合权重，并强制限制
     Amazon Chronos-3 家族总权重 `sum(w[c3_mask]) <= c3_cap`（默认 `0.35`），避免单一底座过集中。
  3. Stage 2（严格嵌套活跃剪枝 + 各向异性条件 Meta-Ridge）：
     - 每折仅保留活跃模型子集（防止死权重噪声），围绕 `v16` 5 组条件交互特征
       （`diff * h_norm / is_promo / is_sparse / level_z / is_weekend`）进行二阶残差修正；
     - 支持 `--meta-alpha`（主项 L2）与 `--meta-alpha-inter`（二阶交互项独立强正则，如 `2000 / 30000`），
       以及可选 `--meta-raw-main`、`--meta-drop-noisy-inter`、`--meta-huber-delta`（默认 `0.0` 精确 L2）。
  4. Stage 3（发薪时钟客流微校准）：严格嵌套拟合 `payday_tx_cal(gamma=0.2)`。
  5. Stage 4（`SCHOOL` 隔离保护与后处理）：锁定非 TSFM 的 `SCHOOL` top-6 路由（`--school-lock-legacy`，
     `F4_SCH=0.50097`）+ Sierra 跨季校准 + 严格因果营业概率 + `HOME APPLIANCES` `log1p` 经验贝叶斯封顶。

冠军复现命令（`v24_l2_aniso`, LB `0.36656`）：
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.ensemble_v20 --version v24_l2_aniso ^
      --extra-dirs v21,v22,v24 --out reports/ensemble_summary_v24_l2_aniso.json ^
      --oof-out data/processed/v24/oof_ensemble_v24_l2_aniso.npy ^
      --stage1-exclude res_xgb_tfm3_basket_v24 --force-global --school-lock-legacy ^
      --meta-version v16 --meta-sel-reg 0.0015 --meta-alpha 2000 --meta-alpha-inter 30000 ^
      --meta-huber-delta 0.0 --meta-force-models tsfm_tirex_v16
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
    build_meta_matrix,
)
from src.ensemble_v15 import (
    _eval_32f_v15,
    _fit_school_top6_simplex,
    _score_key_v15,
)
from src.ensemble_v16 import build_meta_context_v16, build_meta_matrix_v16
from src.ensemble_v18 import (
    _nested_capped_global_simplex,
    _nested_capped_horizon_simplex,
    _run_capped_pruned_cond_ridge_lofo,
    fit_capped_simplex_weights,
)
from src.ensemble_v19 import (
    _load_candidates_v19,
    _nested_capped_cluster_simplex,
    _nested_payday_tx_cal,
)
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v14 import compute_payday_clock_tx_te
from src.open_prob_v19 import predict_open_probability

V20_DIR = DATA_PROCESSED_DIR / "v20"

# Locked v19_champ anchor (All-Time Best CV + Best Public LB 0.36706)
V19_ANCHOR = {
    "f4_all33": 0.370675,
    "f4_32f": 0.365856,
    "all6_open": 0.374330,
    "fold_f4": 0.373263,
    "s15_open": 0.389430,
    "s16_open": 0.374332,
    "f4_school": 0.500965,
    "zero_mse_share": 0.188528,
    "seasonal_open": 0.381928,
    "h9_16": 0.377914,
}

# Clean v19_champ excluded models (do not re-enter by default)
V19_CHAMP_DEFAULT_EXCLUDE = frozenset({"res_lgb_tfm3_zgate_v19", "pf_xgb_ar_v19"})


def build_meta_context_v20(panel) -> dict[str, dict[str, np.ndarray]]:
    """Extend v16 meta context with strictly causal `basket_surge` (`store_lp_delta14`)."""
    ctx = build_meta_context_v16(panel)
    for fs in ALL_FOLDS_AND_TEST:
        pr = load_promos_v12(panel, fs.name)
        b = compute_causal_basket_promos(panel, pr, fs.cutoff)[fs.val_start : fs.val_end + 1, :, 18]
        ctx[fs.name]["basket_surge"] = np.clip(b, -2.0, 2.0).astype(np.float64)[:, :, None]  # (16, 54, 1)
    return ctx


def build_meta_matrix_v20(preds_fold: np.ndarray, p0_fold: np.ndarray, c_fold: dict[str, np.ndarray]) -> np.ndarray:
    """`v16` meta-matrix + `diff * basket_surge` -> `(16*54*33, 7*M + 4)`."""
    base = build_meta_matrix_v16(preds_fold, p0_fold, c_fold)
    M = preds_fold.shape[0]
    diff = preds_fold - p0_fold[None]
    bs = c_fold["basket_surge"][None]  # (1, 16, 54, 1)
    extra = (diff * bs).reshape(M, -1).T.astype(np.float64)
    return np.concatenate([base, extra], axis=1)


def _solve_aniso_huber_ridge(
    Xs: np.ndarray,
    r: np.ndarray,
    M: int,
    alpha_main: float,
    alpha_inter: float = 0.0,
    huber_delta: float = 0.0,
    n_irls: int = 4,
    drop_noisy_inter: bool = False,
    alpha_ctx: float = 0.0,
) -> np.ndarray:
    """在训练折内求解各向异性 L2（及可选 Huber IRLS）线性元学习器。

    前 `M` 列主模型差值项与 4 列全局上下文项使用 `alpha_main`（或 `alpha_ctx`），
    其余二阶条件交互项使用更强正则 `alpha_inter`（如 `30000`），有效抑制交互过拟合。
    """
    D = Xs.shape[1]
    ai = float(alpha_inter) if alpha_inter > 0.0 else float(alpha_main)
    pen = np.full(D, ai, dtype=np.float64)
    pen[:M] = float(alpha_main)
    if 4 * M + 4 <= D:
        pen[4 * M : 4 * M + 4] = float(alpha_ctx) if alpha_ctx > 0.0 else float(alpha_main)
    if drop_noisy_inter and 6 * M + 4 <= D:
        # Prune noisy diff*is_sparse and diff*is_weekend blocks while retaining h_norm, is_promo, level_z
        pen[3 * M : 4 * M] = 1e9
        pen[5 * M + 4 : 6 * M + 4] = 1e9
    if huber_delta <= 0.0:
        return np.linalg.solve(Xs.T @ Xs + np.diag(pen), Xs.T @ r)
    w = np.ones(len(r), dtype=np.float64)
    beta = np.zeros(D, dtype=np.float64)
    for _ in range(max(1, int(n_irls))):
        Xw = Xs * w[:, None]
        beta = np.linalg.solve(Xw.T @ Xs + np.diag(pen), Xw.T @ r)
        res = np.abs(r - Xs @ beta)
        w = np.where(res <= huber_delta, 1.0, huber_delta / np.maximum(res, 1e-6))
    return beta


def _run_capped_pruned_cond_ridge_lofo_v20(
    oof_stack,
    p0_oof,
    y_log,
    opened,
    meta_ctx,
    c3_mask: np.ndarray,
    c3_cap: float,
    alpha: float,
    fam_mask: np.ndarray,
    meta_version: str = "v20",
    min_weight: float = 0.002,
    sel_reg: float = 1e-4,
    alpha_inter: float = 0.0,
    huber_delta: float = 0.0,
    force_indices: list[int] | None = None,
    drop_noisy_inter: bool = False,
    raw_main: bool = False,
    stage1_exclude_indices: list[int] | None = None,
):
    force_set = set(force_indices or [])
    s1_excl_set = set(stage1_exclude_indices or [])
    if (
        meta_version in ("v13", "v16")
        and abs(sel_reg - 1e-4) < 1e-12
        and alpha_inter <= 0.0
        and huber_delta <= 0.0
        and not force_set
        and not drop_noisy_inter
        and not raw_main
        and not s1_excl_set
    ):
        return _run_capped_pruned_cond_ridge_lofo(
            oof_stack, p0_oof, y_log, opened, meta_ctx, c3_mask, c3_cap,
            alpha=alpha, fam_mask=fam_mask, meta_version=meta_version, min_weight=min_weight,
        )
    M = oof_stack.shape[0]
    op3 = np.broadcast_to(opened[:, :, :, None], y_log.shape) & fam_mask[None, None, None, :]
    if meta_version == "v20":
        build_fn = build_meta_matrix_v20
    elif meta_version == "v16":
        build_fn = build_meta_matrix_v16
    else:
        build_fn = build_meta_matrix
    out = p0_oof.copy().astype(np.float64)
    for held in range(len(FOLDS_V11)):
        tr = [k for k in range(len(FOLDS_V11)) if k != held]
        mg = op3[tr]
        Xg_s = np.stack([oof_stack[i, tr][mg] for i in range(M)], axis=1)
        wg_tr = fit_capped_simplex_weights(Xg_s, y_log[tr][mg], c3_mask, c3_cap=c3_cap, reg=sel_reg)
        act_tr_set = {i for i in range(M) if wg_tr[i] > min_weight} | force_set
        if s1_excl_set:
            s1_tr_idx = [i for i in range(M) if i not in s1_excl_set]
            Xg_s1 = np.stack([oof_stack[i, tr][mg] for i in s1_tr_idx], axis=1)
            w_s1_tr = fit_capped_simplex_weights(Xg_s1, y_log[tr][mg], c3_mask[s1_tr_idx], c3_cap=c3_cap, reg=1e-4)
            act_tr_set |= {s1_tr_idx[p] for p, wv in enumerate(w_s1_tr) if wv > min_weight}
        act_tr = sorted(act_tr_set)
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
        if raw_main:
            sd[: len(act_tr)] = 1.0
        Xs = (Xtr - mu) / sd
        beta = _solve_aniso_huber_ridge(
            Xs, rtr, len(act_tr), alpha_main=alpha, alpha_inter=alpha_inter, huber_delta=huber_delta,
            drop_noisy_inter=drop_noisy_inter, alpha_ctx=(2000.0 if raw_main else 0.0),
        )
        fh = FOLDS_V11[held]
        Xev = (build_fn(sub[:, held], p0_oof[held], meta_ctx[fh.name]) - mu) / sd
        pred_h = np.clip(p0_oof[held].ravel() + (Xev @ beta), 0.0, 18.0).reshape(HORIZON, N_STORES, N_FAMILIES)
        for fi in range(N_FAMILIES):
            if fam_mask[fi]:
                out[held, :, :, fi] = pred_h[:, :, fi]

    Xga = np.stack([oof_stack[i][op3] for i in range(M)], axis=1)
    wga = fit_capped_simplex_weights(Xga, y_log[op3], c3_mask, c3_cap=c3_cap, reg=sel_reg)
    act_all_set = {i for i in range(M) if wga[i] > min_weight} | force_set
    if s1_excl_set:
        s1_a_idx = [i for i in range(M) if i not in s1_excl_set]
        Xga_s1 = np.stack([oof_stack[i][op3] for i in s1_a_idx], axis=1)
        w_s1_a = fit_capped_simplex_weights(Xga_s1, y_log[op3], c3_mask[s1_a_idx], c3_cap=c3_cap, reg=1e-4)
        act_all_set |= {s1_a_idx[p] for p, wv in enumerate(w_s1_a) if wv > min_weight}
    act_all = sorted(act_all_set)
    if len(act_all) < 2:
        act_all = list(np.argsort(wga)[-min(4, M):])
    sub_a = oof_stack[act_all]
    X_a_l, r_a_l = [], []
    for k in range(len(FOLDS_V11)):
        fk = FOLDS_V11[k]
        Xk = build_fn(sub_a[:, k], p0_oof[k], meta_ctx[fk.name])
        mk = op3[k].ravel()
        X_a_l.append(Xk[mk])
        r_a_l.append((y_log[k] - p0_oof[k]).ravel()[mk])
    Xa = np.concatenate(X_a_l, axis=0)
    ra = np.concatenate(r_a_l, axis=0)
    mu_a = Xa.mean(axis=0)
    sd_a = np.maximum(Xa.std(axis=0), 1e-6)
    if raw_main:
        sd_a[: len(act_all)] = 1.0
    Xsa = (Xa - mu_a) / sd_a
    beta_a = _solve_aniso_huber_ridge(
        Xsa, ra, len(act_all), alpha_main=alpha, alpha_inter=alpha_inter, huber_delta=huber_delta,
        drop_noisy_inter=drop_noisy_inter, alpha_ctx=(2000.0 if raw_main else 0.0),
    )
    cfg = {
        "alpha": float(alpha),
        "alpha_inter": float(alpha_inter if alpha_inter > 0.0 else alpha),
        "huber_delta": float(huber_delta),
        "drop_noisy_inter": bool(drop_noisy_inter),
        "raw_main": bool(raw_main),
        "meta_version": meta_version,
        "min_weight": float(min_weight),
        "sel_reg": float(sel_reg),
        "active_indices": [int(i) for i in act_all],
        "exclude_school": True,
        "mu": mu_a.tolist(),
        "sd": sd_a.tolist(),
        "beta": beta_a.tolist(),
    }
    return out.astype(np.float32), cfg


def _load_candidates_v20(exclude: set[str] | None = None, extra_dirs: list[str] | None = None):
    excl = set(exclude or set()) | set(V19_CHAMP_DEFAULT_EXCLUDE)
    names, paths, oofs, tests = [], {}, [], []

    # 0. Optional extra directories (e.g., v21) scanned first
    for ed in (extra_dirs or []):
        d_path = DATA_PROCESSED_DIR / ed
        if not d_path.is_dir():
            continue
        for p in sorted(d_path.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("_ckpt_", "oof_", "feats_", "tfm", "school_spec_")):
                continue
            if stem in excl or stem in paths:
                continue
            oof_m, test_m, _ = load_model_preds(stem, in_dir=d_path)
            names.append(stem)
            paths[stem] = p
            oofs.append(oof_m)
            tests.append(test_m)

    # 1. All promoted v20 artifacts next
    if V20_DIR.is_dir():
        for p in sorted(V20_DIR.glob("*.npz")):
            stem = p.stem
            if stem.startswith(("_ckpt_", "oof_", "feats_", "tfm", "school_spec_")):
                continue
            if stem in excl or stem in paths:
                continue
            oof_m, test_m, _ = load_model_preds(stem, in_dir=V20_DIR)
            names.append(stem)
            paths[stem] = p
            oofs.append(oof_m)
            tests.append(test_m)

    # 2. Clean 34-model v19_champ pool
    n19, p19, o19, t19 = _load_candidates_v19(exclude=excl)
    for nm, p, o, t in zip(n19, [p19[k] for k in n19], o19, t19):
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
    parser.add_argument("--meta-version", choices=["auto", "v13", "v16", "v20"], default="auto")
    parser.add_argument("--meta-alpha", type=float, default=0.0, help="Optional fixed Meta-Ridge alpha (0=auto sweep)")
    parser.add_argument("--meta-alpha-inter", type=float, default=0.0, help="Optional anisotropic L2 alpha for 2nd-order regime interactions (0=isotropic)")
    parser.add_argument("--meta-huber-delta", type=float, default=0.0, help="Optional Huber IRLS delta inside nested Meta-Ridge training (0=exact L2)")
    parser.add_argument("--meta-force-models", type=str, default="", help="Comma-separated orthogonal paradigm models kept active in Stage-2 Meta-Ridge")
    parser.add_argument("--meta-drop-noisy-inter", action="store_true", help="Prune noisy diff*is_sparse and diff*is_weekend interaction blocks")
    parser.add_argument("--meta-raw-main", action="store_true", help="Regularize Stage-2 main model diffs in raw weight units instead of standardized units")
    parser.add_argument("--meta-force-s1", action="store_true", help="Keep all Stage-1 active models inside Stage-2 Meta-Ridge active set")
    parser.add_argument("--extra-dirs", type=str, default="", help="Comma-separated extra subdirs under data/processed/ (e.g. v21)")
    parser.add_argument("--version", type=str, default="v20", help="Manifest version tag")
    parser.add_argument("--school-max-rmsle", type=float, default=0.50105, help="Max F4_SCH allowed for SCHOOL routing")
    parser.add_argument("--school-spec", type=str, default="v13/school_spec_v13.npz", help="Relative path under data/processed/ to school_spec .npz")
    parser.add_argument("--school-lock-legacy", action="store_true", help="Restrict SCHOOL selector pool to v11..v15 models so new 32f models never disturb safe v20 SCHOOL")
    parser.add_argument("--force-global", action="store_true", help="Keep global_simplex in Stage 1 (skip horizon/cluster simplex)")
    parser.add_argument("--simplex-reg", type=float, default=1e-4, help="L2 diversity regularization on Stage-1 global simplex weights")
    parser.add_argument("--meta-sel-reg", type=float, default=1e-4, help="L2 diversity regularization for Stage-2 Meta-Ridge active_indices selection")
    parser.add_argument("--stage1-exclude", type=str, default="", help="Comma-separated models excluded from Stage-1 simplex (kept available for Stage-2 Meta-Ridge)")
    parser.add_argument("--out", type=str, default=str(REPORTS_DIR / "ensemble_summary_v20.json"))
    parser.add_argument("--oof-out", type=str, default=str(V20_DIR / "oof_ensemble_v20.npy"))
    parser.add_argument("--quiet-models", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.oof_out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    excl = {s.strip() for s in args.exclude.split(",") if s.strip()}
    extra_dirs = [s.strip() for s in args.extra_dirs.split(",") if s.strip()]

    panel = load_panel_v11(verify_dates=True)
    y_log, y_raw, opened = get_fold_ground_truth(panel)
    for f in FOLDS_V11:
        warm = panel.opened[: f.cutoff].any(axis=0)
        opened[f.index] = opened[f.index] & warm[None, :]

    names, paths, oofs, tests = _load_candidates_v20(exclude=excl, extra_dirs=extra_dirs)
    c3_mask = np.array([("chronos3" in n) or ("_c3_" in n) for n in names], dtype=bool)
    ver_tag = f"_{args.version}"
    new_list = [n for n in names if n.endswith(ver_tag)]
    print(f"Loaded {len(names)} candidates ({len(new_list)} new {args.version}, C3-family={int(c3_mask.sum())}, cap={args.c3_cap:.2f}):", flush=True)
    print(f"  {args.version}: {new_list}\n", flush=True)

    hashes = {nm: sha256_file(paths[nm]) for nm in names}
    rel_paths = {nm: str(paths[nm].relative_to(DATA_PROCESSED_DIR)).replace("\\", "/") for nm in names}

    per_model = {}
    for nm, om in zip(names, oofs):
        per_model[nm] = evaluate_oof_v11(om, panel, label=nm, verbose=(nm.endswith(ver_tag) and not args.quiet_models))

    oof_stack = np.stack(oofs, axis=0).astype(np.float64)
    test_stack = np.stack(tests, axis=0).astype(np.float64)
    res = np.stack([(oof_stack[i, :4] - y_log[:4]).ravel() for i in range(len(names))], axis=0)
    corr = np.corrcoef(res)

    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False

    print(f"\n================ v20 STAGE 1: SIMPLEX COMPARISON (C3 <= {args.c3_cap:.2f}) ================")
    s1_excl = {s.strip() for s in args.stage1_exclude.split(",") if s.strip()}
    if s1_excl:
        s1_idx = [i for i, n in enumerate(names) if n not in s1_excl]
        g_oof, g_w_sub = _nested_capped_global_simplex(
            oof_stack[s1_idx], y_log, opened, c3_mask[s1_idx], c3_cap=args.c3_cap, reg=args.simplex_reg, fam_mask=m32
        )
        g_w = np.zeros(len(names), dtype=np.float64)
        for pos, orig_i in enumerate(s1_idx):
            g_w[orig_i] = g_w_sub[pos]
    else:
        g_oof, g_w = _nested_capped_global_simplex(oof_stack, y_log, opened, c3_mask, c3_cap=args.c3_cap, reg=args.simplex_reg, fam_mask=m32)
    m_g = evaluate_oof_v11(g_oof, panel, label="v20_global_simplex_32f")
    best_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    c3_sum = float(g_w[c3_mask].sum())
    print(f"  [32f] F4={best_32['f4_32f']:.5f} Seas={best_32['seas_32f']:.5f} All6={best_32['all6_32f']:.5f} | C3_w={c3_sum:.4f}")
    print("  Global 32f weights (> 0.003):")
    for n, w in sorted(zip(names, g_w), key=lambda kv: kv[1], reverse=True):
        if w > 0.003:
            tag = " [C3]" if (("chronos3" in n) or ("_c3_" in n)) else (" [NEW]" if n.endswith("_v20") else "")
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

    for reg_h in (() if args.force_global else (0.15, 0.5)):
        h_oof, h_wg, h_wh = _nested_capped_horizon_simplex(oof_stack, y_log, opened, c3_mask, c3_cap=args.c3_cap, reg_h=reg_h, fam_mask=m32)
        m_h = evaluate_oof_v11(h_oof, panel, label=f"v20_horizon_simplex_reg={reg_h:g}")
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

    g_32 = _eval_32f_v15(g_oof, y_log, opened, panel.school_idx)
    for reg_c in (() if args.force_global else (0.5, 1.0, 2.0)):
        c_oof, c_wg, c_cw, c_ids = _nested_capped_cluster_simplex(
            oof_stack, y_log, y_raw, opened, c3_mask, panel.school_idx, c3_cap=args.c3_cap, reg_c=reg_c
        )
        m_c = evaluate_oof_v11(c_oof, panel, label=f"v20_cluster3_simplex_reg={reg_c:g}")
        s32 = _eval_32f_v15(c_oof, y_log, opened, panel.school_idx)
        print(f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} | foldF4={m_c['folds_open']['F4']:.5f} S16={m_c['s16_open']:.5f}")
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

    # Stage 2: Nested active-pruned Meta-Ridge
    print(f"\n================ v20 STAGE 2: NESTED ACTIVE-PRUNED META-RIDGE ================")
    use_meta_ridge = False
    meta_ridge_cfg = None
    p0_oof = best["oof"]
    pre_mr_32 = _eval_32f_v15(p0_oof, y_log, opened, panel.school_idx)
    best_mr_score = 0.60 * pre_mr_32["f4_32f"] + 0.40 * pre_mr_32["all6_32f"]
    if args.meta_version == "auto":
        mv_list = (
            ("v16", build_meta_context_v16(panel)),
            ("v20", build_meta_context_v20(panel)),
        )
    elif args.meta_version == "v20":
        mv_list = (("v20", build_meta_context_v20(panel)),)
    elif args.meta_version == "v16":
        mv_list = (("v16", build_meta_context_v16(panel)),)
    else:
        mv_list = (("v13", build_meta_context_v13(panel)),)

    alphas_sweep = (float(args.meta_alpha),) if args.meta_alpha > 0.0 else (2000.0, 3500.0, 5000.0, 8000.0, 12000.0)
    force_names = {s.strip() for s in args.meta_force_models.split(",") if s.strip()}
    force_idx = sorted({i for i, n in enumerate(names) if n in force_names})
    s1_excl_idx = [i for i, n in enumerate(names) if n in s1_excl] if args.meta_force_s1 else None
    for mv, mctx in mv_list:
        for alpha in alphas_sweep:
            mr_oof, mr_cfg = _run_capped_pruned_cond_ridge_lofo_v20(
                oof_stack, p0_oof.astype(np.float64), y_log, opened, mctx, c3_mask, args.c3_cap,
                alpha=alpha, fam_mask=m32, meta_version=mv, min_weight=0.002, sel_reg=args.meta_sel_reg,
                alpha_inter=args.meta_alpha_inter, huber_delta=args.meta_huber_delta, force_indices=force_idx,
                drop_noisy_inter=args.meta_drop_noisy_inter, raw_main=args.meta_raw_main,
                stage1_exclude_indices=s1_excl_idx,
            )
            m_mr = evaluate_oof_v11(mr_oof, panel, label=f"pruned_ridge_{mv}_alpha={alpha:g}")
            s32 = _eval_32f_v15(mr_oof, y_log, opened, panel.school_idx)
            score_mr = 0.60 * s32["f4_32f"] + 0.40 * s32["all6_32f"]
            print(
                f"  [32f] F4={s32['f4_32f']:.5f} Seas={s32['seas_32f']:.5f} All6={s32['all6_32f']:.5f} score={score_mr:.5f} "
                f"(act={len(mr_cfg['active_indices'])}, foldF4={m_mr['folds_open']['F4']:.5f}, S16={m_mr['s16_open']:.5f}, z={m_mr['zero_mse_share']:.4f})"
            )
            prox_ok = m_mr["zero_mse_share"] <= V19_ANCHOR["zero_mse_share"] + 0.0045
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

    # Stage 3: Nested payday-clock traffic micro-calibration
    print(f"\n================ v20 STAGE 3: NESTED MICRO-CALIBRATIONS ================")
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
        print(
            f"  [tx_cal] gamma={gamma:g} beta={beta_all:+.4f} "
            f"dF4_32f={s32['f4_32f']-pre_tx_32['f4_32f']:+.5f} dAll6_32f={s32['all6_32f']-pre_tx_32['all6_32f']:+.5f} "
            f"dfoldF4={m_tx['folds_open']['F4']-pre_tx_m['folds_open']['F4']:+.5f} dS16={m_tx['s16_open']-pre_tx_m['s16_open']:+.5f}"
        )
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

    # Stage 4: Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration (protect F4_SCH <= 0.50105!)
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
    sch_path = DATA_PROCESSED_DIR / args.school_spec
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
            and (not args.school_lock_legacy or any(n.endswith(s) for s in ("_v11", "_v12", "_v13", "_v14", "_v15")))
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

    print("\n--- Joint SCHOOL Routing x Cross-Seasonal Sierra Calibration Audit (v20) ---")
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
            sch_ok = mj["f4_school"] <= args.school_max_rmsle
            s16_ok = mj["s16_open"] <= V19_ANCHOR["s16_open"] + 0.00005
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
    mv_out = meta_ridge_cfg.get("meta_version", "v16") if meta_ridge_cfg else "none"
    print(
        f"\n>>> FINAL {args.version} WINNER: mode={best['mode']} C3_w={c3_final:.4f} meta_ridge={use_meta_ridge} ({mv_out}) "
        f"payday_tx_cal={use_payday_tx_cal} open_prob={use_open_prob} school_top6={use_school_top6_simplex} "
        f"sierra_cal={use_sierra_sch_cal} eb_cap={use_eb_cap}\n"
        f"    F4_all33={bm['f4_all33']:.5f} (32f={bm['f4_32f']:.5f}, SCH={bm['f4_school']:.5f}) | "
        f"foldF4={bm['folds_open']['F4']:.5f} S15o={bm['s15_open']:.5f} S16o={bm['s16_open']:.5f} "
        f"SeasO={bm['seasonal_open']:.5f} All6o={bm['all6_open']:.5f} z_mse={bm['zero_mse_share']:.4f} H9-16={bm['h9_16']:.5f}\n"
        f"    vs v19 (F4_all=0.37067, All6o=0.37433): "
        f"dAll={bm['f4_all33']-V19_ANCHOR['f4_all33']:+.5f} dAll6={bm['all6_open']-V19_ANCHOR['all6_open']:+.5f} "
        f"dfoldF4={bm['folds_open']['F4']-V19_ANCHOR['fold_f4']:+.5f} dS16={bm['s16_open']-V19_ANCHOR['s16_open']:+.5f} "
        f"dSCH={bm['f4_school']-V19_ANCHOR['f4_school']:+.5f}"
    )

    manifest = {
        "version": args.version,
        "mode": best["mode"],
        "c3_cap": float(args.c3_cap),
        "c3_weight": c3_final,
        "decoupled_32f": True,
        "exclude": sorted(excl | V19_CHAMP_DEFAULT_EXCLUDE),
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
    oof_out = Path(args.oof_out)
    oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(oof_out, best["oof"].astype(np.float32))
    print(f"Saved manifest to {out_path} and OOF to {oof_out}.")


if __name__ == "__main__":
    main()
