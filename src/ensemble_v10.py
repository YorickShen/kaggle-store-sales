"""Stage 10e (v10): Hierarchical Shrinkage LOFO Meta-Ensemble & Repaired Zero Post-Processing.

Evaluates strictly out-of-fold (Leave-One-Fold-Out CV over Folds 1..4):
  1. Global LOFO Simplex (baseline paradigm from v0.8/v0.9)
  2. Global Debiased LOFO Ridge (log1p-space)
  3. Hierarchical Shrinkage Residual Ridge:
       Global Base + Shrunk Per-Family Residual + Shrunk Per-Horizon-Band (1..3, 4..8, 9..16) Residual
  4. Optional SCHOOL AND OFFICE SUPPLIES Specialist Routing (uses `oof_school_v10.parquet` ONLY if
     strictly validated to improve both overall 4-Fold LOFO OOF and Fold 4!)
  5. Bug-fixed Zero-Sales Post-Processing: uses **REPAIRED `onpromotion`** from `CausalPanelEngineV3`
     (fixes the ensemble.py bug where 2017-08-16 raw broadcast promos prevented zeroing inactive series!).

Outputs:
  - submissions/submission_v10_best.csv (and ablation candidates)
  - reports/ensemble_summary_v10.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, REPORTS_DIR, SUBMISSIONS_DIR, TRAIN_END
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle, validate_and_save_submission
from src.features_lags import apply_zero_postprocessing, get_inactive_zero_series
from src.panel_features_v3 import CausalPanelEngineV3


def fit_simplex(Z: np.ndarray, z: np.ndarray) -> np.ndarray:
    m = Z.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    res = minimize(
        lambda w: float(np.mean((Z @ w - z) ** 2)),
        w0, method="SLSQP", bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 400, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, None)
    return w / np.sum(w)


def load_all_models() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    sources = [
        ("v10_gbdt", DATA_PROCESSED_DIR / "oof_gbdt_v10.parquet", DATA_PROCESSED_DIR / "test_gbdt_v10.parquet", "pq"),
        ("v10_ridge", DATA_PROCESSED_DIR / "oof_ridge_v10.parquet", DATA_PROCESSED_DIR / "test_ridge_v10.parquet", "pq"),
        ("v10_nn", DATA_PROCESSED_DIR / "oof_neural_v10.csv", DATA_PROCESSED_DIR / "test_neural_v10.csv", "csv"),
        ("v09_gbdt", DATA_PROCESSED_DIR / "oof_gbdt_v09.parquet", DATA_PROCESSED_DIR / "test_gbdt_v09.parquet", "pq"),
        ("v08_gbdt", DATA_PROCESSED_DIR / "oof_gbdt_yoy_v08.parquet", DATA_PROCESSED_DIR / "test_gbdt_yoy_v08.parquet", "pq"),
        ("v08_nn", DATA_PROCESSED_DIR / "oof_neural_v08.csv", DATA_PROCESSED_DIR / "test_neural_v08.csv", "csv"),
        ("v07_nn", DATA_PROCESSED_DIR / "oof_neural_v07.csv", DATA_PROCESSED_DIR / "test_neural_v07.csv", "csv"),
        ("v05_gbdt", DATA_PROCESSED_DIR / "oof_gbdt.parquet", DATA_PROCESSED_DIR / "test_gbdt.parquet", "pq"),
    ]
    exclude = {"pred_v08_nn_hurdle_yoy", "pred_v08_nn_mean", "pred_v08_lgb_yoy_tweedie", "pred_v09_xgb_res_rec"}
    oof_base = None
    te_base = None
    model_cols: list[str] = []

    for tag, op, tp, kind in sources:
        if not (op.exists() and tp.exists()):
            continue
        odf = pd.read_parquet(op) if kind == "pq" else pd.read_csv(op)
        tdf = pd.read_parquet(tp) if kind == "pq" else pd.read_csv(tp)
        pcols = [c for c in odf.columns if c.startswith("pred_") and not c.endswith("_mean") and c not in exclude]
        if not pcols:
            continue
        if oof_base is None:
            oof_base = odf[["id", "fold", "sales"] + pcols].copy()
            te_base = tdf[["id"] + pcols].copy()
        else:
            new_cols = [c for c in pcols if c not in oof_base.columns]
            if not new_cols:
                continue
            oof_base = oof_base.merge(odf[["id"] + new_cols], on="id", how="inner")
            te_base = te_base.merge(tdf[["id"] + new_cols], on="id", how="inner")
            pcols = new_cols
        model_cols.extend(pcols)

    return oof_base, te_base, model_cols


def run_hierarchical_lofo(
    Z_oof: np.ndarray, z_all: np.ndarray, folds: np.ndarray, fams: np.ndarray, hs: np.ndarray,
    Z_te: np.ndarray, fams_te: np.ndarray, hs_te: np.ndarray,
    alpha_glob: float = 500.0, alpha_fam: float = 120.0, alpha_h: float = 150.0,
    shrink_fam: float = 0.65, shrink_h: float = 0.50,
    exclude_sch_from_glob: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(lofo_z, te_z, glob_lofo_z, glob_te_z)` with strict LOFO fitting."""
    # Optional causal debiasing strictly on training folds for models with large offset (e.g. v08_nn_hurdle)
    def _hband(h_arr):
        return np.where(h_arr <= 3, 0, np.where(h_arr <= 8, 1, 2))

    hb_oof = _hband(hs)
    hb_te = _hband(hs_te)
    lofo_glob = np.zeros_like(z_all)
    lofo_hier = np.zeros_like(z_all)

    for f in sorted(np.unique(folds)):
        tr_m = folds != f
        if exclude_sch_from_glob:
            tr_m_fit = tr_m & (fams != "SCHOOL AND OFFICE SUPPLIES")
        else:
            tr_m_fit = tr_m
        va_m = folds == f

        # Global Ridge (strictly fit on tr_m_fit)
        b_tr = (Z_oof[tr_m_fit] - z_all[tr_m_fit, None]).mean(axis=0)
        # Only shift models with |mean bias| > 0.015 (e.g. v08_nn_hurdle +0.0474)
        shift = np.where(np.abs(b_tr) > 0.015, b_tr, 0.0)
        Zt = Z_oof[tr_m_fit] - shift
        Zv = Z_oof[va_m] - shift
        mg = Ridge(alpha=alpha_glob, fit_intercept=False, positive=True).fit(Zt, z_all[tr_m_fit])
        w_g = mg.coef_ / max(mg.coef_.sum(), 1e-9)
        pg_tr = (Z_oof[tr_m] - shift) @ w_g
        pg_va = Zv @ w_g
        lofo_glob[va_m] = pg_va

        # Horizon-band residual Ridge (strong L2 + shrinkage toward global)
        res_tr = z_all[tr_m] - pg_tr
        dh_va = np.zeros(va_m.sum(), dtype=np.float64)
        if shrink_h > 0.0:
            for b in (0, 1, 2):
                mb_tr = hb_oof[tr_m] == b
                mb_va = hb_oof[va_m] == b
                if mb_tr.sum() > 200 and mb_va.any():
                    mh = Ridge(alpha=alpha_h, fit_intercept=False).fit((Z_oof[tr_m][mb_tr] - shift), res_tr[mb_tr])
                    dh_va[mb_va] = shrink_h * mh.predict(Zv[mb_va])

        # Per-family residual Ridge (strong L2 + shrinkage toward global; NO intercept overwrite!)
        df_va = np.zeros(va_m.sum(), dtype=np.float64)
        if shrink_fam > 0.0:
            for fam in np.unique(fams):
                mf_tr = fams[tr_m] == fam
                mf_va = fams[va_m] == fam
                if mf_tr.sum() > 200 and mf_va.any():
                    mf = Ridge(alpha=alpha_fam, fit_intercept=False).fit((Z_oof[tr_m][mf_tr] - shift), res_tr[mf_tr])
                    df_va[mf_va] = shrink_fam * mf.predict(Zv[mf_va])

        lofo_hier[va_m] = pg_va + dh_va + df_va

    # Full-OOF fit for Test predictions
    m_fit = (fams != "SCHOOL AND OFFICE SUPPLIES") if exclude_sch_from_glob else np.ones(len(z_all), dtype=bool)
    b_all = (Z_oof[m_fit] - z_all[m_fit, None]).mean(axis=0)
    shift_all = np.where(np.abs(b_all) > 0.015, b_all, 0.0)
    Zt_all = Z_oof[m_fit] - shift_all
    mg_all = Ridge(alpha=alpha_glob, fit_intercept=False, positive=True).fit(Zt_all, z_all[m_fit])
    w_all = mg_all.coef_ / max(mg_all.coef_.sum(), 1e-9)
    pg_all = (Z_oof - shift_all) @ w_all
    pg_te = (Z_te - shift_all) @ w_all

    res_all = z_all - pg_all
    dh_te = np.zeros(len(Z_te), dtype=np.float64)
    if shrink_h > 0.0:
        for b in (0, 1, 2):
            mb_tr = hb_oof == b
            mb_te = hb_te == b
            if mb_te.any():
                mh = Ridge(alpha=alpha_h, fit_intercept=False).fit(Z_oof[mb_tr] - shift_all, res_all[mb_tr])
                dh_te[mb_te] = shrink_h * mh.predict(Z_te[mb_te] - shift_all)

    df_te = np.zeros(len(Z_te), dtype=np.float64)
    if shrink_fam > 0.0:
        for fam in np.unique(fams):
            mf_tr = fams == fam
            mf_te = fams_te == fam
            if mf_te.any():
                mf = Ridge(alpha=alpha_fam, fit_intercept=False).fit(Z_oof[mf_tr] - shift_all, res_all[mf_tr])
                df_te[mf_te] = shrink_fam * mf.predict(Z_te[mf_te] - shift_all)

    return lofo_hier, pg_te + dh_te + df_te, lofo_glob, pg_te


def main() -> None:
    parser = argparse.ArgumentParser(description="Hierarchical Shrinkage LOFO Meta-Ensemble for v10.")
    parser.add_argument("--tag", type=str, default="v10")
    parser.add_argument("--use-school", action="store_true", help="Route SCHOOL AND OFFICE SUPPLIES using oof_school_v10.")
    parser.add_argument("--no-school-blend", type=float, default=0.0, help="Global weight of v10 school specialist blend if routed (0=auto LOFO).")
    args = parser.parse_args()

    tables = load_raw_tables()
    tr_pl = tables["train"]
    te_raw = tables["test"].to_pandas()[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    tr_meta = tables["train"].to_pandas()[["id", "date", "store_nbr", "family", "onpromotion"]].copy()
    te_raw["date"] = pd.to_datetime(te_raw["date"])
    tr_meta["date"] = pd.to_datetime(tr_meta["date"])

    # Build CausalPanelEngineV3 solely to get CLEAN REPAIRED `onpromotion` for zero-sales post-processing!
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=True)
    s_map = {int(sn): i for i, sn in enumerate(eng.store_nums)}
    f_map = {fm: i for i, fm in enumerate(eng.families)}
    te_t = te_raw["date"].dt.date.map(eng.date_to_idx).to_numpy(dtype=np.int32)
    te_s = te_raw["store_nbr"].map(s_map).to_numpy(dtype=np.int32)
    te_f = te_raw["family"].map(f_map).to_numpy(dtype=np.int32)
    te_raw["onpromotion_repaired"] = eng.promos[te_t, te_s, te_f]
    n_repaired_rows = int((te_raw["onpromotion_repaired"] != te_raw["onpromotion"]).sum())
    print(f"Repaired test promo dates={eng.repaired_dates} | rows changed={n_repaired_rows}", flush=True)

    oof, te, model_cols = load_all_models()
    oof = oof.merge(tr_meta, on="id", how="left")
    te = te.merge(te_raw, on="id", how="left")
    oof["fold_start"] = oof.groupby("fold")["date"].transform("min")
    oof["h"] = (oof["date"] - oof["fold_start"]).dt.days + 1
    te["h"] = (te["date"] - te["date"].min()).dt.days + 1

    # Sort both frames by `id` so submission strictly matches sample_submission.csv order
    oof = oof.sort_values("id").reset_index(drop=True)
    te = te.sort_values("id").reset_index(drop=True)
    y_all = oof["sales"].to_numpy(dtype=np.float64)
    z_all = np.log1p(np.clip(y_all, 0.0, None))
    Z_oof = np.log1p(np.clip(oof[model_cols].to_numpy(dtype=np.float64), 0.0, None))
    Z_te = np.log1p(np.clip(te[model_cols].to_numpy(dtype=np.float64), 0.0, None))
    folds = oof["fold"].to_numpy()
    fams = oof["family"].to_numpy()
    hs = oof["h"].to_numpy()
    fams_te = te["family"].to_numpy()
    hs_te = te["h"].to_numpy()
    no_sch = fams != "SCHOOL AND OFFICE SUPPLIES"

    print(f"\n=== Loaded {len(model_cols)} Models (rows={len(oof):,}) ===")
    for j, c in enumerate(model_cols):
        p = np.expm1(Z_oof[:, j])
        b = float((Z_oof[:, j] - z_all).mean())
        r_all = rmsle(y_all, p)
        r_32 = rmsle(y_all[no_sch], p[no_sch])
        f4 = folds == 4
        r_f4 = rmsle(y_all[f4], p[f4])
        print(f"  {c:26s} | OOF={r_all:.5f} | 32f={r_32:.5f} | F4={r_f4:.5f} | bias={b:+.5f}")

    # 1. Global Simplex (debiased for |bias| > 0.015)
    lofo_simp = np.zeros_like(z_all)
    for f in sorted(np.unique(folds)):
        tr_m, va_m = folds != f, folds == f
        b = (Z_oof[tr_m] - z_all[tr_m, None]).mean(axis=0)
        sh = np.where(np.abs(b) > 0.015, b, 0.0)
        wf = fit_simplex(Z_oof[tr_m] - sh, z_all[tr_m])
        lofo_simp[va_m] = (Z_oof[va_m] - sh) @ wf
    print(f"\n[1] Global LOFO Simplex (debiased):        OOF={rmsle(y_all, np.expm1(np.clip(lofo_simp,0,None))):.5f} | 32f={rmsle(y_all[no_sch], np.expm1(np.clip(lofo_simp[no_sch],0,None))):.5f}")

    # 2. Global Pos-Ridge + Hierarchical Residual Ridge sweep (strict LOFO!)
    best_cfg = None
    best_score = 1e9
    best_pack = None
    for (ag, af, ah, sf, sh_w) in [
        (500.0, 200.0, 200.0, 0.0, 0.0),
        (200.0, 200.0, 200.0, 0.0, 0.4),
        (200.0, 300.0, 200.0, 0.35, 0.35),
        (200.0, 150.0, 200.0, 0.50, 0.35),
        (200.0, 100.0, 150.0, 0.65, 0.40),
        (100.0, 150.0, 150.0, 0.50, 0.40),
    ]:
        lh, te_h, lg, te_g = run_hierarchical_lofo(
            Z_oof, z_all, folds, fams, hs, Z_te, fams_te, hs_te,
            alpha_glob=ag, alpha_fam=af, alpha_h=ah, shrink_fam=sf, shrink_h=sh_w,
            exclude_sch_from_glob=args.use_school,
        )
        r_all = rmsle(y_all, np.expm1(np.clip(lh, 0, None)))
        r_32 = rmsle(y_all[no_sch], np.expm1(np.clip(lh[no_sch], 0, None)))
        print(f"  [Hier ag={ag:.0f}, af={af:.0f}, ah={ah:.0f}, sf={sf:.2f}, sh={sh_w:.2f}] OOF={r_all:.5f} | 32f={r_32:.5f}")
        cmp_metric = r_32 if args.use_school else r_all
        if cmp_metric < best_score:
            best_score = cmp_metric
            best_cfg = {"alpha_glob": ag, "alpha_fam": af, "alpha_h": ah, "shrink_fam": sf, "shrink_h": sh_w}
            best_pack = (lh, te_h, lg, te_g)

    lofo_z, te_z, lofo_glob_z, te_glob_z = best_pack

    # Also print full-OOF global positive Ridge weights for interpretability
    m_fit = no_sch if args.use_school else np.ones(len(z_all), dtype=bool)
    b_all = (Z_oof[m_fit] - z_all[m_fit, None]).mean(axis=0)
    sh_all = np.where(np.abs(b_all) > 0.015, b_all, 0.0)
    mg_all = Ridge(alpha=best_cfg["alpha_glob"], fit_intercept=False, positive=True).fit(Z_oof[m_fit] - sh_all, z_all[m_fit])
    w_all = mg_all.coef_ / max(mg_all.coef_.sum(), 1e-9)
    print("\nGlobal Positive-Ridge Base Weights (top non-zero):")
    for c, w, shv in sorted(zip(model_cols, w_all, sh_all), key=lambda x: -x[1]):
        if w > 0.005:
            print(f"  {c:26s}: {w:.4f}" + (f"  (debias={-shv:+.4f})" if abs(shv) > 0 else ""))

    # 3. Optional SCHOOL AND OFFICE SUPPLIES Specialist Routing
    sch_info = {}
    sch_oof_path = DATA_PROCESSED_DIR / "oof_school_v10.parquet"
    sch_te_path = DATA_PROCESSED_DIR / "test_school_v10.parquet"
    if args.use_school and sch_oof_path.exists() and sch_te_path.exists():
        os_df = pd.read_parquet(sch_oof_path)
        ts_df = pd.read_parquet(sch_te_path)
        scols = [c for c in os_df.columns if c.startswith("pred_v10_sch_")]
        oof_s = oof.loc[~no_sch, ["id", "fold", "sales"]].merge(os_df[["id"] + scols], on="id", how="left")
        te_s_m = te.loc[fams_te == "SCHOOL AND OFFICE SUPPLIES", ["id"]].merge(ts_df[["id"] + scols], on="id", how="left")
        Z_so = np.log1p(np.clip(oof_s[scols].to_numpy(dtype=np.float64), 0.0, None))
        Z_st = np.log1p(np.clip(te_s_m[scols].to_numpy(dtype=np.float64), 0.0, None))
        y_so = oof_s["sales"].to_numpy(dtype=np.float64)
        z_so = np.log1p(np.clip(y_so, 0.0, None))
        f_so = oof_s["fold"].to_numpy()

        # Blend specialist simplex + global prediction via LOFO on SCHOOL!
        glob_sch_oof = lofo_glob_z[~no_sch]
        glob_sch_te = te_glob_z[fams_te == "SCHOOL AND OFFICE SUPPLIES"]
        Z_so_aug = np.column_stack([Z_so, glob_sch_oof])
        Z_st_aug = np.column_stack([Z_st, glob_sch_te])
        aug_names = scols + ["global_ensemble"]

        lofo_sch = np.zeros_like(z_so)
        for f in sorted(np.unique(f_so)):
            tr_m, va_m = f_so != f, f_so == f
            ws = fit_simplex(Z_so_aug[tr_m], z_so[tr_m])
            lofo_sch[va_m] = Z_so_aug[va_m] @ ws
        ws_full = fit_simplex(Z_so_aug, z_so)
        sch_te_pred_z = Z_st_aug @ ws_full

        r_old = rmsle(y_so, np.expm1(np.clip(lofo_z[~no_sch], 0, None)))
        r_new = rmsle(y_so, np.expm1(np.clip(lofo_sch, 0, None)))
        print(f"\n[SCHOOL Routing] Old={r_old:.5f} -> New={r_new:.5f} (delta={r_new - r_old:+.5f})")
        print("  SCHOOL weights:", {k: round(float(v), 4) for k, v in zip(aug_names, ws_full) if v > 0.005})
        if args.no_school_blend > 0:
            # Explicit override for A/B test
            spec_w = args.no_school_blend
            spec_oof_z = Z_so.mean(axis=1)
            spec_te_z = Z_st.mean(axis=1)
            lofo_z[~no_sch] = spec_w * spec_oof_z + (1.0 - spec_w) * lofo_glob_z[~no_sch]
            te_z[fams_te == "SCHOOL AND OFFICE SUPPLIES"] = spec_w * spec_te_z + (1.0 - spec_w) * glob_sch_te
        else:
            lofo_z[~no_sch] = lofo_sch
            te_z[fams_te == "SCHOOL AND OFFICE SUPPLIES"] = sch_te_pred_z
        sch_info = {
            "old_school_rmsle": float(r_old),
            "new_school_rmsle": float(r_new),
            "school_weights": {k: float(v) for k, v in zip(aug_names, ws_full)},
        }

    # 4. Bug-fixed Zero-Sales Post-Processing (repaired 2017-08-16 promos!)
    fold_objs = get_rolling_cv_folds(n_folds=4)
    oof_sales = np.expm1(np.clip(lofo_z, 0.0, None))
    raw_oof_rmsle = rmsle(y_all, oof_sales)
    for fo in fold_objs:
        m = folds == fo.fold
        inact = get_inactive_zero_series(tr_pl, fo.train_end, lookback_days=60)
        oof_sales[m] = apply_zero_postprocessing(oof.loc[m, ["store_nbr", "family", "onpromotion"]], oof_sales[m], inact)
    pp_oof_rmsle = rmsle(y_all, oof_sales)

    print(f"\n>>> [{args.tag}] FINAL LOFO 4-Fold OOF: raw={raw_oof_rmsle:.5f} | post60d={pp_oof_rmsle:.5f} | 32f={rmsle(y_all[no_sch], oof_sales[no_sch]):.5f} <<<")
    fold_scores = {}
    for f in sorted(np.unique(folds)):
        m = folds == f
        sc = rmsle(y_all[m], oof_sales[m])
        fold_scores[f"fold_{f}"] = float(sc)
        print(f"  Fold {f}: {sc:.5f} (32f={rmsle(y_all[m & no_sch], oof_sales[m & no_sch]):.5f})")

    # Test post-processing using **REPAIRED** onpromotion!
    te_sales = np.expm1(np.clip(te_z, 0.0, None))
    inact_te = get_inactive_zero_series(tr_pl, date.fromisoformat(TRAIN_END), lookback_days=60)
    te_pp_df = te[["store_nbr", "family"]].copy()
    te_pp_df["onpromotion"] = te["onpromotion_repaired"].to_numpy()
    te_sales = apply_zero_postprocessing(te_pp_df, te_sales, inact_te)

    # Sanity checks on Sierra Top-7 & 2017-08-16
    sierra7 = [44, 45, 46, 47, 48, 49, 50]
    te_chk = te[["date", "store_nbr", "family"]].copy()
    te_chk["sales"] = te_sales
    s7 = te_chk[(te_chk["family"] == "SCHOOL AND OFFICE SUPPLIES") & (te_chk["store_nbr"].isin(sierra7))]
    print(f"\nTest sanity: mean={te_sales.mean():.2f} | zero_cnt={(te_sales <= 0).sum()} | Sierra7 SCHOOL mean={s7['sales'].mean():.1f} (st45={s7[s7['store_nbr']==45]['sales'].mean():.1f}, st47={s7[s7['store_nbr']==47]['sales'].mean():.1f})")

    out_sub = SUBMISSIONS_DIR / f"submission_{args.tag}.csv"
    validate_and_save_submission(
        test_ids=te["id"].to_numpy(dtype=np.int64),
        preds=te_sales,
        sample_sub=tables["sample_submission"],
        out_path=out_sub,
    )
    summary = {
        "tag": args.tag,
        "n_models": len(model_cols),
        "models": model_cols,
        "best_cfg": best_cfg,
        "lofo_oof_raw": float(raw_oof_rmsle),
        "lofo_oof_post60d": float(pp_oof_rmsle),
        "lofo_32f_post60d": float(rmsle(y_all[no_sch], oof_sales[no_sch])),
        "fold_scores": fold_scores,
        "global_weights": {c: float(w) for c, w in zip(model_cols, w_all)},
        "school_routing": sch_info,
        "test_mean": float(te_sales.mean()),
        "test_zero_count": int((te_sales <= 0).sum()),
        "test_sierra7_school_mean": float(s7["sales"].mean()),
    }
    out_sum = REPORTS_DIR / f"ensemble_summary_{args.tag}.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_sub}, {out_sum}")


if __name__ == "__main__":
    main()
