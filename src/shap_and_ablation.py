"""Stage 5: TreeSHAP Economic Explainability, Ablation Progression, and Hybrid Diagnostics.

Generates 4 publication-grade 300-DPI figures (`figures/07_*.png` .. `10_*.png`) and
exports quantitative SHAP attribution summaries (`reports/shap_summary.json`) for the
final course report and GitHub documentation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR, SEED
from src.data_utils import get_rolling_cv_folds, load_raw_tables, rmsle
from src.features_lags import build_v03_lag_frame

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 11.5
plt.rcParams["axes.titleweight"] = "bold"


def plot_ablation_and_horizon_curve(
    public_lb_scores: dict[str, float],
    oof_v04: pd.DataFrame,
) -> Path:
    """Figure 07: Version-by-version CV & Kaggle Public LB ablation + 1..16 day horizon curve."""
    v01 = json.loads((REPORTS_DIR / "v01_baseline_metrics.json").read_text(encoding="utf-8"))
    v02 = json.loads((REPORTS_DIR / "v02_domain_metrics.json").read_text(encoding="utf-8"))
    v03 = json.loads((REPORTS_DIR / "v03_lags_metrics.json").read_text(encoding="utf-8"))
    v04 = json.loads((REPORTS_DIR / "v04_hybrid_metrics.json").read_text(encoding="utf-8"))

    versions = [
        "v0.1\nBaseline\n(17 feats)",
        "v0.2\n+Domain FE\n(68 feats)",
        "v0.3\n+Calendar Lags\n(108 feats)",
        "v0.4\nMulti-Horizon\nGPU Hybrid",
    ]
    cv_scores = [
        v01["overall_oof_rmsle"],
        v02["overall_oof_rmsle"],
        v03["overall_oof_rmsle"],
        v04["overall_oof_rmsle"],
    ]
    lb_scores = [
        public_lb_scores["v0.1"],
        public_lb_scores["v0.2"],
        public_lb_scores["v0.3"],
        public_lb_scores["v0.4"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    x = np.arange(len(versions))
    ax1.plot(x, lb_scores, marker="o", linewidth=2.3, markersize=8, color="#dc2626", label="Kaggle Public LB RMSLE")
    ax1.plot(x, cv_scores, marker="s", linewidth=2.3, markersize=8, color="#1d4ed8", label="4-Fold Rolling OOF RMSLE")
    for idx, (cv_v, lb_v) in enumerate(zip(cv_scores, lb_scores)):
        ax1.text(idx, lb_v + 0.0022, f"{lb_v:.5f}", ha="center", fontsize=9, color="#991b1b", fontweight="bold")
        ax1.text(idx, cv_v - 0.0038, f"{cv_v:.5f}", ha="center", fontsize=9, color="#1e3a8a", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(versions)
    ax1.set_ylabel("RMSLE (Lower is Better)")
    ax1.set_title("Ablation Study: Local Rolling CV vs. Kaggle Public LB")
    ax1.set_ylim(min(cv_scores) - 0.010, max(lb_scores) + 0.010)
    ax1.legend(loc="upper right")

    # Panel B: Per-horizon day (h = 1..16) error curve
    hor_rows = []
    for h in range(1, 17):
        sub = oof_v04[oof_v04["horizon"] == h]
        yt = sub["sales"].to_numpy()
        hor_rows.append(
            {
                "horizon": h,
                "ridge_econ": rmsle(yt, sub["pred_ridge_econ"].to_numpy()),
                "v03_fixed_lag16": rmsle(yt, sub["pred_lgbm_v03_global"].to_numpy()),
                "v04_hybrid": rmsle(yt, sub["pred_v04_hybrid_post"].to_numpy()),
            }
        )
    hdf = pd.DataFrame(hor_rows)
    ax2.plot(hdf["horizon"], hdf["ridge_econ"], marker="^", linestyle=":", color="#d97706", alpha=0.85, label="Econometric Per-Series Ridge")
    ax2.plot(hdf["horizon"], hdf["v03_fixed_lag16"], marker="o", linestyle="--", color="#64748b", linewidth=1.8, label="v0.3 Single LightGBM (Fixed Lag >= 16)")
    ax2.plot(hdf["horizon"], hdf["v04_hybrid"], marker="s", color="#16a34a", linewidth=2.2, label="v0.4 Multi-Horizon GPU Hybrid")
    ax2.set_xticks(range(1, 17))
    ax2.set_xlabel("Forecast Horizon h (Days Ahead)")
    ax2.set_ylabel("4-Fold OOF RMSLE")
    ax2.set_title("Forecast Error by Horizon Day (1 to 16 Days Ahead)")
    ax2.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout()
    out_path = FIGURES_DIR / "07_ablation_progression.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def compute_and_plot_shap() -> tuple[dict, Path, Path]:
    """Fit Fold-4 reference LightGBM and compute exact TreeSHAP attributions on 10,000 summer-2017 rows."""
    tables = load_raw_tables()
    tr_pd, _, feature_cols, cat_cols = build_v03_lag_frame(tables, train_start_filter="2015-01-01")
    tr_pd["date_only"] = pd.to_datetime(tr_pd["date"]).dt.date
    clean_flag = tr_pd["is_clean_train_row"].to_numpy(dtype=np.int8) == 1
    y_log = np.log1p(np.clip(tr_pd["sales"].to_numpy(dtype=np.float64), 0.0, None))

    f4 = get_rolling_cv_folds(n_folds=4)[-1]
    tr_mask = (tr_pd["date_only"] <= f4.train_end) & clean_flag
    va_mask = (tr_pd["date_only"] >= f4.val_start) & (tr_pd["date_only"] <= f4.val_end)

    model = lgb.LGBMRegressor(
        objective="regression",
        metric="rmse",
        learning_rate=0.05,
        num_leaves=127,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_estimators=960,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        tr_pd.loc[tr_mask, feature_cols],
        y_log[tr_mask],
        categorical_feature=cat_cols,
    )

    va_df = tr_pd.loc[va_mask].sample(n=min(10000, int(va_mask.sum())), random_state=SEED).reset_index(drop=True)
    X_sample = va_df[feature_cols]

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    ranking_idx = np.argsort(mean_abs_shap)[::-1]
    top20_idx = ranking_idx[:20]

    top_shap_list = [
        {
            "rank": int(r + 1),
            "feature": feature_cols[i],
            "mean_abs_shap": round(float(mean_abs_shap[i]), 5),
        }
        for r, i in enumerate(ranking_idx[:30])
    ]

    # Group SHAP importance by economic / engineering domain
    domain_groups = {
        "Autoregressive Sales Lags & Weekday Profile": [
            c for c in feature_cols if c.startswith("sales_")
        ],
        "Hierarchical & Store Traffic (Transactions) Lags": [
            c for c in feature_cols if c.startswith(("store_sales_", "family_sales_", "cluster_fam_sales_", "tx_"))
        ],
        "Promotion Elasticity & Store/Chain Spillover": [
            c for c in feature_cols if "promo" in c
        ],
        "Static Store & Product Identity": [
            "store_nbr", "family", "city", "state", "type", "cluster", "days_since_open"
        ],
        "Calendar, Seasonality & Bi-Weekly Paydays": [
            "time_idx", "year", "month", "day", "dow", "dayofyear", "weekofyear",
            "is_weekend", "is_month_start", "is_month_end", "is_payday_15", "is_payday",
            "is_post_payday", "days_since_payday", "days_until_payday",
            "sin_doy", "cos_doy", "sin_dow", "cos_dow", "sin_dom", "cos_dom",
        ],
        "Macroeconomic Oil & Deduplicated Holidays": [
            c for c in feature_cols if c.startswith(("oil_", "is_active_holiday", "is_national", "is_regional", "is_transfer", "is_additional", "is_makeup", "is_commercial", "holiday_"))
        ],
    }
    col_to_idx = {c: i for i, c in enumerate(feature_cols)}
    group_shap_totals = {}
    for gname, cols in domain_groups.items():
        idxs = [col_to_idx[c] for c in cols if c in col_to_idx]
        # Sum of mean(|SHAP|) across features in this economic block
        group_shap_totals[gname] = round(float(np.sum(mean_abs_shap[idxs])), 5)

    # Figure 08: Top-20 Mean |SHAP| Bar + Domain Group Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    top20_names = [feature_cols[i] for i in top20_idx][::-1]
    top20_vals = [mean_abs_shap[i] for i in top20_idx][::-1]
    ax1.barh(top20_names, top20_vals, color="#2563eb")
    ax1.set_xlabel("Mean |SHAP Value| (Impact on log1p(Sales))")
    ax1.set_title("Top-20 Individual Features by TreeSHAP Attribution")
    for idx, val in enumerate(top20_vals):
        ax1.text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.3)
    ax1.set_xlim(0, max(top20_vals) * 1.18)

    g_items = sorted(group_shap_totals.items(), key=lambda kv: kv[1], reverse=False)
    g_Palette = ["#64748b", "#d97706", "#7c3aed", "#0d9488", "#16a34a", "#1d4ed8"]
    ax2.barh([k for k, _ in g_items], [v for _, v in g_items], color=g_Palette[: len(g_items)])
    ax2.set_xlabel("Cumulative Mean |SHAP| Across Block Features")
    ax2.set_title("Attribution Share by Economic / Engineering Module")
    for idx, (_, val) in enumerate(g_items):
        ax2.text(val + 0.01, idx, f"{val:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, max(v for _, v in g_items) * 1.22)

    fig.tight_layout()
    p08 = FIGURES_DIR / "08_shap_feature_attribution.png"
    fig.savefig(p08)
    plt.close(fig)

    # Figure 09: 3-Panel Economic Mechanism Deep-Dive (Promo Elasticity, Paydays, Store Traffic & Oil)
    promo_cols = [c for c in feature_cols if "promo" in c]
    promo_idxs = [col_to_idx[c] for c in promo_cols]
    total_promo_shap = np.sum(shap_vals[:, promo_idxs], axis=1)

    pay_cols = ["day", "is_month_end", "is_month_start", "is_payday_15", "is_payday", "is_post_payday", "days_since_payday", "days_until_payday", "sin_dom", "cos_dom"]
    pay_idxs = [col_to_idx[c] for c in pay_cols if c in col_to_idx]
    total_payday_shap = np.sum(shap_vals[:, pay_idxs], axis=1)

    tx_cols = [c for c in feature_cols if c.startswith("tx_")]
    tx_idxs = [col_to_idx[c] for c in tx_cols]
    total_tx_shap = np.sum(shap_vals[:, tx_idxs], axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Diminishing Marginal Returns of Promotion (Total Promo SHAP vs log1p(onpromotion))
    has_p = va_df["onpromotion"].to_numpy() > 0
    axes[0].scatter(
        va_df.loc[~has_p, "log_onpromotion"],
        total_promo_shap[~has_p],
        s=8,
        alpha=0.25,
        color="#94a3b8",
        label="No Promo (0)",
    )
    axes[0].scatter(
        va_df.loc[has_p, "log_onpromotion"],
        total_promo_shap[has_p],
        s=10,
        alpha=0.32,
        color="#16a34a",
        label="Active Promo (>0)",
    )
    # Binned mean curve for active promos
    promo_df_plot = pd.DataFrame(
        {"log_p": va_df["log_onpromotion"].to_numpy(), "shap_p": total_promo_shap}
    )
    promo_df_plot["bin"] = pd.cut(promo_df_plot["log_p"], bins=12)
    b_curve = promo_df_plot.groupby("bin", observed=True).agg(
        x=("log_p", "mean"), y=("shap_p", "mean")
    ).dropna()
    axes[0].plot(b_curve["x"], b_curve["y"], color="#14532d", linewidth=2.2, marker="o", markersize=4, label="Mean Elasticity Curve")
    axes[0].axhline(0.0, color="#334155", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("log(1 + onpromotion)")
    axes[0].set_ylabel("Total Promotion Module SHAP (Delta log-sales)")
    axes[0].set_title("A. Promotion Elasticity & Concave Returns")
    axes[0].legend(fontsize=8.3)

    # Panel B: Bi-Weekly Payday Cycle Attribution across Days Since Payday
    pay_plot = pd.DataFrame(
        {
            "days_since_payday": va_df["days_since_payday"].to_numpy(),
            "pay_shap": total_payday_shap,
        }
    )
    pay_agg = pay_plot.groupby("days_since_payday", as_index=False)["pay_shap"].mean()
    bar_c = ["#dc2626" if d in (0, 1, 2) else "#64748b" for d in pay_agg["days_since_payday"]]
    axes[1].bar(pay_agg["days_since_payday"], pay_agg["pay_shap"], color=bar_c)
    axes[1].axhline(0.0, color="#334155", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("Days Elapsed Since Last Payday (15th / Month-End)")
    axes[1].set_ylabel("Mean Payday/Day-of-Month SHAP")
    axes[1].set_title("B. Payday & Post-Payday Consumption Impulse")

    # Panel C: Lagged Store Customer Traffic (Transactions) Transmission
    axes[2].scatter(
        va_df["tx_dow_mean4w"],
        total_tx_shap,
        s=9,
        alpha=0.25,
        color="#0d9488",
    )
    axes[2].axhline(0.0, color="#334155", linestyle="--", linewidth=1.0)
    axes[2].set_xlabel("4-Week Same-Weekday Store Traffic log(1 + tx)")
    axes[2].set_ylabel("Total Store-Traffic Module SHAP")
    axes[2].set_title("C. Store Foot-Traffic Spillover Attribution")

    fig.tight_layout()
    p09 = FIGURES_DIR / "09_shap_economic_elasticity.png"
    fig.savefig(p09)
    plt.close(fig)

    promo_lift_active_vs_zero = float(np.mean(total_promo_shap[has_p]) - np.mean(total_promo_shap[~has_p]))
    payday_window_lift = float(
        pay_plot.loc[pay_plot["days_since_payday"].isin([0, 1, 2]), "pay_shap"].mean()
        - pay_plot.loc[~pay_plot["days_since_payday"].isin([0, 1, 2]), "pay_shap"].mean()
    )

    shap_info = {
        "sample_rows": int(len(va_df)),
        "validation_window": f"{f4.val_start} ~ {f4.val_end}",
        "top_30_individual_features": top_shap_list,
        "module_cumulative_mean_abs_shap": group_shap_totals,
        "economic_quantification": {
            "mean_promo_shap_delta_log_sales_active_vs_zero": round(promo_lift_active_vs_zero, 5),
            "implied_multiplicative_promo_sales_lift_pct": round((np.exp(promo_lift_active_vs_zero) - 1.0) * 100.0, 2),
            "payday_first_3days_shap_lift_delta_log_sales": round(payday_window_lift, 5),
            "implied_payday_impulse_pct": round((np.exp(payday_window_lift) - 1.0) * 100.0, 2),
        },
    }
    return shap_info, p08, p09


def plot_hybrid_weights_and_family_gains(oof_v04: pd.DataFrame) -> Path:
    """Figure 10: Per-Horizon-Bucket Simplex Weights + Top-12 Improved Product Families."""
    v04 = json.loads((REPORTS_DIR / "v04_hybrid_metrics.json").read_text(encoding="utf-8"))
    bw = v04["per_bucket_simplex_weights"]
    buckets = list(bw.keys())
    models = list(next(iter(bw.values())).keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))
    bottom = np.zeros(len(buckets), dtype=np.float64)
    palette = ["#d97706", "#2563eb", "#0d9488", "#7c3aed", "#ec4899", "#1e3a8a", "#16a34a", "#dc2626"]
    for idx, m in enumerate(models):
        vals = np.array([bw[b].get(m, 0.0) for b in buckets], dtype=np.float64)
        if np.max(vals) > 0.005:
            ax1.bar(buckets, vals, bottom=bottom, label=m, color=palette[idx % len(palette)])
            bottom += vals
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Optimal Convex Ensemble Weight")
    ax1.set_xlabel("Forecast Horizon Bucket")
    ax1.set_title("Optimal Hybrid Ensemble Weights by Horizon Bucket")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: Top-12 Product Families with Largest OOF RMSLE Reduction (v0.4 Hybrid vs Econometric Ridge / v0.3)
    fam_gains = []
    for fam, g in oof_v04.groupby("family"):
        yt = g["sales"].to_numpy()
        sc_ridge = rmsle(yt, g["pred_ridge_econ"].to_numpy())
        sc_v03 = rmsle(yt, g["pred_lgbm_v03_global"].to_numpy())
        sc_v04 = rmsle(yt, g["pred_v04_hybrid_post"].to_numpy())
        fam_gains.append(
            {
                "family": str(fam),
                "gain_vs_ridge": sc_ridge - sc_v04,
                "gain_vs_v03": sc_v03 - sc_v04,
                "v04_rmsle": sc_v04,
            }
        )
    fdf = pd.DataFrame(fam_gains).sort_values("gain_vs_v03", ascending=False).head(12).iloc[::-1]
    ax2.barh(fdf["family"], fdf["gain_vs_v03"] * 1000.0, color="#16a34a")
    ax2.set_xlabel("RMSLE Reduction vs. v0.3 Single LightGBM (x 1e-3)")
    ax2.set_title("Top-12 Product Families Improved by v0.4 Multi-Horizon Hybrid")
    for idx, val in enumerate(fdf["gain_vs_v03"] * 1000.0):
        ax2.text(val + 0.15, idx, f"-{val:.2f}e-3", va="center", fontsize=8.3)
    ax2.set_xlim(0, max(fdf["gain_vs_v03"] * 1000.0) * 1.24)

    fig.tight_layout()
    p10 = FIGURES_DIR / "10_hybrid_weights_and_family_gains.png"
    fig.savefig(p10)
    plt.close(fig)
    return p10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lb-v01", type=float, default=0.43277)
    parser.add_argument("--lb-v02", type=float, default=0.42244)
    parser.add_argument("--lb-v03", type=float, default=0.40496)
    parser.add_argument("--lb-v04", type=float, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    public_lb = {
        "v0.1": args.lb_v01,
        "v0.2": args.lb_v02,
        "v0.3": args.lb_v03,
        "v0.4": args.lb_v04,
    }
    oof_v04 = pd.read_parquet(DATA_PROCESSED_DIR / "oof_v04_hybrid.parquet")

    print("[Stage 5] Generating Figure 07 (Ablation & Horizon Error Curve)...", flush=True)
    p07 = plot_ablation_and_horizon_curve(public_lb, oof_v04)

    print("[Stage 5] Computing exact TreeSHAP attributions & Figures 08-09...", flush=True)
    shap_info, p08, p09 = compute_and_plot_shap()
    shap_info["public_lb_progression"] = public_lb

    print("[Stage 5] Generating Figure 10 (Hybrid Weights & Family Gains)...", flush=True)
    p10 = plot_hybrid_weights_and_family_gains(oof_v04)

    out_json = REPORTS_DIR / "shap_summary.json"
    out_json.write_text(json.dumps(shap_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[DONE] Stage 5 SHAP & Ablation analysis finished in {time.perf_counter() - t0:.1f}s")
    for p in (p07, p08, p09, p10, out_json):
        print(f"  -> {p}")


if __name__ == "__main__":
    main()
