"""Deterministic, hash-verified submission builder (supports both v11 and v12 manifests).

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -m src.make_submission ^
      --manifest reports/ensemble_summary_v12.json --out submissions/sub_v12.csv

Supports:
  - `global_simplex` (v11/v12/v13), `per_family_simplex` (v11), `horizon_simplex` (v12/v13),
    and `family_horizon_simplex` (v13)
  - Optional `conditional_ridge_meta` second-order stacker (v13)
  - Nested `use_school_route` (v12) and `use_school_spec` specialist blend + `use_sierra_sch_cal` (v13)
  - CV-gated `use_home_appl_eb_cap` (v12), `use_eb_cap_log1p` (v13), & `use_sparse_nonpromo_cal`
  - Optional `model_rel_paths` relative to `data/processed/` (defaults to `v11/<name>.npz`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cv_v11 import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    HORIZON,
    N_FAMILIES,
    N_STORES,
    REPORTS_DIR,
    V11_DIR,
    evaluate_oof_v11,
    load_panel_v11,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=str(REPORTS_DIR / "ensemble_summary_v11.json"))
    parser.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent.parent / "submissions" / "sub_v11.csv"))
    parser.add_argument("--receipt", type=str, default=str(REPORTS_DIR / "submission_receipt_v11.json"))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest.get("version", "v11")
    names: list[str] = manifest["models"]
    expected_hashes: dict[str, str] = manifest["model_sha256"]
    rel_paths: dict[str, str] = manifest.get("model_rel_paths", {})
    weights = np.asarray(manifest["weights"], dtype=np.float64)

    panel = load_panel_v11(verify_dates=True)
    assert [str(f) for f in panel.families] == manifest["families"], "Family ordering mismatch!"

    # Verify SHA256 of every model artifact
    test_list = []
    name_to_idx = {}
    for i, nm in enumerate(names):
        name_to_idx[nm] = i
        p = (DATA_PROCESSED_DIR / rel_paths[nm]) if nm in rel_paths else (V11_DIR / f"{nm}.npz")
        actual = sha256_file(p)
        if actual != expected_hashes[nm]:
            raise RuntimeError(f"SHA256 mismatch for {p}: expected {expected_hashes[nm]}, got {actual}")
        z = np.load(p, allow_pickle=True)
        test_list.append(np.asarray(z["test"], dtype=np.float32))
    print(f"[make_submission] Verified SHA256 for all {len(names)} model artifacts ({version}).")

    test_stack = np.stack(test_list, axis=0).astype(np.float64)  # (M, 16, 54, 33)
    mode = manifest.get("mode", "global_simplex")
    if mode == "family_horizon_simplex" and manifest.get("family_horizon_weights") is not None:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        fhw = np.asarray(manifest["family_horizon_weights"], dtype=np.float64)
        for bi, (lo, hi) in enumerate(manifest["horizon_bands"]):
            for fi in range(N_FAMILIES):
                pred_log[lo:hi, :, fi] = np.tensordot(fhw[bi, fi], test_stack[:, lo:hi, :, fi], axes=(0, 0))
    elif mode == "cluster_simplex" and manifest.get("cluster_weights") is not None and manifest.get("cluster_ids") is not None:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        cw = np.asarray(manifest["cluster_weights"], dtype=np.float64)
        cids = np.asarray(manifest["cluster_ids"], dtype=np.int32)
        gw = weights if weights.ndim == 1 else cw.mean(axis=0)
        for fi in range(N_FAMILIES):
            wf = cw[cids[fi]] if 0 <= cids[fi] < cw.shape[0] else gw
            pred_log[:, :, fi] = np.tensordot(wf, test_stack[:, :, :, fi], axes=(0, 0))
    elif mode == "horizon_simplex" and manifest.get("horizon_weights") is not None:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        hw = np.asarray(manifest["horizon_weights"], dtype=np.float64)
        for bi, (lo, hi) in enumerate(manifest["horizon_bands"]):
            pred_log[lo:hi] = np.tensordot(hw[bi], test_stack[:, lo:hi], axes=(0, 0))
    elif mode == "promo_simplex" and manifest.get("promo_weights") is not None:
        from src.features_v12 import load_promos_v12
        pw = np.asarray(manifest["promo_weights"], dtype=np.float64)
        p_test = load_promos_v12(panel, "TEST")[1688:1704] > 0.0
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        for pv_i, pv in ((0, False), (1, True)):
            mk = p_test == pv
            pred_log[mk] = np.tensordot(pw[pv_i], test_stack, axes=(0, 0))[mk]
    elif weights.ndim == 1:
        pred_log = np.tensordot(weights, test_stack, axes=(0, 0))
    else:
        pred_log = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float64)
        for fi in range(N_FAMILIES):
            pred_log[:, :, fi] = np.tensordot(weights[fi], test_stack[:, :, :, fi], axes=(0, 0))

    # Optional v13 / v16 second-order conditional Ridge meta-stacker
    if manifest.get("use_meta_ridge") and manifest.get("meta_ridge_cfg") is not None:
        mc = manifest["meta_ridge_cfg"]
        ts_meta = test_stack[mc["active_indices"]] if mc.get("active_indices") is not None else test_stack
        if mc.get("meta_version") == "v20":
            from src.ensemble_v20 import build_meta_context_v20, build_meta_matrix_v20
            meta_ctx = build_meta_context_v20(panel)["TEST"]
            X_te = build_meta_matrix_v20(ts_meta, pred_log, meta_ctx)
        elif mc.get("meta_version") == "v16":
            from src.ensemble_v16 import build_meta_context_v16, build_meta_matrix_v16
            meta_ctx = build_meta_context_v16(panel)["TEST"]
            X_te = build_meta_matrix_v16(ts_meta, pred_log, meta_ctx)
        else:
            from src.ensemble_v13 import build_meta_context_v13, build_meta_matrix
            meta_ctx = build_meta_context_v13(panel)["TEST"]
            X_te = build_meta_matrix(ts_meta, pred_log, meta_ctx)
        mu = np.asarray(mc["mu"], dtype=np.float64)
        sd = np.asarray(mc["sd"], dtype=np.float64)
        beta = np.asarray(mc["beta"], dtype=np.float64)
        pred_adj = np.clip(pred_log.ravel() + ((X_te - mu) / sd) @ beta, 0.0, 18.0).reshape(HORIZON, N_STORES, N_FAMILIES)
        if mc.get("exclude_school", False):
            pred_sch = pred_log[:, :, panel.school_idx].copy()
            pred_log = pred_adj
            pred_log[:, :, panel.school_idx] = pred_sch
        else:
            pred_log = pred_adj
        print(f"[make_submission] Applied conditional Ridge meta-stacker ({mc.get('meta_version', 'v13')}) alpha={mc['alpha']:g} (exclude_school={bool(mc.get('exclude_school', False))})")

    # Optional v15 promo-split conditional Ridge meta-stacker
    if manifest.get("use_promo_split_ridge") and manifest.get("promo_split_ridge_cfg") is not None:
        from src.ensemble_v13 import build_meta_context_v13, build_meta_matrix
        from src.features_v12 import load_promos_v12
        pc = manifest["promo_split_ridge_cfg"]
        meta_ctx = build_meta_context_v13(panel)["TEST"]
        X_te = build_meta_matrix(test_stack, pred_log, meta_ctx)
        p_flat = (load_promos_v12(panel, "TEST")[1688:1704] > 0.0).ravel()
        pred_adj = pred_log.ravel().copy()
        for pv, tag in ((False, "nopromo"), (True, "promo")):
            bc = pc["branches"][tag]
            mh = p_flat == pv
            mu = np.asarray(bc["mu"], dtype=np.float64)
            sd = np.asarray(bc["sd"], dtype=np.float64)
            beta = np.asarray(bc["beta"], dtype=np.float64)
            pred_adj[mh] = np.clip(pred_adj[mh] + ((X_te[mh] - mu) / sd) @ beta, 0.0, 18.0)
        pred_adj = pred_adj.reshape(HORIZON, N_STORES, N_FAMILIES)
        if pc.get("exclude_school", True):
            pred_sch = pred_log[:, :, panel.school_idx].copy()
            pred_log = pred_adj
            pred_log[:, :, panel.school_idx] = pred_sch
        else:
            pred_log = pred_adj
        print(f"[make_submission] Applied promo-split conditional Ridge alpha={pc['alpha']:g}")

    # Optional v15 per-family shrunk residual bias calibration
    if manifest.get("use_fam_bias_cal") and manifest.get("fam_bias_cfg") is not None:
        fc = manifest["fam_bias_cfg"]
        shifts = np.asarray(fc["shifts"], dtype=np.float64)
        pred_log = np.clip(pred_log - shifts[None, None, :], 0.0, 18.0)
        print(f"[make_submission] Applied per-family shrunk bias cal gamma={fc['gamma']:g}")

    # Optional v14 Zero-Jensen Two-Way Mean-Log Macro Reconciliation
    if manifest.get("use_macro_reconcile") and manifest.get("macro_reconcile_cfg") is not None:
        mrec = manifest["macro_reconcile_cfg"]
        mp = DATA_PROCESSED_DIR / mrec["rel_path"]
        actual_m = sha256_file(mp)
        if actual_m != mrec["sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {mp}: expected {mrec['sha256']}, got {actual_m}")
        mz = np.load(mp)
        lam_f = float(mrec["lam_f"])
        lam_s = float(mrec["lam_s"])
        fam_t = np.asarray(mz["fam_test"], dtype=np.float64)
        sto_t = np.asarray(mz["store_test"], dtype=np.float64)
        bu_fam = pred_log.mean(axis=1)
        bu_sto = pred_log.mean(axis=2)
        damp = 1.0 - np.exp(-np.clip(pred_log, 0.0, 18.0))
        pred_rec = np.clip(pred_log + damp * (lam_f * (fam_t[:, None, :] - bu_fam[:, None, :]) + lam_s * (sto_t[:, :, None] - bu_sto[:, :, None])), 0.0, 18.0)
        if mrec.get("exclude_school", True):
            pred_sch = pred_log[:, :, panel.school_idx].copy()
            pred_log = pred_rec
            pred_log[:, :, panel.school_idx] = pred_sch
        else:
            pred_log = pred_rec
        print(f"[make_submission] Applied Zero-Jensen macro reconcile lam_f={lam_f}, lam_s={lam_s}")

    # Optional v19 nested payday-clock traffic OLS micro-calibration
    if manifest.get("use_payday_tx_cal") and manifest.get("payday_tx_cfg") is not None:
        from src.features_v14 import compute_payday_clock_tx_te
        pc_tx = manifest["payday_tx_cfg"]
        gamma_tx = float(pc_tx["gamma"])
        beta_tx = float(pc_tx["beta"])
        pte_t = compute_payday_clock_tx_te(panel, cutoff=1688)[1688:1704]
        pred_adj = np.clip(pred_log + gamma_tx * beta_tx * pte_t[:, :, None], 0.0, 18.0)
        if pc_tx.get("exclude_school", True):
            pred_sch = pred_log[:, :, panel.school_idx].copy()
            pred_log = pred_adj
            pred_log[:, :, panel.school_idx] = pred_sch
        else:
            pred_log = pred_adj
        print(f"[make_submission] Applied payday_tx_cal gamma={gamma_tx:g} beta={beta_tx:+.4f}")

    # Optional v13 nested SCHOOL mean-rank top-K routing
    if manifest.get("use_school_rank_route") and manifest.get("school_rank_cfg") is not None:
        rcfg = manifest["school_rank_cfg"]
        sp = DATA_PROCESSED_DIR / rcfg["school_spec_rel_path"]
        actual_s = sha256_file(sp)
        if actual_s != rcfg["school_spec_sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {sp}: expected {rcfg['school_spec_sha256']}, got {actual_s}")
        sz = np.load(sp, allow_pickle=True)
        lookup = {nm: test_stack[i, :, :, panel.school_idx] for i, nm in enumerate(names)}
        for j, snm in enumerate(sz["model_names"]):
            lookup[str(snm)] = np.asarray(sz["test_models"][j], dtype=np.float64)
        sel = list(rcfg["selected_models"])
        missing = [nm for nm in sel if nm not in lookup]
        if missing:
            raise RuntimeError(f"Missing SCHOOL rank-route models: {missing}")
        pred_log[:, :, panel.school_idx] = np.mean([lookup[nm] for nm in sel], axis=0)
        print(f"[make_submission] Applied SCHOOL mean-rank top-{len(sel)} routing: {sel}")

    # Optional v15 nested SCHOOL top-6 regularized simplex
    if manifest.get("use_school_top6_simplex") and manifest.get("school_top6_cfg") is not None:
        tcfg = manifest["school_top6_cfg"]
        sp = DATA_PROCESSED_DIR / tcfg["school_spec_rel_path"]
        actual_s = sha256_file(sp)
        if actual_s != tcfg["school_spec_sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {sp}: expected {tcfg['school_spec_sha256']}, got {actual_s}")
        sz = np.load(sp, allow_pickle=True)
        lookup = {nm: test_stack[i, :, :, panel.school_idx] for i, nm in enumerate(names)}
        for j, snm in enumerate(sz["model_names"]):
            lookup[str(snm)] = np.asarray(sz["test_models"][j], dtype=np.float64)
        sel = list(tcfg["selected_models"])
        sw = np.asarray(tcfg["weights"], dtype=np.float64)
        pred_log[:, :, panel.school_idx] = np.tensordot(sw, np.stack([lookup[nm] for nm in sel], axis=0), axes=(0, 0))
        print(f"[make_submission] Applied SCHOOL top-6 simplex: {sel} w={np.round(sw, 3).tolist()}")

    # Optional v13 dedicated SCHOOL specialist blend
    if manifest.get("use_school_spec") and manifest.get("school_spec_cfg") is not None:
        scfg = manifest["school_spec_cfg"]
        sp = DATA_PROCESSED_DIR / scfg["rel_path"]
        actual_s = sha256_file(sp)
        if actual_s != scfg["sha256"]:
            raise RuntimeError(f"SHA256 mismatch for {sp}: expected {scfg['sha256']}, got {actual_s}")
        sz = np.load(sp, allow_pickle=True)
        sch_t = np.asarray(sz["test_models"], dtype=np.float64)  # (4, 16, 54)
        cand = np.concatenate([pred_log[:, :, panel.school_idx][None], sch_t], axis=0)
        sw = np.asarray(scfg["weights"], dtype=np.float64)
        pred_log[:, :, panel.school_idx] = np.tensordot(sw, cand, axes=(0, 0))
        print(f"[make_submission] Applied SCHOOL specialist blend weights={np.round(sw, 4).tolist()}")

    # Optional v13 cross-seasonal Sierra SCHOOL bias calibration
    if manifest.get("use_sierra_sch_cal") and manifest.get("sierra_sch_cfg") is not None:
        sc = manifest["sierra_sch_cfg"]
        sierra = panel.is_sierra > 0.5
        shift_t = float(sc["shift_test"])
        pred_log[:, sierra, panel.school_idx] = np.clip(pred_log[:, sierra, panel.school_idx] - shift_t, 0.0, 18.0)
        print(f"[make_submission] Applied Sierra SCHOOL seasonal cal shift={-shift_t:+.4f}")

    # Optional v19 causal store open probability multiplier
    if manifest.get("use_open_prob"):
        from src.open_prob_v19 import predict_open_probability
        op_p = predict_open_probability(panel, cutoff=1688, run_lengths=True)
        pred_log = pred_log * op_p[:, :, None]
        print(f"[make_submission] Applied causal predict_open_probability (min={float(op_p.min()):.4f})")

    # Optional v13 per-store log1p-space EB demand cap
    if manifest.get("use_eb_cap_log1p") and manifest.get("eb_cap_log1p_cfg") is not None:
        ec = manifest["eb_cap_log1p_cfg"]
        ha_only = bool(ec.get("ha_only", True))
        thresh = float(ec.get("thresh", 1.0))
        min_h28 = float(ec.get("min_h28", 0.0))
        alpha_eb = float(ec.get("alpha", 5.0))
        cut = 1688
        op7 = panel.opened[cut - 7 : cut]
        op28 = panel.opened[cut - 28 : cut]
        fam_ids = [panel.family_to_idx["HOME APPLIANCES"]] if ha_only else list(range(N_FAMILIES))
        n_capped_fams = 0
        for fi in fam_ids:
            wk = panel.log_sales[cut - 7 : cut, :, fi]
            h28 = panel.log_sales[cut - 28 : cut, :, fi]
            wk_m = float(wk[op7].mean())
            h28_m = float(h28[op28].mean())
            if h28_m > min_h28 and wk_m < thresh * h28_m:
                wk_sum = (wk * op7).sum(axis=0)
                wk_cnt = op7.sum(axis=0).astype(np.float64)
                level = (wk_sum + alpha_eb * wk_m) / (wk_cnt + alpha_eb)
                factor = float(np.sqrt(wk_m / max(h28_m, 1e-8)))
                before = pred_log[:, :, fi].copy()
                pred_log[:, :, fi] = np.minimum(before, level[None, :] * factor)
                n_capped_fams += int((pred_log[:, :, fi] < before - 1e-6).any())
        print(f"[make_submission] Applied log1p EB cap (ha_only={ha_only}, thresh={thresh}) on {n_capped_fams} families")

    # Optional nested SCHOOL targeted route
    if manifest.get("use_school_route") and manifest.get("school_models"):
        s_idx = [name_to_idx[nm] for nm in manifest["school_models"]]
        pred_log[:, :, panel.school_idx] = np.mean(test_stack[s_idx, :, :, panel.school_idx], axis=0)

    # Optional CV-gated HOME APPLIANCES EB shrinkage cap
    if manifest.get("use_home_appl_eb_cap") and manifest.get("home_appl_cfg"):
        ha_idx = panel.family_to_idx["HOME APPLIANCES"]
        factor = float(manifest["home_appl_cfg"].get("factor", 1.0))
        cut = 1688
        raw = panel.raw_sales[:cut, :, ha_idx]
        op = panel.opened[:cut]
        m7 = raw[cut - 7 : cut][op[cut - 7 : cut]].mean()
        m28 = raw[cut - 28 : cut][op[cut - 28 : cut]].mean()
        if m28 > 0.05 and m7 < 0.75 * m28:
            ratio = float(np.clip((m7 / m28) ** (0.5 * factor), 0.55, 1.0))
            pred_log[:, :, ha_idx] = np.log1p(np.expm1(pred_log[:, :, ha_idx]) * ratio)
            print(f"[make_submission] Applied HOME APPLIANCES EB cap ratio={ratio:.4f}")

    # Optional CV-gated ultra-sparse promo==0 scaling
    if manifest.get("use_sparse_nonpromo_cal") and manifest.get("sparse_cal_cfg"):
        from src.features_v12 import load_promos_v12
        cfg = manifest["sparse_cal_cfg"]
        zthresh = float(cfg["zero_thresh"])
        alpha = float(cfg["alpha"])
        cut = 1688
        lo = max(0, cut - 180)
        op = panel.opened[lo:cut, :, None]
        zrate = ((panel.raw_sales[lo:cut] == 0.0) & op).sum(axis=0) / np.maximum(op.sum(axis=0), 1.0)
        ultra = zrate > zthresh
        pr_t = load_promos_v12(panel, "TEST")[1688:1704]
        mask = (pr_t == 0.0) & ultra[None, :, :]
        pred_log[mask] = pred_log[mask] * alpha
        print(f"[make_submission] Applied sparse promo==0 scaling alpha={alpha} on {int(mask.sum())} test cells")

    # Optional legacy v11 bias table
    if manifest.get("use_bias_cal") and manifest.get("bias_table") is not None:
        bt = np.asarray(manifest["bias_table"], dtype=np.float64)
        for bi, (lo, hi) in enumerate(manifest["bias_bands"]):
            for fi in range(N_FAMILIES):
                pred_log[lo:hi, :, fi] -= bt[bi, fi]

    pred_log = np.clip(pred_log, 0.0, 18.0)
    pred_sales = np.expm1(pred_log)

    # Align exactly to sample_submission.csv via test_id_grid
    test_ids = panel.test_id_grid[1688:1704].ravel()
    assert (test_ids >= 0).all(), "Missing test IDs in test_id_grid!"
    order = np.argsort(test_ids)
    sub_df = pd.DataFrame({"id": test_ids[order].astype(np.int64), "sales": pred_sales.ravel()[order].astype(np.float64)})

    sample_ids = pd.read_csv(DATA_RAW_DIR / "sample_submission.csv", usecols=["id"])["id"].to_numpy(dtype=np.int64)
    assert len(sub_df) == len(sample_ids) == 28512, f"Bad row count: {len(sub_df)}"
    assert np.array_equal(sub_df["id"].to_numpy(), sample_ids), "ID alignment mismatch with sample_submission.csv!"
    assert np.isfinite(sub_df["sales"].to_numpy()).all(), "NaN/Inf in submission!"
    assert (sub_df["sales"].to_numpy() >= 0.0).all(), "Negative predictions in submission!"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(out_path, index=False, float_format="%.6f")
    out_hash = sha256_file(out_path)

    # Verify saved OOF diagnostics if present
    oof_ens_path = (DATA_PROCESSED_DIR / version / f"oof_ensemble_{version}.npy")
    oof_metrics = None
    if oof_ens_path.is_file():
        oof_ens = np.load(oof_ens_path)
        oof_metrics = evaluate_oof_v11(oof_ens, panel, label=f"{version}_final_oof")

    sch_idx = panel.school_idx
    hist_sch = panel.raw_sales[1673:1688, :, sch_idx].mean(axis=0)
    top7 = np.argsort(hist_sch)[-7:]
    sch7_mean = float(pred_sales[:, top7, sch_idx].mean())

    daily_mean = {
        panel.dates[1688 + k].strftime("%Y-%m-%d"): round(float(pred_sales[k].mean()), 2)
        for k in (0, 14, 15)
    }
    receipt = {
        "version": version,
        "mode": mode,
        "use_school_route": bool(manifest.get("use_school_route", False)),
        "use_school_rank_route": bool(manifest.get("use_school_rank_route", False)),
        "use_school_top6_simplex": bool(manifest.get("use_school_top6_simplex", False)),
        "use_school_spec": bool(manifest.get("use_school_spec", False)),
        "use_sierra_sch_cal": bool(manifest.get("use_sierra_sch_cal", False)),
        "use_meta_ridge": bool(manifest.get("use_meta_ridge", False)),
        "use_payday_tx_cal": bool(manifest.get("use_payday_tx_cal", False)),
        "use_open_prob": bool(manifest.get("use_open_prob", False)),
        "use_promo_split_ridge": bool(manifest.get("use_promo_split_ridge", False)),
        "use_fam_bias_cal": bool(manifest.get("use_fam_bias_cal", False)),
        "use_home_appl_eb_cap": bool(manifest.get("use_home_appl_eb_cap", False)),
        "use_eb_cap_log1p": bool(manifest.get("use_eb_cap_log1p", False)),
        "use_sparse_nonpromo_cal": bool(manifest.get("use_sparse_nonpromo_cal", False)),
        "models": names,
        "model_sha256": expected_hashes,
        "output_path": str(out_path),
        "output_sha256": out_hash,
        "rows": int(len(sub_df)),
        "test_sales_mean": round(float(sub_df["sales"].mean()), 4),
        "test_log1p_mean": round(float(np.log1p(sub_df["sales"]).mean()), 5),
        "test_zero_lt_0_1": round(float((sub_df["sales"] < 0.1).mean()), 4),
        "sierra_top7_school_mean": round(sch7_mean, 2),
        "key_days_mean": daily_mean,
        "oof_f4_all33": round(float(oof_metrics["f4_all33"]), 5) if oof_metrics else None,
        "oof_f4_32f": round(float(oof_metrics["f4_32f"]), 5) if oof_metrics else None,
        "oof_seasonal_open": round(float(oof_metrics["seasonal_open"]), 5) if oof_metrics else None,
        "oof_all6_open": round(float(oof_metrics["all6_open"]), 5) if oof_metrics else None,
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[make_submission] WROTE {out_path} ({len(sub_df)} rows, sha256={out_hash[:12]}...)\n"
        f"  mean={receipt['test_sales_mean']:.2f} | logm={receipt['test_log1p_mean']:.5f} | "
        f"SCH7={sch7_mean:.1f} | key_days={daily_mean}"
    )


if __name__ == "__main__":
    main()
