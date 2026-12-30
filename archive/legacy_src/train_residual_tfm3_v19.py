"""H2 / v19_04: Zero-gated Post-2016 LightGBM Residual over Google TimesFM-3.0.

Reuses read-only causal feature/anchor helpers from `src.train_residual_tfm3_v18` and
`data/processed/v18/tfm3_hist_anchor_v18.npz` (NEVER modifies v18!), while ALWAYS enabling
the proven Hurdle Law `(1 - zr91)` zero-gate and writing strictly to `data/processed/v19/`.

Usage:
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v19 --self-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v19 --smoke-test
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.train_residual_tfm3_v19
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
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
    evaluate_oof_v11,
    get_fold_ground_truth,
    load_panel_v11,
    save_model_preds,
)
from src.data_utils import load_raw_tables
from src.features_v12 import load_promos_v12
from src.panel_features_v3 import CausalPanelEngineV3
from src.train_gbdt_v11 import patch_exact_sierra_dates
from src.train_promo_lgb_v18 import print_v18_f4_diag
from src.train_residual_tfm3_v18 import (
    _apply_hurdle_zero_gate,
    _build_strict_origin_residual_matrix,
    _causal_zr91_at_cutoff,
    _dual_self_test,
    _fit_and_predict,
    _get_eval_tfm3_anchor,
    _load_tfm3_anchor_pool,
)

V12_DIR = DATA_PROCESSED_DIR / "v12"
V16_DIR = DATA_PROCESSED_DIR / "v16"
V19_DIR = DATA_PROCESSED_DIR / "v19"
MODEL_NAME = "res_lgb_tfm3_zgate_v19"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    if args.self_test:
        _dual_self_test(panel)
        return

    t0 = time.time()
    V19_DIR.mkdir(parents=True, exist_ok=True)

    anchor_pool = _load_tfm3_anchor_pool()
    tables = load_raw_tables()
    eng = CausalPanelEngineV3(tables, repair_promo_anomaly=False)
    patch_exact_sierra_dates(eng)
    orig_num, _ = eng.get_feature_names()
    tip = orig_num.index("time_idx")
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12 = cz["cal_v12"], cz["hol_v12"]

    def _run_fold(fs) -> np.ndarray:
        tf = time.time()
        # STRICT post-2016 isolation: S16/F1..F4/TEST NEVER see toxic 2015 origins!
        if fs.cutoff >= 1323:
            allowed = sorted(o for o in anchor_pool if o >= 1243 and o + HORIZON <= fs.cutoff)
        else:
            allowed = sorted(o for o in anchor_pool if o < 957 and o + HORIZON <= fs.cutoff)
        if len(allowed) < 3:
            raise RuntimeError(f"Fold {fs.name} has only {len(allowed)} allowed origins: {allowed}")

        promos_fs = load_promos_v12(panel, fs.name)
        a_ev = _get_eval_tfm3_anchor(fs.name)
        X_ev, _, _, meta_ev = _build_strict_origin_residual_matrix(
            panel, eng, promos_fs, fs.cutoff, a_ev, cal_v12, hol_v12, tip, ref_idx=fs.train_end, is_eval=True,
        )
        n_num, n_cat = meta_ev["n_num"], meta_ev["n_cat"]

        Xs, rs, ws = [], [], []
        for o in allowed:
            Xo, ro, wo, _ = _build_strict_origin_residual_matrix(
                panel, eng, panel.promos, o, anchor_pool[o], cal_v12, hol_v12, tip,
                ref_idx=fs.train_end, is_eval=False, center_resid=True,
            )
            Xs.append(Xo); rs.append(ro); ws.append(wo)

        X_es_tr = np.concatenate(Xs[:-1], axis=0)
        r_es_tr = np.concatenate(rs[:-1], axis=0)
        w_es_tr = np.concatenate(ws[:-1], axis=0)
        X_es_val, r_es_val = Xs[-1], rs[-1]

        X_tr = np.concatenate(Xs, axis=0)
        r_tr = np.concatenate(rs, axis=0)
        w_tr = np.concatenate(ws, axis=0)
        del Xs, rs, ws
        gc.collect()

        r_hat, best_it = _fit_and_predict(
            "lgb", X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev,
            n_num=n_num, n_cat=n_cat, n_seeds=args.seeds,
        )
        r_grid = np.zeros_like(a_ev)
        hh = meta_ev["horizon"] - 1
        r_grid[hh, meta_ev["store_idx"], meta_ev["family_idx"]] = r_hat
        zr91_ev = _causal_zr91_at_cutoff(panel, fs.cutoff)
        pred = _apply_hurdle_zero_gate(a_ev, r_grid, zr91_ev)
        print(
            f"  [{MODEL_NAME}] {fs.name:4s} origins={len(allowed):2d} ({allowed[0]}..{allowed[-1]}) "
            f"best_it={best_it:3d} r_hat_mean={r_hat.mean():+.4f} ({time.time() - tf:.1f}s)",
            flush=True,
        )
        del X_tr, r_tr, w_tr, X_es_tr, r_es_tr, w_es_tr, X_es_val, r_es_val, X_ev
        gc.collect()
        return pred.astype(np.float32)

    if args.smoke_test:
        tf = time.time()
        pred_f4 = _run_fold(FOLDS_V11[3])
        print_v18_f4_diag(pred_f4, panel, MODEL_NAME, time.time() - tf)
        return

    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    for fs in ALL_FOLDS_AND_TEST:
        ckpt = V19_DIR / f"_ckpt_{MODEL_NAME}_{fs.name}.npy"
        if ckpt.is_file():
            pred = np.load(ckpt)
            print(f"  [{MODEL_NAME}] {fs.name:4s} loaded ckpt", flush=True)
        else:
            pred = _run_fold(fs)
            np.save(ckpt, pred)
        if fs.index >= 0:
            oof[fs.index] = pred
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            wm = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            print(f"    -> {fs.name} open_RMSLE={float(np.sqrt(np.mean(((pred - yt)[wm]) ** 2))):.5f}", flush=True)
        else:
            test = pred
            print(f"    -> TEST_logm={test.mean():.5f}", flush=True)

    m = evaluate_oof_v11(oof, panel, label=MODEL_NAME, verbose=True)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool)
    m32[panel.school_idx] = False
    v16 = np.load(V16_DIR / "oof_ensemble_v16.npy")
    c32 = float(
        np.corrcoef(
            (oof[:4][..., m32] - y_log[:4][..., m32]).ravel(),
            (v16[:4][..., m32] - y_log[:4][..., m32]).ravel(),
        )[0, 1]
    )
    print(f"  corr32({MODEL_NAME}, v16) = {c32:.4f}", flush=True)
    save_model_preds(
        MODEL_NAME,
        oof,
        test,
        {
            "family": MODEL_NAME,
            "centered": True,
            "post2016_only": True,
            "hurdle_zero_gate": "1-zr91",
            "corr32_vs_v16": c32,
            "metrics": m,
        },
        out_dir=V19_DIR,
    )
    for p in V19_DIR.glob(f"_ckpt_{MODEL_NAME}_*.npy"):
        p.unlink()
    print(f"[{MODEL_NAME}] Saved in {(time.time() - t0) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
