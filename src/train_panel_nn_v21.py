"""Track 1A (v21_01, v21_02): Upgrade Legacy Panel HurdleNets with Basket Promos & Promo Transitions.

Subclasses `StoreHistoryV15` to inject strictly causal, origin-exact features:
  - `promo_trans_v18` (8 dims, `streak/gap` scaled `/5.0`): appended to END of per-series `x`
    so `CountHurdleNetV15` and `HurdleNetV13` selector indices `[0, 1, 10, 13]` stay intact.
  - `basket_v20` (20 dims, clipped `[-10, 10]`): appended to END of store-level `ctx`.

Models (4 seeds, final-25% SWA, zero val-fold ES leakage, per-fold `.npy` checkpoints):
  1. `nn_count_hurdle_basket_v21` (`CountHurdleNetV15`, `matched=True`)
  2. `nn_hurdle_store_basket_v21` (`HurdleNetV13`, `matched=False`)

Writes strictly to `data/processed/v21/`.

Usage:
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_panel_nn_v21 --self-test
  D:\\miniconda3\\envs\\bupt_dl\\python.exe -u -m src.train_panel_nn_v21 --models count,store
"""

from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch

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
from src.features_basket_v20 import compute_causal_basket_promos
from src.features_v12 import load_promos_v12
from src.features_v18 import compute_promo_transition_features
from src.panel_data_v15 import StoreHistoryV15
from src.train_panel_nn_v15 import _train_one_seed

V12_DIR = DATA_PROCESSED_DIR / "v12"
V13_DIR = DATA_PROCESSED_DIR / "v13"
V14_DIR = DATA_PROCESSED_DIR / "v14"
V20_DIR = DATA_PROCESSED_DIR / "v20"
V21_DIR = DATA_PROCESSED_DIR / "v21"
V24_DIR = DATA_PROCESSED_DIR / "v24"


class StoreHistoryV21(StoreHistoryV15):
    """StoreHistoryV15 + strictly causal `basket_v20` (ctx, 20) and `promo_trans_v18` (x, 8)."""

    def __init__(
        self,
        panel,
        cutoff: int,
        promos_repaired: np.ndarray,
        cal_v12: np.ndarray,
        hol_v12: np.ndarray,
        oil_f: np.ndarray,
        feats_13: dict[str, np.ndarray],
        feats_14: dict[str, np.ndarray],
        matched: bool = False,
        include_hurdle_feats: bool = True,
        horizon: int = HORIZON,
    ) -> None:
        super().__init__(
            panel, cutoff, promos_repaired, cal_v12, hol_v12, oil_f, feats_13, feats_14,
            matched=matched, include_hurdle_feats=include_hurdle_feats, horizon=horizon,
        )
        self.basket_v20 = np.clip(
            compute_causal_basket_promos(panel, promos_repaired, cutoff=cutoff), -10.0, 10.0
        ).astype(np.float32)
        pt = compute_promo_transition_features(promos_repaired[: cutoff + horizon]).astype(np.float32)
        pt[..., 4] /= 5.0
        pt[..., 5] /= 5.0
        self.promo_trans_v18 = pt

    def features(
        self,
        origin: np.ndarray,
        target: np.ndarray,
        store: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x15, ctx15, ids = super().features(origin, target, store)
        t_p = np.clip(target, 0, self.basket_v20.shape[0] - 1)
        x = np.concatenate([x15, self.promo_trans_v18[t_p, store]], axis=-1).astype(np.float32)
        ctx = np.concatenate([ctx15, self.basket_v20[t_p, store]], axis=1).astype(np.float32)
        return x, ctx, ids


def _dual_self_test(panel, cal_v12: np.ndarray, hol_v12: np.ndarray, oil_f: np.ndarray) -> None:
    rng = np.random.default_rng(2101)
    for label, o, fname in (("F4_eval", FOLDS_V11[3].cutoff, "F4"), ("inner_1576", 1576, "F4")):
        promos_orig = load_promos_v12(panel, fname) if label == "F4_eval" else panel.promos.copy()
        promos_mut = promos_orig.copy()
        promos_mut[o + HORIZON :] = rng.uniform(0.0, 60.0, size=promos_mut[o + HORIZON :].shape).astype(np.float32)
        f13 = dict(np.load(V13_DIR / f"feats_{fname}.npz"))
        f14 = dict(np.load(V14_DIR / f"feats_{fname}.npz"))

        h_clean = StoreHistoryV21(panel, o, promos_orig, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        orig_arr = np.array([o, o - 30], dtype=np.int64)
        tgt_arr = np.array([o + 15, o - 16], dtype=np.int64)
        st_arr = np.array([0, 12], dtype=np.int64)
        xc, cc, ic = h_clean.features(orig_arr, tgt_arr, st_arr)

        pan_mut = copy.copy(panel)
        rs = panel.raw_sales.copy(); rs[o:] = rng.uniform(0.0, 500.0, size=rs[o:].shape).astype(np.float32)
        tx = panel.raw_tx.copy(); tx[o:] = rng.uniform(100.0, 5000.0, size=tx[o:].shape).astype(np.float32)
        op = panel.opened.copy(); op[o:] = ~op[o:]
        pan_mut.raw_sales = rs
        pan_mut.log_sales = np.log1p(rs).astype(np.float32)
        pan_mut.raw_tx = tx
        pan_mut.opened = op

        h_mut = StoreHistoryV21(pan_mut, o, promos_mut, cal_v12, hol_v12, oil_f, f13, f14, matched=True)
        xm, cm, im = h_mut.features(orig_arr, tgt_arr, st_arr)
        dx = float(np.max(np.abs(xc - xm)))
        dc = float(np.max(np.abs(cc - cm)))
        assert dx == 0.0 and dc == 0.0, f"LEAKAGE at {label} (o={o}): dx={dx}, dc={dc}"
        assert np.isfinite(xc).all() and np.isfinite(cc).all()
        print(f"[self-test] StoreHistoryV21 {label:10s} (o={o}): x={xc.shape} ctx={cc.shape} dx={dx:.1f} dc={dc:.1f}", flush=True)
    print("[train_panel_nn_v21] Dual counterfactual zero-leakage self-test PASSED.", flush=True)


def run_model_v21(
    key: str,
    name: str,
    matched: bool,
    panel,
    cal_v12: np.ndarray,
    hol_v12: np.ndarray,
    oil_f: np.ndarray,
    seeds: tuple[int, ...],
    steps: int,
    n_samples: int,
    device: torch.device,
    out_dir: Path = V21_DIR,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ [{name}] kind={key} matched={matched} seeds={seeds} steps={steps} out={out_dir.name} ================", flush=True)
    oof = np.zeros((len(FOLDS_V11), HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)
    test = np.zeros((HORIZON, N_STORES, N_FAMILIES), dtype=np.float32)

    for fs in ALL_FOLDS_AND_TEST:
        ft0 = time.time()
        ckpt = out_dir / f"_ckpt_{name}_{fs.name}.npy"
        if ckpt.is_file():
            p_avg = np.load(ckpt)
            print(f"  {fs.name:4s} loaded ckpt", flush=True)
        else:
            promos_f = load_promos_v12(panel, fs.name)
            f13 = dict(np.load(V13_DIR / f"feats_{fs.name}.npz"))
            f14 = dict(np.load(V14_DIR / f"feats_{fs.name}.npz"))
            hist = StoreHistoryV21(panel, fs.cutoff, promos_f, cal_v12, hol_v12, oil_f, f13, f14, matched=matched)
            test_t = hist.horizon_features()
            fpreds = []
            for sd in seeds:
                rng = np.random.default_rng(sd + fs.cutoff)
                tensors = hist.sampled_training_v13(rng, n_samples=n_samples, half_life_days=220.0)
                fpreds.append(_train_one_seed(key, hist, tensors, test_t, sd, steps, batch_size=80, device=device))
                del tensors
                gc.collect()
            p_avg = np.mean(fpreds, axis=0).astype(np.float32)
            np.save(ckpt, p_avg)
            del hist, test_t, f13, f14
            gc.collect()

        if fs.index >= 0:
            oof[fs.index] = p_avg
            yt = panel.log_sales[fs.val_start : fs.val_end + 1]
            warm = panel.opened[: fs.cutoff].any(axis=0)
            op = np.broadcast_to((panel.opened[fs.val_start : fs.val_end + 1] & warm[None, :])[:, :, None], yt.shape)
            r = float(np.sqrt(np.mean((p_avg[op] - yt[op]) ** 2)))
            b = float(np.mean((p_avg - yt)[op]))
            print(f"  {fs.name:4s} open_RMSLE={r:.5f} bias={b:+.4f} ({time.time() - ft0:.1f}s)", flush=True)
        else:
            test = p_avg
            print(f"  TEST logmean={p_avg.mean():.4f} ({time.time() - ft0:.1f}s)", flush=True)

    m = evaluate_oof_v11(oof, panel, label=name)
    y_log, _, _ = get_fold_ground_truth(panel)
    m32 = np.ones(N_FAMILIES, dtype=bool); m32[panel.school_idx] = False
    v20 = np.load(V20_DIR / "oof_ensemble_v20.npy")
    c32 = float(np.corrcoef((oof[:4][..., m32] - y_log[:4][..., m32]).ravel(), (v20[:4][..., m32] - y_log[:4][..., m32]).ravel())[0, 1])
    print(f"  corr32({name}, v20) = {c32:.4f}", flush=True)
    save_model_preds(
        name, oof, test,
        {"family": f"panel_nn_v21_{key}", "matched": matched, "seeds": list(seeds), "corr32_vs_v20": c32, "metrics": m},
        out_dir=out_dir,
    )
    for p in out_dir.glob(f"_ckpt_{name}_*.npy"):
        p.unlink()
    print(f"  Saved {name}.npz in {(time.time() - t0) / 60:.2f} min.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="count,store")
    parser.add_argument("--steps", type=int, default=4200)
    parser.add_argument("--n-samples", type=int, default=95000)
    parser.add_argument("--seeds", type=str, default="42,137,271,509")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    panel = load_panel_v11(verify_dates=True)
    cz = np.load(V12_DIR / "calendar_v12.npz")
    cal_v12, hol_v12, oil_f = cz["cal_v12"], cz["hol_v12"], cz["oil_f"]

    if args.self_test:
        _dual_self_test(panel, cal_v12, hol_v12, oil_f)
        return

    V21_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    sel = {x.strip() for x in args.models.split(",") if x.strip()}
    specs = (
        ("count", "nn_count_hurdle_basket_v21", True, V21_DIR),
        ("store", "nn_hurdle_store_basket_v21", False, V21_DIR),
        ("matched", "nn_hurdle_matched_basket_v24", True, V24_DIR),
        ("count_s2", "nn_count_hurdle_basket_s2_v24", True, V24_DIR),
    )
    for key, name, matched, odir in specs:
        if key in sel:
            model_kind = "count" if key.startswith("count") else key
            run_model_v21(model_kind, name, matched, panel, cal_v12, hol_v12, oil_f, seeds, args.steps, args.n_samples, device, out_dir=odir)


if __name__ == "__main__":
    main()
