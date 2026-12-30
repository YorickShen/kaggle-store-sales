"""生成从 v0.1 到 v24 最佳冠军（Public LB 0.36656）的高清中文总结图表。

输出图表（300 DPI，自动适配 Windows 中文字体 Microsoft YaHei / SimHei）：
  1. `figures/11_v01_to_v24_score_curve.png`：
     - 左图：v0.1 → v24 全程 Public LB 下降曲线（0.43277 → 0.36656），标注三大演进阶段与核心算法跃迁；
     - 右图：v11 → v24 严格无泄漏 6 折 CV（F4_all33 / All6_open）与 Public LB 联动放大曲线，标注正向突破与反面消融教训。
  2. `figures/12_v24_champion_architecture.png`：
     - 左图：冠军 `v24_l2_aniso`（LB 0.36656）20 个活跃模型的精确 Stage-2 等效权重 `W_EFF` 分布（按五大正交范式着色）；
     - 右上：五大正交建模范式净权重占比汇总；
     - 右下：`v16`（0.36717）vs `v20`（0.36679）vs `v24_l2_aniso`（0.36656）在全部 6 折（F1–F4, S15, S16）的逐折 RMSLE 对比。

运行命令：
  D:\\miniconda3\\envs\\store-sales\\python.exe -u -m src.plot_final_summary
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FIGURES_DIR = PROJECT_ROOT / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _configure_style() -> None:
    """配置高可读性中文学术图表样式。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FAFAFC"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.7


def plot_score_curve() -> Path:
    """绘制 figures/11_v01_to_v24_score_curve.png。"""
    # 1. 全程里程碑（均取自 Kaggle 实测提交日志，严格单调/关键节点）
    macro_labels = [
        "v0.1\n基线", "v0.2\n经贸特征", "v0.3\n日历滞后", "v0.4\nGPU混合",
        "v0.6\n因果面板\n+促销修复", "v0.7\nSeqGRU\n+Spline", "v0.8\n去偏SWA",
        "v0.9\nV2面板", "v10_c3\n分层融合", "v11\n无泄漏6折",
        "v13\n条件Ridge", "v14\nTSFM+TabM", "v16\n三机构TSFM",
        "v19\n33品类AR", "v20\n购物篮特征", "v23_32f\n锁SCHOOL", "v24\n各向异性L2"
    ]
    macro_lb = [
        0.43277, 0.42244, 0.40496, 0.40021,
        0.37144, 0.37065, 0.37029, 0.37005, 0.36858,
        0.36815, 0.36755, 0.36725, 0.36717, 0.36706, 0.36679, 0.36675, 0.36656
    ]

    # 2. v11 -> v24 严格无泄漏 6 折统一标尺下的 CV 与 LB 对齐序列
    v11_24_labels = [
        "v11", "v12", "v13", "v14", "v15b", "v16",
        "v17*", "v18", "v19", "v20", "v21", "v22*", "v23", "v24★"
    ]
    v11_24_lb = [
        0.36815, 0.36803, 0.36755, 0.36725, 0.36734, 0.36717,
        0.36745, 0.36720, 0.36706, 0.36679, 0.36693, 0.36769, 0.36675, 0.36656
    ]
    v11_24_f4 = [
        0.37525, 0.37382, 0.37298, 0.37272, 0.37191, 0.37121,
        0.37080, 0.37105, 0.37067, 0.37046, 0.37040, 0.36972, 0.37045, 0.37013
    ]
    v11_24_all6 = [
        0.37841, 0.37737, 0.37639, 0.37601, 0.37540, 0.37479,
        0.37423, 0.37462, 0.37433, 0.37421, 0.37416, 0.37367, 0.37419, 0.37393
    ]
    fail_indices = {6, 11}  # v17*, v22*

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.suptitle(
        "Kaggle Store Sales 全程迭代演进曲线：v0.1 基线 (0.43277) → v24 冠军 (0.36656，总降幅 -0.06621)",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.97
    )

    # --- Panel A: 全程宏观下降 ---
    x1 = np.arange(len(macro_labels))
    ax1.axvspan(-0.5, 4.5, color="#EFF6FF", alpha=0.75, label="阶段一：特征清洗与因果促销修复 (v0.1–v0.6)")
    ax1.axvspan(4.5, 8.5, color="#F0FDF4", alpha=0.75, label="阶段二：深度面板网络与残差集成 (v0.7–v10)")
    ax1.axvspan(8.5, 16.5, color="#FFF7ED", alpha=0.80, label="阶段三：严格6折+跨机构TSFM+各向异性Stacking (v11–v24)")

    ax1.plot(x1, macro_lb, color="#1D4ED8", linewidth=2.4, marker="o", markersize=6.5, zorder=4)
    ax1.scatter([x1[-1]], [macro_lb[-1]], color="#DC2626", s=130, marker="*", zorder=6)

    # 精选不重叠的关键里程碑标注
    key_annots = [
        (0, "0.43277\nLGB基线", (10, 4)),
        (2, "0.40496\n日历滞后+地震清洗", (10, 12)),
        (4, "0.37144 (-0.0288!)\n修补2017-08-16异常促销", (-8, 48)),
        (8, "0.36858\nv10分层融合", (8, 22)),
        (12, "0.36717\n三机构TSFM", (-28, -32)),
        (16, "0.36656 ★\n历史最佳 (#347)", (-76, 22)),
    ]
    for idx, txt, (dx, dy) in key_annots:
        ax1.annotate(
            txt, xy=(x1[idx], macro_lb[idx]), xytext=(dx, dy),
            textcoords="offset points", fontsize=8.4,
            fontweight=("bold" if idx in (4, 16) else "normal"),
            color=("#B91C1C" if idx == 16 else "#1E293B"),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9),
            zorder=7,
        )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(macro_labels, fontsize=7.6, rotation=32, ha="right")
    ax1.set_ylabel("Public LB RMSLE（越低越好）", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax1.set_title("(A) 全周期 Public LB 宏观跃迁（v0.1 → v24）", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylim(0.358, 0.443)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    # --- Panel B: v11 -> v24 精细放大（CV vs LB 联动）---
    x2 = np.arange(len(v11_24_labels))
    ax2.plot(x2, v11_24_all6, color="#64748B", linewidth=1.7, linestyle="--", marker="s", markersize=4.8,
             label="严格6折总分 All6_open (F1–F4 + S15 + S16)")
    ax2.plot(x2, v11_24_f4, color="#0284C7", linewidth=2.0, linestyle="-.", marker="^", markersize=5.2,
             label="严格4折近期 F4_all33 (2017-06~08)")
    ax2.plot(x2, v11_24_lb, color="#EA580C", linewidth=2.6, marker="o", markersize=6.5,
             label="Kaggle Public LB（真实测试期 2017-08-16~31）", zorder=5)

    # 标记历史最佳与两个经典反面消融点
    ax2.scatter([x2[-1]], [v11_24_lb[-1]], color="#DC2626", s=165, marker="*", zorder=7)
    for fi in fail_indices:
        ax2.scatter([x2[fi]], [v11_24_lb[fi]], facecolor="white", edgecolor="#DC2626",
                    s=90, linewidth=2.0, marker="v", zorder=7)

    # 精选标注（合理错开上下空间，保证远离底轴边框）
    b_annots = [
        (0, v11_24_lb[0], "0.36815\nv11起点", (4, -30), "#475569"),
        (3, v11_24_lb[3], "0.36725\nTSFM+TabM", (-22, -32), "#1E293B"),
        (5, v11_24_lb[5], "0.36717\n三机构TSFM", (-10, -34), "#1E293B"),
        (6, v11_24_lb[6], "v17* 0.36745\n(C3过集中46.5%\n→ 引入9项硬门控)", (-32, 20), "#B91C1C"),
        (9, v11_24_lb[9], "0.36679\nv20购物篮", (-24, -32), "#1E293B"),
        (11, v11_24_lb[11], "v22* 0.36769\n(SCHOOL外推过冲\n→ 锁定v20 SCHOOL)", (-56, 20), "#B91C1C"),
        (13, v11_24_lb[13], "0.36656 ★\nv24_l2_aniso\n各向异性L2+ResXGB", (-98, -36), "#B91C1C"),
    ]
    for idx, yv, txt, (dx, dy), col in b_annots:
        ax2.annotate(
            txt, xy=(x2[idx], yv), xytext=(dx, dy),
            textcoords="offset points", fontsize=8.0,
            fontweight=("bold" if idx == 13 else "normal"), color=col,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=("#FCA5A5" if col == "#B91C1C" else "#CBD5E1"), alpha=0.93),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9),
            zorder=8,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(v11_24_labels, fontsize=8.8)
    ax2.set_ylabel("RMSLE（越低越好）", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax2.set_title("(B) 严格无泄漏阶段精细冲刺：6折 CV 与 Public LB 联动（v11 → v24）", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylim(0.3638, 0.3795)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out_path = FIGURES_DIR / "11_v01_to_v24_score_curve.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _paradigm_of(name: str) -> str:
    if name.startswith("tsfm_"):
        return "1. 零样本时序基础模型 (TSFM)"
    if name.startswith("res_"):
        return "2. TimesFM-3.0 零门控残差树"
    if name.startswith("pf_"):
        return "3. 33品类独立递归树 (PF-AR)"
    if name.startswith("nn_"):
        return "4. 联合面板神经网络 / TabM"
    return "5. 经典滚动 / Hurdle GBDT"


def plot_champion_architecture() -> Path:
    """绘制 figures/12_v24_champion_architecture.png。"""
    m24 = json.loads((REPORTS_DIR / "ensemble_summary_v24_l2_aniso.json").read_text(encoding="utf-8"))
    m20 = json.loads((REPORTS_DIR / "ensemble_summary_v20.json").read_text(encoding="utf-8"))
    m16 = json.loads((REPORTS_DIR / "ensemble_summary_v16.json").read_text(encoding="utf-8"))

    models = m24["models"]
    gw = np.asarray(m24["global_weights"], dtype=np.float64)
    mr = m24["meta_ridge_cfg"]
    act_idx = mr["active_indices"]
    beta = np.asarray(mr["beta"], dtype=np.float64)
    sd = np.asarray(mr["sd"], dtype=np.float64)
    b_full = np.zeros(len(models), dtype=np.float64)
    for k, idx in enumerate(act_idx):
        b_full[idx] = beta[k] / max(sd[k], 1e-12)
    w_eff = (1.0 - b_full.sum()) * gw + b_full

    palette = {
        "1. 零样本时序基础模型 (TSFM)": "#2563EB",
        "2. TimesFM-3.0 零门控残差树": "#EA580C",
        "3. 33品类独立递归树 (PF-AR)": "#059669",
        "4. 联合面板神经网络 / TabM": "#7C3AED",
        "5. 经典滚动 / Hurdle GBDT": "#64748B",
    }

    fig = plt.figure(figsize=(16.5, 7.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.05], wspace=0.25, hspace=0.36)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "冠军方案 v24_l2_aniso（Public LB 0.36656，#347/1370）多范式有效权重拆解与 6 折逐折增益",
        fontsize=14.2, fontweight="bold", color="#0F172A", y=0.97
    )

    # --- Panel A (左): Top 16 活跃模型精确等效权重 W_EFF ---
    pairs = [(models[i], float(w_eff[i]), _paradigm_of(models[i])) for i in act_idx]
    pairs.sort(key=lambda t: t[1])  # 升序用于 barh 从下到上
    # 展示权重绝对值前 16 个模型
    top_pairs = sorted(pairs, key=lambda t: -abs(t[1]))[:16]
    top_pairs.sort(key=lambda t: t[1])

    y_pos = np.arange(len(top_pairs))
    vals = [t[1] for t in top_pairs]
    cols = [palette[t[2]] for t in top_pairs]
    labels = [t[0] for t in top_pairs]

    bars = ax_left.barh(y_pos, vals, color=cols, alpha=0.90, edgecolor="white", height=0.72)
    ax_left.axvline(0.0, color="#334155", linewidth=1.0)
    for bar, v in zip(bars, vals):
        offset = 0.004 if v >= 0 else -0.004
        ha = "left" if v >= 0 else "right"
        ax_left.text(v + offset, bar.get_y() + bar.get_height() / 2.0, f"{v:+.4f}",
                     va="center", ha=ha, fontsize=8.3, color="#0F172A", fontweight=("bold" if v > 0.13 else "normal"))

    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(labels, fontsize=8.6)
    ax_left.set_xlabel("Stage-2 精确等效线性权重 W_EFF = (1 - sum(b)) * w1 + b（总和严格 = 1.000）", fontsize=9.6, fontweight="bold")
    ax_left.set_title("(A) 活跃模型等效权重分布（L2_w = 0.375，max_w = 0.1795，零共线爆炸）", fontsize=11.0, fontweight="bold", pad=8)
    ax_left.set_xlim(-0.078, 0.225)
    ax_left.grid(True, axis="x")

    handles = [mpatches.Patch(color=c, label=k) for k, c in palette.items()]
    ax_left.legend(handles=handles, loc="lower right", fontsize=8.0, framealpha=0.95)

    # --- Panel B (右上): 五大正交范式净权重聚合 ---
    par_sums: dict[str, float] = {k: 0.0 for k in palette}
    for i in range(len(models)):
        if abs(w_eff[i]) > 1e-9:
            par_sums[_paradigm_of(models[i])] += float(w_eff[i])
    par_items = sorted(par_sums.items(), key=lambda kv: kv[1])
    py = np.arange(len(par_items))
    pvals = [kv[1] for kv in par_items]
    pcols = [palette[kv[0]] for kv in par_items]
    pnames = [kv[0] for kv in par_items]

    pbars = ax_rt.barh(py, pvals, color=pcols, alpha=0.90, height=0.62)
    ax_rt.axvline(0.0, color="#334155", linewidth=0.9)
    for b, v in zip(pbars, pvals):
        ax_rt.text(max(v, 0) + 0.008, b.get_y() + b.get_height() / 2.0, f"{v*100:+.1f}%",
                   va="center", ha="left", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax_rt.set_yticks(py)
    ax_rt.set_yticklabels(pnames, fontsize=8.8)
    ax_rt.set_xlim(-0.05, 0.56)
    ax_rt.set_xlabel("范式净权重占比", fontsize=9.5, fontweight="bold")
    ax_rt.set_title("(B) 五大正交范式净权重汇总（无单一范式垄断）", fontsize=10.8, fontweight="bold", pad=8)
    ax_rt.grid(True, axis="x")

    # --- Panel C (右下): v16 vs v20 vs v24_l2_aniso 逐折 6 折对比 ---
    fold_keys = ["F1", "F2", "F3", "F4", "S15", "S16"]
    def _fold_vals(rep: dict) -> list[float]:
        fo = rep["metrics"]["folds_open"]
        return [fo["F1"], fo["F2"], fo["F3"], fo["F4"], rep["metrics"]["s15_open"], rep["metrics"]["s16_open"]]

    f16 = _fold_vals(m16)
    f20 = _fold_vals(m20)
    f24 = _fold_vals(m24)
    xf = np.arange(len(fold_keys))
    w = 0.25

    ax_rb.bar(xf - w, f16, width=w, color="#94A3B8", label="v16 (LB 0.36717)")
    ax_rb.bar(xf,     f20, width=w, color="#3B82F6", label="v20 (LB 0.36679)")
    b24 = ax_rb.bar(xf + w, f24, width=w, color="#EA580C", label="v24_l2_aniso (LB 0.36656 ★)")

    for bar, v24_i, v16_i in zip(b24, f24, f16):
        diff = v24_i - v16_i
        ax_rb.text(bar.get_x() + bar.get_width() / 2.0, v24_i + 0.0005, f"{diff:+.4f}",
                   ha="center", va="bottom", fontsize=7.6, color="#B91C1C", fontweight="bold")

    ax_rb.set_xticks(xf)
    ax_rb.set_xticklabels(["F1\n(6月下)", "F2\n(7月上)", "F3\n(7月下)", "F4\n(8月上)", "S15\n(15年8月)", "S16\n(16年8月)"], fontsize=8.6)
    ax_rb.set_ylim(0.355, 0.394)
    ax_rb.set_ylabel("Open RMSLE（越低越好）", fontsize=9.5, fontweight="bold")
    ax_rb.set_title("(C) 6 折逐折稳健性对比（标注为 v24 相对 v16 降幅，6/6 全胜）", fontsize=10.8, fontweight="bold", pad=8)
    ax_rb.grid(True, axis="y")
    ax_rb.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    fig.subplots_adjust(left=0.16, right=0.98, top=0.88, bottom=0.09, wspace=0.28, hspace=0.38)
    out_path = FIGURES_DIR / "12_v24_champion_architecture.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_score_curve()
    p2 = plot_champion_architecture()
    print(f"Generated {p1} ({p1.stat().st_size:,} bytes)")
    print(f"Generated {p2} ({p2.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
