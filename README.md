# Kaggle Store Sales — Time Series Forecasting

> **Competition**: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **Metric**: Root Mean Squared Logarithmic Error (RMSLE)  
> **Best Public LB**: **`0.37029`** (`-0.06248` vs. initial LightGBM baseline `0.43277`, `-0.00036` vs. `v0.7` `0.37065`)

![Ablation Progression and Horizon Error Curve](figures/07_ablation_progression.png)

## 1. 迭代记录 (Experiment Log)

统一在 **4 折连续不重叠 16 天滚动验证集（`2017-06-13 ~ 2017-08-15`）** 下评估（历史旧版本脚本已归档在 Git 历史中，当前主干仅保留最新干净流水线）：

| Stage | 核心方案 | 4-Fold OOF | **Public LB** | 关键结论 |
| :--- | :--- | :---: | :---: | :--- |
| Baseline | LightGBM + 17 基础特征 | `0.39314` | `0.43277` | 基础基准 |
| + Domain FE | 68 维经贸特征（原油/发薪日/假期/促销溢出）+ `2015+` 对齐 | `0.39261` | `0.42244` | `-0.01033` |
| + Calendar Lags | 108 维无断点日历滞后 + 闭店/地震清洗 | `0.38274` | `0.40496` | `-0.01748` |
| + Hybrid | 多步长 GPU 混合（未修 `2017-08-16` 促销异常） | `0.37835` | `0.40021` | `-0.00475` |
| Clean v0.6 | `CausalPanelEngine`（修复 `2017-08-16` + 闭店掩码）+ Hurdle/Direct GBDT + Dense-YoY + PyTorch CUDA 神经套件 | `0.38145` (LOFO) / `0.37960` | `0.37144` | `-0.02877` |
| v0.7 | 修复 `SeqGRU` 全量 35d 外生 + 10d 节假日 + 活跃区间 21d `Spline` + `CausalPanel` 特征补全 + 3 种子 Bagging NN | `0.38057` (LOFO) / `0.37912` | `0.37065` | `-0.00079` |
| **Current v0.8** | **Dense-YoY 3s XGB + 2s Cat/LGB（CV 对齐轮数）+ 3s SWA `HurdleNet`（LOFO 去偏 `-0.0474`）+ 21d `lam=1.5` `Spline`** | **`0.37995`** (LOFO) / `0.37982` (raw) | **`0.37029`** | **`-0.00036`** |

---

## 2. 项目结构 (Clean Layout)

```text
store-sales/
├── data/
│   ├── raw/                     # 原始数据集 (CSV，.gitignore 忽略)
│   └── processed/               # 当前 OOF / Test 预测与张量缓存 (.gitignore 忽略)
├── figures/                     # 高清 EDA、消融与 SHAP 分析图
├── notebooks/                   # 交互式分析与验证 Notebook
│   ├── 01_eda_and_diagnosis.ipynb
│   ├── 02_data_engineering_preview.ipynb
│   ├── 03_domain_features.ipynb
│   ├── 04_lags_and_zero_leakage.ipynb
│   ├── 05_multi_horizon_and_hybrid.ipynb
│   └── 06_shap_economic_explainability.ipynb
├── reports/                     # 项目报告与最新汇总 JSON
│   ├── eda_report.md
│   ├── eda_summary.json
│   ├── ensemble_summary.json
│   ├── project_report.md
│   └── shap_summary.json
├── src/                         # 模块化干净流水线 (无 v0X 版本前缀)
│   ├── config.py                # 路径、日期窗口与随机种子
│   ├── data_utils.py            # 数据加载、滚动 CV、RMSLE、提交校验
│   ├── check_data.py            # 原始数据完整性校验
│   ├── eda.py                   # 探索性数据分析与出图
│   ├── features_calendar.py     # 原油、发薪日、周期日历与门店对齐节假日
│   ├── features_lags.py         # 滞后特征、开业日期与零值后处理工具
│   ├── panel_features.py        # CausalPanelEngine (前缀和、闭店掩码、促销修复)
│   ├── export_panel_tensors.py  # 导出 PyTorch CUDA 训练用 panel_tensors.npz
│   ├── train_gbdt.py            # Direct + Hurdle XGBoost-GPU / LightGBM / CatBoost-GPU
│   ├── train_gbdt_yoy.py        # 去年同期密集采样 XGBoost-GPU (Direct + Hurdle)
│   ├── train_neural.py          # PyTorch CUDA 3 路神经套件 (Spline / SeqGRU / HurdleNet)
│   ├── train_neural_residual.py # 两阶段样条残差 + 同类型门店残差网络
│   ├── ensemble.py              # LOFO 凸优化集成与零值后处理
│   └── shap_and_ablation.py     # TreeSHAP 归因与消融图表
├── submissions/
│   └── submission_best.csv      # 历史提交记录 (.gitignore 忽略；当前最优为 submission_v08_debiased_pure.csv, LB 0.37029)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. 复现指令 (Quick Start)

```bash
# 1. GBDT 流水线 (store-sales 环境)
conda activate store-sales
python src/check_data.py
python src/train_gbdt.py
python src/train_gbdt_yoy.py
python src/export_panel_tensors.py

# 2. PyTorch CUDA 神经网络流水线 (bupt_dl 环境，RTX 4060)
conda activate bupt_dl
python src/train_neural.py
python src/train_neural_residual.py

# 3. 集成并生成最终提交
conda activate store-sales
python src/ensemble.py
```
