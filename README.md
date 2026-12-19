# Kaggle Store Sales — Time Series Forecasting

> **Competition**: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **Evaluation Metric**: Root Mean Squared Logarithmic Error (RMSLE)  
> **Best Result**: **4-Fold LOFO OOF RMSLE = `0.37833` (`In-Sample Blend = 0.37677`)** ｜ **Kaggle Public LB = `0.37144`** (**`-0.06133`** vs. Baseline `0.43277`, **`-0.02877`** vs. `v0.4` `0.40021`)

![Ablation Progression and Horizon Error Curve](figures/07_ablation_progression.png)

## 1. 项目亮点 (Highlights)

本项目围绕厄瓜多尔最大连锁商超集团 **Corporación Favorita** 54 家门店 × 33 个商品品类（1,782 条时间序列、300 万+ 样本）未来 16 天日销售额预测展开，采用 **「`notebooks/*.ipynb` 交互式数据工程验证 + `src/*.py` 模块化训练复现」** 的混合工程架构：

- **经贸与业务规律深度融合**：系统建模国际原油价格（`oil.csv`）滞后传导、厄瓜多尔公共部门双周发薪日脉冲（每月 15 日与月末）、按门店所属州/市去重对齐的节假日与调休规则（`transferred` / `Work Day`）、商品促销跨店引流溢出、8 家新开业门店前导零掩码、2016-04-16 7.8 级大地震脉冲剔除，以及安第斯山区 **8 月返校季（Back-to-School）** 极值季节性路由。
- **零未来信息泄露保证**：补齐每年 12 月 25 日圣诞闭店日构建无断点日历网格，设计 **四段分步长特征引擎 (`L ∈ {2, 7, 14, 16}`)**，并在 Notebook 中通过**逐比特零泄露数学单元测试（抹除验证起点后全部目标值重算，`max_abs_diff == 0.0`）**。
- **跨范式 GPU 异构混合（Hybrid Ensemble）**：融合 **1,782 条单序列指数加权计量岭回归 (`Per-Series Ridge`)** + **分步长与跨年全局梯度提升树 (`LightGBM` + `XGBoost CUDA GPU` + `CatBoost CUDA GPU`)** + **深度残差神经网络 (`Residual MLP`)**，在对数空间通过留一折交叉验证（LOFO CV）求解单纯形凸优化权重。
- **TreeSHAP 经贸可解释性**：定量拆解促销边际收益递减弹性（平均乘数拉升 **+133.73%**）与双周发薪日净消费脉冲（控制星期与促销后仍带来 **+5.17%** 净增量）。

![TreeSHAP Attribution](figures/08_shap_feature_attribution.png)

---

## 2. 实验追踪与消融总表 (Experiment Tracking & Ablation Study)

所有实验统一在 **4 折连续不重叠 16 天滚动起点验证集（Rolling-Origin CV：`2017-06-13 ~ 2017-08-15`，共 114,048 条验证样本）** 下严格评测：

| Version | Pipeline & Controlled Improvements | Local 4-Fold OOF RMSLE | Fold 4 (`07-31~08-15`) | **Kaggle Public LB** | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v0.1` | **Baseline**: LightGBM + 17 基础日历与门店特征 (`2013+`) | `0.39314` | `0.41180` | `0.43277` | 基础时序 CV 基准线 |
| `v0.2` | **+ Domain FE**: 68 维经贸特征（原油传导/发薪日/去重假期/促销溢出）+ `2015+` 有效促销期对齐 | `0.39261` | `0.40130` | `0.42244` | Public LB 直降 **`-0.01033`**（未滤 2013–14 促销缺失期 OOF 为 `0.39846`） |
| `v0.3` | **+ Calendar-Exact Lags & Cleaning**: 108 维无断点日历滞后 (`lag>=16`) + 客流滞后 + 开业/地震过滤 + 30d 零值后处理 | `0.38274` | `0.39077` | `0.40496` | 逐比特零泄露断言通过，Public LB 再降 **`-0.01748`** |
| **`v0.4`** | **+ Multi-Horizon GPU Hybrid**: 四段分步长 (`L∈{2,7,14,16}`) + 计量 Ridge + LGBM + XGB-GPU + Cat-GPU + 残差 MLP + 8 月返校季路由 | `0.37835` | `0.38426` | `0.40021` | 8 模型 LOFO 凸优化融合，全步长桶一致超越 `v0.3`（但未修复 `2017-08-16` 促销异常与 2016 闭店 `lag_364=0`） |
| `v0.5` | **+ Causal Panel Hurdle/Direct GBDTs**: `CausalPanelEngine` 前缀和 + 闭店掩码 + 促销分箱条件期望 + `2017-08-16` 促销修复 | `0.38151` | `0.39631` | — | 5 路均值（`xgb_hur=0.38178`、`lgb_hur=0.38258`），Fold 1–3 全面超越 `v0.3/v0.4` |
| `v0.6` | **+ PyTorch CUDA Neural + Dense-YoY**: `v0.4` + `v0.5` + `AdaptiveCalendarSpline` / `DirectSeqConvGRU` / `PanelHurdleResidualNet` / `Dense-YoY XGB` / `ResidualCalendarNet`（异常切片回退） | `0.37833` | `0.38899` | `0.37189` | 替换 `2017-08-16` 与 `Store 18/25` 共 2,772 行异常切片，Public LB 直降 **`-0.02832`** |
| **`v0.6 (clean-only)`** | **100% Repaired `v0.5 + v0.6 + v0.6b` Consensus**（`0% v0.4`，彻底消除 `2017-08-16` 外溢污染） | `0.38145` | `0.39759` | **`0.37144`** | Public LB 再降 **`-0.00045`**，较 `v0.4` 累计大降 **`-0.02877`** |

---

## 3. 目录结构 (Directory Layout)

```text
store-sales/
├── data/
│   ├── raw/            # 原始数据集 (7 个 CSV，已由 .gitignore 忽略)
│   └── processed/      # OOF 与测试集预测 Parquet 缓存 (已由 .gitignore 忽略)
├── figures/            # 10 张 300-DPI 高清 EDA、消融、SHAP 与融合分析图 (01~10)
├── notebooks/          # 交互式数据探索、清洗、零泄露断言与 SHAP 分析 (.ipynb 已执行带输出)
│   ├── 01_eda_and_diagnosis.ipynb
│   ├── 02_data_engineering_preview.ipynb
│   ├── 03_v02_domain_features.ipynb
│   ├── 04_v03_lags_and_zero_leakage.ipynb
│   ├── 05_v04_multi_horizon_and_hybrid.ipynb
│   └── 06_shap_economic_explainability.ipynb
├── reports/            # 完整课程项目报告与各版本指标 JSON
│   ├── eda_report.md
│   ├── project_report.md       # 完整课程提交级项目报告文档
│   ├── eda_summary.json
│   ├── v01_baseline_metrics.json
│   ├── v02_domain_metrics.json
│   ├── v03_lags_metrics.json
│   ├── v04_hybrid_metrics.json
│   └── shap_summary.json
├── src/                # 模块化特征流水线、滚动 CV 训练与融合复现脚本 (.py)
│   ├── __init__.py
│   ├── config.py
│   ├── check_data.py
│   ├── eda.py
│   ├── data_utils.py
│   ├── features_v02.py
│   ├── features_v03.py
│   ├── features_v04.py
│   ├── train_baseline.py
│   ├── train_v02_domain.py
│   ├── train_v03_lags.py
│   ├── train_v04_hybrid.py
│   ├── refine_v04_hybrid.py
│   ├── finalize_v04_blend.py
│   └── shap_and_ablation.py
├── submissions/        # Kaggle 提交文件 (.csv，已由 .gitignore 忽略)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. 环境配置与复现指南 (Quick Start & Reproduction)

```bash
# 1. 创建环境并安装依赖
conda create -y -n store-sales python=3.11
conda activate store-sales
pip install -r requirements.txt

# 2. 下载并校验原始数据 (需配置 ~/.kaggle/kaggle.json)
kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
python src/check_data.py

# 3. 依次复现 EDA、v0.1 ~ v0.4 训练融合与 Stage 5 TreeSHAP 分析
python src/eda.py
python src/train_baseline.py
python src/train_v02_domain.py
python src/train_v03_lags.py
python src/train_v04_hybrid.py
python src/refine_v04_hybrid.py
python src/finalize_v04_blend.py
python src/shap_and_ablation.py --lb-v04 0.40021
```
