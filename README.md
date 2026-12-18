# Kaggle Store Sales — Time Series Forecasting

> **Competition**: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **Metric**: Root Mean Squared Logarithmic Error (RMSLE)

## 1. 项目目标 (Project Objective)

本项目围绕厄瓜多尔连锁商超集团 **Corporación Favorita** 54 家门店 × 33 个商品品类的 16 天日销售额预测展开，结合**机器学习与经贸宏观特征工程**，系统探索：
- 国际原油价格（`oil.csv`）对资源依赖型经济体消费需求的滞后传导效应；
- 厄瓜多尔双周发薪日效应（每月 15 日与月末）及商品促销弹性；
- 节假日与调休规则（`transferred` / `Work Day` / `Local` / `Regional`）及 2016-04-16 7.8 级地震外生冲击建模；
- 严格滚动时间窗交叉验证（Rolling 16-Day CV）、线性趋势 + GBDT/深度学习混合架构与 SHAP 经贸可解释性分析。

## 2. 目录结构 (Directory Layout)

```text
store-sales/
├── data/
│   ├── raw/            # 原始数据集 (7 个 CSV，已通过 .gitignore 忽略)
│   └── processed/      # 清洗与特征工程后的 Parquet 缓存
├── figures/            # EDA、消融对比与 SHAP 报告配图
├── notebooks/          # 交互式数据探索、清洗与特征工程验证 (.ipynb)
│   ├── 01_eda_and_diagnosis.ipynb
│   ├── 02_data_engineering_preview.ipynb
│   ├── 03_v02_domain_features.ipynb
│   └── 04_v03_lags_and_zero_leakage.ipynb
│   └── 05_v04_multi_horizon_and_hybrid.ipynb
├── reports/            # 课程项目报告与实验指标文档 (.md / .json)
├── src/                # 模块化特征流水线、滚动 CV 训练与提交复现 (.py)
│   ├── __init__.py
│   ├── config.py       # 路径、日期边界与全局配置
│   ├── check_data.py   # 自动解压与原始数据完整性校验
│   ├── eda.py          # 批量 EDA 统计与 300-DPI 报告配图生成
│   ├── data_utils.py   # 4 折 16 天滚动时序 CV、评估指标与数据加载
│   ├── features_v02.py # v0.2 经贸领域特征工程 (原油/发薪日/去重假期/促销溢出)
│   ├── features_v03.py # v0.3 完整日历网格滞后 (lag>=16)、客流滞后与开业/地震清洗
│   ├── features_v04.py # v0.4 四段分步长起点锚定特征引擎 (L in {2, 7, 14, 16})
│   ├── train_baseline.py      # v0.1 LightGBM 基线训练与提交生成
│   ├── train_v02_domain.py    # v0.2 经贸特征消融训练与提交生成
│   ├── train_v03_lags.py      # v0.3 滞后特征 + 零值窗口校准训练与提交生成
│   ├── train_v04_hybrid.py    # v0.4 多步长异构模型 (Ridge/LGBM/XGB-GPU/Cat-GPU/MLP) 训练
│   ├── refine_v04_hybrid.py   # v0.4 补齐 2015+ 全局 GPU XGBoost & CatBoost 跨年周期模型
│   └── finalize_v04_blend.py  # v0.4 LOFO 凸优化融合 + 8 月返校季路由与提交生成
├── submissions/        # Kaggle 提交文件 (.csv)
├── .gitignore
├── requirements.txt
└── README.md
```

## 3. 快速开始 (Quick Start)

1. 从 Kaggle 赛题页面的 **Data** 标签页下载 `store-sales-time-series-forecasting.zip`，放入 `data/raw/` 目录（或解压后的 7 个 `.csv` 文件直接放入 `data/raw/`）。
2. 运行数据检查脚本（若存在 zip 会自动解压并校验 7 个必需文件）：

```bash
python src/check_data.py
```

## 4. 实验追踪表 (Experiment Tracking)

| Version | Description | Local CV (Rolling RMSLE) | Kaggle Public LB | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `v0.1` | Baseline (LightGBM + 基础日历特征) | `0.39314` (Fold 4: `0.41180`) | `0.43277` | 4-Fold Rolling 16d CV, 17 基础特征 |
| `v0.2` | + 经贸特征（油价传导/发薪日/调休假期/促销 + 2015+ 完整促销期对齐） | `0.39261` (Fold 4: `0.40130`) | `0.42244` | 68 维特征，Public LB 大幅下降 `-0.01033`（未滤 2013–14 促销缺失期 OOF 为 `0.39846`） |
| `v0.3` | + 完整日历滞后 (`lag>=16`) & 客流滞后 & 地震/开业清洗 & 30d 零值后处理 | `0.38274` (Fold 4: `0.39077`) | `0.40496` | 108 维特征 + 逐比特零泄露断言，Public LB 再降 `-0.01748`（累计 `-0.02781`） |
| `v0.4` | + Multi-Horizon (`L∈{2,7,14,16}`) + Hybrid（计量 Ridge + LGBM + XGB-GPU + Cat-GPU + 残差 MLP + 8 月返校季路由） | `0.37835` (Fold 4: `0.38426`) | `0.40021` | 8 模型 LOFO 凸优化融合，全步长桶一致超越 `v0.3`，累计线上直降 `-0.03256` |
