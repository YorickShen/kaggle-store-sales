# Kaggle Store Sales — Time Series Forecasting

> **Competition**: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **Metric**: Root Mean Squared Logarithmic Error (RMSLE)  
> **Best Public LB (`v12`, ref `60380821`)**: **`0.36803`** (`-0.06474` vs. baseline `0.43277`, `-0.00012` vs. `v11` `0.36815`, `-0.00055` vs. `v10_c3` `0.36858`, `-0.00110` vs. unshifted `v10_c2` `0.36913`)  
> **Best Strict Leak-Free 6-Fold CV (`v12`)**: **`F4_all33 = 0.37382`** (`32f = 0.36917`, `SCH = 0.50051`, `S15o = 0.39259`, `S16o = 0.37679`, `SeasO = 0.38474`, `All6o = 0.37737`; **`-0.00143` vs. `v11` `0.37525`**, zero early-stopping leakage, zero LB-tuned shifts)

![Ablation Progression and Horizon Error Curve](figures/07_ablation_progression.png)

## 1. `v12` 严格无泄漏 6 折升级（官方 6 张表，零外部数据）

在 `v11` 基础上，逐项落地并通过了以下结构性升级（`data/processed/v12/` 非破坏隔离）：
1. **`isolated_blanks` 促销 A/B（`src/promo_ab_v12.py`）**：保留 `2017-08-16` 整日异常修复（`17.137 → 9.017`），在 `F3/F4/S16` 上验证 `with_blanks` 三折全面优于 `whole_only`（标记门店日 `0.39400 → 0.36971`，`-0.02429`）。
2. **共享因果特征包 + Stage-1 `transactions` 预测器（`src/features_v12.py`）**：反事实零泄漏 `max_diff=0.0`；Stage-1 `log1p(tx)` `shock_corr`: `F1 +0.5739`、`F2 +0.5681`、`F3 +0.3499`、`F4 +0.6794`、`S15 +0.6108`、`S16 +0.4411`；同步补齐 `Event`、地方假 `±2d`、提前发薪日、因果 `oil`、`local_13w/39w`、收缩 `beta_promo`、`eb_vel_7_28`、修复反馈发散后的 `ets_level` 与促销生命周期特征。
3. **升级版面板神经网络（`src/train_panel_nn_v12.py`）**：3 seeds + 末尾 20% SWA + `cluster/city/state` Embedding + **真实 `log1p(tx)` 辅助损失监督**，3 个模型全部超越 `v11` 同架构（`nn_hurdle_store_v12` `32f -0.00220`、`nn_hurdle_matched_v12` `h1-3 -0.00258`）。
4. **4 桶 `stride=1` Direct `log1p` GBDT（`src/train_gbdt_v12.py`）**：周年高斯季节核权重，`gbdt_xgb_dir_hb_v12` 刷新全项目单模短步长最佳（`h1 = 0.36251`、`h2 = 0.36145`），`gbdt_lgb_dir_hb_v12` 较 `v11` `lgb_tweedie` 下降 **`-0.01403`**。
5. **分步长正则 Simplex + 嵌套 `SCHOOL` 定向路由 + CV 门控 `HOME APPLIANCES` EB 收缩**（`src/ensemble_v12.py`）：

| 方案 | `F4_all33` | `F4_32f` | `F4_SCH` | `S15o` | `S16o` | `SeasO` | `All6o` | `h1–3` | `h9–16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v11` `global_simplex_lofo` (LB `0.36815`) | `0.37525` | `0.36978` | `0.52071` | `0.39255` | `0.37735` | `0.38500` | `0.37841` | `0.35969` | `0.38294` |
| `v12` `eq_gbdt_v12` (3 Direct 4-bucket) | `0.38312` | `0.37480` | `0.59046` | `0.40096` | `0.38237` | `0.39174` | `0.38592` | `0.36399` | `0.39205` |
| `v12` `eq_nn_v12` (3 upgraded NN+SWA) | `0.37554` | `0.36980` | `0.52703` | `0.39496` | `0.38048` | `0.38776` | `0.37951` | `0.36026` | `0.38342` |
| `v12` `horizon_simplex_reg=0.05` (12 mods) | `0.37495` | `0.36924` | `0.52584` | `0.39222` | `0.37724` | `0.38477` | `0.37814` | `0.35891` | `0.38275` |
| **`v12` Winner** (`+school_top2 + ha_cap`) | **`0.37382`** | **`0.36917`** | **`0.50051`** | `0.39259` | **`0.37679`** | **`0.38474`** | **`0.37737`** | **`0.35828`** | **`0.38155`** |

> `submissions/sub_v12.csv`（28,512 行，SHA256 `5ae79b7020f0...`，Kaggle ref `60380821`，**Public LB `0.36803`**）：`mean = 430.54`、`logm = 3.58847`、`SCH7 = 427.2`、`HOME APPLIANCES EB cap = 0.6830`、`2017-08-16 = 434.86`、`2017-08-30 = 425.21`、`2017-08-31 = 382.34`。

---

## 2. `v11` 严格无泄漏 6 折基准（当前已提交最佳 Public LB `0.36815`）

`v11` 修复了 `v10` 中的两处验证泄漏与可复现性问题：
1. **统一 6 折验证（`src/cv_v11.py`）**：保留 `F1–F4`（`2017-06-13..08-15`），新增 `S15`（`2015-08-16..31`）与 `S16`（`2016-08-16..31`）季节对齐伪测试折，使用 `warm-open` 掩码剔除闭店日与 `S15` 冷启动新店 Store 42，并直接从 `train.csv`/`test.csv` 读取真实原始 `onpromotion`。
2. **因果神经促销修复（`src/promo_imputer_v11.py`）**：零泄漏检验 `max_diff=0.0`，将 `2017-08-16` 异常促销从 `17.137` 修补为 `9.017`，保留 `2017-08-30` 真实促销峰值 `12.060`，并修补 `F3/F4/S16/TEST` 中的单店缺失空白。
3. **零早停泄漏**：PyTorch 面板网络采用固定 AdamW + 余弦退火步数；GBDT 采用严格无重叠的内部 16 天 holdout 早停后再全量 refit，并移除外推风险较高的 `time_idx`、引入 `series_id` / `ADI_91` / `days_since_nz` / `last_nz_log` 与精确按年对齐的 Sierra 开学日历（`2017-09-04`）。
4. **跨范式真异构集成 + 唯一可复现入口**：`src/ensemble_v11.py` 在 6 折严格嵌套 LOFO 下融合 6 个面板神经网络 + 1 个局部回归 + 3 个干净 GBDT，所有偏差校准与品类权重均经 CV 门控；`src/make_submission.py` 校验 10 个模型 SHA256 并确定性输出 `submissions/sub_v11.csv`（两次运行 SHA256 完全一致）。

| 模型 / 集成 | `F4_all33` | `F4_32f` | `F4_SCH` | `S15o` | `S16o` | `SeasO` | `All6o` | `32f_bias` | `zero_bias` | 嵌套 LOFO 权重 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gbdt_lgb_tweedie_v11` | `0.39915` | `0.39218` | `0.57941` | `0.42711` | `0.40297` | `0.41517` | `0.40437` | `+0.0730` | `+0.3230` | `0.0000` |
| `local_demand_v11` | `0.41398` | `0.39548` | `0.80667` | `0.53484` | `0.40618` | `0.47465` | `0.43442` | `+0.0050` | `+0.2849` | `0.0000` |
| `nn_panel_factor_v11` | `0.39043` | `0.37877` | `0.66304` | `0.43051` | `0.39554` | `0.41333` | `0.39794` | `+0.0074` | `+0.2469` | `0.0332` |
| `nn_family_graph_v11` | `0.38498` | `0.37915` | `0.53921` | `0.41205` | `0.38574` | `0.39906` | `0.38956` | `+0.0007` | `+0.2504` | `0.0000` |
| `gbdt_cat_series_v11` | `0.38261` | `0.37571` | `0.56001` | `0.41438` | `0.38604` | `0.40041` | `0.38842` | `+0.0054` | `+0.2452` | `0.0309` |
| `nn_adaptive_cal_v11` | `0.38188` | `0.37448` | `0.57011` | `0.41348` | `0.38832` | `0.40105` | `0.38815` | `+0.0087` | `+0.2546` | `0.1363` |
| `gbdt_xgb_hurdle_v11` | `0.38166` | `0.37533` | `0.54692` | `0.40059` | `0.38189` | `0.39132` | `0.38479` | `+0.0021` | `+0.2423` | `0.2625` |
| `nn_storenet_v11` | `0.38108` | `0.37495` | `0.54190` | `0.40516` | `0.38239` | `0.39389` | `0.38525` | `+0.0015` | `+0.2457` | `0.0024` |
| `nn_hurdle_store_v11` | `0.37853` | `0.37397` | **`0.50307`** | `0.39726` | `0.38140` | `0.38938` | `0.38205` | `+0.0120` | **`+0.2376`** | `0.1895` |
| `nn_hurdle_matched_v11` | **`0.37732`** | **`0.37271`** | `0.50317` | `0.39790` | `0.38028` | `0.38916` | `0.38117` | `+0.0071` | `+0.2399` | **`0.3450`** |
| `eq_gbdt_only` (3 clean GBDTs) | `0.38195` | `0.37548` | `0.55016` | `0.40575` | `0.38388` | `0.39493` | `0.38617` | `+0.0268` | `+0.2702` | — |
| `eq_nn_local_only` (7 NN/Local) | `0.37755` | `0.37056` | `0.55673` | `0.39773` | `0.37942` | `0.38865` | `0.38116` | `+0.0060` | `+0.2514` | — |
| **`v11` `global_simplex_lofo`** | **`0.37525`** | **`0.36978`** | `0.52071` | **`0.39255`** | **`0.37735`** | **`0.38500`** | **`0.37841`** | `+0.0069` | `+0.2428` | **Winner** |

> `v11` 最终提交 `submissions/sub_v11.csv`（28,512 行，SHA256 `9a6b94008332c4d5...`，Kaggle ref `60368880`，**Public LB `0.36815`**）：`mean = 429.74`、`logm = 3.58923`、`SCH7 = 371.6`、`2017-08-16 = 429.18`、`2017-08-30 = 430.15`、`2017-08-31 = 382.58`（完全无需任何 LB 手调标量偏移）。

---

## 3. 历史迭代记录 (v0.1 – v10_c3)

统一在 **4 折连续不重叠 16 天滚动验证集（`2017-06-13 ~ 2017-08-15`）** 下评估（历史旧版本脚本已归档在 Git 历史中，当前主干仅保留最新干净流水线）：

| Stage | 核心方案 | 4-Fold OOF | **Public LB** | 关键结论 |
| :--- | :--- | :---: | :---: | :--- |
| Baseline | LightGBM + 17 基础特征 | `0.39314` | `0.43277` | 基础基准 |
| + Domain FE | 68 维经贸特征（原油/发薪日/假期/促销溢出）+ `2015+` 对齐 | `0.39261` | `0.42244` | `-0.01033` |
| + Calendar Lags | 108 维无断点日历滞后 + 闭店/地震清洗 | `0.38274` | `0.40496` | `-0.01748` |
| + Hybrid | 多步长 GPU 混合（未修 `2017-08-16` 促销异常） | `0.37835` | `0.40021` | `-0.00475` |
| Clean v0.6 | `CausalPanelEngine`（修复 `2017-08-16` + 闭店掩码）+ Hurdle/Direct GBDT + Dense-YoY + PyTorch CUDA 神经套件 | `0.38145` (LOFO) / `0.37960` | `0.37144` | `-0.02877` |
| v0.7 | 修复 `SeqGRU` 全量 35d 外生 + 10d 节假日 + 活跃区间 21d `Spline` + `CausalPanel` 特征补全 + 3 种子 Bagging NN | `0.38057` (LOFO) / `0.37912` | `0.37065` | `-0.00079` |
| v0.8 | Dense-YoY 3s XGB + 2s Cat/LGB（CV 对齐轮数）+ 3s SWA `HurdleNet`（LOFO 去偏 `-0.0474`）+ 21d `lam=1.5` `Spline` | `0.37995` (LOFO) / `0.37898` | `0.37029` | `-0.00036` |
| v0.9+v0.8 | `CausalPanelEngineV2`（169 维）3s XGB/2s Cat Hurdle + `v0.8` Dense-YoY & 去偏 SWA NN 50/50 融合 | `0.37889` (32-fam `0.37077`) | `0.37005` | `-0.00024` |
| v10_full | `CausalPanelEngineV3`（181 维：洁净修复 `2017-08-16` / 长周末 / Sierra×Costa / LOO 同品类促销）+ Partial-Horizon + 3 桶分步长 GBDT + `DLinear` + `SmoothHurdle` + `DampedLinearSpline` + `Ridge` + `SCHOOL` 专项 + 分层残差 Ridge LOFO | **`0.37576`** (32-fam `0.37070`) | `0.36980` | `-0.00025` |
| v10_final | Clean-21 多样化 Simplex + 分步长 Simplex + `SCHOOL` `h=1..7 / h=8..16` 步长分段路由 + 修复后 `2017-08-16` 零值后处理 | `0.37603` (LOFO, Fold 1 `0.37289`, 32-fam `0.37078`) | `0.36942` | `-0.00038` |
| v10_c2 | `0.65 * v10_final + 0.35 * v09_v08`（`32f`）+ `SCHOOL h=8..16` 切换为 `0.55 lgb_dir + 0.45 lgb_res_hur`（OOF `0.53276`，无校准纯融合） | `~0.3759` (OOF) | `0.36913` | `-0.00029` |
| **Current v10_c3** | **`v10_c2` + 保守 `-0.023` `32f` `log1p` 偏差对齐（对应 Fold 4 实测 `+0.0313` 正偏）** | — | **`0.36858`** | **`-0.00055`（较 `v0.9+v0.8` `-0.00147`）** |

---

## 4. 项目结构 (Clean Layout)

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
│   └── submission_best.csv      # 历史提交记录 (.gitignore 忽略；当前最优为 submission_v10_c3_cal_schlgb.csv, LB 0.36858)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. 复现指令 (Quick Start)

```bash
# 1. 因果神经促销修复 + 6 折面板神经网络 & 异构模型 (bupt_dl 环境，RTX 4060 GPU)
conda activate bupt_dl
python -m src.cv_v11
python -m src.promo_imputer_v11
python -m src.panel_data_v11
python -m src.train_panel_nn_v11 --models hurdle,hurdle_matched,storenet --seeds 2 --samples 90000
python -m src.train_diverse_v11 --models local,factor,adaptive,graph --seeds 2

# 2. 干净无泄漏 6 折 GBDT 套件 (store-sales 环境)
conda activate store-sales
python -m src.train_gbdt_v11

# 3. 严格嵌套 LOFO 集成 (生成 manifest) + 确定性 SHA256 校验提交
conda activate bupt_dl
python -m src.ensemble_v11
conda activate store-sales
python -m src.make_submission --manifest reports/ensemble_summary_v11.json --out submissions/sub_v11.csv
```

> 历史提交回执见 `reports/submission_receipt_v11.json` 与 `reports/ensemble_summary_v11.json`。
