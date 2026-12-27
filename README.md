# Kaggle Store Sales — Time Series Forecasting

> **Competition**: [Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **Metric**: Root Mean Squared Logarithmic Error (RMSLE)  
> **Best Public LB (`v16`, ref `60529753`, Rank `356 / 1,359`)**: **`0.36717`** (`-0.06560` vs. baseline `0.43277`, `-0.00008` vs. `v14` `0.36725`, `-0.00038` vs. `v13` `0.36755`, `-0.00086` vs. `v12` `0.36803`, `-0.00098` vs. `v11` `0.36815`, `-0.00141` vs. `v10_c3` `0.36858`)  
> **Best Strict Leak-Free 6-Fold CV (`v16`)**: **`F4_all33 = 0.37121`** (`32f = 0.36641`, `SCH = 0.50098`, `S15o = 0.39005`, `S16o = 0.37433`, `SeasO = 0.38224`, `All6o = 0.37479`; **`-0.00151` F4 / `-0.00128` 32f / `-0.00063` SeasO / `-0.00122` All6o vs. `v14`**, **`-0.00070` F4 / `-0.00061` All6o vs. `v15b`**, zero early-stopping leakage, zero LB-tuned shifts, zero external data)

![Ablation Progression and Horizon Error Curve](figures/07_ablation_progression.png)

## -2. `v16` 跨机构多基础模型（Chronos-3 2.8yr + Google TimesFM 3.0 + NX-AI TiRex）+ 严格嵌套剪枝 Meta-Ridge（新最佳 CV & LB）

在 `v15b` 基础上引入 **两家全新非 Amazon 预训练时序基础模型**、将 `Chronos-3-base` 上下文扩展至 **2.8 年（`ctx=1024`）**，并用 **100% 严格嵌套活跃剪枝 Meta-Ridge** 消除死权重噪声（全部严格遵守官方 6 张表、零外部数据、零早停泄漏，`data/processed/v16/` 非破坏隔离）：
1. **`tsfm_chronos3_base_ctx1k_v16`（`amazon/chronos-3-base`, `ctx=1024`, `--no-lead1`, 零样本）**：
   - 较 `ctx=512` 全面暴降：**`F4_all33: 0.38573 → 0.38146`（`-0.00427`）**、**`F4_32f: 0.37636 → 0.37235`（`-0.00401`，零样本击败全部 GBDT / TabM / WaveNet！）**、**`H 9-16: 0.39360 → 0.38806`（`-0.00554`）**、**`GROCERY II = 0.5659`（创全项目单模历史最佳！）**、`32f_bias = +0.0001`。
   - **全局 29 模 Simplex 直接拿下第 1 名权重 `28.25%`！**
2. **`tsfm_timesfm3_cov_v16`（Google `google/timesfm-3.0-pytorch`, 原生 `past_only + past_future` 协变量, 零样本，`src/train_tsfm_v16.py`）**：
   - **`F4_32f = 0.37622`**（零样本超越 `Chronos-3-base ctx=512` 与 `gbdt_xgb_recursive_v14`），`GROCERY II = 0.5754`、`32f_bias = +0.0028`、`corr_nn13 = 0.9457`，拿下 **`4.04%` 权重**（**双机构零样本 TSFM 总权重达 `32.29%`！**）。
3. **`tsfm_tirex_v16`（NX-AI `TiRex` xLSTM, 零样本，`1.45 min` 全 6 折）**：`F4_32f = 0.39024`、**`zero_mse_share = 0.165`（历史最低零值误差占比）**、`corr_nn13 = 0.9037`。
4. **3 轴时空面板 Transformer `AxialPanelNetV16`（`src/train_axial_panel_v16.py`）**：实现 `H=16 × S=54 × F=33` 因子化注意力 + 零泄漏自测（`diff=(0,0,0,0)`）；修复后 F4 Smoke Test `F4_32f = 0.39601`（未达 `<=0.378` 晋级门控，按实验纪律跳过全量训练）。
5. **100% 严格嵌套活跃剪枝 Meta-Ridge + 非 TSFM `SCHOOL` 路由（`src/ensemble_v16.py`）**：
   - 在每折训练集上仅保留 `wg_tr > 0.002` 的活跃模型（29 模 / 120 噪声列 → **12 个跨 5 范式活跃模型 / 52 干净列**），`alpha=2000` 让 **`All6_32f` 历史首次跌破 `0.370`（`0.36964`！）**、`Seas_32f` 跌破 `0.376`（`0.37596`！）；同时隔离纯零样本 TSFM 不进入 `SCHOOL` 排名池，恢复 `F4 SCH = 0.50098`。

| 版本 | `F4_all33` | `F4_32f` | `F4_SCH` | `S15o` | `S16o` | `SeasO` | `All6o` | `H 9–16` | **Public LB** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v14` (`ref 60482254`) | `0.37272` | `0.36769` | `0.50799` | `0.39022` | `0.37543` | `0.38287` | `0.37601` | — | `0.36725` (#356) |
| `v15b` (`ref 60495239`) | `0.37191` | `0.36714` | **`0.50098`** | **`0.38979`** | `0.37545` | `0.38266` | `0.37540` | `0.37922` | `0.36734` (#361) |
| **`v16` (Best CV & LB)** | **`0.37121`** | **`0.36641`** | **`0.50098`** | `0.39005` | **`0.37433`** | **`0.38224`** | **`0.37479`** | **`0.37832`** | **`0.36717` (#356)** |

> `submissions/sub_v16.csv`（28,512 行，29 模 SHA256 全验，`output_sha256 = 8a2582c384a33743...`，Kaggle ref `60529753`，**Public LB `0.36717`，Rank `356 / 1,359`**，距前 200 名 `0.36217` 差 `0.00500`）：`mean = 435.59`、`logm = 3.59170`、`SCH7 = 449.45`、`2017-08-16 = 441.80`、`2017-08-30 = 428.72`、`2017-08-31 = 397.49`（4 折明细创历史全线最佳：`F1 0.37144` / `F2 0.36172` / `F3 0.37757` / `F4 0.37391`）。

## -1. `v15 / v15b` 零断崖双轴 Chronos + 离散计数分布头 + 扩容 TabM（历史最佳严格 6 折 CV）

在 `v14` 基础上定位并修复了两处关键边界悬崖，并新增离散计数分布神经网络与扩容跨店上下文 `TabM`（全部严格遵守官方 6 张表、零外部数据、零早停泄漏，`data/processed/v15/` 非破坏隔离）：
1. **消除 `StoreHistoryV15` 右边界截断（`src/panel_data_v15.py`）**：`features_v14.py` 的 `promo_lead_v14` 在 `val_end` 截断导致前瞻通道在 `h=14..16` 塌陷（`F4 SCHOOL h=16 +0.2913`）；改为仅保留后向无边界偏移通道 `prev3 / 3.0` 与 `days_since_last / 60.0`，搭配 `cond_promo_v14` / `dow_ewma` / `payday_clock_tx_te`，通过零泄漏自测（`x=(2,33,115), ctx=(2,46), dx=0.0, dc=0.0`）。
2. **彻底消除 Chronos-3 `h=16` 断崖（`src/train_chronos2_v14.py --no-lead1` + `src/train_chronos_v15.py`）**：原 `p_lead1[-1]=0.0` 截断在 `h=16`（测试集 8/31 发薪日）引发 `+0.06`～`+0.08` RMSLE 断崖（`chronos3_base_v14` `S15 h16 = 0.6089`）。替换为无截断 `p_lag1` 并构建双轴（family-grouped + store-grouped）干净底座：
   - **`tsfm_chronos3_base_clean_v15`**（`ctx=512`, 零样本）：**`S15o` 从 `0.42783` 暴降至 `0.39914`（`-0.02869`！）**，`All6o = 0.38779`（`-0.00583`，零样本持平训练态 `gbdt_xgb_recursive_v14`），`F4_32f = 0.37636`，**全局 32f Simplex 第 1 名权重 `16.42%`**！
   - **`tsfm_chronos3_small_clean_v15`**（`ctx=1024`, 零样本）：`F4_all33` 从 `0.39108` 降至 **`0.38574`（`-0.00534`）**，`H 9-16` 直降 **`-0.00953`**，`All6o = 0.39201`，权重 **`6.53%`**。
   - **`tsfm_chronos2_store1k_v15`**（按门店 33 品类跨注意力，`ctx=1024`, 零样本）：`F4_all33 = 0.39357`（`32f = 0.38211`，优于 `v14` family-grouped `-0.00237`），权重 **`4.13%`**（**干净 Chronos 家族总权重跃升至 `27.08%`**）。
3. **离散计数 6 桶 + 连续尾部网络 `CountHurdleNetV15`（`src/train_panel_nn_v15.py`）**：针对 11 个低频离散品类显式建模 `{0, (0,1.5], 2, 3, 4, ≥5}` 分布，`F4_all33 = 0.37704`、**`SCH = 0.51505`（较 `v13` `-0.0100`）**、**`GROCERY II = 0.5879`（`-0.0049`）**，拿下 **全局 32f 第 2 名权重 `12.20%`**。
4. **扩容跨店上下文 `TabM`（`src/train_tabm_v15.py`）**：`d_block=512, n_blocks=3, k=32, 3 seeds` + `store_mean_mu / store_promo_frac / fam_chain_mu`：**`F4_32f = 0.37197`（较 `v14` `-0.00110`）**、`GROCERY II = 0.5764`、`LINGERIE = 0.6119`，权重 `3.67%`。
5. **均衡 6 折 Stacking + `school_top6_simplex`（`src/ensemble_v15.py`）**：采用 `(0.40, 0.35, 0.25)` 季节均衡评分、收紧 `cond_ridge (alpha=8000)` 要求 `Seas_32f` 严格不退化，并升级为 `school_top6_simplex(0.05) + sierra_cal(0.6)`（6 折全线优于 `v14`，`F4 SCH: 0.5080 → 0.5010`）。

| 版本 | 模型数 / 关键变化 | `F4_all33` | `F4_32f` | `F4_SCH` | `S15o` | `S16o` | `SeasO` | `All6o` | `Public LB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v14` Winner | 20 模多范式（含 `p_lead1` Chronos） | `0.37272` | `0.36769` | `0.50799` | `0.39022` | `0.37543` | `0.38287` | `0.37601` | **`0.36725` (#356)** |
| `v15` | 26 模（`CountHurdleNet` + `TabM-big` + `alpha=5k`） | **`0.37182`** | **`0.36706`** | **`0.50098`** | `0.39053` | **`0.37532`** | `0.38297` | `0.37545` | `0.36736` (#362) |
| **`v15b` (Best CV)** | **26 模（零断崖 Chronos `27.1%` + `alpha=8k`）** | `0.37191` | `0.36714` | **`0.50098`** | **`0.38979`** | `0.37545` | **`0.38266`** | **`0.37540`** | `0.36734` (#361) |

> **诚实说明**：`v15b` 在全部 3 个严格 6 折晋级门控上全面超越 `v14`（`dF4=-0.00081, d32f=-0.00055, dSeas=-0.00021, dAll6=-0.00061`），Public LB 与 `v14` 相差仅 `+0.00009`（单 16 天测试窗口噪声范围内），因此不再针对单窗口做 LB 试探。`sub_v14.csv`（`0.36725`, #356）保留为最佳 Public LB，`sub_v15b.csv`（ref `60495239`, SHA256 `b5df71402436ebcb...`, `mean=434.87`, `2017-08-31=394.24`）保留为最佳严格 6 折 CV 基准。

## 0. `v14` 多范式突破（TSFM + TabM + Seq2Seq WaveNet + 递归滚动 GBDT）

在 `v13` 基础上引入 **4 个全新建模范式**（全部严格遵守官方 6 张表、零外部数据、零早停泄漏，`data/processed/v14/` 非破坏隔离）：
1. **严格因果新特征包（`src/features_v14.py`）**：反事实零泄漏 `max_diff = 0.0`；新增 `payday_clock_tx_te`（门店 × 发薪时钟距离 × 周末 EB 交易残差）、`promo_lead_v14`（已知未来促销前瞻 `lead1..3 / next3 / next7 / days_to_next_promo`）、`cond_promo_v14`（180 天条件促销/非促销均值与收缩弹性 `promo_lift_eb`）以及原点精确 `dow_ewma`（`alpha=0.70/0.88`）。
2. **预训练时序基础模型（`src/train_chronos2_v14.py`）**：启用 `cross_learning=True` 按品类组注意力跨 54 家门店协同推理 + 19 分位数期望积分（避免零膨胀中位数坍缩）：
   - **`tsfm_chronos3_base_v14`**（`amazon/chronos-3-base`, `ctx_len=512`, 零训练）：`F1 = 0.37917`（零样本击败 `CatBoost` 与 `XGB-ETS`），`32f = 0.37764`、`32f_bias = +0.0011`、`S16o = 0.38511`、`corr = 0.9463`，**全局 32 族 Simplex 直接拿下 13.52% 权重（第 2 名）**！
   - **`tsfm_chronos2_zs_v14`**（`amazon/chronos-2`, `ctx_len=1024`, 零训练）：`32f = 0.38448`、`SeasO = 0.40234`、**`corr = 0.9274`**，拿下 **5.91% 权重**。
3. **ICLR 2025 表格深度集成 `TabM`（`src/train_tabm_v14.py`）**：`k=32` BatchEnsemble MLP + `PiecewiseLinearEmbeddings`（复用 `StoreHistoryV13` + `v14` 新特征）：
   - **`nn_tabm_v14`**（直接回归）：**`F4_all33 = 0.38016`、`32f = 0.37307`、`S16o = 0.37858`**，全面击败 `v13` 全部 GBDT（`GROCERY II = 0.5795` 创单模最佳）。
   - **`nn_tabm_hurdle_v14`**（双头 Hurdle）：`F4_all33 = 0.38180`、`32f = 0.37381`、`zero_mse_share = 0.184` / `zero_bias = +0.2358`。
4. **原始长序列 `Seq2Seq Dilated WaveNet`（`src/train_wavenet_v14.py`）**：256 天扩张因果卷积（`d=[1..64]`）+ 非共享 BiGRU 解码器 + Hurdle 头：`32f = 0.37665`、`zero_mse_share = 0.186`、`corr vs adaptive_cal = 0.9613`。
5. **M5 第 1 名范式递归 1 步滚动 GBDT（`src/train_gbdt_v14.py`）**：`gbdt_xgb_recursive_v14`（`32f = 0.37634`、`All6o = 0.38780`、**`zero_mse_share = 0.179` / `zero_bias = +0.2298` 创全场最低**，拿下 **11.26% 全局权重第 3 名**！）与 `gbdt_lgb_recursive_v14`（`corr = 0.9575`）。
6. **多范式嵌套 Stacking（`src/ensemble_v14.py`）**：`horizon_simplex (reg_h=0.15)` + 解耦 `32f` 条件 Ridge（`alpha=12000`）+ 联合门控 `SCHOOL mean_rank top-3`（`['nn_hurdle_matched_v11', 'nn_hurdle_matched_v13', 'sch_lgb_dir']`, `TEST SCH7=401.5`）+ 跨季节 Sierra 校准（`shrink=0.6`）+ `HOME APPLIANCES log1p EB cap`（宏观 GBDT 软协调 `lam=(0,0)` 未过门控自动拒绝）。

| 模型 / 集成 | `F4_all33` | `F4_32f` | `S15o` | `S16o` | `SeasO` | `All6o` | `zero_bias` | `Public LB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tsfm_chronos2_zs_v14` (零训练) | `0.39540` | `0.38448` | `0.40597` | `0.39870` | `0.40234` | `0.39764` | `+0.2445` | — |
| `tsfm_chronos3_base_v14` (零训练) | `0.38714` | `0.37764` | `0.42783` | `0.38511` | `0.40695` | `0.39362` | `+0.2366` | — |
| `nn_wavenet_seq2seq_v14` | `0.38756` | `0.37665` | `0.42079` | `0.38713` | `0.40425` | `0.39300` | `+0.2477` | — |
| `gbdt_xgb_recursive_v14` | `0.38454` | `0.37634` | `0.40395` | `0.38509` | `0.39460` | `0.38780` | **`+0.2298`** | — |
| `nn_tabm_hurdle_v14` | `0.38180` | `0.37381` | `0.40213` | `0.37986` | `0.39111` | `0.38482` | `+0.2358` | — |
| `nn_tabm_v14` | `0.38016` | `0.37307` | `0.40125` | `0.37858` | `0.39004` | `0.38337` | `+0.2446` | — |
| `v13` Winner | `0.37298` | `0.36818` | `0.39112` | `0.37574` | `0.38348` | `0.37639` | `+0.2314` | `0.36755` (#369) |
| **`v14` Winner** (20 模多范式) | **`0.37272`** | **`0.36769`** | **`0.39022`** | **`0.37543`** | **`0.38287`** | **`0.37601`** | **`+0.2293`** | **`0.36725` (#356)** |

> `submissions/sub_v14.csv`（28,512 行，SHA256 `91c5062d48ac0fd6...`，Kaggle ref `60482254`，**Public LB `0.36725`，Rank `356 / 1,358`**）：`mean = 435.43`、`logm = 3.59188`、`SCH7 = 450.6`、`2017-08-16 = 444.57`、`2017-08-30 = 426.69`、`2017-08-31 = 388.88`。

## 1. `v13` Route-A 严格无泄漏 6 折升级（官方 6 张表，零外部数据）

针对 `v12` 审计暴露的 4 类根因，完成非破坏性隔离升级（`data/processed/v13/`）：
1. **原点精确因果特征 + 滚动分位数（`src/features_v13.py`）**：修复 `tx_dow4` / `pred_log_tx` / `local_13w/39w` 训练集内跨步长泄漏（Test A/B 反事实零泄漏 `max_diff = 0.0`），升级为 3 通道步长匹配 Stage-1 `transactions`（`F4 shock_corr = +0.7165` vs `v12 +0.6794`，`S16 = +0.4784` vs `v12 +0.4411`），新增 7 个因果滚动分位数（`q50_14/28/91`、`q20_28`、`q80_28/91`、`max_28`）。
2. **修复并扩充多范式面板网络（`src/panel_data_v13.py`, `src/train_panel_nn_v13.py`, `src/train_v10_ported_v13.py`）**：移除未中心化 `log_tx` 列，补入 Sierra BTS 与分位数特征，`HurdleNetV13` 增加 `LayerNorm` 与真实 `log1p(tx)` 辅助监督（`nn_hurdle_store_v13` 创单模 `All6_32f = 0.37442`、`SeasO = 0.38787` 最佳；`nn_hurdle_matched_v13` 创 `F4_32f = 0.37117` 最佳；`nn_spline_v13` `GROCERY II = 0.5745`），并移植 `DLinear`/`Spline` 与 4 个 `SCHOOL` 专项子模型。
3. **8 桶 Hurdle / ETS-Margin / Direct GBDT（`src/train_gbdt_v13.py`）**：`gbdt_xgb_hurdle_8b_v13`（`All6o = 0.38375`）较 `v11` 全面提分（`F4_32f = 0.37370`, `S15o = 0.39850`, `S16o = 0.38133`），4 模等权 `eq_gbdt_v13` 达 `F4_32f = 0.37260`, `SeasO = 0.38953`。
4. **解耦 `32f` 条件 Ridge 元学习 + 嵌套 Friedman `mean_rank` `SCHOOL` 路由 + 跨季节 Sierra 校准 + `log1p` EB 封顶（`src/ensemble_v13.py`）**：剔除高方差 `SCHOOL` 对 32 品类权重与 Ridge 的污染，并在 20 候选池上使用 6 折完全一致的 `mean_rank top-4` 路由（`['nn_hurdle_matched_v11', 'nn_hurdle_matched_v13', 'nn_hurdle_store_v11', 'sch_lgb_dir']`），**6/6 折全面战胜 `v12`**。

| 方案 / 代表单模 | `F4_all33` | `F4_32f` | `F4_SCH` | `S15o` | `S16o` | `SeasO` | `All6o` | `h1–3` | `h9–16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nn_hurdle_matched_v13` (4s SWA) | `0.37675` | **`0.37117`** | `0.52504` | `0.39848` | `0.37992` | `0.38928` | `0.38083` | `0.36182` | `0.38468` |
| `nn_hurdle_store_v13` (4s SWA) | `0.37745` | `0.37181` | `0.52703` | **`0.39646`** | **`0.37916`** | **`0.38787`** | `0.38083` | `0.36215` | `0.38470` |
| `gbdt_xgb_hurdle_8b_v13` | `0.38076` | `0.37370` | `0.56161` | `0.39850` | `0.38133` | `0.38998` | `0.38375` | `0.36412` | `0.38845` |
| `eq_gbdt_v13` (4 模 8 桶等权) | `0.38104` | `0.37260` | `0.59055` | `0.39782` | `0.38113` | `0.38953` | `0.38379` | `0.36488` | `0.38834` |
| `v12` Winner (LB `0.36803`) | `0.37382` | `0.36917` | **`0.50051`** | `0.39259` | `0.37679` | `0.38474` | `0.37737` | `0.35828` | `0.38155` |
| **`v13` Winner (LB `0.36755`)** | **`0.37298`** | **`0.36818`** | `0.50282` | **`0.39112`** | **`0.37574`** | **`0.38348`** | **`0.37639`** | **`0.35768`** | **`0.38044`** |

> `submissions/sub_v13.csv`（28,512 行，SHA256 `a003957c5832...`，两次独立运行哈希完全一致，Kaggle ref `60402942`，**Public LB `0.36755`**）：`mean = 433.05`、`logm = 3.59083`、`SCH7 = 453.3`、`2017-08-16 = 444.95`、`2017-08-30 = 420.18`、`2017-08-31 = 382.87`（6 折明细：`F1 0.37281` / `F2 0.36217` / `F3 0.37941` / `F4 0.37727` / `S15 0.39112` / `S16 0.37574`）。

---

## 2. `v12` 严格无泄漏 6 折升级（官方 6 张表，零外部数据）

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

## 3. `v11` 严格无泄漏 6 折基准（当前已提交最佳 Public LB `0.36815`）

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

## 4. 历史迭代记录 (v0.1 – v10_c3)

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

## 5. 项目结构 (Clean Layout)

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
