# Kaggle Store Sales — Time Series Forecasting（厄瓜多尔零售销量时序预测）

> **赛题链接**：[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)  
> **官方评价指标**：均方根对数误差（RMSLE，越低越好）  
> **历史最佳 Public LB（`v24_l2_aniso`，Ref `60692860`）**：**`0.36656`**（实时排名 **`#347 / 1,370`**，前 **25.3%**；较初始基线 `0.43277` 累计下降 **`-0.06621`**）  
> **严格无泄漏 6 折本地 CV（`v24_l2_aniso`）**：**`F4_all33 = 0.37013`**｜**`F4_32f = 0.36529`**｜**`All6_open = 0.37393`**｜**`S16_open = 0.37389`**｜**`z_mse = 0.1878`**  
> **合规性声明**：100% 仅使用官方 6 张原始数据表（`data/raw/`），**零外部数据、零未来/目标泄漏、零验证集早停泄漏、零针对 Public LB 的人工标量微调**。

---

## 一、从 `v0.1` 到 `v24` 全程分数下降曲线与演进历程

![v0.1 至 v24 分数演进曲线](figures/11_v01_to_v24_score_curve.png)

项目历经 **24 个主要版本、39 次真实 Kaggle 提交与严格自动化科研闭环**，完整经历了三个技术跃迁阶段：

### 阶段一：特征工程、数据诊断与因果促销修复（`v0.1 → v0.6`，`0.43277 → 0.37144`，降幅 `-0.06133`）
- 解决了厄瓜多尔发薪日周期（每月 15 日/月末）、2016 年 4 月地震冲击、门店开业前零值与闭店日掩码等业务强先验。
- **最大单次跃迁（`-0.02877`）**：诊断出测试集首日 `2017-08-16` 全连锁促销字段异常飙升（均值 `17.137`，正常同星期约 `~9.0`）且跨店方差异常坍塌；通过严格因果重构修复该异常，同时完整保留 `2017-08-30` 真实促销峰值（`12.060`）。

### 阶段二：联合面板深度学习与残差混合集成（`v0.7 → v10_c3`，`0.37144 → 0.36858`，降幅 `-0.00286`）
- 构建 `CausalPanelEngine`（181 维严格因果前缀和面板特征），引入 PyTorch CUDA 面板神经网络套件（`HurdleNet`、`SeqGRU`、`Spline`、`DLinear`）与 Dense-YoY 树模型混合，并首次对高方差开学品类 `SCHOOL AND OFFICE SUPPLIES` 实施隔离路由。

### 阶段三：不可变 6 折无泄漏框架、跨机构基础模型与各向异性 Stacking（`v11 → v24`，`0.36858 → 0.36656`，降幅 `-0.00202`）
- **`v11–v13`（筑牢零泄漏底座）**：建立不可变 6 折评估基准（4 折近期连续滚动 `F1–F4` + 2 折跨年 8 月季节对齐 `S15/S16`），引入 Stage-1 客流 `transactions` 预测器、滚动分位数、解耦 `32f` 条件 Meta-Ridge 与跨季节 Sierra 开学校准，LB 稳步推进至 `0.36755`。
- **`v14–v16`（跨机构零样本 TSFM + TabM + 零断崖修复）**：先后引入 **Amazon Chronos-2/3**、**Google TimesFM-3.0**、**NX-AI TiRex** 三家不同机构预训练时序基础模型以及 **ICLR 2025 TabM**、**Seq2Seq WaveNet**、**离散计数分布 `CountHurdleNet`**；通过 `--no-lead1` 彻底消除 `h=16` 发薪日特征截断悬崖并将上下文扩展至 2.8 年（`ctx=1024`），LB 突破至 `0.36717`。
- **`v17–v20`（反虚假提分 9 项门控 + 购物篮促销溢出特征）**：复盘 `v17` 因 Chronos-3 权重过集中（`46.5%`）导致“CV 降而 LB 反涨（`0.36745`）”的教训后，建立 9 项硬门控（含 `C3 <= 35%` 线性限额、`F4/S16` 双近端折非退化、`TEST_logm` 漂移报警）；随后提出 **零门控 `TimesFM-3.0` 残差学习**、**33 品类独立递归树（`pf_lgb_ar`）** 与 **20 维因果跨品类购物篮促销溢出特征（`features_basket_v20`）**，连续将 LB 推进至 `0.36706`（`v19`）与 `0.36679`（`v20`）。
- **`v21–v24`（`SCHOOL` 锁定、正交 `ResXGB` 与各向异性精确 L2 Meta-Ridge）**：通过 `v22/v23` 线上 A/B 证伪线性促销外推对测试期 `SCHOOL` 的过冲风险，永久锁定 `v20` `SCHOOL` 路由（`v23_32f` 破纪录 `0.36675`）；最终在 `v24_l2_aniso` 中加入 **6 种子非对称树 XGBoost 残差模型（`res_xgb_tfm3_basket_v24`，单模 `32f=0.37017` 全库第 1）**，升级 **各向异性精确 L2 Meta-Ridge（`alpha_main=2000, alpha_inter=30000, huber=0.0`）** 并保持超低权重条件数（`L2_w = 0.375`），一举创下历史最佳 **`0.36656`**！

### 完整版本演进对照表（`v0.1 → v24`）

| 阶段 / 版本 | 核心算法与工程增量 | 严格 CV (`F4_all33` / `All6o`) | Public LB | 相对上一最佳 | 状态 / 关键结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v0.1` | LightGBM 基础 17 特征（4 折滚动） | `0.39314` (4F) | `0.43277` | Baseline | 初始基线 |
| `v0.2` | 68 维经贸/发薪/原油/节假日特征 + `2015+` 对齐 | `0.39261` (4F) | `0.42244` | `-0.01033` | 领域先验显效 |
| `v0.3` | 108 维无断点日历滞后 + 闭店/地震清洗 | `0.38274` (4F) | `0.40496` | `-0.01748` | 滞后与异常清洗 |
| `v0.4` | 多步长 GPU 混合（Ridge+LGB+XGB+Cat+MLP） | `0.37880` (4F) | `0.40021` | `-0.00475` | 未修 `08-16` 促销 |
| `v0.6` | `CausalPanelEngine` + **修复 `2017-08-16` 促销异常** + PyTorch Hurdle | `0.38145` (4F) | `0.37144` | **`-0.02877`** | 最大单次跃迁 |
| `v0.7` | 3 种子 Bagging NN（全外生 `SeqGRU` + 21d `Spline`） | `0.38057` (4F) | `0.37065` | `-0.00079` | 神经套件方差下降 |
| `v0.8` | Dense-YoY 3s XGB + LOFO 去偏 SWA `HurdleNet` | `0.37995` (4F) | `0.37029` | `-0.00036` | 去偏 + 周年密集采样 |
| `v0.9` | `CausalPanelEngineV2` (169 维) + `v0.8` 50/50 融合 | `0.37889` (4F) | `0.37005` | `-0.00024` | 特征扩容 |
| `v10_c3` | `V3` (181 维) + `DLinear` + 分步长 Simplex + `SCHOOL` 分段 | `0.37590` (4F) | `0.36858` | `-0.00147` | 早期架构封顶 |
| `v11` | **不可变 6 折无泄漏框架** + 因果神经促销修补器 + 10 模 Simplex | `0.37525` / `0.37841` | `0.36815` | `-0.00043` | 彻底消除泄漏与手调 |
| `v12` | Stage-1 客流预测 + SWA 面板 NN + 4 桶 Direct GBDT + 分步长 Simplex | `0.37382` / `0.37737` | `0.36803` | `-0.00012` | 客流辅助监督生效 |
| `v13` | 原点精确因果分位数 + 8 桶 GBDT + 解耦 `32f` 条件 Ridge + Sierra 校准 | `0.37298` / `0.37639` | `0.36755` | `-0.00048` | 二阶条件 Stacking |
| `v14` | **4 大新范式**：Chronos-2/3 + TabM + Seq2Seq WaveNet + 递归 1 步 GBDT | `0.37272` / `0.37601` | `0.36725` | `-0.00030` | 多范式突破 |
| `v15b` | 零断崖 `--no-lead1` 双轴 Chronos + 离散计数 `CountHurdleNet` + `TabM-big` | `0.37191` / `0.37540` | `0.36734` | `+0.00009` | 消除 `h=16` 悬崖 |
| `v16` | **三机构 TSFM**（Chronos-3 1k + Google TimesFM-3.0 + TiRex）+ 活跃剪枝 Ridge | `0.37121` / `0.37479` | `0.36717` | `-0.00008` | 零样本基础模型新高 |
| `v17*` | *反面案例*：基于 Chronos-3 的残差堆叠（`C3` 族权重飙至 `46.5%`） | `0.37080` / `0.37423` | `0.36745` | `+0.00028` | **淘汰**→催生 9 项门控 |
| `v18` | `C3 <= 35%` 限额 + 零门控后 2016 `CatBoost-TimesFM3` 残差 | `0.37105` / `0.37462` | `0.36720` | — | 验证新门控有效 |
| `v19` | **33 品类独立递归树 `pf_lgb_ar`** + `TabM-TimesFM3` 残差 + 发薪微校准 | `0.37067` / `0.37433` | `0.36706` | `-0.00011` | 打破全局池化 |
| `v20` | **`features_basket_v20` 20 维购物篮溢出** + `Chronos-3-Large (ctx=1024)` | `0.37046` / `0.37421` | `0.36679` | `-0.00027` | 跨品类促销溢出大胜 |
| `v22*` | *反面案例*：线性 `onpromotion` `SCHOOL` 专项（测试期 Megamaxi 过冲） | `0.36972` / `0.37367` | `0.36769` | `+0.00090` | **淘汰**→永久锁 `SCHOOL` |
| `v23_32f` | 干净 6 种子 `res_cat_bag` + 3 种子 `pf_lgb` + **锁定 `v20` `SCHOOL`** | `0.37045` / `0.37419` | `0.36675` | `-0.00004` | 刷新纪录 |
| **`v24_l2_aniso`** | **6 种子 `res_xgb_tfm3_basket_v24` + 各向异性精确 L2 Meta-Ridge (`2k/30k`) + 零共线双胞胎 (`L2_w=0.375`)** | **`0.37013` / `0.37393`** | **`0.36656`** | **`-0.00019`** | **历史最佳冠军 (`#347/1370`) ★** |
| `v24_final` | 50% Raw-Main 3-Int L2(`d7`+8s `CountHurdle`) + 30% `a_3int` + 20% `l2_aniso` | `0.37008` / `0.37380` | `0.36673` | `+0.00017` | 历史第 3（证伪丢弃 `sparse/wknd` 与 `d7/d6` 并存） |

---

## 二、冠军方案 `v24_l2_aniso`（Public LB `0.36656`）算法体系详解

![v24 冠军多范式权重与 6 折对比](figures/12_v24_champion_architecture.png)

### 1. 端到端系统架构

```mermaid
flowchart TD
    A["官方 6 张原始表 (train/test/stores/oil/holidays/transactions)"] --> B["严格因果预处理层 (&lt; cutoff)"]
    B --> B1["promo_imputer_v11: 修复 2017-08-16 异常促销"]
    B --> B2["features_v12~v18: Stage-1 客流 / 滚动分位数 / 发薪时钟 / 促销跃迁"]
    B --> B3["features_basket_v20: 20 维跨品类购物篮促销溢出 (6-PCA + 5引流品类 + 4汇总)"]

    B1 & B2 & B3 --> C["五大正交基模型范式 (全 6 折严格嵌套 OOF + Test)"]
    C --> M1["范式 1: 零样本 TSFM<br/>Chronos-3-Large/Base(1k) + TiRex<br/>净权重 +26.8%"]
    C --> M2["范式 2: TimesFM-3.0 零门控残差树<br/>6s ResXGB-v24 + 6s ResCat-v21<br/>净权重 +21.7%"]
    C --> M3["范式 3: 33 品类独立递归树<br/>pf_lgb_ar_basket (20/21)<br/>净权重 +11.9%"]
    C --> M4["范式 4: 联合面板神经网络 / TabM<br/>HurdleNet / CountHurdle / AdaptiveCal / TabM<br/>净权重 +42.0%"]
    C --> M5["范式 5: 经典递归/Hurdle GBDT<br/>xgb_rec_v14 / lgb_rec_v14 / xgb_hur_v11<br/>净权重 -2.3% (低零偏锚点)"]

    M1 & M2 & M3 & M4 & M5 --> S1["Stage 1: C3 &lt;= 35% 线性约束全局 Simplex (32f 解耦, C3=27.3%)"]
    S1 --> S2["Stage 2: 严格嵌套活跃剪枝 + 各向异性精确 L2 条件 Meta-Ridge<br/>(alpha_main=2000, alpha_inter=30000, huber=0.0, 20 活跃模型, L2_w=0.375)"]
    S2 --> S3["Stage 3: 严格嵌套发薪时钟客流微校准 (gamma=0.2)"]
    S3 --> S4["Stage 4: 锁定非 TSFM SCHOOL Top-6 + Sierra 跨季校准 + 因果营业概率 + EB 封顶"]
    S4 --> OUT["make_submission.py: 40 模全量 SHA256 核验 → sub_v24_l2_aniso.csv (LB 0.36656)"]
```

### 2. 核心算法创新点拆解

1. **五大正交范式真正互补（无单一架构垄断）**：
   - **跨机构零样本基础模型（TSFM）**：`Chronos-3-Large (ctx=1024)` 捕获 2.8 年跨店长程周期并拿下最高单模等效权重（`+0.1795`）；`Chronos-3-Base (ctx=1024)`（`+0.1338`）与 xLSTM 架构的 `TiRex`（零值误差占比 `0.165` 全场最低）提供跨机构多样性，且通过 Stage-1 硬约束将 Amazon Chronos-3 家族总权重严格限制在 `27.35% <= 35%`。
   - **零门控 `TimesFM-3.0` 残差学习（Residual Hybrid）**：以 Google `TimesFM-3.0` 为零 Amazon 底座，在其后 2016 零中心化残差上训练非对称深度树 **`res_xgb_tfm3_basket_v24`**（`+0.1570`）与对称树 **`res_cat_tfm3_basket_bag_v21`**（`+0.0599`），乘以严格因果零门控 $(1 - \text{zr}_{91})$ 防止零销量区间残差漂移。
   - **联合面板神经网络（Joint-Panel Hurdle NNs）**：同时跨 54 店 × 33 品类共享表征的 `HurdleNet`、`CountHurdleNet`（离散 6 桶 + 连续尾部）、`AdaptiveCalNet` 与 `TabM-big`，合计贡献 `+42.0%` 稳健主体权重。
   - **33 品类独立多尺度递归树（`pf_lgb_ar_basket`）**：彻底打破全局池化中头部高频品类（`DAIRY`）与尾部间歇品类（`LINGERIE/HARDWARE`）的梯度冲突，以极低残差相关性（`corr32 = 0.9726`）贡献 `+11.9%` 净权重。
2. **20 维严格因果购物篮促销溢出特征（`src/features_basket_v20.py`）**：
   - 测试集已知所有 33 个品类的同步促销排期 `onpromotion`。我们在 `< cutoff` 营业门店日上拟合 6 维主成分（PCA/SVD）+ 5 大引流品类（生鲜/饮料/日杂/清洁/乳品）促销水平与 14 天因果增量 + 4 维门店汇总，量化“主品类大促带动全店客流外溢”的零售物理规律。
3. **各向异性精确 L2 条件 Meta-Ridge 与线性权重条件数控制（`src/ensemble_v20.py`）**：
   - Stage-2 在活跃模型子集上构造 5 组条件交互特征（预测步长 `h_norm`、是否促销 `is_promo`、是否稀疏 `is_sparse`、销量水平 `level_z`、是否周末 `is_weekend`），并对主项与二阶交互项施加**各向异性 L2 正则**（`alpha_main = 2000`、`alpha_inter = 30000`、`huber_delta = 0.0` 精确匹配 RMSLE 条件期望），使交互项权重范数从 `0.0393` 压降至 `0.0256`。
   - **关键线性代数诊断**：通过精确展开等效线性权重
     $$w_{\text{eff}, m} = \left(1 - \sum_{j} b_j\right) w_{1, m} + b_m, \quad \sum_{m} w_{\text{eff}, m} \equiv 1$$
     发现当两个相关性高达 `0.99998` 的同源模型（如 `res_cat_d7` 与 `res_cat_d6`）同时进入线性 Ridge 时，会诱发大幅正负对消爆炸（`+0.56 * d7 - 0.42 * d6`，使权重范数 `L2_w` 从 `0.375` 暴涨至 `0.71~0.83`）进而拖累线上泛化；`v24_l2_aniso` 通过保持无双胞胎洁净池将 `L2_w` 控制在 `0.375`、`max_w = 0.1795`，在真实测试期取得最佳泛化。
4. **严格隔离保护高方差开学品类 `SCHOOL AND OFFICE SUPPLIES`**：
   - 在 Stage 1–3 全程将该品类与其余 32 品类解耦，Stage 4 强制锁定经 6 折与线上 A/B 双重验证的非 TSFM `school_top6_simplex` + Sierra 跨季校准（`F4_SCH = 0.50097`），避免测试期 8 月底开学促销峰值的剧烈外推失真。

---

## 三、防泄漏工程与自动化验证体系

1. **不可变 6 折时间序列裁判（[src/cv_v11.py](src/cv_v11.py)）**：固定 `F1–F4`（近期连续 4 折）+ `S15/S16`（跨年 8 月季节折），所有验证折严格满足 `train_end + 1 == cutoff == val_start`。
2. **静态 AST 防泄漏扫描**：所有活跃特征与集成脚本均通过 `leakage_scan.py --timeseries --strict`（`0 HIGH, 0 WARN`），自动拦截负向 `shift`、`bfill`、居中滚动窗口与全量表拟合。
3. **双反事实零泄漏自测**：对 `t >= cutoff` 注入极端扰动值，断言截断点及目标窗口内特征差异严格为 `max_abs_diff == 0.0`。
4. **9 项硬门控与自动化回归测试（[autoresearch/judge_gate.py](autoresearch/judge_gate.py) / [tests/test_autoresearch_guards.py](tests/test_autoresearch_guards.py)）**：锁死 `v16` 基准指标复现、确认门控能够拦截 `v17` 过拟合回归，且每次提交均经 [src/make_submission.py](src/make_submission.py) 全量校验 40 个模型 `.npz` 的 SHA256 并落盘双哈希回执。

---

## 四、项目目录结构（整理后）

```text
store-sales/
├── README.md                              # 项目中文总说明、演进曲线与算法详解（本文件）
├── AGENTS.md                              # 自动化科研工作区规范与活跃代码白名单
├── requirements.txt                       # Python 依赖清单
├── src/                                   # 活跃可复现源码（详见 src/README.md）
│   ├── README.md                          # 中文源码架构导览与依赖说明
│   ├── cv_v11.py                          # 不可变 6 折验证裁判与统一产物规范
│   ├── promo_imputer_v11.py               # 因果神经网络促销异常修补器
│   ├── features_v12~v18.py                # 共享因果特征包（客流/分位数/发薪/促销跃迁）
│   ├── features_basket_v20.py             # 20 维因果跨品类购物篮促销溢出特征
│   ├── open_prob_v19.py                   # 严格因果门店营业概率估计
│   ├── train_chronos*.py / train_tsfm_v16.py        # 范式 1：三机构零样本 TSFM
│   ├── train_residual_xgb_tfm3_v24.py / *_cat_*.py  # 范式 2：TimesFM-3.0 零门控残差树
│   ├── train_pf_lgb_ar_v20.py                       # 范式 3：33 品类独立递归 LightGBM
│   ├── train_panel_nn_*.py / train_tabm_*.py        # 范式 4：联合面板神经网络 / TabM
│   ├── train_gbdt_*.py / train_hurdle2s_cat_v22.py  # 范式 5：经典滚动 / Hurdle GBDT
│   ├── ensemble_v20.py                    # 最终冠军 4 阶段多层 Stacking 主引擎
│   ├── make_submission.py                 # 唯一确定性 SHA256 校验推理与提交入口
│   ├── plot_final_summary.py              # 一键重绘 v0.1→v24 曲线与冠军拆解图
│   └── eda.py / shap_and_ablation.py      # 探索性分析与 TreeSHAP 经济弹性归因
├── autoresearch/                          # 自动化科研控制面
│   ├── judge_gate.py                      # 9 项硬门控评估脚本
│   ├── memory.md                          # 完整认知缓存（已证实胜招与证伪死胡同）
│   ├── program.md                         # 科研宪章与晋级标准
│   └── results.tsv                        # 全历史实验台账（v11–v24）
├── figures/                               # 12 张高清分析与总结图表
│   ├── 01~10_*.png                        # EDA、地震冲击、日历发薪、TreeSHAP 经济归因
│   ├── 11_v01_to_v24_score_curve.png      # v0.1→v24 全程 LB 下降曲线与 CV-LB 联动图
│   └── 12_v24_champion_architecture.png   # 冠军 v24_l2_aniso 多范式权重与 6 折对比图
├── notebooks/                             # 01–06 交互式 EDA 与可解释性分析 Notebook
├── reports/                               # 精简里程碑汇总 JSON、提交回执与 EDA/项目报告
├── tests/                                 # 防泄漏与不可变裁判回归测试套件
│   └── test_autoresearch_guards.py
├── archive/                               # 已归档零引用历史脚本与早期报告（详见 archive/README.md）
│   ├── legacy_src/                        # v0.1–v10 与淘汰实验脚本（34 个）
│   └── legacy_reports/                    # 早期汇总与冗余回执（37 个）
├── data/                                  # 原始官方 6 表与版本化缓存（.gitignore 忽略大文件）
└── submissions/                           # 本地提交 CSV（当前最佳：sub_v24_l2_aniso.csv）
```

---

## 五、快速复现指南（Quick Start）

项目在单张 **RTX 4060 Laptop GPU（8 GB 显存）** 上使用两个隔离 Conda 环境运行：
- `store-sales`：GBDT（XGBoost / LightGBM / CatBoost）、Stacking、绘图、单元测试与 Kaggle CLI；
- `bupt_dl`：PyTorch CUDA、面板神经网络、TabM 与零样本 TSFM（Chronos-3 / TimesFM-3.0 / TiRex）。

```bash
# 1. 运行防泄漏与不可变裁判全量单元测试（store-sales 环境）
conda activate store-sales
pytest tests/test_autoresearch_guards.py -v

# 2. 对核心特征与集成代码执行静态防泄漏扫描与反事实零泄漏自测
python -m src.features_basket_v20 --self-test
python -m src.open_prob_v19 --self-test

# 3. 确定性复现最佳冠军提交（校验 40 个模型 SHA256，生成 LB 0.36656 对应提交）
python -m src.make_submission \
    --manifest reports/ensemble_summary_v24_l2_aniso.json \
    --out submissions/sub_v24_l2_aniso.csv \
    --receipt reports/submission_receipt_v24_l2_aniso.json

# 4. 校验冠军 OOF 与提交产物是否通过全部 9 项硬门控
python autoresearch/judge_gate.py \
    --oof data/processed/v24/oof_ensemble_v24_l2_aniso.npy \
    --sub submissions/sub_v24_l2_aniso.csv \
    --manifest reports/ensemble_summary_v24_l2_aniso.json \
    --mode ensemble

# 5. 一键重新绘制本文档中的高清分数演进图与多范式架构拆解图
python -m src.plot_final_summary
```

> 完整的历史实验记录与复盘经验详见 [autoresearch/memory.md](autoresearch/memory.md) 与 [autoresearch/results.tsv](autoresearch/results.tsv)；冠军完整配置与双哈希回执见 [reports/ensemble_summary_v24_l2_aniso.json](reports/ensemble_summary_v24_l2_aniso.json) 与 [reports/submission_receipt_v24_l2_aniso.json](reports/submission_receipt_v24_l2_aniso.json)。
