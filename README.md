<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="Store Sales 时序预测：严格无泄漏因果特征工程与多范式 Stacking，Public LB 0.36656（#347 / 1,370）">
</p>

<p align="center">
  <a href="https://www.kaggle.com/competitions/store-sales-time-series-forecasting">Kaggle 赛题</a> ·
  <a href="https://www.kaggle.com/competitions/store-sales-time-series-forecasting/leaderboard">排行榜 (#347)</a> ·
  <a href="reports/project_report.pdf">实验报告 (PDF)</a> ·
  <a href="autoresearch/results.tsv">实验台账 (72 轮)</a> ·
  <a href="reports/ensemble_summary.json">冠军配置清单</a>
</p>

---

## 摘要

本仓库记录了 Kaggle **Store Sales - Time Series Forecasting** 竞赛（厄瓜多尔 Corporación Favorita 零售集团：54 家门店 × 33 个商品大类，共 1,782 条平行时间序列，预测未来 16 天销量）的严格无泄漏、消费级单卡（8 GB 显存）完整求解方案。仅使用官方提供的 6 张原始数据表，不引入外部数据，最终集成方案（`v24_l2_aniso`）将 Public LB RMSLE 从 **`0.43277`**（LightGBM 基线）降至 **`0.36656`**（**`-0.06621`**，排名 **`#347 / 1,370`**，37 次有效提交）。主要提升来自：`2017-08-16` 异常促销因果修补（`-0.02877`）、宏观油价与地震事件建模、双周发薪残差、20 维因果跨品类购物篮 PCA 溢出特征、多机构零样本时序基础模型，以及带共线条件数控制的各向异性精确 L2 嵌套 Stacking。

---

## 核心结果

| 指标维度 | 初始基线 | 最终方案（`v24_l2_aniso`） | 累计变化 |
| :--- | :---: | :---: | :---: |
| **Kaggle Public LB（RMSLE）** | `0.43277` | **`0.36656`**（`ref 60692860`） | **`-0.06621`** |
| **排行榜实时名次** | — | **`#347 / 1,370`**（前 **25.3%**） | — |
| **不可变 6 折 CV（`All6_open`）** | — | **`0.37393`**（`F4_all33 = 0.37013`） | — |
| **32 个非开学品类（`F4_32f`）** | — | **`0.36529`**（`F4 = 0.37241`，`S16 = 0.37389`） | — |
| **零值误差（`z_mse`）/ `L2_w`** | — | **`0.1878`** / **`0.3747`**（`C3 = 27.35% ≤ 35%`） | SHA256 双锁 |

<p align="center">
  <img src="figures/score_progression.png" width="100%" alt="从初始基线 0.43277 到最终方案 0.36656 的 Public LB 下降曲线及 6 折 CV 联动">
</p>

---

## 系统架构与方法

<p align="center">
  <img src="figures/system_architecture.png" width="100%" alt="Store Sales 端到端严格因果多范式预测与四阶段 Stacking 架构图">
</p>

### 1. 因果数据修复与特征工程

- **异常促销因果修补（[`src/promo_imputer.py`](src/promo_imputer.py)）**：测试集首日 `2017-08-16` 全连锁 `onpromotion` 均值异常突增至 `17.137`（正常同星期约 `9.0`）。不读取任何销量标签的神经网络排期预测器（严格基于 `< cutoff` 历史）将其重构为 `9.017`，同时完整保留 `2017-08-30` 的真实促销峰值（`12.060`），贡献全流程最大单次下降（`-0.02877`）。
- **地震冲击与石油价格（[`src/features.py`](src/features.py)）**：`2016-04-16` 7.8 级地震使震后 15 天日均销量激增 `+24.1%`（`421.8 → 523.3`，其中 `SCHOOL & OFFICE` 达 `2.99×`），故通过 `is_quake_acute` 标志与 `warm-open` 掩码隔离急性期冲击，并在残差树中采用后 2016 窗口避免污染分裂阈值。对于 WTI 原油价格，2013–2017 年油价由 `98.0` 跌至 `43.3–49.2`，而同期门店日均销量因扩张升至 `480.1`（呈伪负相关），因此 `build_causal_oil_features` 在因果前向填充（处理 `3.5%` 缺失）后改用平稳化的 `ma7`、`ma30`、`pct14` 与 `ratio_ma30` 相对动态特征。
- **跨品类购物篮溢出（[`src/features_basket.py`](src/features_basket.py)）**：严格在 `< cutoff` 营业门店日上拟合标准化协方差 PCA（前 6 主成分累计解释 **`57.61%`** 的 33 品类同步促销方差，最高非对角相关性 `GROCERY I ↔ BEVERAGES = 0.912`），拼接 5 大引流品类当日水平与 14 天因果增量及 4 维门店汇总，共 20 维（`-0.00027` LB）。
- **零膨胀与双周发薪（[`src/features_payday.py`](src/features_payday.py)）**：2017 年营业门店日零销量占比仍达 `15.09%`（`BOOKS 88.5%` vs `GROCERY I 0.0%`），据此采用 19 分位数期望积分、Hurdle/Count 面板网络、零门控 `(1 - zr_91)` 及门店 × 发薪距离 × 周末经验贝叶斯残差。

### 2. 五类正交模型与各向异性精确 L2 Stacking

40 个底层模型池（Stage-2 剪枝后 20 个活跃模型）通过严格嵌套 LOFO 在 [`src/ensemble.py`](src/ensemble.py) 中融合：

| 模型类别 | 代表模型 | 等效净权 | 互补作用 |
| :--- | :--- | :---: | :--- |
| 零样本 TSFM | `Chronos-3-Large/Base (ctx=1k)`、`TiRex` | `+26.8%` | 长周期趋势稳、零值误差最低 |
| 零门控残差树 | `TimesFM-3.0` + 6s `ResXGB` / `ResCat` | `+21.7%` | 非 Amazon 底座 + 非线性促销纠偏 |
| 独立品类递归树 | 33 棵 `PF-LGB-AR` | `+11.9%` | 消除高低频品类梯度冲突 |
| 联合面板 NN / TabM | `HurdleNet`、`CountHurdleNet`、`TabM (SWA)` | `+42.0%` | 跨店共享嵌入、无树叶外推封顶 |
| 经典滚动 GBDT | `XGB/LGB-Rec`、`XGB-Hurdle` | `-2.3%` | 细粒度去偏锚点 |

Stage 1 将 `SCHOOL AND OFFICE SUPPLIES` 解耦并硬性约束 `Chronos-3 <= 35%`（实测 `27.35%`）；Stage 2 针对残差 $r_i = \log(1+y_i) - p_{0,i}$ 求解各向异性精确 L2 岭回归（`α_main = 2000`，5 组条件交互 `α_inter = 30000`，`huber_delta = 0.0`），将等效线性权重范数稳定压在 **`L2_w = 0.3747`**：

$$w_{\text{eff}, m} = \left(1 - \sum_{j=1}^M b_j\right) w_{1, m} + b_m, \qquad \sum_{m=1}^M w_{\text{eff}, m} = 1$$

<p align="center">
  <img src="figures/champion_architecture.png" width="100%" alt="冠军方案 Top-16 活跃模型等效权重分布、五类范式占比与 6 折逐折对比">
</p>

---

## 自动化实验闭环

<p align="center">
  <img src="figures/autoresearch_loop.png" width="100%" alt="AI 辅助自动化实验闭环：认知缓存、假设实现、防泄漏冒烟门、9 项硬门控、Git 棘轮与人工复核">
</p>

自 `v11` 锁定不可变 6 折基准以来，[`autoresearch/results.tsv`](autoresearch/results.tsv) 完整记录了 **72 轮结构化实验**：**`1` baseline、`47` keep、`18` revert、`6` smoke_reject**（拦截率 **33.3%**）。每轮候选改动均需通过静态反泄漏扫描、`< cutoff` 反事实扰动自测（`max_abs_diff == 0.0`）以及 [`autoresearch/judge_gate.py`](autoresearch/judge_gate.py) 的 9 项门控检查。

三次关键线上证伪实验直接固化了最终约束：

- **`v17*`（`LB +0.00028`）**：均值 CV 下降掩盖了 `Chronos-3` 权重过集中（`46.5%`）→ 新增 `C3 ≤ 35%` 上限。
- **`v22*`（`LB +0.00090`）**：线性 `SCHOOL` 促销斜率在本地创下 `0.36972`，但在测试期极端促销处外推过冲 → 锁定保守的非 TSFM Top-6 旁路路由（`F4_SCH = 0.50097`）。
- **`v24_d7x5`（`LB +0.00011`）**：将相关性高达 `0.99998` 的 `depth=7` 与 `depth=6` `CatBoost` 残差同时输入 Ridge，触发 `+0.56 d7 - 0.42 d6` 正负对消（`L2_w: 0.375 → 0.829`）→ 启用等效权重范数监控。

---

## 快速复现

```bash
# 1. 运行防泄漏与不可变 6 折回归测试
pytest tests/test_autoresearch_guards.py -v

# 2. 运行核心因果特征反事实零泄漏自测（max_abs_diff == 0.0）
python -m src.features_basket --self-test
python -m src.open_prob --self-test

# 3. 确定性复现最终提交文件（校验 40 个底层模型 SHA256，输出 submissions/submission.csv）
python -m src.make_submission \
  --manifest reports/ensemble_summary.json \
  --out submissions/submission.csv \
  --receipt reports/submission_receipt.json

# 4. 重新编译 Typst 实验报告（需 Typst 0.15+）
typst compile reports/project_report.typ reports/project_report.pdf
```

全部早期探索脚本与 Notebook 均可从 Git 历史提交 `10a8d9e` 完整追溯。

---

## 合规说明与引用

本方案仅使用 Kaggle 官方提供的 6 张数据表，无外部数据与排行榜探测。

```bibtex
@misc{shen2026storesales,
  author = {Shen, Yue},
  title  = {Leak-Free Multi-Paradigm Forecasting and Anisotropic L2 Stacking for Store Sales},
  year   = {2026},
  url    = {https://github.com/YorickShen/kaggle-store-sales}
}
```
