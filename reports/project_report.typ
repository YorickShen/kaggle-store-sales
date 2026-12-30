// =============================================================================
// Kaggle Store Sales 零售销量时序预测实验报告（《模式识别与机器学习》课程大作业）
// 编译命令: typst compile reports/project_report.typ reports/project_report.pdf --root .
// =============================================================================

#set document(
  title: "Kaggle Store Sales 零售销量时序预测实验报告",
  author: "沈约",
  description: "模式识别与机器学习课程大作业：Store Sales 零售销量预测",
)

#set page(
  paper: "a4",
  margin: (top: 1.9cm, bottom: 1.9cm, left: 1.95cm, right: 1.95cm),
  header: none,
  footer: context {
    set text(font: ("Times New Roman", "SimSun"), size: 9.5pt, fill: luma(60))
    align(center)[第 #counter(page).display() 页 / 共 #counter(page).final().first() 页]
  },
)

#set text(
  font: ("Times New Roman", "SimSun"),
  size: 11pt,
  lang: "zh",
  region: "cn",
  fill: black,
)

// 全文统一行距与段间距
#set par(
  justify: true,
  leading: 0.78em,
  spacing: 0.78em,
  first-line-indent: (amount: 2em, all: true),
)

#show strong: set text(font: ("Times New Roman", "SimHei"), weight: "bold", fill: black)

#show heading: set text(font: ("Times New Roman", "SimHei"), weight: "bold", fill: black)
#show heading: set block(sticky: true)
#show heading.where(level: 1): set text(size: 13.5pt)
#show heading.where(level: 1): set block(above: 1.25em, below: 0.55em)
#show heading.where(level: 2): set text(size: 11.5pt)
#show heading.where(level: 2): set block(above: 0.95em, below: 0.42em)

#show raw.where(block: false): set text(font: ("Consolas", "SimSun"), size: 9.5pt, fill: black)

#show raw.where(block: true): it => block(
  width: 100%,
  fill: rgb("#F8F9FB"),
  stroke: 0.7pt + rgb("#D0D7DE"),
  radius: 2pt,
  inset: (x: 8pt, y: 6pt),
  breakable: false,
)[
  #set par(justify: false, first-line-indent: 0pt, leading: 0.56em)
  #set text(font: ("Consolas", "SimSun"), size: 8.2pt)
  #it
]

#show math.equation: set text(font: "New Computer Modern Math", size: 10.6pt, fill: black)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 0.65em, below: 0.65em)

#set list(indent: 1.5em, body-indent: 0.45em, spacing: 0.52em)

#show figure.where(kind: table): set figure(supplement: [表])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: image): set figure(supplement: [图])
#show figure.caption: set text(font: ("Times New Roman", "SimHei"), size: 9.8pt, fill: black)
#show figure.caption: set par(first-line-indent: 0pt, leading: 0.58em)
#show figure: set block(breakable: false, above: 0.65em, below: 0.72em)

// 统一学术三线表
#let three-line-table(
  columns: auto,
  align: center + horizon,
  font-size: 9.6pt,
  inset: (x: 4.5pt, y: 3.8pt),
  headers: (),
  rows: (),
  bold-rows: (),
) = {
  let body-cells = ()
  for (ri, r) in rows.enumerate() {
    let is-bold = bold-rows.contains(ri)
    for c in r {
      if is-bold {
        body-cells.push(strong(c))
      } else {
        body-cells.push(c)
      }
    }
  }
  set text(font: ("Times New Roman", "SimSun"), size: font-size, fill: black)
  set par(justify: false, first-line-indent: 0pt, leading: 0.56em)
  table(
    columns: columns,
    align: align,
    fill: none,
    stroke: none,
    inset: inset,
    table.hline(stroke: 1.5pt + black),
    table.header(
      ..headers.map(h => text(font: ("Times New Roman", "SimHei"), weight: "bold")[#h]),
    ),
    table.hline(stroke: 0.75pt + black),
    ..body-cells,
    table.hline(stroke: 1.5pt + black),
  )
}

#let table-note(body) = {
  v(-0.42em)
  align(left)[
    #set par(first-line-indent: 0pt, leading: 0.56em)
    #set text(font: ("Times New Roman", "SimSun"), size: 8.8pt, fill: luma(45))
    #body
  ]
  v(0.5em)
}

#let shot-box(path, width: 100%) = box(
  stroke: 0.65pt + rgb("#CBD5E1"),
  radius: 1.5pt,
  inset: 1.5pt,
)[#image(path, width: width)]

// =============================================================================
// 题头区（简洁居中 + GitHub / Kaggle 链接）
// =============================================================================
#align(center)[
  #v(0.15cm)
  #text(font: ("Times New Roman", "SimHei"), size: 18pt, weight: "bold", fill: black)[
    Kaggle Store Sales 零售销量时序预测实验报告
  ]
  #v(0.24cm)
  #text(font: ("Times New Roman", "SimSun"), size: 10.5pt, fill: black)[
    人工智能学院　　信息工程　　2024219101 班　　2024211818　　沈约
  ]
  #v(0.16cm)
  #set par(first-line-indent: 0pt, leading: 0.6em, spacing: 0.25em)
  #text(font: ("Times New Roman", "SimSun"), size: 9.6pt, fill: luma(40))[
    #box(baseline: 16%)[#image("../figures/github_mark.svg", height: 9.2pt)]
    #h(0.32em)
    #link("https://github.com/YorickShen/kaggle-store-sales")[#text(fill: rgb("#1D4ED8"))[https://github.com/YorickShen/kaggle-store-sales]]
  ]
  \
  #text(font: ("Times New Roman", "SimSun"), size: 9.6pt, fill: luma(40))[
    #box(baseline: 16%)[#image("../figures/kaggle_mark.svg", height: 9.2pt)]
    #h(0.32em)
    #link("https://www.kaggle.com/competitions/store-sales-time-series-forecasting")[#text(fill: rgb("#1D4ED8"))[https://www.kaggle.com/competitions/store-sales-time-series-forecasting]]
  ]
  #v(0.35cm)
]

// =============================================================================
// 一、竞赛背景与实验环境
// =============================================================================
= 一、竞赛背景与实验环境

== 1.1 竞赛背景

本项目为《模式识别与机器学习》课程大作业，选题为 Kaggle 时间序列预测竞赛 *Store Sales - Time Series Forecasting*。赛题由厄瓜多尔连锁零售商 *Corporación Favorita* 提供真实数据，覆盖全国 22 个城市、16 个省的 *54 家门店*与 *33 个商品大类*（如生鲜 `PRODUCE`、饮料 `BEVERAGES`、日杂 `GROCERY I`、家电 `HOME APPLIANCES` 与文具 `SCHOOL AND OFFICE SUPPLIES` 等），共 *1,782 条平行时间序列*。任务要求基于 2013-01-01 至 2017-08-15（1,688 天）的历史数据，预测未来 16 天（2017-08-16 至 2017-08-31）共 28,512 条门店—品类日度销量，对应零售补货排程与库存控制场景。

该数据集包含四类典型的经贸特征：

- *原油价格与宏观环境*：厄瓜多尔经济高度依赖原油出口且采用美元化货币制度。2013–2017 年 WTI 原油价格由 *\$110.62/桶* 跌至 *\$26.19/桶*，直接影响居民消费能力与门店营收走势。
- *双周发薪周期*：公共部门与多数企业集中在每月 15 日和月末发薪，带来规律性的现金流脉冲，并与周末效应叠加。
- *促销弹性与跨品类溢出*：已知的未来促销排期（`onpromotion`）不仅拉动本品类销量，还会通过进店客流带动其他关联品类的消费。
- *外生冲击与季节波动*：包含 2016 年 4 月 16 日马纳比省 7.8 级地震带来的囤货与停业变化、法定调休假期，以及高原区每年 8 月下旬开学季的文具销量尖峰。

评价指标 RMSLE 衡量的是相对误差而非绝对销量差，能够同时兼顾高销必需品的缺货风险与长尾低销品的滞销成本。

== 1.2 实验环境

实验仅使用官方提供的 6 张 CSV 数据表，不引入外部数据。最终方案 `v24_l2_aniso` 在 Kaggle 排行榜取得 *Public LB 0.36656*（账号 `YorickShen`，排名 *\#347 / 1,370*，*37 次有效提交*），较初始 LightGBM 基线（0.43277）下降 *0.06621*（相对降幅 15.30%）。具体配置见表 1。

#figure(
  kind: table,
  caption: [实验环境与核心配置],
  three-line-table(
    columns: (1.25fr, 1.9fr, 1.2fr, 1.85fr),
    align: (left + horizon, left + horizon, left + horizon, left + horizon),
    headers: ("配置项", "取值", "配置项", "取值"),
    rows: (
      ("计算平台", "RTX 4060 Laptop GPU（8 GB）", "评价指标", "RMSLE"),
      ("运行环境", "双 Conda：GBDT / PyTorch+TSFM", "建模空间", "log1p(sales)"),
      ("数据规模", "训练 1,688 天 / 测试 16 天", "验证方式", "6 折时间序列 CV"),
      ("源码规模", "10 个核心模块（无版本号）", "最终方案", "v24_l2_aniso（40 模池）"),
      ("基线成绩", "LightGBM 0.43277", "线上成绩", "0.36656（#347，37 次）"),
    ),
  ),
)

// =============================================================================
// 二、项目结构
// =============================================================================
= 二、项目结构

== 2.1 系统架构与目录

项目在迭代过程中曾保留多个带版本号的并行脚本（如 `ensemble_v11.py`–`v20.py`）。收尾阶段将历代融合代码合并至单一 `src/ensemble.py`，只保留复现冠军方案所需的 10 个核心源文件（早期脚本保留在 Git 历史提交 `10a8d9e` 中）。系统整体流程如图 1 所示。

#figure(
  kind: image,
  caption: [Store Sales 整体预测流程（v24_l2_aniso）],
  image("../figures/system_architecture.png", width: 100%),
)

整理后的仓库目录如下：

```text
store-sales/
├── src/                        # 10 个核心源文件
│   ├── cv.py                   # 面板加载与 6 折切分
│   ├── promo_imputer.py        # 异常促销检测与排期修补
│   ├── features.py             # Stage-1 客流预测、假期、发薪与原油特征
│   ├── features_payday.py      # 发薪距离×周末经验贝叶斯残差
│   ├── features_basket.py      # 20 维跨品类促销溢出特征（6 维 PCA）
│   ├── open_prob.py            # 因果开店概率估计
│   ├── ensemble.py             # 四阶段 Stacking 融合引擎
│   ├── make_submission.py      # 模型哈希校验与提交 CSV 生成
│   ├── plot_final_summary.py   # 分数曲线与权重分布绘图
│   └── __init__.py
├── tests/test_autoresearch_guards.py   # 反泄漏与门控回归测试
├── autoresearch/               # 门控脚本、实验指令、记忆账本与台账
├── figures/                    # 图表、排名截图与源码截图
├── reports/                    # 清单 JSON、回执与本报告 PDF
└── submissions/                # 提交结果 CSV
```

== 2.2 核心模块

表 2 列出了 10 个核心模块的大小、职责与防泄漏检查结果。项目将树模型（LightGBM/XGBoost/CatBoost）与深度学习/基础模型（PyTorch/Chronos/TimesFM/TiRex）拆分为两个独立的 Conda 环境，避免依赖冲突；所有底层 `.npz` 预测缓存及最终提交 CSV 均记录 SHA256 哈希，便于复现核验。

#figure(
  kind: table,
  caption: [核心模块职责与检查结果],
  three-line-table(
    columns: (1.62fr, 0.72fr, 2.48fr, 1.13fr),
    align: (left + horizon, right + horizon, left + horizon, center + horizon),
    font-size: 9.2pt,
    headers: ("模块路径", "大小", "主要职责", "泄漏检查"),
    rows: (
      ("src/cv.py", "18.7 KB", "构建 1,704×54×33 连续面板与 6 折切分", "首日原油 bfill"),
      ("src/promo_imputer.py", "13.6 KB", "检测并修补 2017-08-16 异常促销（不读销量）", "0 HIGH / 0 WARN"),
      ("src/features.py", "35.9 KB", "Stage-1 交易预测、地方假、调休与油价", "0 HIGH / 0 WARN"),
      ("src/features_payday.py", "12.8 KB", "发薪距离×周末经验贝叶斯客流残差", "0 HIGH / 0 WARN"),
      ("src/features_basket.py", "6.9 KB", "20 维促销溢出（6D PCA + 5 引流 + 4 汇总）", "自测 diff=0.0"),
      ("src/open_prob.py", "6.3 KB", "用历史营业时长估计停业/复工概率", "自测 diff=0.0"),
      ("src/ensemble.py", "72.8 KB", "限额 Simplex + 各向异性 L2 Ridge + 后处理", "嵌套 LOFO"),
      ("src/make_submission.py", "22.9 KB", "校验 40 模哈希并生成确定性 CSV", "SHA256 锁定"),
      ("src/plot_final_summary.py", "15.6 KB", "绘制分数曲线与权重图", "只读汇总"),
      ([`src/__init__.py`], "51 B", "包入口文件", "—"),
    ),
  ),
)

// =============================================================================
// 三、数据与特征工程
// =============================================================================
= 三、数据与特征工程

== 3.1 数据表与指标

官方提供的 6 张原始数据表说明如表 3 所示。

#figure(
  kind: table,
  caption: [官方 6 张原始数据表],
  three-line-table(
    columns: (1.48fr, 0.98fr, 3.34fr),
    align: (left + horizon, right + horizon, left + horizon),
    headers: ("文件名", "记录数", "字段内容与用途"),
    rows: (
      ("train.csv", "3,000,888", "2013-01-01 ~ 2017-08-15 门店—品类销量与促销"),
      ("test.csv", "28,512", "2017-08-16 ~ 2017-08-31 已知未来促销排期"),
      ("stores.csv", "54", "城市、省、门店类型（A–E）与聚类编号"),
      ("transactions.csv", "83,488", "历史门店日度交易笔数（训练客流预测器）"),
      ("oil.csv", "1,218", "WTI 原油价格（因果前向填充）"),
      ("holidays_events.csv", "350", "国家/地方假期、调休与地震事件"),
    ),
  ),
)

赛题指标 RMSLE 的定义如式 (1) 所示：

$ "RMSLE" = sqrt(frac(1, N) sum_(i=1)^N (log(1 + hat(y)_i) - log(1 + y_i))^2) $

令 $z_i = log(1 + y_i)$，则 RMSLE 等价于 $z$ 空间下的 RMSE，理论最优解为条件期望 $EE[log(1 + y_t) | cal(F)_(< t)]$。统计显示，全训练集零销量占比达 *31.30%*，2017 年营业门店日零销量占比仍达 *15.09%*。因此概率型模型应取期望积分而非中位数，二阶集成应使用 L2 损失以保持期望无偏。

== 3.2 数据异常观察

图 2 基于原始数据展示了三项关键现象：（a）测试首日 `2017-08-16` 全连锁 `onpromotion` 均值突增至 *17.137*（同星期历史均值约 9.0），而 2017-08-30 的峰值 *12.060* 符合历史周三规律；（b）2013–2017 年油价从高位回落与 2016-04-16 强震带来的外生冲击；（c）`SCHOOL AND OFFICE SUPPLIES` 在 2016 年 8–9 月由 *0.50* 飙升至 *57.85*（逾百倍），与日常品类 `GROCERY I` 截然不同。

进一步量化地震与石油价格两类宏观/外生因素，可以更清楚地理解后续算法设计：

- *2016-04-16 地震冲击（突发外生脉冲）*：统计 `train.csv` 可见，震前 31 天（`03-16 ~ 04-15`）全店日均销量为 *421.8*，震后 15 天（`04-16 ~ 04-30`）骤升至 *523.3（+24.1%）*，震后 30 天仍高达 *497.4（+17.9%）*。且品类分化明显，震后首周 `SCHOOL & OFFICE` 达震前 *2.99×*、`PLAYERS & ELECTRONICS` *2.07×*、`PERSONAL CARE` *1.97×*、`GROCERY I` *1.89×*，同时部分受灾门店短期停业。若直接把这段脉冲当作普通历史样本送入树模型或线性趋势外推，模型会把偶然的“囤货脉冲”误学成长期需求上涨或促销响应。因此，我们在 `src/cv.py` 与 `src/features.py` 中显式引入 `is_quake_acute` 事件标志吸收脉冲方差，验证评估用 `warm-open` 掩码剔除停业闭店日，并在后期的 `TimesFM-3.0` 零门控残差树（`ResXGB` / `ResCat`）中使用后 2016 窗口训练，从根源避开地震急性期离群值污染分裂阈值。
- *WTI 原油价格（宏观协变量与伪相关）*：2013–2017 年厄瓜多尔年均油价由 *98.0*（2013）和 *93.2*（2014）腰斩至 *48.7*（2015）、*43.3*（2016）与 *49.2*（2017），但同期门店年均日销量却受连锁扩张与促销加密驱动，从 *216.5* 持续增至 *480.1*；同时原始 `oil.csv`（1,218 行）还存在 *43 天缺失（3.5%）*。这意味着如果直接输入原始油价绝对水平，树模型很容易学出“低油价 = 高销量”的年份伪相关，反而损害外推能力。为此，`src/features.py` 中的 `build_causal_oil_features` 先做因果前向填充处理缺口，再构造 4 个平稳化的动态特征：标准化短期均线 `ma7`（`(ma7−65)/25`）、中期均线 `ma30`（`(ma30−65)/25`）、14 日变化率 `pct14`（裁剪到 `[-0.5, 0.5]`）以及偏离中期均线比值 `ratio_ma30 = s/ma30−1`。这样既能保留油价短期急跌对消费信心的压制信号，又避免了模型按年份死记绝对油价水平，再配合现代滑动窗口与长上下文 `Chronos-3 (ctx=1024)` 一起抑制历史分布漂移。

#figure(
  kind: image,
  caption: [（a）2017-08-16 促销异常修补；（b）WTI 原油波动与地震事件；（c）开学季文具销量脉冲],
  image("../figures/feature_engineering.png", width: 100%),
)

图 3 和图 4 进一步展示了周期规律、稀疏分化和跨品类促销相关性。从图 3 可以看到：每月 1–4 日（`dom=2` 峰值 `1.196×`）、15 日前后及月末 31 日（`1.067×`）存在明显双波脉冲；周末销量远高于周中（周日 `1.277×` vs 周四 `0.789×`，相差 `1.62×`）；2017 年营业日各品类零销量占比呈两极分化（`BOOKS` 达 `88.5%`，`GROCERY I`、`PRODUCE` 等为 `0.0%`）。图 4(a) 的红蓝共动矩阵清晰呈现了高促销刚需品类的同步促销簇（最高 `GROCERY I ↔ BEVERAGES = 0.912`），图 4(b) 显示前 6 个主成分即可累计解释 *57.61%* 的 33 品类促销方差。

#figure(
  kind: image,
  caption: [（a）2016–2017 双周发薪脉冲；（b）星期效应；（c）2017 年品类零销量占比分化],
  image("../figures/fe_payday_weekday.png", width: 100%),
)

#figure(
  kind: image,
  caption: [（a）Top-12 高促销品类共动矩阵（红蓝配色）；（b）促销 PCA 碎石图（前 6 主成分累计 57.61%）],
  image("../figures/fe_basket_correlation.png", width: 100%),
)

== 3.3 特征工程设计

所有特征严格以截断日 `cutoff` 为界，仅使用 `< cutoff` 历史销量与已知未来促销、日历协变量，汇总如表 4 所示。

#figure(
  kind: table,
  caption: [特征工程模块与作用],
  three-line-table(
    columns: (1.55fr, 1.38fr, 2.15fr, 0.92fr),
    align: (left + horizon, center + horizon, left + horizon, center + horizon),
    font-size: 9.2pt,
    headers: ("模块", "主要特征", "针对的问题", "主要影响"),
    rows: (
      ("promo_imputer.py", "门店/品类/星期嵌入\nMLP 排期预测", "修补 08-16 异常 17.137，\n保留 08-30 真实值 12.060", "LB −0.02877"),
      ("features.py", "Stage-1 交易预测、\n地方假/调休/油价", "填补未来客流缺失，\n刻画宏观与假期变化", "LB −0.01748\n(配合清洗)"),
      ("features_payday.py", "门店×发薪距离×周末\n经验贝叶斯残差", "刻画 15 日与月末\n现金流脉冲及周末共振", "改善 F4/S16"),
      ("features_basket.py", "6D PCA + 5 引流品\n+ 4 维门店汇总", "捕捉高促销引流品\n对其他品类的带动效应", "LB −0.00027"),
      ("open_prob.py", "连续营业时长与\n停业/复工风险率", "平滑冷启动门店与\n震后闭店预测", "减少闭店误报"),
    ),
  ),
)

针对 `2017-08-16` 的异常促销日，`promo_imputer.py` 不读取任何销量标签，仅利用 `< cutoff` 的历史排期统计训练神经网络 `SchedulePredictor`（图 5），将该日均值重构为 `9.017`，同时完整保留 `2017-08-30` 的正常峰值 `12.060`。

#figure(
  kind: image,
  caption: [`SchedulePredictor` 神经网络结构（`src/promo_imputer.py` 第 61–83 行）],
  shot-box("../figures/vscode_promo.png", width: 82%),
)

针对跨品类促销共动现象，`features_basket.py` 在 $t < "cutoff"$ 的营业门店日上对 33 维对数促销向量 $L_(t, s, f) = log(1 + P_(t, s, f))$ 拟合标准化协方差矩阵，取前 6 个特征向量 $V_6 in RR^(33 times 6)$ 并固定符号方向，再拼接 5 大引流品类（`PRODUCE`、`BEVERAGES`、`GROCERY I`、`CLEANING`、`DAIRY`）当日水平与 14 天因果增量及 4 维门店统计量，构成式 (2) 的 20 维溢出特征（核心 PCA 实现见图 6）：

$ bold(b)_(t, s) = [ Z_(t, s) V_6 , thin { L_(t, s, d), thin L_(t, s, d) - macron(L)_(< t, s, d)^(14) }_(d in cal(D)), thin mu_(t, s), thin "frac"_(t, s), thin Delta_(t, s)^(14), thin Delta_(t, s)^(1) ] $

#figure(
  kind: image,
  caption: [`compute_causal_basket_promos` 因果 PCA 实现（`src/features_basket.py` 第 61–103 行）],
  shot-box("../figures/vscode_basket.png", width: 84%),
)

== 3.4 特征到算法的映射

图 7 概括了本文如何由图 2–4 的数据观察直接确定特征与算法选型：

#figure(
  kind: image,
  caption: [数据与特征观察到算法设计的对应关系],
  image("../figures/fe_to_algo_map.png", width: 100%),
)

归纳起来，本赛题同时存在*周期强、零值多、品类耦合、非平稳*四个难点，单一模型难以兼顾：树模型擅长促销与跨品类交互，但在开学季容易封顶；零样本时序基础模型趋势外推稳健且零值误差低，但对细分促销不够敏感；面板神经网络共享跨店/品类嵌入且无外推截断。因此后续采用了多类异构模型组合与分级融合的思路。

// =============================================================================
// 四、验证与算法设计
// =============================================================================
= 四、验证与算法设计

== 4.1 交叉验证与门控

为兼顾近期趋势与跨年 8 月下旬同季节表现，`src/cv.py` 锁定了 6 折时间序列验证窗口（表 5），每一折都满足 `train_end + 1 == cutoff == val_start`。

#figure(
  kind: table,
  caption: [6 折交叉验证与测试窗口],
  three-line-table(
    columns: (0.85fr, 1.32fr, 1.9fr, 1.88fr),
    align: (center + horizon, center + horizon, center + horizon, left + horizon),
    headers: ("折名", "截断日 cutoff", "窗口日期（16 天）", "用途"),
    rows: (
      ("F1", "2017-06-13", "2017-06-13 ~ 2017-06-28", "近期滚动第 1 折"),
      ("F2", "2017-06-29", "2017-06-29 ~ 2017-07-14", "近期滚动第 2 折"),
      ("F3", "2017-07-15", "2017-07-15 ~ 2017-07-30", "近期滚动第 3 折"),
      ("F4", "2017-07-31", "2017-07-31 ~ 2017-08-15", "最贴近测试期的近端折"),
      ("S15", "2015-08-16", "2015-08-16 ~ 2015-08-31", "2015 同季节折"),
      ("S16", "2016-08-16", "2016-08-16 ~ 2016-08-31", "2016 同季节近端折"),
      ("TEST", "2017-08-16", "2017-08-16 ~ 2017-08-31", "官方测试期"),
    ),
    bold-rows: (6,),
  ),
)

为防止中期出现的“均值 CV 变好但线上变差”现象，实验用 9 项门控约束候选版本晋级（表 6），包含双近端折（`F4 / S16`）、开学季切片、`Chronos-3` 权重上限以及等效权重范数监控。

#figure(
  kind: table,
  caption: [9 项晋级门控条件与冠军实测值],
  three-line-table(
    columns: (0.6fr, 1.55fr, 2.35fr, 1.45fr),
    align: (center + horizon, left + horizon, left + horizon, center + horizon),
    font-size: 9.2pt,
    headers: ("编号", "指标", "通过条件", "冠军实测"),
    rows: (
      ("G1", "F4_all33", "优于当前锚点", "0.37013"),
      ("G2", "F4_32f", "32 个非开学品类同步下降", "0.36529"),
      ("G3", "All6_open", "6 折营业日均值改善", "0.37393"),
      ("G4", "F4 / S16", "双近端折不退化", "0.37241 / 0.37389"),
      ("G5", "F4_SCH", "SCHOOL 误差不恶化", "0.50097"),
      ("G6", "z_mse", "零销量误差保持低位", "0.18783"),
      ("G7", "C3 占比", "Chronos-3 家族 S1 总权 ≤ 35%", "27.35%"),
      ("G8", "TEST_logm", "测试对数均值无明显漂移", "3.59636"),
      ("G9", "L2_w / max_w", "监控权重范数与单模集中度", "0.3747 / 0.1795"),
    ),
  ),
)

== 4.2 多模型设计

最终的 40 个底层模型池覆盖了五类互补模型（表 7）。

#figure(
  kind: table,
  caption: [五类建模范式与互补作用],
  three-line-table(
    columns: (1.48fr, 2.02fr, 0.78fr, 1.72fr),
    align: (left + horizon, left + horizon, center + horizon, left + horizon),
    font-size: 9.2pt,
    headers: ("模型类别", "代表模型", "净权重", "主要作用"),
    rows: (
      ("1. 零样本 TSFM", "Chronos-3-L/B (ctx=1k)、Chronos-2、TiRex", "+26.8%", "长周期趋势稳、零值误差低"),
      ("2. 零门控残差树", "TimesFM-3.0 + 6s ResXGB / ResCat", "+21.7%", "非 Amazon 底座 + 非线性纠偏"),
      ("3. 独立品类树", "33 棵 PF-LGB-AR (v20/v21)", "+11.9%", "避免高低频品类梯度冲突"),
      ("4. 面板 NN / TabM", "HurdleNet、CountHurdle、TabM (SWA)", "+42.0%", "跨店共享嵌入、无外推封顶"),
      ("5. 经典 GBDT", "XGB/LGB-Rec、XGB-Hurdle", "-2.3%", "细粒度去偏锚点"),
    ),
  ),
)

其中两点改动对降分最直接：（1）*19 分位数期望积分*：在零销量比例较高的品类上，直接取中位数容易塌缩到 0；在 0.05–0.95 的 19 个分位点上对 $log(1 + q_k)$ 求平均，更贴近 RMSLE 对应的条件期望；（2）*零门控多起点残差树*：`res_xgb_tfm3_basket_v24` 在 Google `TimesFM-3.0` 预测上拟合残差 $r = z - hat(z)_("TFM3")$，使用近 3 个历史起点 LOO 早停均值避免单起点过拟合，并乘以 $(1 - "zr"_(91))$ 抑制零销量区间漂移。该单模在 32 个非开学品类上取得全场最好成绩（`F4_32f = 0.37017`）。

== 4.3 Stacking 融合

冠军方案 `v24_l2_aniso` 在 `src/ensemble.py` 中按嵌套外折（LOFO）执行四阶段融合，整体机制如图 8 所示。

#figure(
  kind: image,
  caption: [四阶段 Stacking 融合与 SCHOOL 旁路隔离机制],
  image("../figures/stacking_mechanism.png", width: 100%),
)

- *S1 限额 Simplex*：排除 `SCHOOL`，在其余 32 个品类上求解非负权重 $w_1 in Delta^(M-1)$，约束 #box[$sum_(m in cal(C)_3) w_(1, m) <= 0.35$]（实测 0.2735），得到基准融合 #box[$p_0 = sum_(m=1)^M w_(1, m) hat(y)_m$]。
- *S2 各向异性 L2 Ridge*：每折训练集内筛出 20 个活跃模型（`sel_reg=0.0015`，`min_weight=0.002`，保留 `TiRex`），以主差值项 $hat(y)_m - p_0$ 及 5 组条件交互特征（步长、促销、稀疏标志、销量水平、周末标志）组成设计矩阵 $X$，求解式 (3)（核心求解代码见图 9）：

$ hat(beta) = arg min_(beta) sum_(i in cal(T)_("tr")) (r_i - X_i^top beta)^2 + alpha_("main") norm(beta_("main"))_2^2 + alpha_("inter") norm(beta_("inter"))_2^2 $

其中 $r_i = log(1 + y_i) - p_(0, i)$，主项惩罚 $alpha_("main") = 2000$，交互项惩罚 $alpha_("inter") = 30000$。更强的交互项正则将交互权重范数从 0.0393 压到 0.0256。忽略交互项时，融合权重可等效展开为式 (4)，方便检查模型共线对消：

$ w_("eff", m) = (1 - sum_(j=1)^M b_j) w_(1, m) + b_m, quad sum_(m=1)^M w_("eff", m) = 1 $

#figure(
  kind: image,
  caption: [`_solve_aniso_huber_ridge` 求解器实现（`src/ensemble.py` 第 530–563 行）],
  shot-box("../figures/vscode_ensemble.png", width: 84%),
)

- *S3 发薪微校准*：嵌套拟合 `payday_tx_cal`（`gamma=0.2`，`beta=+0.1818`），仅在发薪窗口做轻量客流修正。
- *S4 隔离与后处理*：`SCHOOL` 固定走非 TSFM 的 Top-6 组合并叠加 Sierra 跨季校准（`F4_SCH=0.50097`）；最后结合因果开店概率与 `HOME APPLIANCES` 的经验贝叶斯封顶（`alpha=5.0`，`thresh=1.0`）。

// =============================================================================
// 五、自动化实验流程
// =============================================================================
= 五、自动化实验流程

== 5.1 实验闭环

后期迭代引入了 AI 辅助的自动化实验流程（图 10）。核心做法不是让模型盲目试参，而是把“提假设、写代码”交给 AI，用固定的评估脚本、防泄漏扫描和人工提交审批来保证结果可靠：

#figure(
  kind: image,
  caption: [AI 辅助自动化实验闭环与人工复核流程],
  image("../figures/autoresearch_loop.png", width: 100%),
)

+ *`program.md` 任务约束*：每轮实验前写明当前基准分、残差诊断结果（如 `SCHOOL` 长期未更新、`y <= 10` 占总 MSE 60%）以及优先方向，避免无目的搜索。
+ *`memory.md` 记忆账本*：记录已验证有效方案、已晋级单模和已证伪的失败尝试，避免长对话后重复踩坑。
+ *固定裁判与防泄漏检查*：AI 不能修改 `src/cv.py` 和评估指标；新脚本必须先通过静态扫描（拦截负向 `shift`、`bfill`、居中滚动）和 `< cutoff` 扰动自测，再进入 `judge_gate.py`。
+ *冒烟剪枝与 Git 棘轮*：全折训练前先跑 `F4` 快速验证，不达标立即停止；每轮结果写入 `results.tsv` 并记录 `git_sha`，通过门控才保留，失败直接回滚。
+ *人工复核提交*：所有线上提交都由人工确认；`v17*`、`v22*` 和 `v24_d7x5` 的本地/线上背离正是通过人工复盘发现并补充进门控规则的。

== 5.2 实验记录统计

自 `v11` 建立 6 折统一评估以来，`autoresearch/results.tsv` 共记录 *72 轮实验*（表 8），超过三成（24/72）被冒烟门、门控或线上结果拦截回滚。

#figure(
  kind: table,
  caption: [72 轮实验状态统计],
  three-line-table(
    columns: (1.5fr, 0.72fr, 0.72fr, 3.0fr),
    align: (left + horizon, center + horizon, center + horizon, left + horizon),
    font-size: 9.2pt,
    headers: ("状态", "轮数", "占比", "代表性实验"),
    rows: (
      ("baseline（基准）", "1", "1.4%", "v11_champ：6 折无泄漏基准与神经排期修补"),
      ("keep（保留晋级）", "47", "65.3%", "v12–v16、v18–v20、ResXGB、v24_l2_aniso"),
      ("revert（回滚）", "18", "25.0%", "v17* 过集中、v22* 线性外推、v24_d7x5 共线"),
      ("smoke_reject（冒烟拒绝）", "6", "8.3%", "v16_axial_smoke（F4=0.39601 > 0.378）"),
      ("合计", "72", "100%", "均绑定 git_sha 与 parent_id"),
    ),
    bold-rows: (4,),
  ),
)

// =============================================================================
// 六、迭代改进过程
// =============================================================================
= 六、迭代改进过程

== 6.1 降分过程

图 11 拆解了从 `v0.1`（0.43277）到 `v24`（0.36656）累计降分 *−0.06621* 的主要贡献来源。

#figure(
  kind: image,
  caption: [（a）全周期 Public LB 降分瀑布；（b）后半程正负消融对比（×10⁻⁴ RMSLE）],
  image("../figures/improvement_waterfall.png", width: 100%),
)

整个过程大致分为三个阶段：

- *第一阶段（v0.1 → v0.6，−0.06133，占总提升 92.6%）*：主要靠数据清洗和异常修复。`v0.2` 加入油价和发薪特征（−0.01033）；`v0.3` 清洗地震与闭店异常并补充滞后特征（−0.01748）；`v0.4` 引入多步混合（−0.00475）；`v0.6` 修复 `2017-08-16` 促销异常并引入 Hurdle 模型，取得最大单次下降（*−0.02877*）。
- *第二阶段（v0.7 → v10_c3，−0.00286）*：引入 3 种子 Bagging `SeqGRU+Spline`、`Dense-YoY XGB`、SWA 面板网络及 181 维 V3 特征，成绩突破 `0.370`。
- *第三阶段（v11 → v24，−0.00202）*：重建严格 6 折框架后，依次加入 Stage-1 客流预测、8 桶 GBDT、三机构 TSFM、`C3 ≤ 35%` 限额、33 品类独立树、20 维购物篮溢出特征（−0.00027），最后在 `v24` 加入 6 种子 `ResXGB` 和各向异性 L2 正则（−0.00023），达到 *0.36656*。

== 6.2 版本记录

代表性里程碑的本地 CV 与线上 Public LB 记录见表 9。

#block(breakable: false)[
  #figure(
    kind: table,
    caption: [关键版本 CV 与 Public LB 记录],
    three-line-table(
      columns: (0.95fr, 2.55fr, 0.96fr, 0.96fr, 0.92fr),
      align: (left + horizon, left + horizon, center + horizon, center + horizon, center + horizon),
      font-size: 9.0pt,
      inset: (x: 3.8pt, y: 2.8pt),
      headers: ("版本", "主要改动", "F4_all33", "All6_open", "Public LB"),
      rows: (
        ("v0.1", "LightGBM 17 特征基线", "0.39314*", "—", "0.43277"),
        ("v0.2", "68 维油价与发薪特征", "0.39261*", "—", "0.42244"),
        ("v0.3", "108 维滞后 + 闭店地震清洗", "0.38274*", "—", "0.40496"),
        ("v0.4", "多步混合（未修 08-16 促销）", "0.37880*", "—", "0.40021"),
        ("v0.6", "修复 08-16 促销异常 + Hurdle", "0.38145*", "—", "0.37144"),
        ("v0.7", "3 种子 Bagging NN", "0.38057*", "—", "0.37065"),
        ("v0.8", "Dense-YoY XGB + SWA 网络", "0.37995*", "—", "0.37029"),
        ("v10_c3", "181 维特征 + 分层 Simplex", "0.37590*", "—", "0.36858"),
        ("v11", "6 折无泄漏基准 + 神经修补", "0.37525", "0.37841", "0.36815"),
        ("v12", "Stage-1 客流 + 4 桶 GBDT", "0.37382", "0.37737", "0.36803"),
        ("v13", "滚动分位数 + 8 桶 + 条件 Ridge", "0.37298", "0.37639", "0.36755"),
        ("v14", "Chronos-2/3 + TabM + WaveNet", "0.37272", "0.37601", "0.36725"),
        ("v15b", "去断崖 Chronos + CountHurdle", "0.37191", "0.37540", "0.36734"),
        ("v16", "三机构 TSFM (1k) + 剪枝 Ridge", "0.37121", "0.37479", "0.36717"),
        ("v17*", "反例：C3 残差过集中（46.5%）", "0.37080", "0.37423", "0.36745"),
        ("v18", "C3≤35% + 零门控 Cat 残差", "0.37105", "0.37462", "0.36720"),
        ("v19", "33 品类独立树 + 发薪校准", "0.37067", "0.37433", "0.36706"),
        ("v20", "20D 溢出特征 + C3-Large (1k)", "0.37046", "0.37421", "0.36679"),
        ("v22*", "反例：线性 SCHOOL 外推过冲", "0.36972", "0.37367", "0.36769"),
        ("v23_32f", "6s CatBag + 3s PF-LGB + 锁 SCHOOL", "0.37045", "0.37419", "0.36675"),
        ("v24", "6s ResXGB + 各向异性 L2", "0.37013", "0.37393", "0.36656"),
      ),
      bold-rows: (20,),
    ),
  )
  #table-note[注：标注 `*` 的 `v0.1–v10_c3` 为早期 4 折滚动口径，`v11` 起统一切换为 6 折无泄漏口径；`v17*` 与 `v22*` 为线上证伪回退案例。]
]

== 6.3 失败实验分析

+ *`v17*`（单模型过集中，LB +0.00028）*：加入 `Chronos-3` 残差后均值 CV 下降，但该家族权重涨到 46.5%，测试期波动放大。随后加上 `C3 ≤ 35%` 上限约束。
+ *`v22*`（开学季外推过冲，LB +0.00090）*：对 `SCHOOL` 加入线性促销斜率后本地 `F4_all33` 降到 0.36972，但测试期遇到高促销值发生外推过冲。即使做 `p_cap=12` 截断仍比 `v20` 差，因此锁回稳健的 Top-6 非 TSFM 组合。
+ *`v24_d7x5`（共线对消，LB +0.00011）*：新训 `depth=7` CatBoost 残差虽是单模历史第一，但与旧 `depth=6` 相关性高达 *0.99998*。同时输入线性 Ridge 后出现 $+0.56 d_7 - 0.42 d_6$ 的正负对消，`L2_w` 从 `0.375` 升至 `0.829`，导致线上退化。

// =============================================================================
// 七、实验结果与排名
// =============================================================================
= 七、实验结果与排名

== 7.1 排行榜与曲线

图 12 为 Kaggle 排行榜截图。账号 *`YorickShen`* 最终得分 *0.36656*，排名 *\#347*，共 *37 次有效提交*。

#figure(
  kind: image,
  caption: [Kaggle Store Sales 排行榜截图（YorickShen，#347，0.36656，37 次提交）],
  shot-box("../figures/kaggle_leaderboard.png", width: 82%),
)

图 13 和图 14 分别展示了全周期下降曲线以及冠军方案的等效权重分布和 6 折逐折对比。

#figure(
  kind: image,
  caption: [（a）v0.1 至 v24 Public LB 曲线；（b）v11 至 v24 六折 CV 与 LB 联动],
  image("../figures/score_progression.png", width: 94%),
)

#figure(
  kind: image,
  caption: [v24_l2_aniso 等效权重（Top 16）、五类模型占比与 6 折对比],
  image("../figures/champion_architecture.png", width: 94%),
)

== 7.2 权重明细与消融

全部 20 个 Stage-2 活跃模型的等效权重见表 10（总和为 1.0000，`L2_w=0.3747`，负权绝对值和仅 0.1280）。

#figure(
  kind: table,
  caption: [v24_l2_aniso 活跃模型等效权重明细],
  three-line-table(
    columns: (2.6fr, 0.8fr, 0.85fr, 0.9fr),
    align: (left + horizon, right + horizon, right + horizon, right + horizon),
    font-size: 9.0pt,
    inset: (x: 4.5pt, y: 2.5pt),
    headers: ("模型名称", "S1 权重", "S2 系数 b", "等效权重 W_EFF"),
    rows: (
      ("tsfm_chronos3_large_ctx1k_v20", "0.1090", "+0.5142", "+0.1795"),
      ("nn_hurdle_matched_v13", "0.0000", "+0.1656", "+0.1656"),
      ("res_xgb_tfm3_basket_v24", "0.0000", "+0.1570", "+0.1570"),
      ("tsfm_chronos3_base_ctx1k_v16", "0.1645", "+0.6392", "+0.1338"),
      ("pf_lgb_ar_basket_v20", "0.0449", "+0.2439", "+0.1059"),
      ("nn_adaptive_cal_v12", "0.0446", "+0.2223", "+0.0853"),
      ("nn_count_hurdle_v15", "0.0721", "+0.2965", "+0.0752"),
      ("res_cat_tfm3_basket_bag_v21", "0.1432", "+0.4997", "+0.0599"),
      ("nn_tabm_big_v15", "0.0000", "+0.0550", "+0.0550"),
      ("nn_hurdle_store_v12", "0.0780", "+0.2703", "+0.0307"),
      ("nn_hurdle_matched_v15", "0.0000", "+0.0217", "+0.0217"),
      ("nn_hurdle_store_v13", "0.0952", "+0.3141", "+0.0215"),
      ("gbdt_lgb_recursive_v14", "0.0000", "+0.0181", "+0.0181"),
      ("pf_lgb_ar_basket_3seed_v21", "0.0000", "+0.0129", "+0.0129"),
      ("gbdt_xgb_recursive_v14", "0.0655", "+0.2042", "+0.0032"),
      ("nn_count_hurdle_basket_v21", "0.0331", "+0.1042", "+0.0025"),
      ("nn_panel_factor_v11", "0.0682", "+0.2021", "-0.0075"),
      ("nn_hurdle_matched_v11", "0.0672", "+0.1758", "-0.0307"),
      ("gbdt_xgb_hurdle_v11", "0.0146", "+0.0003", "-0.0445"),
      ("tsfm_tirex_v16", "0.0000", "-0.0453", "-0.0453"),
    ),
    bold-rows: (0, 1, 2, 3),
  ),
)

末轮受控线上 A/B 消融结果如表 11 所示，验证了精确 L2 损失、完整 5 组交互和剔除共线 `d7/d6` 重复模型的必要性。

#block(breakable: false)[
  #figure(
    kind: table,
    caption: [末轮线上 A/B 消融实验],
    three-line-table(
      columns: (1.55fr, 0.85fr, 0.85fr, 0.78fr, 0.78fr, 0.92fr),
      align: (left + horizon, center + horizon, center + horizon, center + horizon, center + horizon, center + horizon),
      headers: ("提交版本", "F4_32f", "All6_open", "z_mse", "L2_w", "Public LB"),
      rows: (
        ("v20_champ", "0.36563", "0.37421", "0.1882", "0.393", "0.36679"),
        ("v23_32f", "0.36562", "0.37419", "0.1881", "0.393", "0.36675"),
        ("v23_sat", "0.36562", "0.37379", "0.1884", "—", "0.36693"),
        ("v24_l2_aniso", "0.36529", "0.37393", "0.1878", "0.375", "0.36656"),
        ("v24_d7x5_gnn_h1", "0.36499", "0.37375", "0.1881", "0.829", "0.36667"),
        ("v24_final", "0.36523", "0.37380", "0.1876", "0.472", "0.36673"),
      ),
      bold-rows: (3,),
    ),
  )
  #table-note[注：`v23_sat` 为饱和截断 `SCHOOL` 方案；`v24_d7x5_gnn_h1` 混入共线 `d7/d6`、图网络与 `Huber(1.0)`；`v24_final` 删去稀疏/周末交互。]
]

== 7.3 结果核验与复现

表 12 汇总了最终预测文件 `submission.csv` 的分布统计与 6 折指标。

#block(breakable: false)[
  #figure(
    kind: table,
    caption: [最终预测结果核验],
    three-line-table(
      columns: (1.48fr, 1.58fr, 1.48fr, 1.36fr),
      align: (left + horizon, right + horizon, left + horizon, right + horizon),
      headers: ("OOF 指标", "实测值", "测试集统计", "实测值"),
      rows: (
        ("F4_all33 / F4_32f", "0.37013 / 0.36529", "行数 / 缺失 / 负值", "28,512 / 0 / 0"),
        ("All6_open / Seas_open", "0.37393 / 0.38183", "销量均值 test_mean", "440.9326"),
        ("F1 / F2", "0.37055 / 0.36042", "对数均值 log1p_mean", "3.59636"),
        ("F3 / F4", "0.37694 / 0.37241", "近零占比 (< 0.1)", "9.7%"),
        ("S15 / S16", "0.38966 / 0.37389", "Sierra Top-7 均值", "449.45"),
        ("H 1-3 / 4-8 / 9-16", "0.3548 / 0.3673 / 0.3775", "08-16 / 08-30 / 08-31", "445.7 / 432.5 / 408.1"),
      ),
    ),
  )
  #table-note[注：CSV 双哈希为 `688ab69d7de48a25f102880221b84474d4837000a25ccdf3e7c6060cd8af9d5b`。误差最高品类为 `LINGERIE`（0.6109）、`GROCERY II`（0.5638）、`CELEBRATION`（0.5274）。]
]

复现命令如下：

```bash
pytest tests/test_autoresearch_guards.py -v
python -m src.features_basket --self-test
python -m src.open_prob --self-test
python -m src.make_submission --manifest reports/ensemble_summary.json \
  --out submissions/submission.csv --receipt reports/submission_receipt.json
```

// =============================================================================
// 八、总结
// =============================================================================
= 八、总结

这次大作业把《模式识别与机器学习》课上学到的几块核心内容真正串起来用了一遍，和做课后习题相比感受很不一样：

- *损失函数与概率建模*：课上推导最小均方误差风险时，最优估计是条件期望。落到本赛题，RMSLE 变换到 `log1p` 空间后就是均方误差，面对大量零销量商品时，中位数会偏向 0，所以零样本模型要改用 19 分位数求期望，二阶融合也要坚持 L2 损失而不是盲目换成 Huber。
- *降维与特征提取（PCA）*：课本里讲协方差矩阵特征分解提取主成分，这次用在 33 个商品品类的同步促销矩阵上，前 6 个主成分就能覆盖 57.6% 的变化。而且在时序场景里，均值、标准差和特征向量都只能在 `cutoff` 之前拟合，不能图方便对整张表做标准化。
- *正则化、共线性与偏差—方差权衡*：最让我印象深的是 `v24_d7x5` 的实验。`depth=7` 的 CatBoost 单模分数最好，但和 `depth=6` 版本相关性高达 0.99998，一起塞进线性 Ridge 后系数发生一正一负抵消，权重范数直接翻倍，线上反而变差。这正好印证了课上讲的多重共线性会放大方差，也说明各向异性 L2 正则（对高维交互项加大惩罚）确实能压住过拟合。
- *集成学习（Bagging 与 Stacking）*：降低集成误差不仅要单模强，更要模型之间相关性低。把树模型、神经网络、零样本时序基础模型和独立品类模型放在一起，再限制单一底座（`Chronos-3`）的占比，线上表现才稳定下来。
- *交叉验证与工程习惯*：前期 `2017-08-16` 促销异常一次就带来了 0.02877 的提升，说明看清数据比调参更重要；后期通过固定的 6 折切分、防泄漏测试和实验记录表，每次改动都有据可查，也更容易发现“本地降了但线上涨了”的问题。

目前误差最大的品类仍集中在 `LINGERIE`、`GROCERY II` 等波动大或零值多的长尾类别上。如果后续还能补充更多外部信息（例如天气、价格变动和商品级库存），这类品类的预测应该还有进一步改进的空间。
