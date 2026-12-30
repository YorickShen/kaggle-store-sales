# Store Sales 自动化实验指令（`program.md`）

## 1. 当前锚点与残差诊断

- **最终线上冠军（`v24_l2_aniso`）**：`F4_all33 = 0.37013`、`F4_32f = 0.36529`、`All6o = 0.37393`、`F4 = 0.37241`、`S16 = 0.37389`、`z_mse = 0.18783`、`C3_w = 27.35%`、`L2_w = 0.3747`、`TEST_logm = 3.59636`，**Public LB `0.36656`**（Ref `60692860`，排名 `#347 / 1,370`）。
- **核心误差结构诊断**：
  1. 泊松散粒噪声不可约下限约 `0.25315`（占总 MSE `46.7%`）；
  2. 误差最高的 3 个尾部品类为 `LINGERIE`（`0.6109`）、`GROCERY II`（`0.5638`）与 `CELEBRATION`（`0.5274`）；
  3. 营业日零销量及小值样本（`y <= 10`）贡献了超过 `60%` 的整体平方误差；
  4. `SCHOOL AND OFFICE SUPPLIES` 在高原区开学季波动剧烈，任何线性促销外推都极易在测试期产生过冲，需保持与其余 32 品类的严格解耦隔离。

## 2. 9 项硬门控与反泄漏约束

所有新增脚本必须通过 `leakage_scan.py --timeseries --strict` 静态扫描与 `< cutoff` 反事实扰动自测（`max_abs_diff == 0.0`），严禁修改 `src/cv.py` 中的 6 折切分与评价指标：

- `F4_all33`、`F4_32f`、`All6_open` 同步优于锚点；
- 双近端折 `F4` 与 `S16` 不得显著退化；
- `F4_SCH <= 0.50147` 且 `z_mse` 不恶化；
- 单一底座 `Chronos-3` 家族在 Stage 1 的总权重不超过 `35%`；
- 监控 `TEST_logm` 漂移与 Stage-2 等效线性权重范数 `L2_w`，拦截共线对消过拟合。

## 3. 实验执行纪律

1. 昂贵全折训练前必须先跑 `F4` 快速冒烟测试（Smoke Gate），不达标立即终止（`smoke_reject`）。
2. 每轮实验连同 `git_sha`、`parent_id`、`cv_primary`、`cv_secondary` 与结论写入 `autoresearch/results.tsv`，通过门控才 `keep`，失败一律 `revert`。
3. 严禁无人工确认直接向 Kaggle 提交预测文件；所有线上 A/B 复盘结果必须及时回写 `autoresearch/memory.md`。
