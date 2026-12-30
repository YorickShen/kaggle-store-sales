# `src/` 源码架构导览

本目录保留 **完整可复现最佳方案（`v24_l2_aniso`，Public LB `0.36656`）及其依赖闭包** 的全部活跃源码，已将零引用的历史 `v0.1–v10` 实验脚本与淘汰分支移至 [`archive/legacy_src/`](../archive/legacy_src/)。

## 1. 不可变评估基准与推理交付（核心控制面）

| 文件 | 职责说明 |
| :--- | :--- |
| `cv_v11.py` | **不可变 6 折时间序列验证裁判**（4 折连续滚动 `F1–F4` + 2 折跨年 8 月季节对齐 `S15/S16` + `warm-open` 掩码 + 统一 `.npz` 模型存储规范与 SHA256 校验） |
| `ensemble_v20.py` | **最终冠军多阶段 Stacking 引擎**：Stage 1（`C3 <= 35%` 约束 Simplex）→ Stage 2（严格嵌套活跃剪枝 + 各向异性精确 L2 条件 Meta-Ridge）→ Stage 3（发薪时钟客流微校准）→ Stage 4（锁定非 TSFM `SCHOOL` 路由 + Sierra 跨季校准 + 因果营业概率 + EB 封顶） |
| `make_submission.py` | **唯一确定性推理与提交入口**：逐一校验 manifest 中全部模型 SHA256，复现测试集推理并写出 `submissions/sub_*.csv` 与双哈希回执 JSON |
| `config.py` / `data_utils.py` / `check_data.py` | 路径常量、原始 6 张官方表读取与数据完整性核验 |
| `eda.py` / `shap_and_ablation.py` / `plot_final_summary.py` | 探索性数据分析（`figures/01–06`）、TreeSHAP 归因（`figures/07–10`）与 `v0.1→v24` 全程曲线/冠军拆解图（`figures/11–12`） |

## 2. 严格因果特征工程（全部通过 `< cutoff` 反事实零泄漏自测 `max_diff == 0.0`）

| 文件 | 职责说明 |
| :--- | :--- |
| `promo_imputer_v11.py` | 因果神经网络促销异常修补（修复 `2017-08-16` 异常飙升 `17.137 → 9.017`，保留 `2017-08-30` 真实峰值） |
| `features_v12.py` / `features_v13.py` | 共享因果特征包、Stage-1 `transactions` 客流预测器、滚动分位数（`q20/q50/q80`）与地方假期/发薪日/原油特征 |
| `features_v14.py` | 发薪时钟客流目标编码 `payday_clock_tx_te`、已知促销前瞻与 180 天条件促销弹性 `cond_promo_v14` |
| `features_v18.py` | 促销状态跃迁（onset/offset/duration）、中低频分段、门店爬坡与 Croston-SBA 间歇需求特征 |
| `features_basket_v20.py` | **核心提分特征**：20 维严格因果跨品类购物篮促销溢出（`< cutoff` PCA + 5 大流量驱动品类促销水平/14 天增量 + 4 维门店汇总） |
| `open_prob_v19.py` | 严格因果门店营业概率预测器 |
| `panel_data_v11.py` .. `panel_data_v15.py` | PyTorch 联合面板神经网络张量数据集构建器（含无右边界截断的 `StoreHistoryV15`） |

## 3. 五大正交建模范式训练脚本

1. **零样本时序基础模型（TSFM）**：
   - `train_chronos2_v14.py` / `train_chronos_v15.py`：Amazon `Chronos-2 / Chronos-3` 零断崖（`--no-lead1`）跨店协同注意力推理（19 分位数期望积分）
   - `train_tsfm_v16.py`：Amazon `Chronos-3-base (ctx=1024)`、Google `TimesFM-3.0`（原生协变量）、NX-AI `TiRex`（xLSTM）
   - `train_chronos3_large_ctx1k_v20.py`：`Chronos-3-Large (ctx=1024, bf16)` 跨店推理（冠军权重第 1 名 `W_EFF = +0.1795`）
2. **基于 TimesFM-3.0 的零门控残差学习（Residual Hybrid）**：
   - `build_tfm3_anchor_cache_v18.py`：构建严格 `< cutoff` 的 13 历史起点 + 6 折 + 测试集 `TimesFM-3.0` 残差底座缓存
   - `train_residual_xgb_tfm3_v24.py`：**`v24` 核心突破**——6 种子 XGBoost-GPU 零门控残差模型（单模 `F4_32f = 0.37017` 全库第 1，`W_EFF = +0.1570`）
   - `train_residual_cat_tfm3_v20.py` / `train_bag_v21.py`：6 种子 CatBoost-GPU 零门控残差模型（支持 `depth=6` 与 `depth=7` 新单模第 1 `F4_all33 = 0.37885`）
   - `train_residual_tabm_tfm3_v20.py` / `train_mod14_tabm_v20.py`：ICLR 2025 `TabM`（`k=32` BatchEnsemble + PLE）残差与现代窗口模型
3. **联合面板神经网络（Joint-Panel Hurdle NNs）**：
   - `train_panel_nn_v11.py` .. `train_panel_nn_v15.py` / `train_panel_nn_v21.py` / `train_diverse_v11.py` / `train_v10_ported_v13.py`：跨 54 店 × 33 品类的 `HurdleNet`、`CountHurdleNet`（离散 6 桶 + 连续尾部）、`AdaptiveCalNet`、`PanelFactorNet` 与 `SCHOOL` 专项面板锚点
   - `train_tabm_v14.py` / `train_tabm_v15.py` / `train_wavenet_v14.py`：`TabM-big` 与 256 天扩张因果卷积 `Seq2Seq WaveNet`
4. **33 品类独立递归树模型（Per-Family AR GBDT）**：
   - `train_pf_gbdt_ar_v19.py` / `train_pf_lgb_ar_v20.py`：打破全局池化的 33 品类独立多尺度递归 LightGBM + `basket_v20`（低残差相关性 `corr32 = 0.9726`，`W_EFF = +0.1059`）
5. **经典直推 / 滚动 / 两阶段 GBDT**：
   - `train_gbdt_v11.py` / `train_gbdt_v13.py` / `train_gbdt_v14.py` / `train_promo_lgb_v18.py` / `train_hurdle2s_cat_v22.py`：M5 风格 1 步递归滚动 XGBoost/LightGBM、8 桶直推 Hurdle、Extra-Trees 促销 GBDT 与显式两阶段 Platt 校准 Hurdle CatBoost

## 4. 集成工具依赖链

`ensemble_v20.py` 复用了早期版本中经验证的底层纯数学函数（保持历史可复现、避免代码复制粘贴）：
`ensemble_v11.py`（Simplex 求解）→ `ensemble_v13.py`（基础特征矩阵 / Sierra 校准 / EB 封顶）→ `ensemble_v15.py`（`32f` 评估与 `SCHOOL top-6`）→ `ensemble_v16.py`（`v16` 5 组条件交互矩阵）→ `ensemble_v18.py`（`C3 <= 35%` 线性约束 Simplex）→ `ensemble_v19.py`（嵌套发薪客流校准）→ **`ensemble_v20.py`（最终主入口）**。
