# `archive/` 历史实验归档说明

本目录用于收纳项目从 `v0.1` 演进至 `v24`（Public LB `0.36656`）过程中**不再被当前活跃代码或测试引用**的历史脚本与中间实验报告，以保持主目录 `src/` 与 `reports/` 简洁易读。

- **`legacy_src/`（34 个脚本）**：
  - 早期 `v0.1–v10` 探索阶段脚本（如 `ensemble.py`、`ensemble_v10.py`、`train_gbdt*.py`、`train_neural_v08.py`、`train_ridge_v10.py`、`train_school_v10.py` 等）。
  - 已被 `ensemble_v20.py` 统一吸收的中间集成脚本（`ensemble_v12.py`、`ensemble_v14.py`、`ensemble_v17.py`、`ensemble_v21.py`）。
  - 在严格 6 折 CV 门控或线上 A/B 中被证伪/淘汰的探索性分支（如 `train_axial_panel_v16.py`、`train_macro_v14.py`、`train_zinb_panel_v17.py`、`train_tabm_count_v17.py`、`train_school_v22.py`、`build_school_v23.py`、`train_chronos3_large_store1k_v21.py`、`train_residual_lgb_tfm3_v21.py` 等）。
- **`legacy_reports/`（37 个 JSON 文件）**：
  - 早期 `v0.7–v10` 汇总文件、中间超参备份（如 `v20_a3500`、`v21_a3500`、`v22_a3000`）与淘汰分支回执（如 `v23_sat`、`v24_d7x5_s2_gnn_h1`）。
  - 所有里程碑版本的汇总与回执（`v11` 至 `v24_l2_aniso` / `v24_final`）均完整保留在主目录 `reports/` 中。

> 所有归档移动均通过 AST 静态导入图校验，确保 `src/` 主干与 `tests/test_autoresearch_guards.py` 零断链。
