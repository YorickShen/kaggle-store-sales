# Store Sales 最小冠军工作区（Public LB `0.36656`）

本项目已完成精简与去版本号整理，仅保留复现最终无泄漏最佳成绩（Public LB **`0.36656`**，Ref `60692860`，排名 **`#347 / 1,370`**）所需的最小核心闭环。历史训练脚本、探索 Notebook 与中间版本记录均可在 Git 提交 `10a8d9e` 中完整找回。

## 核心文件索引

- **不可变 6 折验证与门控**：`src/cv.py`、`autoresearch/judge_gate.py`
- **四阶段 Stacking 融合引擎**：`src/ensemble.py`
- **SHA256 校验提交生成器**：`src/make_submission.py`
- **因果特征与异常修补**：`src/promo_imputer.py`、`src/features.py`、`src/features_payday.py`、`src/features_basket.py`、`src/open_prob.py`
- **冠军清单、回执与实验报告**：`reports/ensemble_summary.json`、`reports/submission_receipt.json`、`reports/project_report.typ`、`reports/project_report.pdf`
- **总结图表生成脚本**：`src/plot_final_summary.py`（输出至 `figures/`）
- **自动化实验台账与认知缓存**：`autoresearch/program.md`、`autoresearch/memory.md`、`autoresearch/results.tsv`
- **归一化本地产物**：
  - `submissions/submission.csv`（唯一最终提交文件，双哈希 `688ab69d7de48a25...`）
  - `data/processed/models/*.npz`（40 个无版本后缀模型缓存）
  - `data/processed/panel_tensors.npz`、`promos.npz`、`school_spec.npz`、`oof_ensemble_*.npy`

## 常用校验命令

```bash
# 运行防泄漏与不可变 6 折回归测试
D:\miniconda3\envs\store-sales\python.exe -m pytest tests/test_autoresearch_guards.py -v

# 运行特征反事实零泄漏自测
D:\miniconda3\envs\store-sales\python.exe -m src.features_basket --self-test
D:\miniconda3\envs\store-sales\python.exe -m src.open_prob --self-test

# 复现比特级最终提交 CSV（核验 40 个底层模型 SHA256）
D:\miniconda3\envs\store-sales\python.exe -m src.make_submission --manifest reports/ensemble_summary.json --out submissions/submission.csv --receipt reports/submission_receipt.json
```
