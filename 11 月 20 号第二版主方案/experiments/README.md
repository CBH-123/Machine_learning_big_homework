# 实验入口

在第二版主方案目录执行，环境见上级 `requirements.txt`：

新增的 [独立研究入口](research_evidence.py) 使用 `python -m experiments research_evidence` 重算 [三项实验与图表](../outputs/research_evidence/README.md)。[分组重训](factor_training.py) 通过 `--retrain --workers 3` 启动，[择时检验与归因](timing.py) 只使用原策略归档和行情。下列 8 个历史入口继续保留。

```sh
python -m experiments --list
python -m experiments holdout_2022
python -m experiments bear_market_2022 --reuse-screen
python -m experiments bear_screen
python -m experiments bear_frozen
python -m experiments coursework_evaluation
python -m experiments outline_audit
python -m experiments price_forecast
python -m experiments stable_price_forecast
```

按表中顺序运行可先生成后续模块需要的结果。默认输出均为原 `outputs/` 子目录；运行会覆盖相应实验结果。`bear_market_2022` 不带 `--reuse-screen` 时重跑完整旧候选网格；带该参数时读取已归档筛选表，仍重建并核对模型账本。`stable_price_forecast --reuse-normalized` 可以复用归档 TCN 点位预测，默认命令会重训。

| 模块 | 作用 | 结果目录 | 保留的旧命令路径 |
|---|---|---|---|
| [holdout_2022](holdout_2022.py) | 2022 年冻结训练与滚动对照 | `outputs/holdout_2022/` | `outputs/holdout_2022/reproduce.py` |
| [bear_market_2022](bear_market_2022.py) | 早期趋势过滤网格与熊市对照 | `outputs/bear_market_2022/` | `outputs/bear_market_2022/run_experiment.py` |
| [bear_screen](bear_screen.py) | 后续熊市阈值敏感性与恢复仓位诊断 | `outputs/bear_repair_revision/` | `outputs/bear_repair_revision/screen.py` |
| [bear_frozen](bear_frozen.py) | 2018、2022 年分别冻结年度模型 | `outputs/bear_repair_revision/` | `outputs/bear_repair_revision/verify_frozen.py` |
| [coursework_evaluation](coursework_evaluation.py) | 收盘预测基准、校准与交易比较 | `outputs/coursework_evaluation/` | `outputs/coursework_evaluation/evaluate.py` |
| [outline_audit](outline_audit.py) | 归档结果的统计核验 | `outputs/coursework_evaluation/` | `outputs/coursework_evaluation/audit_outline.py` |
| [price_forecast](price_forecast.py) | 收盘预测候选、误差和区间预测 | `outputs/price_forecast_improvement/` | `outputs/price_forecast_improvement/experiment.py` |
| [stable_price_forecast](stable_price_forecast.py) | 跨年选择及年度交易隔离核对 | `outputs/stable_price_forecast/` | `outputs/stable_price_forecast/experiment.py` |

旧路径仍可直接用 `python 路径 [原参数]` 执行，通过兼容入口调用同一模块。模块之间使用 `experiments.*` 导入，避免两个同名 `experiment.py` 相互覆盖。

共享配置见 [settings.py](../settings.py)：日期、训练窗口和节奏、原 TCN 和效用模型参数、手续费、熊市规则、25% 收盘预测校准及 bootstrap 设置。各研究独有的候选网格和选择标准保留在各自源码。修改配置后需重训，不应继续复用旧缓存。

正式熊市规则在 [risk.py](../risk.py)，`run_bear_upgrade.py`、年度冻结实验和 `compare.py` 共用该实现；筛选模块保留历史候选实现以复现探索过程。所有这些历史区间均已查看，筛选与后续比较属于回顾性研究。

## 整理后的验证

2026-12-07 已运行全部 8 个入口、统一输入原始行情重训、模型优化的选择与评价两阶段，以及根目录和第二版共 42 项测试。原统一表中 10 种策略的 6 个区间结果保留，新增熊市版与独立入口的归档收益、回撤一致；考核期原方案与熊市版的逐日账户和成交相同。

收盘预测实验额外进行了完整归一化 TCN 重训。该挑战模型相对旧归档最大点位差为 0.1169，影响其自身与双 TCN 平均的少量指标；选中模型仍为 `tcn_25`，所选点位输出和年度交易核对文件逐字节相同。将迁移前的 `normalized_tcn` 函数在当前环境复跑，与迁移后的完整重训逐点一致，最大差为 0。因此保留本次重训的挑战模型归档，未将旧归档的细小数值变化当作性能提升。优化研究的冻结候选也仍为 `ridge_100_entry20`。
