# 实验入口

## 融合稿网络比较

在第二版目录运行。先比较四种网络，再计算同种子 TCN 与分块 Transformer 的等权并行组合。

~~~sh
python -m experiments architecture_comparison
python -m experiments parallel_ensemble
python ../paper/verify_fusion.py
~~~

第一条默认校验并读取[逐日预测](../outputs/architecture_comparison/predictions.csv)。从原始行情重训时将第一条换成 `python -m experiments architecture_comparison --retrain --workers 2`，再执行后两条。已有输出会更新。训练和回放共用第二版经校验的效用票与岭回归票，重训这两种票的命令为 `python compare.py --retrain`。重新生成输入后若散列变化，也需重训价格网络。

- [训练代码](architecture_training.py)沿用历史提交 `545d2ab` 中的 LSTM 和分块 Transformer。串联由 LSTM 输出全部隐状态后接分块 Transformer。原稿的实现未归档，详见[复核说明](../../paper/融合稿实验复核.md)。
- [单网络](architecture_comparison.py)和[并行组合](parallel_ensemble.py)各自从 2016 年开始重建每种信号的月度切换，按区间独立建账。取[单网络汇总](../outputs/architecture_comparison/summary.csv)和[并行汇总](../outputs/parallel_ensemble/summary.csv)的 `period=course`、`branch=full`、`seed=2026` 行对照表 2。`dual` 只用双票，`price` 只评估点位基准。收益和回撤以小数存储。
- [单网络每日账户](../outputs/architecture_comparison/course_daily.csv)与[并行每日账户](../outputs/parallel_ensemble/course_daily.csv)保留实际开盘仓位。[持仓区间](../outputs/parallel_ensemble/course_overlap.csv)按实际仓位是否大于零分组，末日没有下一开盘，不计入 251 个完整区间。

## 第二次复评

安装第二版依赖后在第二版目录执行。下方任选一条，第二条包含第一条的全部对照。

~~~sh
python -m experiments second_review
python -m experiments second_review --refit --workers 2
~~~

入口 [second_review.py](second_review.py) 调用 [四组切换](switch_review.py)，先重算历史并记录配置和结果的校验值，再评估考核期。[交叉复算](switch_followup.py) 核对旧相对表现切换、持仓、账本与熊市扩展，[图表](switch_plot.py) 展示决策来源及连续收益。默认读取十个种子的历史预测。仅在加 `--refit` 时从行情运行 [20 组 TCN 拟合日程](refit_offsets.py)，此参数不会重训全量十种子。

结果写入 [switch_review](../outputs/switch_review/README.md)，不更换主方案。分阶段命令为 `python -m experiments.switch_review --stage history` 和 `python -m experiments.switch_review --stage course`。修改方案导致校验不符时需重新运行历史阶段。

## 评审建议的专项实验

只改收盘收益 TCN 的随机初始化。固定种子 2020–2029，算术平均预测收益后，再按原来的门槛投票。效用模型和 Ridge 沿用经过 SHA-256 核验的同一份归档。无须外部评审文件。输出只写入 [close_ensemble](../outputs/close_ensemble/README.md)，保留主方案原始参数和账本。

在第二版目录下使用 Python 3.12。快速复核可跳过下方两条 `close_seeds` 训练命令，直接加载随包提供的逐日预测。若重训，按顺序完整执行。重训使用 CPU，默认并发两个进程，可将 `--workers` 设为 1 以节省内存。

~~~sh
python -m experiments close_seeds --stage history --workers 2
python -m experiments close_ensemble --stage history
python -m experiments close_seeds --stage course --workers 2
python -m experiments close_ensemble --stage course
python -m experiments disjoint_votes
python -m experiments switch_attribution
python -m experiments review_evidence
python -m experiments review_plot
python -m unittest discover -s tests -v
~~~

- [close_seeds](close_seeds.py) 按原时间块重训收盘收益模型。先落盘固定规则和输入摘要，再生成十列预测及拟合时间。只在考核前的流程完成后才运行考核段。
- [close_ensemble](close_ensemble.py) 先重建连续账户，按历史数据判断是否达到替换条件。历史决策及源代码校验后，再计算考核期表现。旧归档与本次重训分开保留。
- [disjoint_votes](disjoint_votes.py) 将十个种子分成两组，每组五个，遍历 126 种互补分法，只记录决策分歧，不按收益挑分组。
- [switch_attribution](switch_attribution.py) 将信号和切换依据交叉替换，核对四种组合中两端与原账本一致，估算各模块对结果差异的贡献。此项只用于事后解释。
- [review_evidence](review_evidence.py) 在默认种子上另做一次参数冻结，重算投票分组、日期移位、缩放门槛和收益集中度。[review_plot](review_plot.py) 读取以上结果绘图。

## 既有实验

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
