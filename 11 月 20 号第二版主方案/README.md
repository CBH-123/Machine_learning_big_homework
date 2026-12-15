# 11 月 20 号第二版主方案

主方案为分档保护并限仓（two_stage_midcap）。初始资金 10 万元，按创业板指数点位模拟，只做多，遵守 T+1，单边手续费 0.05%。收盘后计算信号，下一交易日开盘执行。

~~~mermaid
flowchart TD
 A[截至前一收盘的行情] --> B[TCN 与收益模型共同决定持仓]
 A --> C[备用岭回归模型]
 B --> D[按过去两年表现每月决定是否启用备用模型]
 C --> D
 D --> E[备用期间每天检查岭回归模拟账户回撤]
 E --> F[达18%时双模型占一半决策权；达20%时占四分之三]
 F --> G[保护期间目标仓位上限87.5%]
 G --> H[下一交易日开盘执行]
~~~

| 分别从现金开始的回测区间 | 扣费收益 | 最大收盘回撤 |
|---|---:|---:|
| 2018–2022 | +86.76% | 17.38% |
| 2023 至 2025-10-09 | +51.47% | 21.73% |
| 作业考核期 2025-10-10 至 2026-10-23 | +40.68% | 6.78% |
| 考核后 15 个交易日 | −5.04% | 9.02% |

考核期终值 140,684.41 元，最长连续完整空仓 30 个交易日。保护在 2023 至截止日的历史区间仅触发过一段，共 38 个交易日。参数经过历史比较，外推效果仍待验证。

## 消融实验

冻结预测模型、交易时点和费率，仅改变保护机制。下表使用 2023 至训练截止日的独立账户。

| 保护设置 | 扣费收益 | 最大回撤 |
|---|---:|---:|
| 原版，20% 时启动 | 50.98% | 23.63% |
| 提前至 18% 启动 | 52.72% | 22.75% |
| 提前启动并分两档 | 54.96% | 21.97% |
| 提前启动并分两档，加 87.5% 仓位上限 | 51.47% | 21.73% |

加入限仓后，最强两个连续交易日的累计涨幅从原版的 31.00% 降至 29.80%。[全部对照组、双倍手续费及各区间指标](outputs/step43_drawdown_jump/comparison.csv) · [主方案逐日归因](outputs/step43_drawdown_jump/two_stage_midcap_attribution.csv) · [原始行情重训结果](outputs/step43_drawdown_jump/retrained.csv)

![回撤与国庆前后行情](outputs/step43_drawdown_jump/drawdown_and_rally.png)

## 复现

12 月 6 日的新增实验、复现命令和关键结果见 [改动记录](outputs/2026-12-06.md)。其中收盘点位与预测区间是针对次日收盘的评价，开盘收益优化实验使用开盘到开盘的收益标签。

在本目录下使用 Python 3.12。第一条实验命令用归档信号跑消融并生成图，第二条从原始行情滚动重训并核对账本。

~~~sh
python -m pip install -r requirements.txt
python run.py
python run.py --retrain
~~~

## 代码导航

| 文件 | 职责 |
|---|---|
| [settings.py](settings.py) | 共享日期、训练节奏、TCN、效用模型、交易成本、熊市与预测校准参数 |
| [risk.py](risk.py) | 供独立入口和统一对照共用的熊市过滤规则 |
| [experiments/](experiments/README.md) | 历史冻结、熊市筛选与收盘预测研究的源码和运行入口 |
| [predictors.py](predictors.py) | 开盘收益目标的 Ridge、梯度提升树和三种子 TCN 平均预测 |
| [optimize.py](optimize.py) | 开发年度选择、历史检查、滚动稳定性与冻结后的考核期评价 |
| [compare.py](compare.py) | 同口径比较基准、单模型、动态切换与最终保护，输出仓位、成本与回撤指标 |
| [run.py](run.py) | 运行入口、保护规则、消融比较和绘图 |
| [strategy.py](strategy.py) | 滚动训练、备用模型切换和各区间评分 |
| [tcn.py](tcn.py) | 训练时序卷积网络并预测 |
| [utility.py](utility.py) | 用持仓收益训练第二个模型 |
| [features.py](features.py) | 按历史行情构造输入特征 |
| [market_data.py](market_data.py) | 读取原始行情、账户数据结构和文件读写 |
| [backtest.py](backtest.py) | 按 T+1 撮合交易、扣费并核对账本 |

## 统一对照实验

```sh
# 使用已提交、包含各模型投票的归档输入，重跑全部比较和账本核对
python compare.py
# 从原始行情重新训练所有模型，再生成同一组比较
python compare.py --retrain
# 第二版的独立测试；根目录 tests/ 对应旧版
python -m unittest discover -s tests -v
```

11 种固定方案共用原始行情、各模型既定的滚动训练结果和同一执行引擎。模型继续使用原方案的特征、标签与重训节奏，不根据对照表挑参数。所有方案均从 10 万元现金开始，只做多、T+1；前一收盘信号在下一开盘执行，最后一天禁增仓、收盘清算。目标仓位不变时不调仓，实际仓位可漂移。

| 名称 | 规则与用途 |
|---|---|
| `buy_hold_100` | 期初目标满仓，持有至期末 |
| `buy_hold_25` / `buy_hold_50` | 期初目标 25% / 50%，其余留现金；此后持有份额，允许仓位漂移 |
| `ma20` | 信号日收盘高于 20 日均线则满仓，否则空仓 |
| `tcn_only` | 原 TCN 带缓冲的一票，不参考效用模型 |
| `utility_only` | 原效用模型的一票，不参考 TCN |
| `dual_consensus` | 两票都持有才满仓，其余空仓 |
| `ridge_only` | 原 Ridge 的 0% / 95% 仓位规则 |
| `adaptive_no_guard` | 原两年证据月度切换，关闭回撤保护 |
| `final_guard` | 固定既有 `two_stage_midcap` 参数，保留分档保护与限仓 |
| `bear_upgrade` | 在 `final_guard` 上追加已归档的熊市波动过滤，其他规则相同 |

输出位于 `outputs/unified_comparison/`：

- [comparison.csv](outputs/unified_comparison/comparison.csv)：11 种方案 × 8 个区间，共 88 行。含收益、回撤、年化波动、平均开盘和收盘仓位、空仓天数、成交笔数、费用、换手、熊市过滤触发及实际改仓天数，以及相对 100% / 25% / 50% 买入持有的收益差。回撤按收盘计算；`gross_turnover_over_initial_capital` 为双边累计成交额除以初始资金。
- [cost_sensitivity.csv](outputs/unified_comparison/cost_sensitivity.csv)：零费用、标准费用、双倍费用，以及标准费用加单边 0.05% / 0.10% 滑点。各场景固定模型投票、切换和保护序列，只改变成交成本；默认主表不加滑点。
- [yearly.csv](outputs/unified_comparison/yearly.csv)：从各区间同一连续账户拆出的分年度复合收益，不在每年重新建仓。
- [comparison.png](outputs/unified_comparison/comparison.png)：2018–2022、2023 至训练截止日、作业考核期的净值与回撤对照。
- [bear_market_comparison.png](outputs/unified_comparison/bear_market_comparison.png)：单列 2018、2022 年的净值与回撤。原六区间加两个年度，共 440 行成本场景。
- [input_signals.csv](outputs/unified_comparison/input_signals.csv) 和 [input_manifest.json](outputs/unified_comparison/input_manifest.json)：重训生成的单模型投票、预测、切换状态与来源校验。文本换行统一成 LF 后计算 SHA-256，避免 Git 跨平台换行转换误报；输入或模型代码不一致时要求重训。
- `ledgers/`：每个方案、每段区间的逐日账户与成交 CSV，运行时重建，不纳入 Git。所有成本场景均经过独立账本核对。
- [experiment.json](outputs/unified_comparison/experiment.json)：固定方案、区间、成本假设、代码与输入校验，以及运行环境。

八个区间分别从现金启动评估账户；用于切换和保护的影子账户从 2016 年连续运行。`development` 和 `check_2025` 是 `history` 的子区间，2018、2022 是 `early` 的子区间，不能当作额外独立样本。`forward` 是已经查看过的考核后 15 个交易日，也不构成新的盲测。

考核期最终方案与简单双模型的收益和回撤相同，平均开盘仓位为 25.79%；初始 25% 买入持有的平均仓位为 26.05%，收益 −4.25%、回撤 12.76%。这提供了低仓位对照，尚不能据此证明未来择时能力。历史区间保护改善了无保护的切换方案，但同期简单双模型仍有更低回撤。完整比较保留所有方案，没有依据已查看区间重新选择主策略。

### 熊市过滤的统一结果

沿用已归档阈值：仅在 Ridge 接管且原回撤保护未启用时，若信号日收盘较 252 个交易日前下跌超过 5%、不高于 10 日均线，且最近 20 日日收益的样本标准差年化后超过 20%，下一开盘目标仓位归零。历史不足 252 日时不启用。规则与独立 `run_bear_upgrade.py` 共用 [risk.py](risk.py)，参数来自 [settings.py](settings.py)。

| 区间 | 原方案收益 / 回撤 | 熊市版收益 / 回撤 | 初始 25% 持有收益 / 回撤 |
|---|---:|---:|---:|
| 2018 | −0.74% / 15.99% | +2.82% / 8.59% | −7.25% / 9.69% |
| 2022 | −2.07% / 16.23% | +3.76% / 7.32% | −7.50% / 8.95% |
| 2023 至训练截止日 | +51.47% / 21.73% | +69.04% / 16.94% | +9.82% / 11.25% |
| 考核期 | +40.68% / 6.78% | +40.68% / 6.78% | −4.25% / 12.76% |

熊市版在 2018、2022 年实际改变仓位 57、54 天，平均开盘仓位为 21.51%、18.84%；25% 持有基准为 23.00%、20.40%，仅提供低仓位参照，仓位并非精确匹配。考核期未改变仓位，逐日账户和成交与原方案完全一致。

成本压力下，熊市版在 2018、2022 年双倍手续费的收益降至 +1.08%、+0.46%；标准费用再加单边 0.10% 滑点则降至 −0.63%、−2.73%。改善仍依赖成本假设，规则也在已查看的历史上形成，不能据此认定稳定外推。原主方案继续保留。年度冻结结果由 `python -m experiments bear_frozen` 复现，不混入本表的滚动训练比较。

### 因子消融、收益归因和随机择时

[查看完整结果与图表](outputs/research_evidence/README.md)。考核期去掉 K 线形态后，TCN 点位 RMSE 从 77.53 降至 77.36，但与固定效用票组合的扣费收益从 40.68% 降至 17.28%。把最佳五笔往返替换为现金后，原策略剩余收益为 16.96%。在交易次数、持仓天数和每段长度匹配的 10,000 次随机择时中，4 次同时达到原策略的收益与回撤水平。以上是事后诊断，未改变主策略。

运行 `python -m experiments research_evidence` 可复算全套诊断，追加 `--retrain --workers 3` 可从原始行情重训全部六组 TCN。

### 实验源码与配置

原先位于 `outputs/` 的 8 个实验脚本已迁入 [experiments/](experiments/README.md)，结果文件保留原路径；旧脚本路径作为兼容命令入口。推荐使用 `python -m experiments --list` 查看入口，例如 `python -m experiments bear_frozen`。共享参数集中于 `settings.py`，各研究的候选网格留在相应实验模块。冻结年度通过显式 `first`、`refit_every` 参数运行，避免临时改写全局训练节奏。

整理后已从原始行情重训统一输入并核对旧结果。修改共享训练配置后应重新运行 `compare.py --retrain`；模型优化研究还需依次运行 `optimize.py --stage select`、`optimize.py --stage evaluate`，刷新带源码校验的冻结记录。

## 模型优化研究

本轮冻结选择为 `ridge_100_entry20`，其考核期收益 −6.82%、最大回撤 20.63%，未超过原方案的 +40.68%、6.78%，因此保留既有主方案。开发期年度夏普中位数较高，未转化成更高累计收益或更低回撤，完整结果保留在 [final_comparison.csv](outputs/model_optimization/final_comparison.csv)。

```sh
# 阶段一：只加载截至 2025-10-09 的行情，用 2018-2022 年选择并冻结候选
python optimize.py --stage select
# 阶段二：核对冻结文件和源代码，再运行考核期评价
python optimize.py --stage evaluate
```

新增预测器统一预测信号日 `t` 之后的 `open[t+2]/open[t+1]-1`。这对应次日开盘成交后持有到再下一开盘的收益。每 20 个交易日重训一次，使用最近 1,260 个成熟标签；用于训练的特征行必须满足 `j+2<=t`，标准化仅拟合训练窗。期末没有区间末端开盘价的预测不计分，不用截止日以后的数据补答案。

候选预测器为全特征 Ridge（alpha 为 10 或 100）、8 特征 Ridge（alpha 为 100）、小型梯度提升树和 TCN。树固定 80 轮、7 个叶节点、每叶至少 60 个样本及 L2=10；TCN 保持原架构，分别使用种子 2024、2025、2026 训练，取三者算术平均，不挑最佳种子。每类预测对应 0.10% 或 0.20% 入场门槛，预测降到 0 或以下才退出。单种子结果只用于稳定性诊断。

另有两组切换候选：月初分别比较双模型与 Ridge 影子账户过去 252 或 504 个交易日的扣费对数收益，采用较高者；历史长度不足时使用 Ridge。这改变了原规则只检查双模型盈利证据的做法。影子账户使用前一收盘已知收益，当前交易日收盘不能影响当前开盘选择。

选择器只接收 2018-2022 五个开发年度。每年分别从现金启动评估账户；候选须至少三年盈利、最差年度收盘回撤不超过 30%、年度平均仓位的均值在 10%-90% 之间。按年度夏普中位数选择，只有严格高于既有主方案时才更换研究候选；同分或无合格新方案时保留既有主方案。并列的新候选依次按开发全区间收益、低换手排序。夏普无风险利率假设为 0。

`selection.json` 在评价 2023 至 2025-10-09 的历史检查区间之前保存，记录候选、协议、源代码和历史预测摘要。阶段二禁止源代码或预测摘要发生变化，考核期从首次信号重新拟合后按预设节奏更新。全部区间此前均已被查看，因此这套研究不能称为新盲测；`run.py` 的既有主方案也不会被自动替换。

输出位于 `outputs/model_optimization/`：

- `prediction_metrics.csv` 和 `prediction_errors.png`：同一开盘收益标签下的 MAE、RMSE、方向准确率和零收益基线，逐种子及平均预测均保留；不将开盘收益误换算为收盘点位。
- `development_metrics.csv`、`selection_table.csv`、`selection.json`：所有开发年度结果、资格筛选与冻结选择；不会用考核期排名回头挑选。
- `history_check.csv`：所有候选在 2023 至训练截止日的检查结果，作为描述性比较，不再据此改选择。
- `rolling_stability.csv`：252 交易日窗口、每次前移 126 日，分别从现金开始；窗口相互重叠，不能当成独立统计样本。
- `seed_stability.csv`：三个 TCN 种子及其平均预测在同一 0.10% 入场门槛下的开发期与历史检查表现，不选择某个最优种子。
- `final_comparison.csv`、`cost_sensitivity.csv`、`strategy_comparison.png`：冻结候选与既有主方案、固定基准在开发期、历史检查期及考核期的交易表现与成本压力。
- `selected_signals.csv`、`selected_daily.csv`、`selected_trades.csv`：冻结研究候选的考核期信号、逐日账户和成交记录，均经过独立账本核对。
- `history_predictions.csv`、`formal_predictions.csv`、`protocol.json`、`evaluation.json`：逐日预测、预设实验规则、来源校验和运行环境。
