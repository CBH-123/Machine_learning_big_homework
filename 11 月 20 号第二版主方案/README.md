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

在本目录下使用 Python 3.12。第一条实验命令用归档信号跑消融并生成图，第二条从原始行情滚动重训并核对账本。

~~~sh
python -m pip install -r requirements.txt
python run.py
python run.py --retrain
~~~

## 代码导航

| 文件 | 职责 |
|---|---|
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

10 种固定方案共用原始行情、各模型既定的滚动训练结果和同一执行引擎。模型继续使用原方案的特征、标签与重训节奏，不根据对照表挑参数。所有方案均从 10 万元现金开始，只做多、T+1；前一收盘信号在下一开盘执行，最后一天禁增仓、收盘清算。目标仓位不变时不调仓，实际仓位可漂移。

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

输出位于 `outputs/unified_comparison/`：

- [comparison.csv](outputs/unified_comparison/comparison.csv)：每种方案、每个区间的收益、回撤、年化波动、平均开盘和收盘仓位、空仓天数、最长连续完整空仓、成交笔数、费用及换手。回撤按收盘计算；`gross_turnover_over_initial_capital` 为双边累计成交额除以初始资金。
- [cost_sensitivity.csv](outputs/unified_comparison/cost_sensitivity.csv)：零费用、标准费用、双倍费用，以及标准费用加单边 0.05% / 0.10% 滑点。各场景固定模型投票、切换和保护序列，只改变成交成本；默认主表不加滑点。
- [yearly.csv](outputs/unified_comparison/yearly.csv)：从各区间同一连续账户拆出的分年度复合收益，不在每年重新建仓。
- [comparison.png](outputs/unified_comparison/comparison.png)：2018–2022、2023 至训练截止日、作业考核期的净值与回撤对照。
- [input_signals.csv](outputs/unified_comparison/input_signals.csv) 和 [input_manifest.json](outputs/unified_comparison/input_manifest.json)：重训生成的单模型投票、预测、切换状态与来源校验。文本换行统一成 LF 后计算 SHA-256，避免 Git 跨平台换行转换误报；输入或模型代码不一致时要求重训。
- `ledgers/`：每个方案、每段区间的逐日账户与成交 CSV，运行时重建，不纳入 Git。所有成本场景均经过独立账本核对。
- [experiment.json](outputs/unified_comparison/experiment.json)：固定方案、区间、成本假设、代码与输入校验，以及运行环境。

`early`、`history`、`course`、`forward` 分别从现金启动评估账户；用于切换和保护的影子账户从 2016 年连续运行。`development` 和 `check_2025` 是 `history` 的子区间，不能当作额外独立样本。`forward` 是已经查看过的考核后 15 个交易日，也不构成新的盲测。

考核期最终方案与简单双模型的收益和回撤相同，平均开盘仓位为 25.79%；初始 25% 买入持有的平均仓位为 26.05%，收益 −4.25%、回撤 12.76%。这提供了低仓位对照，尚不能据此证明未来择时能力。历史区间保护改善了无保护的切换方案，但同期简单双模型仍有更低回撤。完整比较保留所有方案，没有依据已查看区间重新选择主策略。
