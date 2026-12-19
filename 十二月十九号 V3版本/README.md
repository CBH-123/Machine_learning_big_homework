# 十二月十九号 V3版本

这份目录可独立运行。它保留历史排名第一的创业板指数增强方案 `ridge-15bp-etf-v63-on`，含课程日线、辅助数据、历史选模记录、逐日预测、交易账本和独立复算程序。无需调用其他版本，也无需在线下载行情。

**考核期 2025-10-10 至 2026-10-23，共 252 个交易日。** 初始资金 100,000 元。按指数开盘点位模拟、单边扣费 0.05%，每天盘前预测一次，每 20 个交易日重训一次。

| 同期模拟账户 | 期末资产 | 区间净收益 | 最大收盘回撤 |
|---|---:|---:|---:|
| V3 滚动择时 | 193,992.88 元 | **+93.99%** | **8.93%** |
| 首日开盘买入指数并持有 | 83,004.19 元 | -17.00% | 41.06% |

超额收益为两者相差的 **110.99 个百分点**。不加杠杆，不做空，买入当日不能卖出。开盘点位用于执行已经写好的指令。盘中回撤按日线高低点估计约为 11.56%。

[五页课程报告](report/创业板指数增强_滚动预测与回测.pdf) · [每天预测和对账](outputs/locked_review/comparison/daily_check_zh.csv) · [训练日历](outputs/locked_walk/course/guide/training_zh.csv) · [每日买卖原因](outputs/locked_walk/course/guide/decisions_zh.csv) · [选模排名](outputs/locked_walk/selection/validation_ranking.csv) · [数据泄露检查与局限](outputs/locked_review/README.md)

![V3 与指数持有的净值、回撤及重训时间](outputs/locked_walk/course/results.png)

## 每天怎样做决定

1. 09:00 用上一个境内交易日及更早的数据预测当天收盘价。美国市场只用当地交易日期早于当天、已收盘的行情。
2. 价格预测涨幅超过 0.15% 且持仓意愿大于 0.5 是一条入场理由。海外市场下跌、创业板相对大盘偏弱或 ETF 价差也可给出理由。出现风险信号时保留现金。67 次买入中 17 次包含价格理由，8 次仅由它触发。
3. 写下决定后，按 09:30 指数开盘点位模拟成交。收盘后更新历史。只有已经完整发生的收益才可用于下一次重训。最后一天不新开仓。
4. 同一个模型每天都重新预测。考核中一共初训 1 次，重训 12 次，规则、候选、阈值与观察标的保持不变。

**可以核实的范围**　只给历史数据就能从 375 个候选中选出原版。逐日遮住当天境内价格和后续行情，252 天的盘前决策均未改变。早期研究已接触过考核期表现，辅助行情也是事后快照。项目可以复现当时的计算顺序，不能声称整个研究从未见过考核期，也不能将模拟成绩视作实盘承诺。

## 最快的复核方式

在本目录运行，推荐 Python 3.12.16、Windows x64 和 CPU。第一条命令只需标准库，检查随附文件的 SHA-256。后两条命令用四个轻量依赖独立计算，不需要 PyTorch。

~~~sh
python verify.py
python -m pip install -r requirements-replay.txt
python verify.py --replay
~~~

复算程序在临时目录中只拿到一份独立源码、八份行情分区和一个历史冻结文件。它先生成自己的日线预测与交易记录，结束后才与原件对账，不会改写已存结果。应得到 252 次预测、134 笔成交和 193,992.88 元期末资产。

## 完整选模、回测与测试

~~~sh
python -m pip install -r requirements.txt
python verify.py --history --workers 4
python -m experiments.locked_walk check
python -m experiments.locked_walk exam --workers 1 --out .cache/course-new --plot
python -m unittest discover -s tests -p "test_locked*.py" -v
~~~

- `--history` 只复制原始训练代码和四份历史表，临时目录中没有考核行情、已选模型或旧成绩。从头选模，完成后再核对 9 份输出。不同硬件或数值库可能造成末位差异。选模耗时比复算长。
- `check` 校验存档版本，`exam` 使用该版本逐日回测。绘图需中文字体，去掉 `--plot` 可只生成明细。手动指定的输出目录须为空，复跑时换一个新路径。希望保留新一轮训练结果时可执行以下两行。

~~~sh
python -m experiments.locked_walk select --workers 4 --selection .cache/new-selection
python -m experiments.locked_walk exam --selection .cache/new-selection --workers 1 --out .cache/new-course --plot
~~~

## 文件与复核入口

| 内容 | 对应文件 |
|---|---|
| 分开的历史与考核行情 | [history](data/auxiliary/locked_walk/history) · [exam](data/auxiliary/locked_walk/exam) · [来源核对](outputs/locked_review/checks/sources.json) |
| 特征、训练、决策 | [特征](experiments/locked_walk/inputs.py) · [滚动训练](experiments/locked_walk/learn.py) · [交易条件](experiments/locked_walk/strategy.py) |
| 选模与执行 | [排名](experiments/locked_walk/selection.py) · [冻结记录](outputs/locked_walk/selection/frozen.json) · [逐日回放](experiments/locked_walk/replay.py) |
| 账户结果 | [汇总](outputs/locked_walk/course/summary.json) · [逐日资产](outputs/locked_walk/course/daily.csv) · [每笔成交](outputs/locked_walk/course/orders.csv) · [完整买卖](outputs/locked_walk/course/trades.csv) |
| 成交敏感性 | [费用与滑点](outputs/locked_walk/course/slippage.csv) · [指数与 ETF](outputs/locked_walk/course/execution.csv) |
| 独立复算与测试 | [重建程序](experiments/locked_review/replica.py) · [逐日遮挡](experiments/locked_review/boundary.py) · [测试](tests) |

课程报告首页保留了提交人及其他组员的空白栏。填写时请另存副本，避免改变清单中的原件。若阅读器不支持中文表单，可在有微软雅黑及 Arial 字体的 Windows 环境中重新导出，替换下方的示例文字即可。报告是对 V3 的说明，生成脚本不参与训练或交易。

~~~sh
python -m pip install -r report/requirements.txt
python report/build.py --sender "提交人姓名" --members "组员姓名" --out .cache/report-signed.pdf
~~~

数据用于复核本次课程实验。来源包含课程提供的创业板指日线，以及新浪和 Yahoo Finance 历史行情快照。详细的数据范围、假设和限制见[复核记录](outputs/locked_review/README.md)。
