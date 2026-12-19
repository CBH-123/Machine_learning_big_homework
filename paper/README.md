# 创业板指数增强课程论文

## 当前修订版

[查看修订版 PDF](创业板指数增强研究_修订版.pdf) · [下载可编辑 Word](创业板指数增强研究_修订版.docx)

这份七页报告是目前推荐的课程论文版本。它以仓库的第二版主方案和已存档实验为依据，明确区分正式主策略与探索性扩展。提交前请在首页补上提交人和其他组员的姓名、学号。

本次修订主要补足两处容易被扣分的内容：

- 按实际成交区间评价次日开盘买入、下一开盘卖出的毛收益。考核期有 251 个可评分标签，零收益基准、三种子 TCN 均值和 Ridge-100 的收益 RMSE 分别为 **2.1303%、2.1379%、2.1616%**。TCN 均值没有胜过零收益基准。Ridge-100 对应策略扣费收益 **−6.82%**、最大回撤 **20.63%**，不能替代主方案。
- 弱市过滤被单列为**探索性分析**，不再列入正式主策略。它改善了 2018、2022 年的回测，却降低 2023 年收益；加入每边 0.10% 滑点后，2018 和 2022 年的单独执行账户都亏损。报告保留了这些不利结果，并说明这些历史年份已被查看，不能当作盲测证据。

报告还保留 TCN、LSTM、Transformer 的同口径比较，十随机种子配对消融、五组因子屏蔽热力图、滚动重训日期实验、净值与回撤可视化、持仓归因及手续费和滑点压力测试。正式考核期主结果为净收益 **40.68%**、最大收盘回撤 **6.78%**；默认种子是十组中收益最高且回撤最低的一组，报告对此作了说明。

## 对应的代码与结果

交易目标对齐实验无需重训即可检查：

- [实验协议](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/model_optimization/protocol.json)
- [逐模型预测指标](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/model_optimization/prediction_metrics.csv)
- [策略结果对照](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/model_optimization/final_comparison.csv)
- [逐日预测](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/model_optimization/formal_predictions.csv)

论文中的主实验汇总表可直接核查：

- [TCN、LSTM、Transformer 对照](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/paper_study/networks.csv)
- [五组因子屏蔽消融](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/paper_study/factor_pairs.csv)
- [架构误差区间](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/paper_study/architecture_ci.csv)
- [十随机种子配对表](paired.csv)
- [滑点压力测试汇总](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/review_supplement/shadow_cost.csv)
- [月份归因对照](../11%20%E6%9C%88%2020%20%E5%8F%B7%E7%AC%AC%E4%BA%8C%E7%89%88%E4%B8%BB%E6%96%B9%E6%A1%88/outputs/review_supplement/month_attribution.csv)

运行以下命令可重建配对结果与补充实验：

python paper/audit.py

python "11 月 20 号第二版主方案/review_supplement.py"

从头重训网络和五组因子消融需运行：

python "11 月 20 号第二版主方案/paper_study.py" --workers 2

该命令会重新训练多组模型，耗时较长。训练完成后，再运行 python paper/check_study.py 核对预测、拟合时间和表格。汇总 CSV 已归档；逐次训练日程与预测明细由重训生成。

## 历史版本

[早期五页报告](ChiNext_Report.pdf)与 [LaTeX 源码](main.tex)基于第二版主方案的 `a9f756a` 提交。另有 [Word 融合稿](创业板指数增强研究_课程论文融合稿.docx)、[网络对照复算](融合稿实验复核.md)和[逐项记录](fusion_check.csv)。运行 `python paper/verify_fusion.py` 可查看旧稿差异。

七页修订版用 `paper_study.py` 比较同一效用票下的双票策略。旧稿复算采用了不同的网络结构，完整策略还包含月度切换和分档保护。两组结果应分别解读，提交时以本页顶部的修订版为准。
