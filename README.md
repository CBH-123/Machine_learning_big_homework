# 创业板指数增强课程项目

[作业要求](docs/coursework.md) · [课程原件](docs/2026_Coursework_Chinese.docx) · [维护与打包](docs/maintenance.md) · [第二版研究记录](SECOND_VERSION.md) · [V3 系列实验对照](docs/v3-experiments.md)

项目用创业板日线研究价格预测和仓位管理。**第二版与 V3 各有独立的代码、账本和课程论文**。提交前请按版本配对。V3.1 至 V3.7 用于比较不同的预测与交易规则。

## 考核期存档

2025-10-10 至 2026-10-23，共 252 个交易日。各账户初始资金 10 万元，按指数点位模拟，买卖各收 0.05% 手续费。下表为存档中的区间累计净收益与最大收盘回撤，教师另行评分。

| 版本 | 累计净收益 | 最大收盘回撤 | 代码与记录 | 配套材料 |
|---|---:|---:|---|---|
| V2 | 40.68% | 6.78% | [第二版主方案](11%20月%2020%20号第二版主方案/README.md) | [修订论文 · 7 页](paper/创业板指数增强研究_修订版.pdf) · [可编辑稿](paper/创业板指数增强研究_修订版.docx) |
| V3 | 93.99% | 8.93% | [滚动预测与交易](十二月十九号%20V3版本/README.md) | [课程报告 · 5 页](十二月十九号%20V3版本/report/创业板指数增强_滚动预测与回测.pdf) · [独立复核](十二月十九号%20V3版本/outputs/locked_review/README.md) |
| V3.1 | 89.39% | 7.49% | [收盘预测分仓](V3.1/README.md) | [实验汇总](V3.1/outputs/exam/summary.json) |
| V3.7 | 79.26% | 8.93% | [冻结规则](V3.7/frozen.json) | [单次考核成绩](V3.7_冻结考核/成绩单.md) · [只读复核](V3.7_冻结考核/README.md) |

**研发数据边界**　V3.2 至 V3.7 的历史目录只含考核前输入。V3.7 的 **159.06%** 来自考核前 668 个交易日，包含开发期。详见[历史对照与局限](docs/v3-experiments.md)。已有考核成绩只用于报告和核对，不能用于选型、调参或更换规则。

## 日常检查

在仓库根目录使用 Python 3.12。以下命令只需标准库，校验文件、历史日期、已有账本、首页成绩、文档链接及交付包。不会运行考核策略。

```powershell
python -B check_project.py
```

增加 V3.2 至 V3.7 的历史测试时，在独立环境中执行以下命令。每个版本只在自己的临时目录内运行。

```powershell
python -m pip install -r V3.7/requirements.txt
python -B check_project.py --history
```

## 生成课程提交包

根据团队确定的交付版本选择一条命令。输出位于 `dist/`，包含对应版本的代码、数据、结果、报告和校验清单。已有 ZIP 不会被覆盖。

```powershell
python -B package_coursework.py --version V2
python -B package_coursework.py --version V3
```

默认报告留有署名栏。**提交前核对姓名和学号**，通过 `--report` 指定已填写的同版 PDF 副本。详见[打包与复核步骤](docs/maintenance.md)。

## 其他资料

- [第二版论文说明](paper/README.md)和[融合稿实验复核](paper/融合稿实验复核.md)记录了论文修订、随机种子影响及部分网络对照数据的差异。
- [论文大纲](论文大纲/README.md)保留早期写作思路。[原版评估说明](docs/evaluation.md)对应根目录的早期研究脚本。根目录的 `run.py` 与第二版目录内的同名脚本用途不同。
