# 基于时序卷积与交易效用的创业板指数增强

[阅读 5 页报告](ChiNext_Report.pdf) · [LaTeX 主文件](main.tex) · [课程题目](../docs/2026_Coursework_Chinese.docx)

另有 [Word 融合稿](创业板指数增强研究_课程论文融合稿.docx)及[网络对照复算](融合稿实验复核.md)。融合稿表 2 和摘要与历史实现的复算有差异，见[逐项记录](fusion_check.csv)。运行 `python paper/verify_fusion.py` 查看差异。

本文对应题目一。考核期为 2025-10-10 至 2026-10-23。实验证据来自仓库第二版主方案（基线提交 `a9f756a`）。本文没有修改策略或重新选择交易参数。开发期间已查看考核期表现，结果用于回顾性分析。

## 本地编译

提交前请在 [authors.tex](authors.tex) 将提交人和其他组员占位文字换成真实姓名。正文分为五个文件，参考文献在 [第五节](05-evidence.tex) 末尾。仓库已包含全部图片。进入 `paper` 目录后，用安装了中文宏包和 Fandol 字体的 TeX Live 编译两次以解析引用。

```sh
xelatex -halt-on-error -jobname=ChiNext_Report main.tex
xelatex -halt-on-error -jobname=ChiNext_Report main.tex
```

也可以运行 `tectonic main.tex`，将生成的 `main.pdf` 另存为 `ChiNext_Report.pdf`。不同字体版本可能影响分页。

## 核对实验

从仓库根目录运行以下命令。第一条依赖 NumPy，第二条另需 Matplotlib、Pillow 和中文字体（如微软雅黑或 Noto Sans CJK SC）。这两步读取已提交的原始行情和实验记录，无需训练模型。第二步会更新六张配图，高宽比为 0.618 或 0.707。

```sh
python paper/verify.py
python paper/plots.py
```

| 论文内容 | 第二版主方案下的主要数据文件 |
|---|---|
| 因子相关和分组重训 | `outputs/research_evidence/factor_ic.csv`、`ablation.csv` |
| 价格误差、重抽样区间 | `outputs/coursework_evaluation/prediction_daily.csv`、`outline_evidence.json` |
| 同口径比较、入场门槛和成本 | `outputs/unified_comparison/comparison.csv`、`input_signals.csv`、`cost_sensitivity.csv` |
| 持仓、收益分解、日内最低估值 | `data/raw/SZ#399006.txt` 和 `outputs/coursework_evaluation/` 下的 `course_daily.csv`、`course_trades.csv` |
| 投票分组、交易盈亏与随机择时 | `outputs/research_evidence/vote_groups.csv`、`round_trips.csv`、`random_timing.csv` |

6.78% 以收盘资产及初始资金计算。7.39% 以开盘成交后的份额按当日最低点估值，与此前最高收盘资产比较。日线不能识别盘中高低点的先后顺序。极端交易日的排序只用于事后解释。

对数收益按当日开盘成交后的持仓拆成当日开盘至收盘、当日收盘至下一开盘两段。考核期末空仓，共 41 笔往返，每笔扣除 `log((1+f)/(1-f))` 的对数成本。核对脚本用未舍入值还原期末资产。
