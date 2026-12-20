# 维护、核对与课程交付

[仓库首页](../README.md) · [作业要求](coursework.md) · [历史实验对照](v3-experiments.md)

## 从哪里开始

在仓库根目录执行命令。推荐 Python 3.12，Windows 下可先运行 `python -m venv .venv` 和 `.\.venv\Scripts\Activate.ps1`。根目录的 `requirements.txt` 对应早期模型，第二版及 V3 均有自己的依赖文件。

| 目的 | 命令 | 范围 |
|---|---|---|
| 日常检查 | `python -B check_project.py` | 标准库，校验快照、历史输入、存量账本、首页数字、本地链接及打包工具 |
| 提交前测试 | `python -B check_project.py --history` | 增加 V3.2 至 V3.7 的历史单元测试 |
| 重建历史结果 | `python -B check_project.py --rebuild-history` | 包含前两项，再运行六个历史目录的 `verify.py` |

后两项先运行 `python -m pip install -r V3.7/requirements.txt`。六个目录共用同一组历史测试依赖。此次在 Windows、Python 3.12.10、NumPy 2.5.3、SciPy 1.16.3、threadpoolctl 3.8.0、tzdata 2025.3、Matplotlib 3.10.7 上验证。CI 依照原版依赖范围安装，具体版本可能不同。

[自动检查](../.github/workflows/check.yml)在推送、拉取请求和手动触发时执行 `--history`，并检查已跟踪文件是否改变。历史测试按版本独立启动子进程，临时目录只复制对应清单中的文件。根目录直接使用默认的 unittest 发现机制无法覆盖各版测试。

## 检查边界

- **归档完整性**　[快照索引](../maintenance/snapshots.json)对应维护前的提交 `e4ca069`。V3 至 V3.7 沿用各目录的原始清单。第二版使用[单独清单](../maintenance/v2.sha256)，文本先统一换行，PNG 和 PDF 逐字节校验。校验失败时先用 `git status --short` 和 `git diff` 定位差异，保留现场，避免直接刷新清单掩盖改动。
- **输入时间**　逐行检查 V3、V3.1 的历史分区及 V3.2 至 V3.7 的数据目录。境内截至 2025-10-09，海外截至当地 2025-10-08，历史 TCN 的训练截止日必须早于预测日。日期检查不能证明外部行情从未修订，也不能证明历次人工决策都未见过考核成绩。
- **只读对账**　从 V3 的现有成交单和每日资产核算 T+1、费用、终值与最大回撤。V3.7 调用[只读程序](../V3.7_冻结考核/check_result.py)，并核对冻结协议与历史代码的关系。V2 和 V3.1 校验归档及首页指标，不重放其交易。检查会读取存档做哈希或核账，不会调用考核入口。
- **输出隔离**　新研究另建目录。部分旧脚本默认会写入 `outputs/`。第二版的 `run.py`、`compare.py` 如需单独复现，务必通过 `--out` 指定不同的 `.cache/` 子目录。两者涉及考核期，日常维护无需执行。[第二版完整记录](../SECOND_VERSION.md)保留了相关命令。
- **文档**　检查仓库首页四行成绩与存档是否一致，并检查各版说明、论文说明和文档中 Markdown 本地链接的目标文件。PDF 内文、外部网址与最终署名仍需人工核对。

## 打包与交付

只打包有对应课程论文的版本。V2 配[七页修订稿](../paper/创业板指数增强研究_修订版.pdf)，V3 配[五页报告](../十二月十九号%20V3版本/report/创业板指数增强_滚动预测与回测.pdf)。两个版本均包含本版原始数据和存档，独立于其他版本。交付包包含考核期数据，不应用作新实验的历史输入。

1. 先运行检查。若要试打包，使用 `python -B package_coursework.py --version V3`，输出为 `dist/coursework-V3.zip`。第二版将版本号改为 `V2`。
2. 另存一份同版 PDF 填写组员信息。第二版可从[可编辑稿](../paper/创业板指数增强研究_修订版.docx)导出。V3 的表单和重新导出步骤见[该版说明](../十二月十九号%20V3版本/README.md)。保留原始文件。
3. 使用新文件名打包正式副本，例如 `python -B package_coursework.py --version V3 --report "dist/已署名.pdf" --out "dist/V3-final.zip"`。程序检查 PDF 文件头和结束标记，无法确认内容是否与版本匹配。
4. 解压后核对外层 `课程报告.pdf` 的姓名、学号、页数和成绩。V3 子目录内的原始报告保留用于校验。进入该目录运行 `python -B verify.py` 仅核对文件，无需回放。发送前按[课程原件](2026_Coursework_Chinese.docx)核对提交方式。

打包按已验证清单选取文件，忽略本地缓存和未登记文件，生成外层 SHA-256 清单并逐项回读压缩包。第二版包内说明中指向包外论文资料的链接改为对应提交的 GitHub 地址，访问这些补充资料需要仓库权限。工具拒绝覆盖已有文件。`dist/` 已从 Git 排除，请将带有个人信息的提交副本放在此处。
