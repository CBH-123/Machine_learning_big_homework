"""Generate the compact Chinese figure for the review follow-up."""
from pathlib import Path
from statistics import median
import os

import settings
import strategy
from experiments.close_ensemble import OUT, SINGLE, MEAN, MEMBERS, MAIN

os.environ.setdefault("MPLCONFIGDIR", str(settings.PROJECT_ROOT / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter

INK, TEAL, BLUE, RUST, SOFT = "#142E42", "#00776D", "#4266A7", "#B84B30", "#536A7A"


def read(stem):
    return strategy.read(OUT/(stem+".csv"))


def style(ax, title):
    ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=15, color=INK)
    ax.grid(axis="x", color="#dce6ea", linewidth=.75)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def main():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "text.color": INK,
                        "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": INK,
                        **{"axes.spines."+side: False for side in ("top", "right", "bottom", "left")}})
    fig = plt.figure(figsize=(12, 8.5), facecolor="white")
    fig.text(.045, .94, "十次训练，交易结果有多大差别？", size=21, weight="bold")
    fig.text(.046, .899, "考核期  2025-10-10 至 2026-10-23     ·     上图左侧编号为随机种子     ·     10 万元起步，单边费用 0.05%，回撤按收盘计算",
             size=11, color=SOFT)
    scores = {r["model"]: r for r in read("course_results") if r["branch"] == MAIN}
    idx = [*MEMBERS, MEAN]
    labels = [s+("   默认" if s == SINGLE else "") for s in MEMBERS]+["十次平均"]
    colors = [TEAL if s == SINGLE else BLUE if s == MEAN else "#91A9BA" for s in idx]
    for x, field, heading in ((.131, "total_return", "考核期扣费收益"), (.623, "max_drawdown", "考核期最大回撤")):
        ax = fig.add_axes([x, .487, .332, .32])
        vals = [float(scores[s][field]) for s in idx]
        style(ax, heading)
        ax.barh(range(len(idx)), vals, height=.57, color=colors)
        ax.set_yticks(range(len(idx)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals)*1.24)
        for i, v in enumerate(vals):
            ax.text(v+max(vals)*.022, i, f"{v:.2%}", color=INK, ha="left", va="center", size=9)
        mid = median(vals[:-1])
        ax.text(1, 1.06, f"单次中位数  {mid:.2%}", color=RUST, transform=ax.transAxes, ha="right", size=10)
    ax = fig.add_axes([.131, .135, .332, .205])
    style(ax, "四种投票后的平均涨跌")
    votes = [r for r in read("vote_groups") if r["period"] == "course"]
    for i, r in enumerate(votes):
        value = float(r["mean_gross_return"])
        ax.barh(i, value, height=.54, color=TEAL if value > 0 else RUST)
        ax.text(value+(.00024 if value >= 0 else -.00024), i, f"{value:+.3%}",
                ha="left" if value > 0 else "right", va="center", size=9)
    ax.axvline(0, color=SOFT, lw=.8)
    ax.set_yticks(range(4), [f"{n}  {r['intervals']} 次" for n,r in
                  zip(("两票持有", "仅 TCN", "仅效用", "两票都空"), votes)])
    ax.invert_yaxis()
    ax.set_xlim(-.011, .011)
    ax.set_xticks([-.01, -.005, 0, .005, .01])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax = fig.add_axes([.623, .135, .332, .205])
    style(ax, "考核前的决策分歧率")
    rates = [next(r for r in read(name) if r["period"] == "pre_course")
             for name in ("history_stability", "disjoint_votes")]
    for i, (row, label, color) in enumerate(zip(rates, ("单次训练", "两组各取五次平均"), (TEAL, BLUE))):
        for j, key in enumerate(("tcn", "dual", "fallback")):
            y = j+(i-.5)*.31
            value = float(row[key])
            ax.barh(y, value, height=.26, color=color, label=label if not j else None)
            ax.text(value+.005, y, f"{value:.2%}", va="center", size=9)
    ax.set_yticks(range(3), ["TCN 持有票", "双模型同意", "备用接管"])
    ax.set_xlim(0, max(float(row[key]) for row in rates for key in ("tcn","dual","fallback"))*1.35)
    ax.invert_yaxis()
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.45, -.12), fontsize=9)
    fig.text(.045, .048, "左下为默认种子在考核期的开盘至下一开盘毛收益。右下为 2018 年至 2025-10-09 的逐日分歧比例，每种五对五分法中两组互不重叠。", size=9, color=SOFT)
    fig.text(.045, .022, "十次平均先合成每天的预测，再按原规则交易。十次训练共用同一段行情，仅用于检查结果对随机初始化的敏感性。", size=9, color=SOFT)
    fig.savefig(OUT/"review.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
