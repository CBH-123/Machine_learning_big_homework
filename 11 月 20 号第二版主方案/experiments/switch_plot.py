"""Show the actual decision branch on each trading session, not just the model architecture."""
import os
from pathlib import Path
from itertools import groupby

from experiments.switch_review import OUT, SINGLE, MEAN, RULES
import settings
import strategy
os.environ.setdefault("MPLCONFIGDIR",str(settings.PROJECT_ROOT/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, patches
from matplotlib.ticker import PercentFormatter

INK, MUTED = "#152e45", "#435d72"
DUAL, RIDGE, MIX = "#00796b", "#86a5c8", "#d77429"
NAMES = ("原规则", "仅双模型", "比较相对收益", "连续两月确认")


def main():
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "font.size":10, "text.color":INK,
                         "xtick.color":MUTED, "ytick.color":INK, "axes.titlecolor":INK,
                         **{"axes.spines."+s:False for s in ("top","right","bottom","left")}})
    def read(stage,key):
        return strategy.read(OUT/f"{stage}_{key}.csv")
    daily = read("history","daily")+read("course","daily")
    fig = plt.figure(figsize=(12,8.4))
    fig.text(.04,.94,"什么时候用双模型，什么时候由岭回归接管？",fontsize=20,weight="bold")
    fig.text(.04,.892,"原规则与两月确认对照   /   2018 年首个交易日至 2026-10-23    ·    横轴按交易日排列",color=MUTED,fontsize=11)
    ax = fig.add_axes([.215,.607,.745,.176])
    groups = [(s,k) for s in (SINGLE,MEAN) for k in ("original","confirm2")]
    for i,(src,rule) in enumerate(groups):
        rows = [r for r in daily if r["source"]==src and r["rule"]==rule]
        states = [MIX if int(r["guard"]) else RIDGE if int(r["ridge"]) else DUAL for r in rows]
        start = 0
        for col, g in groupby(states):
            n = len(list(g))
            ax.barh(i,n,left=start,height=.65,color=col,linewidth=0)
            start += n
    ax.set_xlim(0,len(rows))
    ax.set_yticks(range(4),["默认种子 · 原规则","默认种子 · 两月确认","十次平均 · 原规则","十次平均 · 两月确认"])
    ax.invert_yaxis()
    ticks = [next(i for i,r in enumerate(rows) if r["date"].startswith(str(y))) for y in range(2018,2027)]
    ax.set_xticks(ticks,range(2018,2027))
    for x in ticks:
        ax.axvline(x,color="white",lw=.8,alpha=.65)
    ax.axvline(1883,color=INK,lw=1.2,ls="--")
    ax.text(1883,-.65,"考核开始",ha="center",size=10)
    ax.tick_params(length=0,pad=7)
    fig.legend(handles=[patches.Patch(color=c,label=t) for c,t in
                       [(RIDGE,"岭回归接管"),(MIX,"接管中启用分档保护"),(DUAL,"双模型决定仓位")]],
               loc="upper left",bbox_to_anchor=(.206,.87),ncol=3,frameon=False)
    fig.text(.04,.506,"考核前连续账户    /    2018 年初至 2025-10-09",size=14,weight="bold")
    stats = {(r["source"],r["rule"]):r for r in read("history","metrics") if r["period"]=="pre_course"}
    for x,key,title in ((.163,"total_return","累计净收益"),(.615,"max_drawdown","最大收盘回撤")):
        ax = fig.add_axes([x,.164,.318,.248])
        for j,(src,color) in enumerate(((SINGLE,DUAL),(MEAN,"#4b78af"))):
            for i,rule in enumerate(RULES):
                v = float(stats[src,rule][key])
                y = i+(j-.5)*.35
                ax.barh(y,v,height=.293,color=color)
                ax.text(v+(.022 if key=="total_return" else .003),y,f"{v:.2%}",va="center",size=9)
        ax.set_yticks(range(4),NAMES)
        ax.invert_yaxis()
        ax.set_xlim(0,2.32 if key=="total_return" else .38)
        ax.set_title(title,fontsize=12,loc="left",weight="bold",pad=12)
        ax.tick_params(length=0,pad=6)
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.26)
    fig.legend(handles=[patches.Patch(color=c,label=t) for c,t in
                       [(DUAL,"默认种子 2026"),("#4b78af","十次平均")]],
               loc="upper center",bbox_to_anchor=(.5,.12),ncol=2,frameon=False)
    fig.text(.04,.041,"上图颜色表示谁决定仓位，空仓日也计入。下图从 10 万元现金连续回测，单边费率 0.05%，各年不重新开户。",color=MUTED,size=10)
    fig.savefig(OUT/"routes.png",dpi=145,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
