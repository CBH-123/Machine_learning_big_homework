"""只从 V3.3 的历史账本绘制历史比较图。"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT=Path(__file__).resolve().parent
source=ROOT/"outputs/comparable"


def draw(output):
    with (source/"daily.csv").open(encoding="utf-8-sig") as f:
        daily=list(csv.DictReader(f))
    with (source/"metrics.csv").open(encoding="utf-8-sig") as f:
        metrics={r["strategy"]:r for r in csv.DictReader(f) if r["period"]=="comparable"}
    fonts={f.name for f in font_manager.fontManager.ttflist}
    cn=next((s for s in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei") if s in fonts),None)
    plt.rcParams.update({"font.family":cn or "DejaVu Sans","axes.unicode_minus":False})
    fig=plt.figure(figsize=(12,7),facecolor="white",dpi=142)
    ink="#142F45"
    top=fig.add_axes([.08,.49,.88,.285])
    bottom=fig.add_axes([.08,.235,.88,.17])
    caption="V3.3   |   历史累计收益提高，2025 年复核期略低于 V3" if cn else "V3.3   |   Higher historical return, lower return in 2025 review"
    fig.text(.075,.929,caption,fontsize=19,weight="bold",color=ink)
    dates=[r["date"] for r in daily]
    subtitle="交易日    /    单边费用 0.05%    /    未使用考核行情" if cn else "sessions    /    5 bp fee per side    /    Pre-assessment only"
    fig.text(.075,.875,f"{dates[0]}   —   {dates[-1]}     /     {len(dates)} {subtitle}",color="#526D80",fontsize=11)
    labels=("原版 V3","V3.3") if cn else ("V3","V3.3")
    cut=next(i for i,d in enumerate(dates) if d.startswith("2025"))
    for ax in (top,bottom):
        ax.axvspan(cut,len(dates),color="#EEF4FA",zorder=-1)
    top.text(cut+10,.04,"2025 年历史复核" if cn else "2025 review",transform=top.get_xaxis_transform(),
             color="#526D80",fontsize=9,va="bottom")
    for key,name,col in zip(("v3","stable_carry_sector"),labels,("#8D6084","#087E73")):
        returns=np.r_[0.,[float(r[key+"_equity"])/100000.-1 for r in daily]]
        dd=np.r_[0.,[-float(r[key+"_drawdown"]) for r in daily]]
        top.plot(returns,label=name,color=col,lw=1.8)
        bottom.plot(dd,color=col,lw=1.65)
    top.legend(loc="upper right",bbox_to_anchor=(1.0,1.24),ncol=2,frameon=False,fontsize=10)
    ticks=[1]+[i+1 for i in range(1,len(dates)) if dates[i][5:7] in ("01","07") and dates[i][5:7]!=dates[i-1][5:7]]+[len(dates)]
    for ax,label in [(top,"累计净收益" if cn else "Net return"),(bottom,"收盘回撤" if cn else "Drawdown")]:
        ax.set_title(label,fontsize=11,color=ink,loc="left",pad=10)
        ax.set_xlim(0,len(dates))
        ax.grid(axis="y",color="#D9E5EA",lw=.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=9,labelcolor="#526D80")
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xticks(ticks, [dates[i-1][:7].replace("-",".") for i in ticks])
    top.tick_params(labelbottom=False)
    with (ROOT/"outputs/review/metrics.csv").open(encoding="utf-8-sig") as f:
        review={r["strategy"]:r for r in csv.DictReader(f) if r["period"]=="review"}
    for i,(col,name) in enumerate(zip(("net","dd","review_net"),("全段累计净收益","全段最大收盘回撤","复核期单独起算净收益") if cn else
                                      ("Net return","Maximum drawdown","2025 review return"))):
        x=.08+i*.312
        fig.text(x,.12,name,color="#526D80",fontsize=10)
        for j,(k,c) in enumerate((("v3","#8D6084"),("stable_carry_sector","#087E73"))):
            val=review[k]["net"] if col=="review_net" else metrics[k][col]
            fig.text(x+j*.115,.062,f"{float(val):.2%}",fontsize=15,color=c,weight="bold")
    fig.savefig(output,dpi=142)
    plt.close(fig)


if __name__=="__main__":
    draw(ROOT/"history.png")
