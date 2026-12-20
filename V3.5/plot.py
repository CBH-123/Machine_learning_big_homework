"""从已保存的历史账本绘制累计收益及分期差异。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from audit import read

ROOT = Path(__file__).resolve().parent
INK,MID,LIGHT = "#112F46","#516A7E","#DBE5EB"
GREEN,RED,BLUE = "#087A6B","#B84934","#3E5E91"


def draw(output):
    data=read(ROOT/"outputs/comparable/daily.csv")
    metrics=read(ROOT/"outputs/comparable/metrics.csv")
    table={(x["strategy"],x["period"]):x for x in metrics}
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei") if n in fonts),None)
    plt.rcParams.update({"font.family":font or "DejaVu Sans","axes.unicode_minus":False})
    def label(cn,en):
        return cn if font else en

    fig=plt.figure(figsize=(12.6,8.2), facecolor="white", dpi=142)
    fig.text(.075,.928,label("V3.5   |   回撤有所降低，累计收益落后于 V3",
                            "V3.5   |   Smaller drawdown, lower cumulative return"),color=INK,fontsize=20,weight="bold")
    fig.text(.076,.876,label("2023.01.03 – 2025.10.09     /     668 个交易日     /     单边手续费 0.05%     /     仅使用考核前历史",
                            "03 Jan 2023 – 09 Oct 2025    /    668 sessions    /    5 bp per side    /    Pre-assessment only"),
             color=MID,fontsize=11)
    ax=fig.add_axes([.083,.491,.875,.277])
    dates=[r["date"] for r in data]
    years=[1]+[i+1 for i in range(1,len(data)) if dates[i][:4]!=dates[i-1][:4]]
    ax.axvspan(years[-1],len(data),color="#EEF4F8",zorder=-3)
    ax.text(years[-1]+9,.06,label("2025 年截至 10 月 9 日","2025 through 9 Oct"),transform=ax.get_xaxis_transform(),
            color=MID,fontsize=9.5)
    for code,title,color in (("v3","V3",BLUE),("v35","V3.5",GREEN)):
        curve=np.r_[0.,[float(r[code+"_equity"])*1e-5-1 for r in data]]
        ax.plot(curve,color=color,label=f"{title}   {curve[-1]:.2%}",lw=1.65)
    ax.set_title(label("累计净收益","Cumulative return after fees"),fontsize=12,color=INK,loc="left",pad=12)
    ax.legend(loc="upper right",bbox_to_anchor=(1.,1.25),ncol=2,frameon=False,fontsize=11)
    ax.spines[:].set_visible(False)
    ax.set_xlim(0,len(data))
    ax.set_ylim(-.14,1.36)
    ax.set_yticks(np.arange(0,1.30,.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ticks=[1]+[i+1 for i in range(1,len(dates)) if dates[i][5:7] in ("01","07") and dates[i][5:7]!=dates[i-1][5:7]]+[len(data)]
    ax.set_xticks(ticks,[dates[i-1][:7].replace("-",".") for i in ticks])
    ax.tick_params(length=0,pad=7,labelsize=9.5,labelcolor=MID)
    ax.grid(axis="y",color=LIGHT,lw=.9)
    fig.text(.077,.378,label("V3.5 比 V3 改变了多少","V3.5 relative to V3"),color=INK,fontsize=12.5,weight="bold")
    captions=label(["2023","2024","2025 截至 10.09","全段"],["2023","2024","2025 to 9 Oct","Full period"])
    for i,key in enumerate(("net","dd")):
        sub=fig.add_axes([.17+.452*i,.123,.32,.171])
        desc=label(["净收益差，百分点","最大回撤差，百分点"],["Change in net return (pp)","Change in maximum drawdown (pp)"])
        sub.set_title(desc[i],loc="left",fontsize=10.5,color=MID,pad=10)
        vals=np.array([100*(float(table["v35",yr][key])-float(table["v3",yr][key])) for yr in ("2023","2024","2025","comparable")])
        maxval=max(abs(vals))
        colors=[GREEN if (z>0)==(i==0) else RED for z in vals]
        sub.axvline(0,color=MID,lw=.9)
        sub.barh(range(4),vals,height=.48,color=colors)
        sub.set_yticks(range(4),captions)
        sub.set_xticks([])
        sub.set_xlim(-1.5*maxval,1.5*maxval)
        sub.set_ylim(3.5,-.5)
        sub.spines[:].set_visible(False)
        sub.tick_params(length=0,pad=7,labelsize=9,labelcolor=MID)
        for j,value in enumerate(vals):
            sub.text(value+(.05 if value>0 else -.05)*maxval,j,f"{value:+.2f}",
                     ha="left" if value>0 else "right",va="center",color=colors[j],fontsize=10)
    fig.text(.076,.043,label("绿色表示改善。分年数据从年初空仓起算，全段连续计价。策略在 2022 年底以前的行情上开发。",
                           "Green indicates improvement. Annual accounts reset. The full period compounds across years."),
             fontsize=10,color=MID)
    fig.savefig(output)
    plt.close(fig)


if __name__=="__main__":
    draw(ROOT/"history.png")

