"""仅从已生成的账本绘制历史比较图。"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from audit import read

ROOT=Path(__file__).resolve().parent
INK,MID,GRID="#102B43","#476278","#DDE6EC"
TEAL,BLUE,RED="#007968","#4065A0","#B3442B"


def draw(output):
    path=ROOT/"outputs/comparable"
    data=read(path/"daily.csv")
    table={(r["period"],r["strategy"]):float(r["net"]) for r in read(path/"metrics.csv")}
    fonts={f.name for f in font_manager.fontManager.ttflist}
    font=next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei") if n in fonts),None)
    plt.rcParams.update({"font.family":font or "DejaVu Sans","axes.unicode_minus":False})
    def text(cn,en):
        return cn if font else en

    fig=plt.figure(figsize=(13,8.2),dpi=140,facecolor="white")
    fig.text(.074,.924,text("V3.6 各期收益均高于 V3，日历信息在 2025 年的贡献转负",
                            "V3.6 led V3 in each period. The calendar effect reversed in 2025."),
             color=INK,fontsize=19,weight="bold")
    fig.text(.075,.872,text("2023.01.03 – 2025.10.09     /     668 个交易日     /     单边手续费 0.05%     /     仅含考核前历史",
                            "03 Jan 2023 – 09 Oct 2025     /     668 sessions     /     5 bp per side     /     Pre-assessment history"),
             color=MID,fontsize=11)
    ax=fig.add_axes([.083,.48,.855,.285])
    dates=[r["date"] for r in data]
    year25=next(i+1 for i,d in enumerate(dates) if d.startswith("2025"))
    ax.axvspan(year25,len(data),color="#EFF5F8",zorder=-2)
    ax.axvline(year25,color="#B0C4CF",lw=1,linestyle="--")
    ax.text(year25+10,.07,text("锁定后历史复核","Historical review"),transform=ax.get_xaxis_transform(),
            color=MID,fontsize=9.5)
    for k,label,c in (("v3","V3",BLUE),("v36","V3.6",TEAL)):
        curve=np.r_[0.,[float(r[k+"_equity"])/100000-1 for r in data]]
        ax.plot(curve,label=f"{label}   {curve[-1]:.2%}",color=c,lw=1.9)
    ax.set_title(text("累计净收益","Cumulative net return"),loc="left",fontsize=12.5,weight="bold",color=INK,pad=14)
    ax.legend(loc="upper right",bbox_to_anchor=(1.018,1.27),frameon=False,ncol=2,fontsize=11)
    ax.spines[:].set_visible(False)
    ax.set_xlim(0,len(data))
    ax.set_ylim(-.16,1.68)
    ax.set_yticks(np.arange(0,1.61,.30))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ticks=[1]+[i+1 for i in range(1,len(dates)) if dates[i][5:7] in ("01","07") and dates[i][5:7]!=dates[i-1][5:7]]+[len(data)]
    ax.set_xticks(ticks,[dates[i-1][:7].replace("-",".") for i in ticks])
    ax.tick_params(length=0,pad=8,labelsize=9.5,labelcolor=MID)
    ax.grid(axis="y",color=GRID,lw=.9)
    captions=text(["2023","2024","2025 至 10 月 9 日"],["2023","2024","2025 to 9 Oct"])
    for i,ref in enumerate(("v3","control")):
        left=.165+i*.45
        sub=fig.add_axes([left,.145,.32,.165])
        sub.set_xlim(-1.3,9.6 if not i else 4.6)
        sub.set_ylim(2.55,-.55)
        titles=text(["V3.6 比 V3 多赚了多少","日历信息贡献了多少"],
                    ["V3.6 vs V3","V3.6 vs the model without calendar inputs"])
        fig.text(left-.09,.359,titles[i],fontsize=12,color=INK,weight="bold")
        values=np.array([100*(table[y,"v36"]-table[y,ref]) for y in ("2023","2024","2025")])
        colors=[TEAL if v>0 else RED for v in values]
        sub.axvline(0,color=MID,lw=.9)
        sub.barh(range(3),values,height=.44,color=colors)
        sub.set_yticks(range(3),captions)
        sub.set_xticks([])
        sub.spines[:].set_visible(False)
        sub.tick_params(length=0,pad=7,labelsize=9.5,labelcolor=MID)
        for j,v in enumerate(values):
            sub.annotate(f"{v:+.2f}",(v,j),xytext=(6 if v>0 else -6,0),textcoords="offset points",
                         color=colors[j],va="center",ha="left" if v>0 else "right",fontsize=10.5,weight="bold")
    fig.text(.075,.079,text("下图为分年净收益差，单位为百分点。右图用 V3.6 减去同一规则下去掉日历信息的收益。",
                            "Bars show annual return differences in percentage points. The control uses the same rule without calendar inputs."),
             fontsize=10,color=MID)
    fig.text(.075,.042,text("分年账户年初空仓，累计曲线跨年连续计价。2023 和 2024 年参与了方案选择。",
                            "Annual accounts reset. The curve compounds across years. The 2023 and 2024 data were used for development."),
             fontsize=10,color=MID)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".cache/history.png")
    draw(p.parse_args().out)

