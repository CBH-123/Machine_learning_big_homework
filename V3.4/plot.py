"""从保存好的逐日账本和延持核算结果绘图。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
from audit import read

ROOT = Path(__file__).resolve().parent
INK, MID, LIGHT = "#112E45", "#496276", "#DDE6EA"
GREEN, CORAL, BLUE = "#007F73", "#B54935", "#3F618D"


def draw(path):
    days = read(ROOT/"outputs/comparable/daily.csv")
    events = read(ROOT/"evidence/episodes.csv")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((s for s in ("Microsoft YaHei","Noto Sans CJK SC","PingFang SC","SimHei") if s in fonts),None)
    plt.rcParams.update({"font.family":cn or "DejaVu Sans","axes.unicode_minus":False})
    fig = plt.figure(figsize=(13,8.1),facecolor="white",dpi=140)
    def note(x,y,zh,en,**kw):
        fig.text(x,y,zh if cn else en,**kw)
    note(.073,.932,"V3.4   |   历史收益领先，优势集中在三次延持",
         "V3.4   |   Three trades account for the historical lead",color=INK,fontsize=21,weight="bold")
    note(.075,.888,"2023.01.03 – 2025.10.09      /      668 个交易日      /      单边手续费 0.05%      /      仅使用考核前历史",
         "03 Jan 2023 – 09 Oct 2025     /     668 sessions     /     5 bp fee per side     /     Pre-assessment only",
         color=MID,fontsize=11)
    main=fig.add_axes([.08,.493,.874,.281])
    bottom=fig.add_axes([.08,.156,.874,.187])
    for ax in (main,bottom):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color=LIGHT,lw=.9)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=8,labelsize=9,labelcolor=MID)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    dates = [r["date"] for r in days]
    cut = next(i for i,d in enumerate(dates) if d[:4]=="2025")
    main.axvspan(cut,len(days),color="#EDF3F8",zorder=-1)
    main.text(cut+10,.046,"2025 年历史复核" if cn else "2025 review",transform=main.get_xaxis_transform(),
              color=MID,fontsize=10)
    for key,name,color in (("v3","V3",BLUE),("v33","V3.3","#AD8951"),("v34","V3.4",GREEN)):
        ret = np.r_[0.,[float(d[key+"_equity"])/100000.-1 for d in days]]
        main.plot(ret,color=color,lw=1.75,label=f"{name}   {ret[-1]:.2%}")
    main.legend(loc="upper right",ncol=3,frameon=False,bbox_to_anchor=(1.01,1.26),fontsize=10)
    main.set_title("累计净收益" if cn else "Cumulative net return",loc="left",fontsize=13,color=INK,pad=14)
    ticks=[1]+[i+1 for i in range(1,len(days)) if dates[i][5:7] in ("01","07") and dates[i][5:7]!=dates[i-1][5:7]]+[len(days)]
    main.set_xticks(ticks,[dates[i-1][:7].replace("-",".") for i in ticks])
    main.set_xlim(0,len(days))
    main.set_ylim(-.14,1.62)
    main.set_yticks(np.arange(0.,1.6,.3))
    labels = [t["date"][2:].replace("-",".") for t in events]
    values = [float(t["relative_advantage"]) for t in events]
    bottom.set_title("每次多持有一天，相对 V3 的净资产变化" if cn else "One extra holding day · net change relative to V3",
                     loc="left",fontsize=13,color=INK,pad=13)
    bottom.axvspan(len(values)-1.5,len(values)-.5,color="#EDF3F8",zorder=-1)
    bottom.bar(range(len(values)),values,width=.54,color=[GREEN if x>=0 else CORAL for x in values])
    bottom.axhline(0,color=MID,lw=.8)
    bottom.set_xlim(-.5,len(values)-.5)
    bottom.set_ylim(-.033,.059)
    bottom.set_yticks([-.02,0,.02,.04])
    bottom.set_xticks(range(len(values)),labels,rotation=32,ha="right",rotation_mode="anchor",fontsize=8.8)
    for i,x in enumerate(values):
        bottom.text(i,x+(.003 if x>0 else -.003),f"{x:+.2%}",color=GREEN if x>=0 else CORAL,
                    fontsize=8.7,ha="center",va="bottom" if x>0 else "top")
    note(.077,.028,"16 次延持中有 10 次获益。去掉贡献最大的 3 次，V3.4 期末净资产比 V3 低约 0.03%。",
         "10 of 16 extensions helped. Without the best three, V3.4 finished about 0.03% below V3.",
         color=MID,fontsize=10.5)
    fig.savefig(path)
    plt.close(fig)


if __name__=="__main__":
    draw(ROOT/"history.png")

