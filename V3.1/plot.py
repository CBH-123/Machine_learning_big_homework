"""从本次的 daily.csv 作图，不读取其他版本或更改任何预测。"""
import csv
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np


def draw(dest):
    dest = Path(dest)
    with (dest/"daily.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei") if f in fonts), None)
    plt.rcParams.update({"font.family": cn or "DejaVu Sans", "axes.unicode_minus": False})
    days = [date.fromisoformat(r["date"]) for r in rows]
    x = np.arange(len(days)+1)
    ticks = [i+1 for i,d in enumerate(days) if i == 0 or d.month != days[i-1].month]
    ticks = ticks[::max(1, int(np.ceil(len(ticks)/8)))]
    if ticks[-1] > len(days)*.94:
        ticks = ticks[:-1]
    ticks.append(len(days))
    names = {"close":"收盘预测","open":"开盘预测","size_open":"仅分仓用开盘预测","hold":"买入持有"} if cn else {
        "close":"Close","open":"Open to open","size_open":"Open for sizing","hold":"Buy and hold"}
    colors = {"close":"#176AAB","open":"#078168","size_open":"#B06027","hold":"#8595A7"}
    ink = "#193047"
    fig = plt.figure(figsize=(12,7.6), dpi=150, facecolor="white")
    fig.text(.072,.942,"V3.1   |   创业板指数增强" if cn else "V3.1   |   ChiNext",weight="bold",fontsize=19,color=ink)
    fig.text(.072,.891,f"{days[0]}   —   {days[-1]}     /     "+(f"{len(days)} 个交易日     /     单边费用 0.05%" if cn else
        f"{len(days)} sessions     /     0.05% fee per side"),color="#50677C",fontsize=11)
    ax = fig.add_axes([.078,.413,.889,.347])
    dd = fig.add_axes([.078,.117,.889,.208], sharex=ax)
    for i,(key,label) in enumerate(names.items()):
        eq = np.r_[100000., [float(r[key+"_equity"]) for r in rows]]
        dr = np.r_[0., [-float(r[key+"_drawdown"]) for r in rows]]
        col = colors[key]
        left = .078 + i*.226
        fig.text(left,.825,label,fontsize=11,color=col,weight="bold")
        fig.text(left,.787,f"{eq[-1]/100000-1:+.2%}   /   {abs(dr.min()):.2%}",color=ink,fontsize=11)
        for area, values in ((ax,eq/10000), (dd,dr)):
            area.plot(x,values,lw=1.85 if i<2 else 1.25,color=col,
                      ls="--" if i==2 else "-",zorder=5-i)
    for area in (ax,dd):
        area.grid(axis="y",color="#DCE6ED",linewidth=.8)
        area.tick_params(axis="both",length=0,labelsize=9,pad=7,labelcolor="#516779")
        area.spines[:].set_visible(False)
        area.set_xlim(0,len(rows))
    ax.tick_params(labelbottom=False)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    dd.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    dd.set_xticks(ticks,[days[i-1].strftime("%Y.%m") for i in ticks])
    dd.set_title("收盘回撤" if cn else "Closing drawdown",loc="left",fontsize=11,color=ink,pad=9)
    fig.text(.078,.027,"上图为账户资产（万元）。各组数字依次为区间净收益与最大收盘回撤。" if cn else
             "Top chart in CNY 10,000. Figures show net return / maximum closing drawdown.",color="#50677C",fontsize=10)
    fig.savefig(dest/"comparison.png",dpi=150)
    plt.close(fig)

