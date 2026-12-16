"""Regenerate six figures using tracked data only. Run python paper/plots.py."""
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image

from verify import OUTPUTS, equity_curves, read, series

dest = Path(__file__).resolve().parent / "figures"
fonts = {font.name for font in font_manager.fontManager.ttflist}
cjk = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                              "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if name in fonts), None)
if not cjk:
    raise SystemExit("Install a Simplified Chinese font such as Noto Sans CJK SC.")
navy, teal, orange, gray, light = "#18364c", "#00776c", "#bf552b", "#677688", "#dae5e6"
plt.rcParams.update({'font.family':cjk,'font.size':8.4, 'figure.dpi':110,'axes.unicode_minus':False,'text.color':navy,
    'axes.edgecolor':'#acbec4','axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'lines.linewidth':1.35,
    'legend.frameon':False,'legend.fontsize':8.2,'axes.titleweight':'bold','pdf.fonttype':42})


def style(ax):
    ax.grid(axis='y',lw=.55,color=light)
    ax.tick_params(pad=3)


def frame(ratio=.618, w=3.26):
    return plt.subplots(figsize=(w,w*ratio))


def write(fig, name):
    width = 1500 if name in ('ablation','factors') else 2000
    fig.savefig(dest/(name+'.png'),dpi=(width+.04)/fig.get_figwidth(),facecolor='white')
    plt.close(fig)


def heat(mat, names, name, mx, fmt):
    from matplotlib.colors import LinearSegmentedColormap
    colors=LinearSegmentedColormap.from_list("strength",['#b94b2e','#f8f1e9','#f3f6f5','#c4e3db','#006b61'])
    fig,ax=frame(.618)
    fig.subplots_adjust(left=.246,right=.995,top=.862,bottom=.04)
    ax.imshow(mat,cmap=colors,vmin=-mx,vmax=mx,aspect='auto')
    ax.set_yticks(range(len(names)),names,fontsize=8.1)
    ax.set_xticks(range(3),['早期','历史期','考核期'],fontsize=8.1)
    ax.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,pad=3.5)
    ax.spines['bottom'].set_visible(False)
    for (i,j),v in np.ndenumerate(mat):
        ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=8.35,color='white' if abs(v)>.83*mx else navy)
    for x in [.5,1.5]:ax.axvline(x,c='white',lw=1.4)
    for x in np.arange(.5,len(names)-1):ax.axhline(x,c='white',lw=1.4)
    write(fig,name)


def plot_heatmaps():
    phases=['early','history','course']
    ic=read('research_evidence/factor_ic.csv')
    ids=['return_1','ma_gap_20','volatility_10','candle_body','upper_shadow','log_amount_change']
    vals=np.array([[float(next(v['rank_ic'] for v in ic if v['factor']==f and v['phase']==q and v['label']=='next_close')) for q in phases] for f in ids])
    heat(vals,['单日收益','均线偏离','波动率','K 线实体','上影线','成交额变化'],'factors',.18,'+.3f')
    abl=read('research_evidence/ablation.csv')
    vals=np.array([[100*float(next(v['difference_vs_full_total_return'] for v in abl if v['excluded']==k and v['phase']==phase)) for phase in phases] for k in ['returns','moving_average','volatility','candle','activity_position']])
    heat(vals,['收益滞后','均线偏离','波动率','K 线形态','量额位置'],'ablation',65,'+.2f')


def plot_prices():
    fig,ax=frame(.707)
    fig.subplots_adjust(left=.149,right=.931,top=.815,bottom=.145)
    pt=[r for r in read('coursework_evaluation/prediction_daily.csv') if r['period']=='course'][:40]
    for col,label,c,ls in [('actual_close','实际收盘',navy,'-'),('TCN_close','原始预测',orange,'--')]:
        ax.plot(np.arange(40),series(pt,col),color=c,label=label,ls=ls,lw=1.17,marker='o' if col=='actual_close' else '',ms=2)
    style(ax)
    ax.set_xlim(-.3,39.3)
    ax.set_xticks([0,10,20,30,39],[pt[i]['target_date'][5:].replace('-','/') for i in [0,10,20,30,39]],fontsize=7.5)
    ax.legend(loc='upper center',bbox_to_anchor=(.45,1.255),ncol=2,handlelength=1.65,columnspacing=1.6)
    write(fig,'price')


def plot_portfolio():
    fig, (a,b)=plt.subplots(2,1,figsize=(5.25,5.25*.618),sharex=True,gridspec_kw={'height_ratios':[1.65,1]})
    fig.subplots_adjust(left=.112,right=.936,top=.865,bottom=.119,hspace=.14)
    styles = {"final_guard": ("主策略", teal, "-"),
              "buy_hold_25": ("初始 25% 持有", gray, "--"),
              "buy_hold_100": ("满仓持有", orange, "-")}
    for i, (name, dates, e, dd) in enumerate(equity_curves()):
        label, c, ls = styles[name]
        x = np.arange(len(e))
        a.plot(x,e,label=label,c=c,ls=ls,zorder=4-i,lw=1.4 if not i else 1.05)
        b.plot(x,dd,c=c,ls=ls,zorder=4-i,lw=1.4 if not i else 1)
        if not i:
            lo=dd.argmin()
            hi=e[:lo].argmax()
            rec=next(j for j in range(lo,len(e)) if e[j]>=e[hi])
            for ax in (a,b):ax.axvspan(hi,rec,color=teal,alpha=.08,lw=0)
            a.scatter([hi,lo,rec],e[[hi,lo,rec]],s=10,color=teal,zorder=5)
            b.scatter([lo],[dd[lo]],color=teal,s=14,zorder=5)
            b.annotate(f'−{-dd[lo]:.2%}',(lo,dd[lo]),xytext=(-19,-18),textcoords='offset points',color=teal,ha='right',arrowprops=dict(arrowstyle='-',lw=.7,color=teal))
    for ax in (a,b):style(ax)
    a.set_ylabel('账户净值')
    a.set_yticks([.6,.8,1,1.2,1.4])
    a.set_ylim(.58,1.50)
    b.set_ylabel('收盘回撤')
    b.set_yticks([0,-.2,-.4])
    b.set_ylim(-.45,.038)
    b.yaxis.set_major_formatter(PercentFormatter(1,0))
    b.set_xlim(0,252)
    idx=[1,50,100,150,200,252]
    b.set_xticks(idx,[dates[i-1][2:10].replace('-','/') for i in idx],fontsize=7.4)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.53,1.013),columnspacing=1.25)
    write(fig,'portfolio')


def plot_votes():
    fig,a=frame(.707)
    fig.subplots_adjust(left=.169,right=.987,top=.807,bottom=.13)
    votes=read('research_evidence/vote_groups.csv')
    for j,(name,label,c) in enumerate([('early','早期','#9ab5c5'),('history','历史期',navy),('course','考核期',teal)]):
        v=series([r for r in votes if r['phase']==name],'mean_return')
        a.bar(np.arange(4)+(j-1)*.245,v,width=.234,color=c,label=label)
    a.set_xticks(range(4),['均空仓','仅效用','仅 TCN','均持有'],fontsize=8)
    a.set_yticks([-.006,-.003,0,.003,.006])
    a.yaxis.set_major_formatter(PercentFormatter(1,1))
    a.set_ylim(-.0078,.0076)
    a.axhline(0,c=gray,lw=.65)
    style(a)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,1.02),ncol=3,handlelength=1.1,columnspacing=1.4,handletextpad=.45)
    write(fig,'votes')


def plot_random_timing():
    fig,b=frame(.707)
    fig.subplots_adjust(left=.161,right=.983,top=.927,bottom=.213)
    samples=read('research_evidence/random_timing.csv')
    r=series(samples,'total_return')
    d=series(samples,'max_drawdown')
    result=json.loads((OUTPUTS/'research_evidence/summary.json').read_text(encoding='utf8'))['random_timing']
    rr=result['total_return']['actual']
    dd=result['max_drawdown']['actual']
    assert ((r>=rr)&(d<=dd)).sum()==4
    b.scatter(d,r,s=2,alpha=.22,color=teal,edgecolor='none')
    b.axvline(dd,color=orange,ls='--',lw=.65)
    b.axhline(rr,color=orange,ls='--',lw=.65)
    b.scatter(dd,rr,s=47,c=orange,marker='*',zorder=10)
    b.text(.23,.85,'主策略',color=orange,fontsize=8.5,transform=b.transAxes)
    b.set_xlabel('最大回撤',fontsize=8.2,labelpad=1.4)
    b.text(-.16,1.02,'净收益',transform=b.transAxes,fontsize=7.7)
    b.set_xticks([0,.15,.30,.45])
    b.set_xlim(0,max(.51,d.max()+.01))
    b.set_yticks([-.4,-.2,0,.2,.4,.6])
    b.set_ylim(min(-.55,r.min()-.02),max(.67,r.max()+.015))
    for axis in [b.xaxis,b.yaxis]:axis.set_major_formatter(PercentFormatter(1,0))
    style(b)
    write(fig,'random')


if __name__ == "__main__":
    dest.mkdir(exist_ok=True)
    plot_heatmaps()
    plot_prices()
    plot_portfolio()
    plot_votes()
    plot_random_timing()
    for file in sorted(dest.glob('*.png')):
        with Image.open(file) as im:
            ratio = im.height / im.width
            assert ratio in (.618, .707)
            print(file.stem, ratio)
