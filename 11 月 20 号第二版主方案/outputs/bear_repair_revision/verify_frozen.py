"""Evaluate the installed bear filter on independently frozen annual models."""
from datetime import date
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"holdout_2022"))
import reproduce as holdout
from reproduce import market_data,run,strategy,plt,dates,font_manager,PercentFormatter
from run_bear_upgrade import bear_filter


def frozen_for_year(rows,older,year):
    first=date(year,1,1)
    last=max(r["date"] for r in rows if r["date"].year==year)
    available=[r for r in rows if r["date"]<=last]
    original=holdout.FIRST
    try:
        holdout.FIRST=first
        forecasts=holdout.frozen_signals(available,older,last)
    finally:
        holdout.FIRST=original
    protected=run.policies(available,forecasts,("two_stage_midcap",))["two_stage_midcap"]
    return bear_filter(available,protected),protected


def evaluate(rows,series,year,variant,mode):
    orders=[r for r in series if r["target_date"].startswith(str(year))]
    if mode=="frozen":
        assert all(r["max_training_label_date"]<f"{year}-01-01" for r in orders)
    m, model_run=strategy.ledger(rows,variant,orders)
    stressed=strategy.backtest.replay(rows,orders,{"name":variant,"kind":"forecast_weight"},
                     rebalance_on_weight_change_only=True,fee_rate=2*holdout.features.FEE_RATE)
    strategy.backtest.verify_consensus_ledger(rows,orders,stressed)
    return {"year":year,"training":mode,**m,
            "double_fee_return":stressed["metrics"]["total_return"]},model_run["curve"]


def plot_curves(curves):
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    fig,axs=plt.subplots(2,2,figsize=(10.6,5.5),sharex="col",layout="constrained")
    for col,year in enumerate((2018,2022)):
        for variant,label,color,ls in (("old","第二版基线","#5c7592","--"),("upgrade","波动确认版","#006d61","-")):
            a=curves[year,variant]
            x=[dates.datestr2num(r["timestamp"][:10]) for r in a]
            axs[0,col].plot(x,[r["equity"]/10000 for r in a],c=color,ls=ls,lw=1.8,label=label)
            axs[1,col].plot(x,[r["drawdown"] for r in a],c=color,ls=ls,lw=1.5)
        axs[0,col].set_title(f"{year} 年｜滚动训练")
        axs[1,col].yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        axs[1,col].xaxis.set_major_locator(dates.MonthLocator(interval=2))
        axs[1,col].xaxis.set_major_formatter(dates.DateFormatter("%m 月"))
    for ax in axs.flat:
        ax.grid(axis="y",alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    axs[0,0].set_ylabel("账户资产（万元）")
    axs[1,0].set_ylabel("收盘回撤")
    axs[0,0].legend(loc="best",frameon=False)
    fig.savefig(OUT/"2018与2022策略回测对照.png",dpi=175,facecolor="white")
    plt.close(fig)


def main():
    rows,_=market_data.read_prices(holdout.PROJECT/"data/raw/SZ#399006.txt")
    archived=strategy.archive_signals(rows)
    rolling=run.policies(rows,archived,("two_stage_midcap",))["two_stage_midcap"]
    upgraded=bear_filter(rows,rolling)
    results=[]
    curves={}
    for y in (2018,2022):
        frozen, original=frozen_for_year(rows,[r for r in archived if r["target_date"]<f"{y}-01-01"],y)
        for mode,a,b in (("rolling",rolling,upgraded),("frozen",original,frozen)):
            for variant,orders in (("old",a),("upgrade",b)):
                m,curve=evaluate(rows,orders,y,variant,mode)
                results.append(m)
                if mode=="rolling":curves[y,variant]=curve
                print(y,mode,variant,*(f"{m[k]:.4%}" for k in ("total_return","max_drawdown","double_fee_return")))
    market_data.write_csv(OUT/"frozen_and_rolling.csv",results)
    plot_curves(curves)


if __name__=="__main__":
    with holdout.threadpool_limits(limits=1,user_api="blas"):
        main()
