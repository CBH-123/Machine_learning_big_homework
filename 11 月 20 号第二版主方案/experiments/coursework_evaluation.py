"""Audit forecast quality and strategy performance for the second submission."""
from pathlib import Path
from itertools import groupby

from settings import FORECAST, PERIODS, TRADING, output_dir

OUT = output_dir("coursework_evaluation")
from experiments import bear_market_2022 as bear
from experiments.bear_market_2022 import holdout, market_data, strategy, tcn, np, plt, font_manager, dates, PercentFormatter
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HISTORY = PERIODS["history"]
COURSE = strategy.PERIODS["course"]
TREND_RULE = ("momentum", 252, 10, 0.0, "daily")
NAMES = {
    "buy_hold":"买入持有", "fixed_25":"固定 25% 仓位", "ma20":"20 日均线", "tcn_only":"仅 TCN",
    "utility_only":"仅效用模型", "ridge_only":"仅备用岭回归", "consensus":"双模型一致",
    "submitted":"第二版主方案", "trend_filter":"第二版加趋势过滤"
}


def targets(records, period):
    return [r for r in records if period[0] <= r["target_date"] <= period[1]]


def ridge_forecast(rows, signals):
    x = holdout.features.build_features(rows)
    close = np.array([r["close"] for r in rows])
    actual = close[1:]/close[:-1]-1
    index = {str(r["date"]):i for i,r in enumerate(rows)}
    forecast = []
    for offset,r in enumerate(signals):
        i = index[r["asof_date"]]
        assert str(rows[i+1]["date"]) == r["target_date"]
        assert r["max_training_label_date"] <= r["fit_asof"] <= r["asof_date"] < r["target_date"]
        if offset % holdout.features.REFIT_EVERY == 0:
            lo = i-holdout.features.TRAIN_WINDOW
            assert lo >= 0 and rows[i]["date"].isoformat() == r["asof_date"]
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            # Returns sliced up to i-1 use price closes no later than i.
            model.fit(x[lo:i],actual[lo:i])
            fit_date = r["asof_date"]
        forecast.append(dict(target_date=r["target_date"],asof_date=r["asof_date"],
                             fit_asof=fit_date,max_training_label_date=fit_date,close_asof=float(close[i]),
                             actual_close=float(close[i+1]),ridge_return=float(model.predict(x[i:i+1])[0]),
                             tcn_return=float(r["predicted_close"])/close[i]-1))
    return forecast


def prediction_tables(rows, archived):
    periods = {"history":ridge_forecast(rows,targets(archived,HISTORY)),
               "course":ridge_forecast(rows,targets(archived,COURSE))}
    first = periods["course"][0]
    assert first["max_training_label_date"] < COURSE[0]
    variants = {"naive":(0.,0.),"TCN":(1.,0.),"ridge_price":(0.,1.),
                "TCN_shrink25":(FORECAST.shrink,0.),"TCN_shrink50":(.5,0.),"TCN_Ridge_equal":(.5,.5)}
    points, metrics = [],[]
    for period, signals in periods.items():
        for label,(a,b) in variants.items():
            pred=np.array([(1+a*r["tcn_return"]+b*r["ridge_return"])*r["close_asof"] for r in signals])
            actual=np.array([r["actual_close"] for r in signals])
            prev=np.array([r["close_asof"] for r in signals])
            error=pred-actual
            metrics.append(dict(period=period,model=label,n=len(pred),mae_points=np.abs(error).mean(),
                                rmse_points=np.sqrt((error**2).mean()),
                                mae_return=np.abs(error/prev).mean(),
                                direction_accuracy=(np.mean(np.sign(pred-prev)==np.sign(actual-prev))
                                                    if label != "naive" else "")))
        for r in signals:
            chosen_predictions = {label+"_close":(1+a*r["tcn_return"]+b*r["ridge_return"])*r["close_asof"]
                                  for label,(a,b) in variants.items()}
            points.append(dict(period=period, **r, **chosen_predictions))
    score = [r for r in metrics if r["period"]=="history"]
    chosen = min(score,key=lambda r:r["rmse_points"])["model"]
    tcn.write_json(OUT/"protocol.json",dict(price_candidate=chosen,
        ranking="Lowest price RMSE on 2023 through 2025-10-09; fixed weights and same target dates.",
        first_course_fit=first["fit_asof"], dates_checked=len(points),
        always_up_direction_accuracy={k:sum(r["actual_close"]>r["close_asof"] for r in v)/len(v)
                                      for k,v in periods.items()},
        price_calibration_changes_orders=False,
        scope="Retrospective comparison; coursework results had already been examined during development."))
    market_data.write_csv(OUT/"prediction_metrics.csv",metrics)
    market_data.write_csv(OUT/"prediction_daily.csv",points)


def portfolio_tables(rows, archived):
    main = holdout.run.policies(rows,archived,(bear.MAIN,))[bear.MAIN]
    adjusted = bear.apply_filter(main,TREND_RULE,bear.regime_inputs(rows))
    course = targets(main,COURSE)
    prev = {str(r["date"]):i for i,r in enumerate(rows)}
    close = np.array([r["close"] for r in rows])
    scores = [{**r,"predicted_return":float(r["predicted_close"])/close[prev[r["asof_date"]]]-1} for r in course]
    tcn_votes = strategy.weighted_forecasts(scores,"buffer")
    utility_votes = holdout.utility.utility_decisions(rows,*map(holdout.date.fromisoformat,COURSE))
    for r,a,b in zip(course,tcn_votes,utility_votes,strict=True):
        assert r["target_date"]==a["target_date"]==b["target_date"]
        assert r[strategy.BASE] == a["strategy_weight"]*b["strategy_weight"]
    weights = {
        "buy_hold":[1.]*len(course),"fixed_25":[.25]*len(course),
        "ma20":[float(close[i]>=close[i-19:i+1].mean()) for r in course if (i:=prev[r["asof_date"]])>=19],
        "tcn_only":[r["strategy_weight"] for r in tcn_votes],"utility_only":[r["strategy_weight"] for r in utility_votes],
        "ridge_only":[r["ridge"] for r in course],"consensus":[r[strategy.BASE] for r in course],
        "submitted":[r["strategy_weight"] for r in course],"trend_filter":[r["strategy_weight"] for r in targets(adjusted,COURSE)]
    }
    assert weights["submitted"] == weights["trend_filter"]
    runs, metrics = {},[]
    for label,sequence in weights.items():
        signals = [{**r,"strategy_weight":w} for r,w in zip(course,sequence,strict=True)]
        for fee in (0., TRADING.fee_rate, 2*TRADING.fee_rate):
            result = strategy.backtest.replay(rows,signals,{"name":label,"kind":"forecast_weight"},
                                             fee_rate=fee,rebalance_on_weight_change_only=True)
            strategy.backtest.verify_consensus_ledger(rows,signals,result)
            record = result["metrics"]
            flat = max((sum(1 for _ in g) for k,g in groupby(result["curve"][1:],
                       key=lambda r:r["open_weight_after_trade"]<=1e-8 and r["units"]<=1e-8) if k),default=0)
            metrics.append(dict(**record,longest_flat=flat))
            if fee == TRADING.fee_rate:
                runs[label] = result
    assert runs["submitted"]["curve"] == runs["trend_filter"]["curve"] == runs["consensus"]["curve"]
    assert runs["submitted"]["trades"] == runs["trend_filter"]["trades"]
    market_data.write_csv(OUT/"strategy_metrics.csv",metrics)
    market_data.write_csv(OUT/"course_daily.csv",runs["submitted"]["curve"])
    market_data.write_csv(OUT/"course_trades.csv",runs["submitted"]["trades"])
    return runs


def draw(runs):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,(ax,dd)=plt.subplots(2,1,figsize=(8.7,4.12),sharex=True,layout="constrained",
                            gridspec_kw={"height_ratios":[1.45,1]})
    for k,color in [("submitted","#08786a"),("fixed_25","#627593"),("buy_hold","#a34d37")]:
        result=runs[k]
        x=[dates.datestr2num(r["timestamp"].split()[0]) for r in result["curve"]]
        ax.plot(x,[r["equity"]/10000 for r in result["curve"]],lw=1.6,c=color,
                label=f"{NAMES[k]} {result['metrics']['total_return']:+.2%}")
        dd.plot(x,[r["drawdown"] for r in result["curve"]],lw=1.4,c=color,
                label=f"{NAMES[k]} {result['metrics']['max_drawdown']:.2%}")
    ax.set_ylabel("账户资产（万元）")
    dd.set_ylabel("收盘回撤")
    dd.yaxis.set_major_formatter(PercentFormatter(1))
    dd.xaxis.set_major_locator(dates.MonthLocator(interval=2))
    dd.xaxis.set_major_formatter(dates.DateFormatter("%Y-%m"))
    for panel in (ax,dd):
        panel.grid(axis="y",alpha=.20)
        panel.legend(loc="lower left",frameon=True,facecolor="white",edgecolor="none")
    fig.savefig(OUT/"正式期净值与回撤.png",dpi=175,facecolor="white")
    plt.close(fig)


def draw_price():
    signals = [r for r in strategy.read(OUT/"prediction_daily.csv") if r["period"]=="course"][:40]
    x = [dates.datestr2num(r["target_date"]) for r in signals]
    fig, ax = plt.subplots(figsize=(8.7,2.65), layout="constrained")
    for field,label,color,style in [("actual_close","实际收盘","#24364a","-"),
                                     ("TCN_close","原 TCN","#6985a0","--"),
                                     ("TCN_shrink25_close","校准后的 TCN","#007969",":")]:
        ax.plot(x,[float(r[field]) for r in signals],c=color,ls=style,lw=1.45,label=label)
    ax.set_ylabel("创业板收盘（点）")
    ax.xaxis.set_major_formatter(dates.DateFormatter("%m-%d"))
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="upper right",frameon=True,facecolor="white",edgecolor="none",ncol=3)
    fig.savefig(OUT/"考核首40日收盘预测.png",dpi=175,facecolor="white")
    plt.close(fig)


def main():
    prices, metadata = market_data.read_prices(holdout.PROJECT/"data/raw/SZ#399006.txt")
    rows=[r for r in prices if str(r["date"])<=COURSE[1]]
    with holdout.threadpool_limits(limits=1,user_api="blas"):
        signals=strategy.archive_signals(rows)
        prediction_tables(rows,signals)
        runs=portfolio_tables(rows,signals)
        draw(runs)
        draw_price()
    print("Replayed",len(runs),"portfolios from",metadata["raw_rows"],"source bars")


if __name__ == "__main__":
    main()
