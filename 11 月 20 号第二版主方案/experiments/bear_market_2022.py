"""Compare prior-close risk filters applied only when the strategy uses Ridge."""
from itertools import product
from pathlib import Path
import sys


from settings import PERIODS as SHARED_PERIODS, TRADING, output_dir

OUT = output_dir("bear_market_2022")
from experiments import holdout_2022 as holdout
import numpy as np
from experiments.holdout_2022 import market_data, run, strategy, tcn, threadpool_limits
from experiments.holdout_2022 import dates, font_manager, PercentFormatter, plt

MAIN = TRADING.final_guard
PERIODS = {
    "2018_2021": ("2018-01-01", "2021-12-31"),
    **{str(y):(f"{y}-01-01",f"{y}-12-31") for y in range(2018, 2022)},
    "2022_frozen": ("2022-01-01", "2022-12-31"),
    "2022_rolling": ("2022-01-01", "2022-12-31"),
    "2018_2022_rolling": ("2018-01-01","2022-12-31"),
    "2023_2025": SHARED_PERIODS["history"],
    "course": SHARED_PERIODS["course"],
}
BASE = ("baseline", 0, 0, 1., "")
ZONES = [("ma", x) for x in (80, 120, 160, 200, 240)]
ZONES += [("drawdown", x) for x in (.12, .16, .20, .24)]
ZONES += [("momentum", x) for x in (63, 126, 252)]
RULES = [BASE] + [(zone, long, short, scale, mode) for (zone,long),short,scale,mode in
                  product(ZONES, (0, 5, 10, 20, 40, 60), (0., .5), ("daily", "entry"))
                  if short or mode == "daily"]


def regime_inputs(rows):
    close = np.array([r["close"] for r in rows])
    averages = {}
    for w in {int(long) for zone,long in ZONES if zone == "ma"} | {5,10,20,40,60}:
        averages[w] = np.r_[np.full(w-1, np.inf), np.convolve(close, np.ones(w)/w, mode="valid")]
    peaks = np.r_[np.full(251, np.inf), np.lib.stride_tricks.sliding_window_view(close,252).max(axis=1)]
    dd = 1-close/peaks
    zones = {("ma",w):close<averages[w] for zone,w in ZONES if zone=="ma"}
    zones.update({("drawdown",v):dd>=v for zone,v in ZONES if zone=="drawdown"})
    zones.update({("momentum",w):np.r_[np.zeros(w,dtype=bool),close[w:]<close[:-w]] for zone,w in ZONES if zone=="momentum"})
    return {str(r["date"]):i for i,r in enumerate(rows)}, zones, {w:close>avg for w,avg in averages.items()}


def apply_filter(signals, rule, inputs):
    if rule == BASE:
        return signals
    idx, zones, recovering = inputs
    zone,long,short,scale,mode = rule
    weak = zones[zone,long]
    output = []
    settled_scale = 1.
    for r in signals:
        target = r["strategy_weight"]
        i = idx[r["asof_date"]]
        if r["switched"] and not r["guard_active"] and target > 0.:
            multiplier = scale if weak[i] and (not short or not recovering[short][i]) else 1.
            if mode == "daily" or not output or output[-1]["base_weight"] == 0. or not output[-1]["switched"] or output[-1]["guard_active"]:
                settled_scale = multiplier
        else:
            settled_scale = 1.
        output.append({**r,"strategy_weight":target*settled_scale,"base_weight":target})
    return output


def setup():
    rows,_ = market_data.read_prices(holdout.PROJECT / "data/raw/SZ#399006.txt")
    archived = strategy.archive_signals(rows)
    pre2022 = [r for r in archived if r["target_date"] < "2022-01-01"]
    frozen_rows = [r for r in rows if str(r["date"]) <= "2022-12-31"]
    frozen = holdout.frozen_signals(frozen_rows, pre2022, frozen_rows[-1]["date"])
    original = run.policies(rows, archived, (MAIN,))[MAIN]
    frozen = run.policies(frozen_rows, frozen, (MAIN,))[MAIN]
    inputs = regime_inputs(rows)
    return rows, original, frozen, inputs


def run_experiment():
    rows, original, frozen, inputs = setup()
    data = []
    for rule in RULES:
        key = "_".join(map(str,rule))
        signals = apply_filter(original,rule,inputs)
        fixed = apply_filter(frozen,rule,inputs)
        for period,(first,last) in PERIODS.items():
            trail = fixed if period=="2022_frozen" else signals
            selected = [r for r in trail if first<=r["target_date"]<=last]
            if period=="2022_frozen":
                assert all(r["max_training_label_date"] < "2022-01-01" for r in selected)
            result = strategy.backtest.replay(rows,selected,{"name":key,"kind":"forecast_weight"},
                                               rebalance_on_weight_change_only=True)
            m = result["metrics"]
            adjusted = sum(r["strategy_weight"]!=r.get("base_weight",r["strategy_weight"]) for r in selected)
            data.append(dict(rule=key, period=period, adjusted=adjusted, **m))
    market_data.write_csv(OUT/"screen.csv",data)
    return rows, original, frozen, inputs


def audited_results(rows, original, frozen, inputs):
    scores = [r for r in strategy.read(OUT/"screen.csv") if r["period"] == "2018_2021"]
    best = max(scores,key=lambda r:float(r["total_return"])-float(r["max_drawdown"]))
    rule = next(r for r in RULES if "_".join(map(str,r)) == best["rule"])
    # Removing the test-period prices must leave every earlier decision unchanged.
    cutoff = "2022-01-01"
    previous_days = [r for r in rows if str(r["date"]) < cutoff]
    previous_signals = [r for r in original if r["target_date"] < cutoff]
    assert apply_filter(previous_signals,rule,regime_inputs(previous_days)) == [
        r for r in apply_filter(original,rule,inputs) if r["target_date"] < cutoff]
    verified = []
    plots = {}
    for period,(first,last) in PERIODS.items():
        source = frozen if period == "2022_frozen" else original
        runs = {}
        for label,active in (("baseline",BASE),("candidate",rule)):
            signals = [r for r in apply_filter(source,active,inputs) if first<=r["target_date"]<=last]
            m, result = strategy.ledger(rows,label,signals)
            runs[label] = result
            fees = strategy.backtest.replay(rows,signals,{"name":label,"kind":"forecast_weight"},
                        fee_rate=2*holdout.features.FEE_RATE,rebalance_on_weight_change_only=True)
            strategy.backtest.verify_consensus_ledger(rows,signals,fees)
            verified.append(dict(period=period, **m, double_fee_return=fees["metrics"]["total_return"],
                                 modified=sum(r.get("base_weight",r["strategy_weight"])!=r["strategy_weight"]
                                              for r in signals)))
            if period == "2022_frozen":
                assert all(r["max_training_label_date"] <= r["fit_asof"] < cutoff for r in signals)
                market_data.write_csv(OUT/f"{label}_2022_daily.csv",result["curve"])
                market_data.write_csv(OUT/f"{label}_2022_trades.csv",result["trades"])
                market_data.write_csv(OUT/f"{label}_2022_signals.csv",signals)
                plots[label] = result["curve"]
        if period == "course":
            assert runs["baseline"]["curve"] == runs["candidate"]["curve"]
            assert runs["baseline"]["trades"] == runs["candidate"]["trades"]
    market_data.write_csv(OUT/"verified.csv",verified)
    tcn.write_json(OUT/"selection.json",{"rule":rule,"ranking":"2018–2021 net return minus maximum drawdown",
                   "interpretation":"Retrospective study, 2022 already observed. The selection score excludes 2022."})
    buy_hold = strategy.read(holdout.OUT/"buy_hold_curve.csv")
    draw_chart({**plots, "buy_hold":buy_hold})
    print("Selected", rule)
    for r in verified:
        print(r["period"],r["name"],*(f"{r[k]:.4%}" for k in
              ("total_return","max_drawdown","double_fee_return")),r["modified"])


def draw_chart(curves):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus":False, "font.size":10, "axes.spines.top":False,
                         "axes.spines.right":False})
    fig,(nav,risk) = plt.subplots(2,1,figsize=(9.8,5.8),sharex=True,layout="constrained",
                                  gridspec_kw={"height_ratios":[1.45,1]})
    for key,label,color,style in (("buy_hold","买入并持有创业板指","#9c4c3c","-"),
                                  ("baseline","第二版原策略（冻结训练）","#526984","--"),
                                  ("candidate","加入趋势过滤（冻结训练）","#007669","-")):
        series = curves[key]
        x = [r["timestamp"].split()[0] for r in series]
        x = [dates.datestr2num(day) for day in x]
        equity = [float(r["equity"])/10000 for r in series]
        dd = [float(r["drawdown"]) for r in series]
        nav.plot(x,equity,lw=1.9,c=color,ls=style,label=f"{label}  {equity[-1]/10-1:+.2%}")
        risk.plot(x,dd,lw=1.55,c=color,ls=style,label=f"{label}  {-min(dd):.2%}")
    nav.set(title="2022 年熊市压力测试",ylabel="账户资产（万元）")
    nav.axhline(10,color="#abb5bf",lw=.8)
    risk.set(ylabel="收盘回撤",xlabel="2022 年交易日 · 起始资金各 10 万元，单边手续费 0.05%")
    risk.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    risk.set_xlim(dates.datestr2num('2022-01-01'), dates.datestr2num('2022-12-31'))
    risk.xaxis.set_major_locator(dates.MonthLocator(interval=2))
    risk.xaxis.set_major_formatter(dates.DateFormatter("%m 月"))
    for ax in (nav,risk):
        ax.legend(loc="lower left",frameon=False)
        ax.grid(axis="y",alpha=.18)
    fig.savefig(OUT/"2022风险过滤对照.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        experiment = setup() if "--reuse-screen" in sys.argv else run_experiment()
        audited_results(*experiment)
