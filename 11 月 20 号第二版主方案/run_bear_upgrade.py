"""Evaluate the second-version bear-market filter and replay its trading ledger."""
import argparse
import statistics
from pathlib import Path

from run import ROOT, PERIODS, PRIMARY, archive_signals, engine, extension, ledger
from run import m, market_data, policies, rebuild, tcn, threadpool_limits, verify_consensus_ledger


def bear_filter(rows, orders):
    """Pause new and existing Ridge exposure during a volatile annual downtrend."""
    close = [bar["close"] for bar in rows]
    positions = {str(bar["date"]):i for i,bar in enumerate(rows)}
    day_returns = [0.] + [b/a-1 for a,b in zip(close,close[1:])]
    signals = []
    for order in orders:
        i = positions[order["asof_date"]]
        weak = False
        if order["switched"] and not order["guard_active"] and i >= 252:
            weak = (close[i] < .95*close[i-252]
                    and close[i] <= statistics.fmean(close[i-9:i+1])
                    and statistics.stdev(day_returns[i-19:i+1]) * (252**.5) > .20)
        signals.append({**order,"strategy_weight":0. if weak else order["strategy_weight"],
                        "bear_filter_active":weak})
    return signals


def compare_bear_upgrade(rows, records, out, *, retrain):
    before = policies(rows,records,("two_stage_midcap",))["two_stage_midcap"]
    after = bear_filter(rows,before)
    cutoff = "2025-10-09"
    prefix_orders = [r for r in before if r["target_date"]<=cutoff]
    prefix_prices = [r for r in rows if str(r["date"])<=cutoff]
    assert bear_filter(prefix_prices,prefix_orders) == [r for r in after if r["target_date"]<=cutoff]
    periods = {str(year):(f"{year}-01-01",f"{year}-12-31") for year in range(2018,2027)}
    periods["2026"] = ("2026-01-01",PERIODS["course"][1])
    for key in ("early","check_2025","history","course"):
        periods[key] = PERIODS[key]
    if retrain:
        periods["forward"] = PERIODS["forward"]
    results = []
    for period,(start,end) in periods.items():
        a,b = ([r for r in series if start<=r["target_date"]<=end] for series in (before,after))
        old,old_log = ledger(rows,"base",a)
        new,new_log = ledger(rows,"bear_upgrade",b)
        double = engine.replay(rows,b,{"name":"double_fee","kind":"forecast_weight"},
                               fee_rate=2*m.FEE_RATE,rebalance_on_weight_change_only=True)
        verify_consensus_ledger(rows,b,double)
        same = old_log["curve"]==new_log["curve"] and old_log["trades"]==new_log["trades"]
        if period=="course":
            assert same
        results.append(dict(period=period,first=a[0]["target_date"],last=a[-1]["target_date"],
                            old_return=old["total_return"],new_return=new["total_return"],
                            old_mdd=old["max_drawdown"],new_mdd=new["max_drawdown"],
                            new_double_fee_return=double["metrics"]["total_return"],
                            changed_days=sum(x["strategy_weight"]!=y["strategy_weight"]
                                             for x,y in zip(a,b,strict=True)),same_ledger=same))
        if period in ("2018","2022","course"):
            for name,data in (("daily",new_log["curve"]),("trades",new_log["trades"]),("signals",b)):
                market_data.write_csv(out/f"{period}_{name}.csv",data)
    market_data.write_csv(out/"bear_upgrade_comparison.csv",results)
    for r in results:
        print(r["period"],*(f"{r[k]:.2%}" for k in ("old_return","new_return","old_mdd","new_mdd")),
              f"changed={r['changed_days']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "bear_repair_revision")
    parser.add_argument("--retrain", action="store_true", help="Retrain from raw daily prices.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prices, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
    if args.retrain:
        prices = extension(prices)
        tcn.torch.set_num_threads(2)
        tcn.torch.use_deterministic_algorithms(True)
        records = rebuild(prices, prices[-1]["date"])[PRIMARY]
    else:
        records = archive_signals(prices)
    compare_bear_upgrade(prices, records, args.out, retrain=args.retrain)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
