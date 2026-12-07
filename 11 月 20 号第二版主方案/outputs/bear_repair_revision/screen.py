"""Check whether a deeper bear-market threshold preserves the active years."""
import itertools
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"bear_market_2022"))
import run_experiment as exp
from run_experiment import np,market_data,strategy,holdout

PERIODS={str(y):(f"{y}-01-01",f"{y}-12-31") for y in range(2018,2027)}
PERIODS.update({"2022_frozen":PERIODS["2022"],"history":strategy.PERIODS["history"],
                "course":strategy.PERIODS["course"],"2025_check":strategy.PERIODS["check_2025"],
                "early":strategy.PERIODS["early"]})
RULES=[(252,10,0.,0.)]
RULES+=list(itertools.product((126,252),(5,10,15,20,30),(.05,.10,.15,.20,.25), (0.,.5)))

def filter_cases(rows,records,rule):
    window,ma,fall,residual,*options=rule
    prices=np.array([r["close"] for r in rows])
    ma_prices=np.r_[np.full(ma-1,np.nan),np.convolve(prices,np.ones(ma)/ma,mode="valid")]
    by_date={str(r["date"]):i for i,r in enumerate(rows)}
    if options:
        kind,threshold=options
        returns=prices[1:]/prices[:-1]-1
        if kind=="vol":
            inputs=np.r_[np.zeros(20),np.lib.stride_tricks.sliding_window_view(returns,20).std(axis=1,ddof=1)*np.sqrt(252)]
        elif kind=="recent_drawdown":
            peaks=np.r_[np.full(59,np.inf),np.lib.stride_tricks.sliding_window_view(prices,60).max(axis=1)]
            inputs=1-prices/peaks
        else:
            horizon=60 if kind=="recent_fall" else 126
            inputs=np.r_[np.zeros(horizon),1-prices[horizon:]/prices[:-horizon]]
    out=[]
    for s in records:
        i=by_date[s["asof_date"]]
        w=s["strategy_weight"]
        if (s["switched"] and not s["guard_active"] and i>=window
                and prices[i] < prices[i-window]*(1-fall) and prices[i]<=ma_prices[i]
                and (not options or inputs[i]>threshold)):
            w*=residual
        out.append({**s,"strategy_weight":w})
    return out

def score(prices,rolling,frozen,key):
    out=[]
    for tag,(a,b) in PERIODS.items():
        records=frozen if tag=="2022_frozen" else rolling
        s=[r for r in records if a<=r["target_date"]<=b]
        result=strategy.backtest.replay(prices,s,{"name":str(key),"kind":"forecast_weight"},rebalance_on_weight_change_only=True)
        m=result["metrics"]
        out.append(dict(rule=str(key),period=tag,net=m["total_return"],mdd=m["max_drawdown"]))
    return out

def restored_exposure(prices, records, rule, fraction, allow_low_drawdown):
    filtered = filter_cases(prices, records, rule)
    result = []
    for original, order in zip(records, filtered, strict=True):
        blocked = original["strategy_weight"] > 0 and order["strategy_weight"] == 0
        confirmed = original[strategy.BASE] or (
            allow_low_drawdown and original["ridge_drawdown_asof"] < .06
        )
        if blocked and confirmed:
            order = {**order, "strategy_weight": original["strategy_weight"] * fraction}
        result.append(order)
    return result


def main():
    prices,old,frozen,_=exp.setup()
    grid=list(RULES)
    for kind,thresholds in [("vol",(.16,.20,.24,.28,.32,.36)),
                            ("recent_drawdown",(.04,.06,.08,.10,.12,.14)),
                            ("recent_fall",(.02,.04,.06,.08,.10)),
                            ("halfyear_fall",(.05,.10,.15,.20))]:
        grid.extend((252,10,fall,residual,kind,level)
                    for fall,residual,level in itertools.product((0.,.05),(0.,.5),thresholds))
    grid.extend((252,ma,fall,0.,"vol",level)
                for ma,fall,level in itertools.product((8,10,12),(.025,.05,.075),(.18,.19,.21,.22,.23)))
    rows=score(prices,old,frozen,"base")
    for key in grid:
        rows.extend(score(prices,filter_cases(prices,old,key),filter_cases(prices,frozen,key),key))
    market_data.write_csv(OUT/"sensitivity.csv",rows)
    selected = (252, 10, .05, 0., "vol", .20)
    overrides = score(prices, old, frozen, "base")
    overrides.extend(score(prices, filter_cases(prices,old,selected),
                           filter_cases(prices,frozen,selected), "locked"))
    for fraction in (.25, .5, 1.):
        for allow_low_drawdown in (False, True):
            rule = "vote_or_low_drawdown" if allow_low_drawdown else "vote_only"
            overrides.extend(score(prices, restored_exposure(prices,old,selected,fraction,allow_low_drawdown),
                                   restored_exposure(prices,frozen,selected,fraction,allow_low_drawdown),
                                   (fraction,rule)))
    market_data.write_csv(OUT/"consensus_override.csv",overrides)

if __name__=="__main__":
    with holdout.threadpool_limits(limits=1,user_api="blas"):
        main()
