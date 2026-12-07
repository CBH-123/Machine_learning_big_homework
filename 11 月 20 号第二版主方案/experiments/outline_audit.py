"""Supplemental evidence for the coursework outline, using archived audited runs."""
from collections import defaultdict
from settings import FORECAST
from experiments.coursework_evaluation import np, OUT, COURSE, holdout, market_data, strategy, tcn, targets


def audit_price():
    records = [r for r in strategy.read(OUT/"prediction_daily.csv") if r["period"] == "course"]
    actual = np.array([float(r["actual_close"]) for r in records])
    baseline = np.array([float(r["naive_close"]) for r in records])-actual
    calibrated = np.array([float(r["TCN_shrink25_close"]) for r in records])-actual
    block_days = FORECAST.bootstrap_block_days
    draws = FORECAST.bootstrap_draws
    rng = np.random.default_rng(FORECAST.bootstrap_seed)
    starts = rng.integers(0,len(actual),size=(draws,int(np.ceil(len(actual)/block_days))))
    samples = ((starts[:,:,None]+np.arange(block_days))%len(actual)).reshape(draws,-1)[:,:len(actual)]
    diffs = np.sqrt(np.mean(calibrated[samples]**2,axis=1))-np.sqrt(np.mean(baseline[samples]**2,axis=1))
    def rmse(err): return float(np.sqrt(np.mean(err**2)))
    return dict(n=len(actual), baseline_rmse=rmse(baseline), calibrated_rmse=rmse(calibrated),
                rmse_difference=rmse(calibrated)-rmse(baseline), bootstrap_95_percentile_interval=np.quantile(diffs,[.025,.975]).tolist(),
                seed=FORECAST.bootstrap_seed,block_days=block_days,draws=draws)


def audit_portfolio():
    rows,_ = market_data.read_prices(holdout.PROJECT/"data/raw/SZ#399006.txt")
    archive = strategy.archive_signals(rows)
    course = targets(archive,COURSE)
    ix = {str(r["date"]):i for i,r in enumerate(rows)}
    assert all(ix[r["target_date"]]==ix[r["asof_date"]]+1 and
               r["max_training_label_date"]<=r["fit_asof"]<=r["asof_date"]<r["target_date"] for r in course)
    assert course[0]["max_training_label_date"] < COURSE[0]
    buy_sell = strategy.read(OUT/"course_trades.csv")
    assert all(r["signal_asof"]<r["date"] for r in buy_sell if r["time"]=="09:30")
    book = strategy.read(OUT/"course_daily.csv")
    valley = min(range(len(book)),key=lambda i:float(book[i]["drawdown"]))
    peak = max(book[:valley+1],key=lambda r:float(r["equity"]))
    recovered = next((r for r in book[valley+1:] if float(r["equity"])>=float(peak["equity"])),None)
    by_vote = defaultdict(list)
    audited_days = book[1:]
    for r, day in zip(course[:-1],audited_days[:-1],strict=True):
        i=ix[r["target_date"]]
        w=float(r[strategy.BASE])
        assert abs(float(day["target_weight"])-w)<1e-12
        by_vote["both_hold" if w else "cash"].append(rows[i+1]["open"]/rows[i]["open"]-1)
    return dict(n_signals=len(course), first_fit=course[0]["fit_asof"],first_label=course[0]["max_training_label_date"],
                n_open_fills=sum(r["time"]=="09:30" for r in buy_sell),peak=peak,trough=book[valley],recovered=recovered,
                conditional_next_open_return={k:dict(n=len(v),mean=float(np.mean(v)),positive=float(np.mean(np.array(v)>0)))
                                               for k,v in by_vote.items()})


if __name__=="__main__":
    with holdout.threadpool_limits(limits=1,user_api="blas"):
        tcn.write_json(OUT/"outline_evidence.json",dict(price=audit_price(),formal=audit_portfolio()))
