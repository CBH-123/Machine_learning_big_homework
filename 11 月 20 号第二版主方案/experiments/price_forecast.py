"""Chronological next-close forecasting experiment for the coursework."""
from pathlib import Path

from settings import FORECAST, MARKET, output_dir

OUT = output_dir("price_forecast_improvement")
from experiments import coursework_evaluation as base
from experiments.coursework_evaluation import np, market_data, strategy, holdout, tcn
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

CUTOFF = MARKET.start.isoformat()
FIELDS = ("return_1","return_2","return_5","return_20","ma_gap_20","volatility_20",
          "candle_body","candle_range","amount_ratio_20","price_position_20")
SPEC = {"ridge_vol":("ridge",252*5,.5),"huber_session":("huber",252*5,.5),
        "ridge_recent":("ridge",252*2,.5),"shallow_boost":("boost",252*5,.5),
        "cross_index_ridge":("ridge",252*5,.5),"cross_index_recent":("ridge",252*2,.5)}
CALIBRATORS = ("TCN_sign_calibration","TCN_slope_calibration","TCN_asymmetric_calibration")
VARIANTS = [*SPEC,"session_TCN","ridge_TCN","TCN_vol_adaptive",*CALIBRATORS]


def market_arrays(rows):
    close, op = (np.array([r[k] for r in rows]) for k in ("close","open"))
    x = holdout.features.build_features(rows)
    idx = [holdout.features.FEATURE_NAMES.index(k) for k in FIELDS]
    vol = np.maximum(x[:,idx[FIELDS.index("volatility_20")]],.003)
    gap = np.r_[np.nan,op[1:]/close[:-1]-1]
    intra = close/op-1
    x = np.column_stack((x[:,idx],gap/vol,intra/vol))
    return close,x,vol


def cross_index_inputs(rows,close,x,vol):
    extra = []
    for symbol in ("csi300","chinext_composite"):
        mapping = {}
        for scope in ("history","formal"):
            path = holdout.ROOT/"data"/"auxiliary"/f"{scope}_{symbol}.csv"
            for r in strategy.read(path):
                day = r["date"]
                assert day not in mapping and (day<CUTOFF)==(scope=="history")
                mapping[day] = float(r["close"])
        assert all(str(r["date"]) in mapping for r in rows if str(r["date"])>="2017-01-03")
        values=np.array([mapping.get(str(r["date"]),np.nan) for r in rows])
        for w in (1,5,20):
            ret=np.r_[np.full(w,np.nan),values[w:]/values[:-w]-1]
            target=np.r_[np.full(w,np.nan),close[w:]/close[:-w]-1]
            extra.extend((ret/vol,(ret-target)/vol))
    return np.column_stack((x,*extra))


def learners(rows, history, course, archived):
    close,x,vol = market_arrays(rows)
    cross_index=cross_index_inputs(rows,close,x,vol)
    date_index = {str(r["date"]):i for i,r in enumerate(rows)}
    past = [(date_index[r["asof_date"]],date_index[r["target_date"]],float(r["predicted_close"]))
            for r in archived if r.get("predicted_close") and r["target_date"] in date_index]
    signal_i, target_i = (np.array([r[k] for r in past]) for k in (0,1))
    model_return = np.array([r[2] for r in past])/close[signal_i]-1
    observed = close[target_i]/close[signal_i]-1
    all_forecasts = []
    for period, signals in (("history",history),("course",course)):
        models = {}
        for j,r in enumerate(signals):
            i = date_index[r["asof_date"]]
            assert str(rows[i+1]["date"]) == r["target_date"]
            assert r["max_training_label_date"] <= r["fit_asof"] <= r["asof_date"] < r["target_date"]
            y = close[1:i+1]/close[:i]-1
            entry = dict(period=period,asof_date=r["asof_date"],target_date=r["target_date"],
                         actual=float(close[i+1]),previous=float(close[i]),vol=float(vol[i]),predictions={})
            p = entry["predictions"]
            p["persistence"] = float(close[i])
            raw = float(r["predicted_close"])
            p["TCN"] = raw
            p["TCN_25"] = float(close[i]+FORECAST.shrink*(raw-close[i]))
            p["TCN_vol_adaptive"] = float(close[i]+np.clip(FORECAST.shrink*np.nanmedian(vol[i-252:i])/vol[i],.1,.5)*(raw-close[i]))
            end = int(np.searchsorted(target_i,i,side="right"))
            assert end>=504 and target_i[end-1]<=i
            recent = slice(end-504,end)
            q = model_return[recent] / vol[signal_i[recent]]
            realized = np.clip(observed[recent] / vol[signal_i[recent]],-3,3)
            z = (raw/close[i]-1)/vol[i]
            direction = 1 if z>0 else -1
            same = direction*q>0
            # Regularize annual moving estimates back toward the existing 25% version.
            sign_size = np.clip((np.sum(realized* np.sign(q))+FORECAST.shrink*20*np.mean(abs(q)))/(len(q)+20),0,.15)
            slope = np.clip((q@realized+FORECAST.shrink*10)/(q@q+10),0,1)
            local = q[same]
            side_slope = np.clip((local@realized[same]+FORECAST.shrink*10)/(local@local+10),0,1)
            p["TCN_sign_calibration"] = float(close[i]*(1+direction*vol[i]*sign_size))
            p["TCN_slope_calibration"] = float(close[i]*(1+z*vol[i]*slope))
            p["TCN_asymmetric_calibration"] = float(close[i]*(1+z*vol[i]*side_slope))
            for name,(kind,lookback,shrink) in SPEC.items():
                inputs = cross_index if name.startswith("cross_index_") else x
                if j % 20 == 0:
                    start = i-lookback
                    z = inputs[start:i]
                    labels = y[start:i]/vol[start:i]
                    assert start>=60 and np.all(np.isfinite(z)) and np.all(np.isfinite(labels))
                    scaler = StandardScaler().fit(z)
                    train = np.clip(scaler.transform(z),-6,6)
                    if kind == "ridge":
                        model = Ridge(alpha=300.)
                    elif kind == "huber":
                        model = HuberRegressor(epsilon=1.5,alpha=10.,max_iter=200)
                    else:
                        model = HistGradientBoostingRegressor(loss="squared_error",max_iter=45,
                              max_leaf_nodes=5,min_samples_leaf=60,l2_regularization=10.,learning_rate=.05,
                              early_stopping=False,random_state=2026)
                    model.fit(train,np.clip(labels,-4.,4.))
                    models[name] = scaler,model,r["asof_date"]
                scaler,model,fit = models[name]
                assert fit<=r["asof_date"]<r["target_date"]
                if j==0 and period=="course":
                    assert fit<CUTOFF
                frac = float(model.predict(np.clip(scaler.transform(inputs[i:i+1]),-6,6))[0])
                p[name] = float(close[i]*(1+shrink*vol[i]*np.clip(frac,-1.,1.)))
            p["session_TCN"] = .5*(p["huber_session"]+p["TCN_25"])
            p["ridge_TCN"] = .5*(p["ridge_vol"]+p["TCN_25"])
            entry["fit_asof"]=models["ridge_vol"][2]
            all_forecasts.append(entry)
    return all_forecasts


def arrays(records,name):
    pred = np.asarray([r["predictions"][name] for r in records])
    actual = np.asarray([r["actual"] for r in records])
    prev = np.asarray([r["previous"] for r in records])
    return pred,actual,prev


def metrics(records,name):
    pred,actual,prev = arrays(records,name)
    base_error = abs(actual-prev)
    error = abs(pred-actual)
    return dict(n=len(records),mae=float(error.mean()),rmse=float(np.sqrt((error**2).mean())),
                point_wins=int(np.sum(error < base_error-1e-9)),point_losses=int(np.sum(error > base_error+1e-9)),
                ties=int(np.sum(abs(error-base_error)<=1e-9)),
                direction=None if name=="persistence" else float(np.mean(np.sign(pred-prev)==np.sign(actual-prev))),
                rmse_return=float(np.sqrt(((error/prev)**2).mean())))


def interval_audit(rows,periods):
    close = np.array([r["close"] for r in rows])
    sigma = market_arrays(rows)[2]
    dates = {str(r["date"]):i for i,r in enumerate(rows)}
    daily_return = close[1:]/close[:-1]-1
    variants = ("fixed_relative","volatility_adjusted")
    points = []
    for name,records in periods.items():
        if name not in ("history","course"):
            continue
        for r in records:
            i = dates[r["asof_date"]]
            lo = i-252
            covered_returns = daily_return[lo:i]
            assert lo>=60 and r["asof_date"]<r["target_date"]
            widths = (np.quantile(abs(covered_returns),.90),
                      float(sigma[i])*np.quantile(abs(covered_returns)/sigma[lo:i],.90))
            for label,w in zip(variants,widths,strict=True):
                center = r["previous"]
                low,high = center*(1-w),center*(1+w)
                actual = r["actual"]
                width = high-low
                penalty = 20*max(low-actual,actual-high,0)
                points.append(dict(period=name,model=label,asof_date=r["asof_date"],
                                   target_date=r["target_date"],low=low,high=high,actual=actual,
                                   covered=low<=actual<=high,interval_width=width,score=width+penalty))
    scores = {}
    for period in ("history","course"):
        for v in variants:
            marks = [r for r in points if r["model"]==v and r["period"]==period]
            scores.setdefault(period,{})[v]=dict(coverage=float(np.mean([r["covered"] for r in marks])),
                avg_width_points=float(np.mean([r["interval_width"] for r in marks])),
                interval_score=float(np.mean([r["score"] for r in marks])))
    chosen=min(variants,key=lambda v:scores["history"][v]["interval_score"])
    market_data.write_csv(OUT/"prediction_intervals.csv",points)
    return dict(nominal_coverage=.90,selection="Lowest historical interval score; 252 past returns at each signal.",
                chosen=chosen,**scores)


def error_diagnosis(rows, records):
    realized, actual, prev = arrays(records,"persistence")
    dates = {str(r["date"]):r for r in rows}
    opens = np.array([dates[r["target_date"]]["open"] for r in records])
    squared = (actual-prev)**2
    bias = (np.array([r["predictions"]["TCN"] for r in records])-actual)/prev
    r = (actual-prev)/prev
    p = (np.array([row["predictions"]["TCN"] for row in records])-prev)/prev
    return dict(actual_return_sd=float(r.std(ddof=1)),TCN_return_sd=float(p.std(ddof=1)),
                return_correlation=float(np.corrcoef(r,p)[0,1]),mean_return_bias=float(bias.mean()),
                largest_26_share_baseline_squared_error=float(np.sort(squared)[-26:].sum()/squared.sum()),
                next_gap_rms_points=float(np.sqrt(np.mean((opens-prev)**2))),
                next_intraday_rms_points=float(np.sqrt(np.mean((actual-opens)**2))))


def trade_check(rows, original, predictions, name):
    raw = base.targets(original,base.COURSE)
    utility = holdout.utility.utility_decisions(rows,*map(holdout.date.fromisoformat,base.COURSE))
    assert [r["target_date"] for r in utility] == [r["target_date"] for r in predictions]
    forecast = [{**r,"predicted_return":p["predictions"][name]/p["previous"]-1}
                for r,p in zip(raw,predictions,strict=True)]
    vote = strategy.weighted_forecasts(forecast,"buffer")
    weights = strategy.backtest.consensus_decisions(vote,utility)
    orders = [{**r,"strategy_weight":float(r["tcn_holds"] and r["utility_holds"])} for r in weights]
    m,_ = strategy.ledger(rows,name,orders)
    return m


def draw_intervals():
    results = strategy.read(OUT/"prediction_intervals.csv")
    rows = [r for r in results if r["period"]=="course" and r["model"]=="volatility_adjusted"][:60]
    x = [base.dates.datestr2num(r["target_date"]) for r in rows]
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        base.plt.rcParams["font.family"]=base.font_manager.FontProperties(fname=str(font)).get_name()
    base.plt.rcParams["axes.unicode_minus"]=False
    fig,ax = base.plt.subplots(figsize=(8.4,3.35),layout="constrained")
    low,high,actual = (np.array([float(r[k]) for r in rows]) for k in ("low","high","actual"))
    ax.fill_between(x,low,high,color="#7db7ab",alpha=.36,label="按波动调整的 90% 预测区间")
    ax.plot(x,actual,color="#254664",lw=1.6,label="实际收盘")
    outside=(actual<low)|(actual>high)
    ax.scatter(np.asarray(x)[outside],actual[outside],s=22,c="#a14835",label="超出预测区间")
    ax.set(title="考核期首 60 个交易日 · 次日收盘区间预测",ylabel="创业板收盘点位")
    ax.xaxis.set_major_formatter(base.dates.DateFormatter("%m-%d"))
    ax.grid(axis="y",alpha=.18)
    ax.legend(frameon=True,facecolor="white",edgecolor="none",fontsize=9)
    fig.savefig(OUT/"次日收盘预测区间.png",dpi=178,facecolor="white")
    base.plt.close(fig)


def main():
    prices,_ = market_data.read_prices(holdout.PROJECT/"data/raw/SZ#399006.txt")
    rows = [r for r in prices if str(r["date"])<=base.COURSE[1]]
    archived = strategy.archive_signals(rows)
    forecasts = learners(rows,base.targets(archived,base.HISTORY),base.targets(archived,base.COURSE),archived)
    audit_end = "2026-03-31"
    earlier = [r for r in rows if str(r["date"])<=audit_end]
    earlier_signals = [r for r in archived if r["target_date"]<=audit_end]
    prefix = learners(earlier,base.targets(earlier_signals,base.HISTORY),
                      base.targets(earlier_signals,base.COURSE),earlier_signals)
    assert prefix==[r for r in forecasts if r["target_date"]<=audit_end]
    history = [r for r in forecasts if r["period"]=="history"]
    course = [r for r in forecasts if r["period"]=="course"]
    assert len(history)==668 and len(course)==252
    periods = {"history":history,"2023":[r for r in history if r["target_date"][:4]=="2023"],
               "2024":[r for r in history if r["target_date"][:4]=="2024"],
               "2025_before_cut":[r for r in history if r["target_date"][:4]=="2025"],"course":course}
    names=["persistence","TCN","TCN_25",*VARIANTS]
    out=[]
    historic = {k:{name:metrics(rs,name) for name in names} for k,rs in periods.items() if k!="course"}
    ratios = {name:[historic[y][name]["rmse_return"]/historic[y]["persistence"]["rmse_return"]
                    for y in ("2023","2024","2025_before_cut")] for name in names}
    # Select before evaluating the coursework table: median improvement across the three
    # time blocks, with the pooled historical return RMSE as a tiebreaker.
    champion = min(names,key=lambda n:(float(np.median(ratios[n])),historic["history"][n]["rmse_return"]))
    test={k:metrics(course,k) for k in names}
    rng=np.random.default_rng(FORECAST.bootstrap_seed)
    n=len(course)
    starts=rng.integers(n,size=(FORECAST.bootstrap_draws,25+1))
    ids=((starts[:,:,None]+np.arange(FORECAST.bootstrap_block_days))%n).reshape(FORECAST.bootstrap_draws,-1)[:,:n]
    def difference(a,b):
        p,y,_=arrays(course,a)
        q,_,_=arrays(course,b)
        delta=np.sqrt(((p-y)[ids]**2).mean(1))-np.sqrt(((q-y)[ids]**2).mean(1))
        return np.quantile(delta,[.025,.975]).tolist()
    trade={k:trade_check(rows,archived,course,k) for k in dict.fromkeys(("TCN","TCN_25",champion))}
    assert abs(trade["TCN"]["total_return"]-.4068441127109428)<1e-10
    for k,group in {**historic,"course":test}.items():
        out.extend(dict(period=k,model=label,**value) for label,value in group.items())
    market_data.write_csv(OUT/"prediction_comparison.csv",out)
    market_data.write_csv(OUT/"predictions.csv",[{**{k:v for k,v in r.items() if k!="predictions"},**r["predictions"]}
                                                for r in forecasts])
    median_vol=float(np.median([r["vol"] for r in history]))
    diagnostics={}
    for label,days in (("course_low_expected_vol",[r for r in course if r["vol"]<=median_vol]),
                       ("course_high_expected_vol",[r for r in course if r["vol"]>median_vol])):
        diagnostics[label]={k:metrics(days,k) for k in dict.fromkeys(("persistence","TCN",champion))}
    tcn.write_json(OUT/"result.json",dict(champion=champion,selection="Minimum median relative return RMSE across 2023, 2024, and pre-cutoff 2025.",
        historical_ratios=ratios,course={k:test[k] for k in dict.fromkeys(("persistence","TCN","TCN_25",champion))},
        rmse_diff_interval_vs_persistence=difference(champion,"persistence"),
        rmse_diff_interval_vs_TCN25=difference(champion,"TCN_25"),
        retained_point_diff_interval_vs_persistence=difference("TCN_25","persistence"),
        error_diagnosis=error_diagnosis(rows,course),interval_predictions=interval_audit(rows,periods),
        prefix_check_through=audit_end,
        trade_replacement=trade,expected_vol_diagnostics=diagnostics,
        interpretation="Historical model selection and retrospective scoring on previously examined coursework data; trading replacement is a diagnostic with routing fixed to the course double-vote path."))
    print("Selection:",champion)
    for k in names:
        print(k,np.round(ratios[k],4),test[k]["mae"],test[k]["rmse"],test[k]["point_wins"],test[k]["direction"])
    print("Trade comparison:",[(k,v["total_return"],v["max_drawdown"]) for k,v in trade.items()])
    draw_intervals()


if __name__ == "__main__":
    with holdout.threadpool_limits(limits=1):
        main()
