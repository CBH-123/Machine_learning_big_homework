"""Walk-forward challenger forecasts and a full ledger isolation audit."""
from pathlib import Path

from settings import FORECAST, MARKET, TRADING, output_dir

OUT = output_dir("stable_price_forecast")
from experiments import price_forecast as prior
from experiments.price_forecast import np, base, market_data, strategy, holdout, tcn, StandardScaler, Ridge

BASE_MODELS = ("tcn_25","vote_regime","session_ridge","session_regime",
               "consensus_blend","online_blend","online_risk_gate")
CANDIDATES = (*BASE_MODELS,"volatility_normalized_TCN","two_TCN_average")


def session_features(rows, records):
    close, x, vol = prior.market_arrays(rows)
    op = np.array([r["open"] for r in rows])
    market = prior.cross_index_inputs(rows,close,x,vol)
    idx = {str(r["date"]):i for i,r in enumerate(rows)}
    days = np.array([idx[r["asof_date"]] for r in records])
    target_days = np.array([idx[r["target_date"]] for r in records])
    assert np.array_equal(days+1,target_days)
    tcn_pred = (np.array([float(r["predicted_close"]) for r in records])/close[days]-1)
    both = np.array([bool(float(r[strategy.BASE])) for r in records])
    ridge = np.array([bool(float(r["ridge"])) for r in records])
    down = np.array([close[d]<close[d-126] for d in days])
    up_tcn = tcn_pred>0
    state=np.column_stack((both,ridge,down,up_tcn)).astype(float)
    states=np.column_stack((state,state[:,0]*state[:,2],state[:,3]*state[:,2]))
    overnight = (op[days+1]/close[days]-1)/vol[days]
    regular = ((close[days+1]-op[days+1])/close[days])/vol[days]
    realized = close[days+1]/close[days]-1
    return close, x[days], market[days], vol[days], days, tcn_pred, states, overnight, regular, realized


def regress(x, labels, alpha):
    fit = StandardScaler().fit(x)
    model = Ridge(alpha=alpha).fit(np.clip(fit.transform(x),-5,5),np.clip(labels,-4,4))
    return fit,model


def normalized_tcn(rows, by_signal):
    cache=OUT/"normalized_tcn.csv"
    if "--reuse-normalized" in sys.argv:
        existing=strategy.read(cache)
        assert [r["target_date"] for r in existing]==[r["target_date"] for r in by_signal]
        return np.array([float(r["predicted_close"]) for r in existing])
    torch=tcn.torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device=torch.device("cpu")
    close,_,vol=prior.market_arrays(rows)
    date_index={str(r["date"]):i for i,r in enumerate(rows)}
    features=holdout.features.build_features(rows)
    windows=np.lib.stride_tricks.sliding_window_view(features,tcn.LOOKBACK,axis=0)
    shift=tcn.LOOKBACK-1
    normalized=np.clip((close[1:]/close[:-1]-1)/vol[:-1],-4,4)/100
    results=[]
    for offset,r in enumerate(by_signal):
        i=date_index[r["asof_date"]]
        if offset%20==0:
            ids=np.arange(i-holdout.features.TRAIN_WINDOW,i)
            assert ids[-1]+1==i and np.all(np.isfinite(windows[ids-shift]))
            model,mean,sigma,_=tcn.fit_window(windows[ids-shift],normalized[ids],device,tcn.EPOCHS)
            fit=r["asof_date"]
            if offset%400==0: print("Normalized TCN fit:",fit,flush=True)
        assert fit<=r["asof_date"]<r["target_date"]
        delta=tcn.predict(model,windows[i-shift:i-shift+1],mean,sigma,device)*100*vol[i]
        results.append(dict(target_date=r["target_date"],asof_date=r["asof_date"],fit_asof=fit,
                            max_training_label_date=fit,predicted_close=float(close[i]*(1+FORECAST.shrink*delta))))
    market_data.write_csv(cache,results)
    return np.array([r["predicted_close"] for r in results])


def forecasts(rows, records):
    close,x,cross,vol,days,tcn_pred,state,overnight,regular,y = session_features(rows,records)
    n=len(records)
    candidates=np.zeros((n,len(BASE_MODELS)))
    candidates[:,0]=tcn_pred*FORECAST.shrink
    label = overnight+regular
    meta = np.column_stack((state,tcn_pred/vol))
    features=np.column_stack((x,meta))
    models=None
    for i in range(126,n):
        if models is None or (i-126)%20==0:
            lo=max(0,i-504)
            sl=slice(lo,i)
            # Positions used for fitting close at or before the current signal date.
            assert days[i-1]+1<=days[i]
            m0=regress(meta[sl],label[sl],180.)
            m1=regress(cross[sl],overnight[sl],360.)
            m2=regress(features[sl],regular[sl],360.)
            models=(m0,m1,m2)
            fit_asof=records[i]["asof_date"]
        assert fit_asof<=records[i]["asof_date"]<records[i]["target_date"]
        def predict(pair,z):
            scaler,model=pair
            return float(model.predict(np.clip(scaler.transform(z.reshape(1,-1)),-5,5))[0])
        reg = .4*predict(models[0],meta[i])*vol[i]
        overnight_forecast = .65*predict(models[1],cross[i])*vol[i]
        intraday_forecast = .25*predict(models[2],features[i])*vol[i]
        candidates[i,1] = reg
        candidates[i,2] = overnight_forecast+intraday_forecast
        candidates[i,3] = overnight_forecast+.5*intraday_forecast+.5*reg
        candidates[i,4] = .5*candidates[i,0]+.25*candidates[i,1]+.25*candidates[i,2]
        lo=max(126,i-252)
        if i-lo>=63:
            recent=slice(lo,i)
            noise = y[recent]/vol[recent]
            expert=candidates[recent,:5]/vol[recent,None]
            reduction=(2*expert*noise[:,None]-expert**2).mean(axis=0)
            # Favor experts with positive past skill and shrink towards a zero-return forecast.
            trust=np.maximum(reduction,0)
            candidates[i,5]=candidates[i,:5]@trust/(trust.sum()+.035)
            state_match=state[recent,2]==state[i,2]
            if state_match.sum()>=42:
                matching=(2*expert[state_match]*noise[state_match,None]-expert[state_match]**2).mean(axis=0)
                match_trust=np.maximum(matching-.002,0)
                candidates[i,6]=candidates[i,:5]@match_trust/(match_trust.sum()+.055)
    point = close[days,None]*(1+candidates)
    extra=normalized_tcn(rows,records)
    return close[days],close[days+1],np.column_stack((point,extra,.5*(extra+point[:,0])))


def score(base_close,actual,pred):
    errors=pred-actual
    control=base_close-actual
    losses=(errors/base_close)**2
    ref=(control/base_close)**2
    return dict(n=len(actual),rmse=float(np.sqrt(np.mean(errors**2))),
                baseline_rmse=float(np.sqrt(np.mean(control**2))),
                mae=float(np.mean(abs(errors))),baseline_mae=float(np.mean(abs(control))),
                relative_return_rmse=float(np.sqrt(losses.mean()/ref.mean())),
                day_wins=int(np.sum(abs(errors)<abs(control)-1e-9)))


def ledger_audit(prices, original, output_forecasts):
    ranges={str(y):(f"{y}-01-01",f"{y}-12-31") for y in range(2018,2027)}
    ranges["2025_before_cutoff"]=("2025-01-01",MARKET.training_cutoff.isoformat())
    for key in ("early","history","course"):
        ranges[key]=strategy.PERIODS[key]
    reports=[]
    for key,bounds in ranges.items():
        orders=base.targets(original,bounds)
        # Forecasts attach to a separate output field; the matching engine reads strategy_weight.
        augmented=[{**r,"research_forecast_close":output_forecasts[r["target_date"]]}
                   if r["target_date"] in output_forecasts else dict(r) for r in orders]
        assert all(a["strategy_weight"]==b["strategy_weight"] for a,b in zip(orders,augmented,strict=True))
        a, left=strategy.ledger(prices,"before",orders)
        b, right=strategy.ledger(prices,"after",augmented)
        assert left["curve"]==right["curve"] and left["trades"]==right["trades"]
        reports.append(dict(period=key,first=orders[0]["target_date"],last=orders[-1]["target_date"],n=len(orders),
                            before_return=a["total_return"],after_return=b["total_return"],
                            before_drawdown=a["max_drawdown"],after_drawdown=b["max_drawdown"],
                            order_count=a["order_count"],identical=True,
                            research_predictions_attached=sum("research_forecast_close" in r for r in augmented)))
    return reports


def uncertainty(actual,pred,control):
    rng=np.random.default_rng(FORECAST.bootstrap_seed)
    n=len(actual)
    starts=rng.integers(n,size=(FORECAST.bootstrap_draws,int(np.ceil(n/FORECAST.bootstrap_block_days))))
    ids=((starts[:,:,None]+np.arange(FORECAST.bootstrap_block_days))%n).reshape(FORECAST.bootstrap_draws,-1)[:,:n]
    paired=np.sqrt(((pred-actual)[ids]**2).mean(1))-np.sqrt(((control-actual)[ids]**2).mean(1))
    return np.quantile(paired,[.025,.975]).tolist()


def main():
    rows,_=market_data.read_prices(holdout.PROJECT/"data/raw/SZ#399006.txt")
    rows=[r for r in rows if str(r["date"])<=base.COURSE[1]]
    archived=strategy.archive_signals(rows)
    signals=[r for r in archived if r.get("predicted_close") and str(r["target_date"])<=base.COURSE[1]]
    date=np.array([r["target_date"] for r in signals])
    selected=(date>="2018-11-01")
    old,actual,p=forecasts(rows,signals)
    # Full 2019–2024 years are used for selection. The 2025 lead-in and the
    # coursework are evaluated after fixing the selected rule.
    year_blocks=[(date>=f"{year}-01-01")&(date<=f"{year}-12-31") for year in range(2019,2025)]
    ratios=[[score(old[w],actual[w],p[w,j])["relative_return_rmse"] for w in year_blocks]
            for j in range(len(CANDIDATES))]
    best=min(range(len(CANDIDATES)),key=lambda j:(-sum(r<1 for r in ratios[j]),np.mean(ratios[j])))
    ranges={"2018_partial":("2018-11-01","2018-12-31")}
    ranges.update({str(y):(f"{y}-01-01",f"{y}-12-31") for y in range(2019,2027)})
    ranges["2025_before_cutoff"]=("2025-01-01",MARKET.training_cutoff.isoformat())
    ranges["course"]=base.COURSE
    results=[]
    for label,(start,end) in ranges.items():
        w=(date>=start)&(date<=end)&selected
        for j,name in enumerate(CANDIDATES):
            results.append(dict(period=label,model=name,**score(old[w],actual[w],p[w,j])))
    market_data.write_csv(OUT/"price_metrics.csv",results)
    market_data.write_csv(OUT/"point_forecasts.csv",[
        dict(target_date=r["target_date"],asof_date=r["asof_date"],actual_close=actual[i],previous_close=old[i],
             selected_close=p[i,best],tcn_shrink25_close=p[i,0],selected_model=CANDIDATES[best])
        for i,r in enumerate(signals) if selected[i]])
    output_forecasts=dict(zip(date[selected],p[selected,best],strict=True))
    original=holdout.run.policies(rows,archived,(TRADING.final_guard,))[TRADING.final_guard]
    audits=ledger_audit(rows,original,output_forecasts)
    market_data.write_csv(OUT/"annual_trading_audit.csv",audits)
    adjusted=base.bear.apply_filter(original,base.TREND_RULE,base.bear.regime_inputs(rows))
    market_data.write_csv(OUT/"annual_trend_trading_audit.csv",ledger_audit(rows,adjusted,output_forecasts))
    formal=(date>=base.COURSE[0])&(date<=base.COURSE[1])
    core=[r for r in results if r["model"]==CANDIDATES[best]]
    tcn.write_json(OUT/"summary.json",dict(selected=CANDIDATES[best],
        selection="2019–2024 calendar blocks: maximize relative return-RMSE win count then minimize mean relative RMSE",
        candidates_by_development_year={k:r for k,r in zip(CANDIDATES,ratios)},
        selected_results=core,
        formal_points_rmse_difference_interval=uncertainty(actual[formal],p[formal,best],old[formal]),
        notes="Retrospective experiment on already examined dates. New outputs are stored apart from the trading signal."))
    for r in auditors_summary(audits): print(r)
    print("Forecast candidate:",CANDIDATES[best])
    for r in results:
        if r["model"] in ("tcn_25",CANDIDATES[best]):
            print(r["period"],r["model"],round(r["rmse"],3),round(r["baseline_rmse"],3),
                  round(r["mae"],3),round(r["baseline_mae"],3))


def auditors_summary(rows):
    return [(r["period"],r["first"],r["last"],round(100*r["after_return"],2),
             round(100*r["after_drawdown"],2),r["identical"]) for r in rows]


if __name__=="__main__":
    with holdout.threadpool_limits(limits=1):
        main()
