"""Check paper tables independently from stored daily predictions, fees, equity and known-label dates."""
from pathlib import Path
import sys,csv
from statistics import median
import numpy as np
base=Path(__file__).resolve().parent.parent/'11 月 20 号第二版主方案'
sys.path.insert(0,str(base))
from experiments.close_ensemble import paired_ci
from experiments.close_seeds import read_inputs,write_csv
import compare, strategy, utility, settings,torch
from threadpoolctl import threadpool_limits
def read(f):
    with (base/'outputs'/f).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def col(rs,k):
    return np.array([float(r[k]) for r in rs])
prices,records=read_inputs('course')
records=records[-252:]
with threadpool_limits(limits=1,user_api='blas'):
    fresh=utility.utility_decisions(prices,settings.MARKET.start,settings.MARKET.end)
assert all(bool(u['strategy_weight'])==r['utility_holds'] and u['max_training_label_date']<=u['fit_asof']<=u['asof_date']==r['asof_date']<r['target_date'] for u,r in zip(fresh,records,strict=True))
close={str(p['date']):p['close'] for p in prices}
scores=read('paper_study/results.csv')
assert len(scores)==66
networks=[]
for r in scores:
    k=r['model']
    seed=r['seed']
    ref=read(f'paper_study/{seed}_{k}.csv')
    fits=read(f'paper_study/{seed}_{k}_fits.csv')
    assert len(fits)==13 and fits[0]['fit_asof']=='2025-10-09'
    assert all(t['n_train']=='1260' and t['last_training_asof']<t['max_training_label_date']<=t['fit_asof'] for t in fits)
    assert len(ref)==252
    orders=[]
    hold=False
    for i,(p,s) in enumerate(zip(ref,records,strict=True)):
        assert p['max_training_label_date']<=p['fit_asof']==fits[i//20]['fit_asof']<=p['asof_date']==s['asof_date']<p['target_date']==s['target_date']
        pred=float(p['predicted_return'])
        if pred>.001:hold=True
        if pred<=0:hold=False
        assert int(p['utility'])==int(s['utility_holds']) and float(p['strategy_weight'])==hold
        assert float(p['actual_close'])==close[p['target_date']] and float(p['close_asof'])==close[p['asof_date']]
        assert abs((1+pred)*close[p['asof_date']]-float(p['predicted_close']))<1e-8
        w=float(hold and s['utility_holds'])
        assert float(p['dual'])==w
        orders.append({**s,'strategy_weight':w,'tcn_holds':hold,strategy.BASE:w,'guard_active':False,'bear_filter_active':False})
    m=compare.audited_run(prices,'dual_consensus',orders)['metrics']
    err=col(ref,'predicted_close')-col(ref,'actual_close')
    st=col(ref,'close_asof')-col(ref,'actual_close')
    hit=np.mean(-st*col(ref,'predicted_return')>0)
    np.testing.assert_allclose([float(r[x]) for x in ['net','mdd','mae','rmse','hit','orders','weight']],[m['total_return'],m['max_drawdown'],np.mean(abs(err)),np.sqrt(np.mean(err**2)),hit,m['order_count'],m['average_open_weight']],atol=1e-9)
    if k in ['full','LSTM','Transformer'] and seed in ['2024','2025','2026']:
        ci=paired_ci(err,st)
        networks.append({**r,'rmse_diff_low':ci[0],'rmse_diff_high':ci[1]})
for k in ['full','LSTM','Transformer']:
    a=[r for r in networks if r['model']==k]
    print(k,a[0]['params'],'MAE/RMSE/hit/net/MDD (seed 2026, then 3-seed median)')
    for f in ['mae','rmse','hit','net','mdd']:print(f,float(a[0][f]),median(col(a,f)))
    print('2026 RMSE difference 95% CI:',a[0]['rmse_diff_low'],a[0]['rmse_diff_high'])
for k in read('paper_study/factor_pairs.csv'):
    get=lambda z:{r['seed']:float(r['net']) for r in scores if r['model']==z}
    full=get('full')
    diff=[v-full[s] for s,v in get(k['removed']).items()]
    assert len(diff)==10 and abs(median(diff)-float(k['median_net_delta']))<1e-9 and sum(v<0 for v in diff)==int(k['lower_net'])
write_csv(base/'outputs/paper_study/architecture_ci.csv',networks)
print('Checked 66 runs, 858 fits, 16632 daily records, 252 utility votes and 5 paired factor groups.')
print(sys.version,torch.__version__,np.__version__)
