"""Frozen-vote controls, counterfactual months and consistent-cost simulation.
The two calendars in the attribution are diagnostics only, never inputs to the live policy.
"""
from math import fsum, sqrt, log1p
from itertools import groupby
from statistics import stdev
from threadpoolctl import threadpool_limits
import backtest, compare, settings, strategy
from risk import bear_filter
from experiments import switch_review as sw
from experiments.close_seeds import write_csv

OUT=settings.output_dir('review_supplement')
WINDOW=504
def simulate(prices,orders,slip=0.,ongoing=False):
    result=backtest.replay(prices,orders,dict(kind='forecast_weight',name='branch'),
             rebalance_on_weight_change_only=True,liquidate_at_end=not ongoing,slippage_rate=slip)
    backtest.verify_consensus_ledger(prices,orders,result,liquidate_at_end=not ongoing)
    return result

def shadow_nav(prices,records,key,slip):
    orders=[dict(r,strategy_weight=r[key]) for r in records]
    return simulate(prices,orders,slip,True)['curve']

def paths(prices,records,slip):
    dual=shadow_nav(prices,records,strategy.BASE,slip)
    rr=shadow_nav(prices,records,'ridge',slip)
    returns=[log1p(x['daily_return']) for x in dual[1:]]
    equity=[x['equity'] for x in rr]
    months=[i for i,r in enumerate(records) if i==0 or r['target_date'][:7]!=records[i-1]['target_date'][:7]]
    need=[]
    for i in months:
        prior=returns[max(i-WINDOW,0):i]
        need.append(i<WINDOW or fsum(prior)<=sqrt(WINDOW)*stdev(prior))
    sources={'original':need,'confirm2':sw.confirm(need),'ridge_only':[True]*len(need),
             'ridge_guard':[True]*len(need),'dual_only':[False]*len(need)}
    out={k:[] for k in sources}
    active=deep=False
    for j,start in enumerate(months):
        stop=months[j+1] if j+1<len(months) else len(records)
        for i in range(start,stop):
            r=records[i]
            # Mark 0 is cash, mark i is the latest close available BEFORE execution i.
            if i and rr[i]['timestamp'][:10]!=r['asof_date']:raise ValueError("Mismatched shadow date")
            drawdown=1-equity[i]/max(equity[max(0,i-252):i+1])
            active=drawdown>=(.09 if active else .18)
            deep=drawdown>=(.10 if deep else .20)
            for k,use in sources.items():
                ridge=use[j]
                guard=ridge and active and k!='ridge_only'
                share=.75 if deep else .5
                target=r['ridge'] if ridge else r[strategy.BASE]
                if guard:target=min(.875,(1-share)*r['ridge']+share*r[strategy.BASE])
                out[k].append(dict(r,strategy_weight=target,switched=ridge,guard_active=guard))
    out['bear_upgrade']=bear_filter(prices,out['original'])
    out['bear_confirm2']=bear_filter(prices,out['confirm2'])
    return out

def attribution(prices,src,arms,unit):
    a,b=[sw.within(arms[k],sw.HISTORY['pre_course']) for k in unit]
    base=simulate(prices,a)['metrics']['total_return']
    alternative=simulate(prices,b)['metrics']['total_return']
    different=sorted({x['target_date'][:7] for x,y in zip(a,b,strict=True) if x['switched']!=y['switched']})
    groups=[[d] for d in different]
    if src=='mean10':groups.append(['2022-11','2024-10'])
    for group in groups:
        replay=[x if x['target_date'][:7] in group else y for x,y in zip(a,b,strict=True)]
        m=simulate(prices,replay)['metrics']
        yield dict(source=src,variant=unit[0],restore='+'.join(group),changed=sum(x['strategy_weight']!=y['strategy_weight'] for x,y in zip(replay,b)),original_net=base,confirm_net=alternative,restored_net=m['total_return'],restored_mdd=m['max_drawdown'],restored_fees=m['fees_paid'],restored_trades=m['order_count'])

def study():
    OUT.mkdir(exist_ok=True,parents=True)
    prices,arch=sw.read_inputs('course')
    data=sw.load('history')+sw.load('course')
    closes={str(p['date']):p['close'] for p in prices}
    scores,months=[],[]
    periods={p:sw.HISTORY[p] for p in ['pre_course','2018','2022','2023']}
    periods.update(sw.COURSE)
    for src in ['2026','mean10']:
        signals=sw.rebuilt_records(arch,data,sw.SOURCES[src],closes)
        control=paths(prices,signals,0.)
        standard=compare.comparison_plans(prices,signals)
        for k,name in [('original','final_guard'),('bear_upgrade','bear_upgrade'),('ridge_only','ridge_only'),('dual_only','dual_consensus')]:
            assert all(x['strategy_weight']==y['strategy_weight'] for x,y in zip(control[k],standard[name],strict=True))
        for pair in [('original','confirm2'),('bear_upgrade','bear_confirm2')]:
            months.extend(attribution(prices,src,control,pair))
        for shadow,execution in [(0.,0.),(0.,.0005),(.0005,.0005),(0.,.001),(.001,.001)]:
            arms=paths(prices,signals,shadow) if shadow else control
            for name,orders in arms.items():
                for period,dates in periods.items():
                    if period not in ['course','pre_course'] and (name not in ['original','bear_upgrade'] or src!='2026'):continue
                    p=sw.within(orders,dates)
                    m=simulate(prices,p,execution)['metrics']
                    scores.append(dict(period=period,source=src,rule=name,shadow_bp=round(shadow*10000),execution_bp=round(execution*10000),
                       net=m['total_return'],mdd=m['max_drawdown'],trades=m['order_count'],fees=m['fees_paid'],ridge_days=sum(x['switched'] for x in p),
                       guard_days=sum(x['guard_active'] for x in p),filter_days=sum(x.get('bear_filter_active',False) for x in p),
                       switches=sum(x['switched']!=y['switched'] for x,y in zip(p,p[1:]))))
    write_csv(OUT/'shadow_cost.csv',scores)
    write_csv(OUT/'month_attribution.csv',months)
    print('account scenarios:',len(scores),'counterfactual months:',len(months))

if __name__=='__main__':
    with threadpool_limits(limits=1): study()
