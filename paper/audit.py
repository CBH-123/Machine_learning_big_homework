"""Run with Python and the second-version requirements. Pass the second-version directory as argument 1."""
from pathlib import Path
import sys,csv,statistics as s
here=Path(__file__).resolve().parent
base=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here.parent/'11 月 20 号第二版主方案'
sys.path.insert(0,str(base))
from experiments.close_ensemble import rebuilt_records, read_inputs
import compare
def read(path):
    with (base/'outputs'/path).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
prices,archive=read_inputs('course')
close={str(p['date']):p['close'] for p in prices}
raw=read('close_ensemble/course_returns.csv')
assert len(raw)==252 and all(r['max_training_label_date']<=r['fit_asof']<=r['asof_date']<r['target_date'] for r in raw)
refs={r['model']:r for r in read('close_ensemble/course_results.csv') if r['branch']=='dual_consensus'}
default={r['name']:r for r in read('unified_comparison/comparison.csv') if r['phase']=='course'}
out=[]
for seed in range(2020,2030):
    signals=rebuilt_records(archive[-252:],raw,(seed,),close)
    item={'seed':seed}
    for name, key in [('tcn_only','tcn'),('utility_only','utility'),('dual_consensus','dual')]:
        orders=[{**r,'strategy_weight':float(r[{'tcn':'tcn_holds','utility':'utility_holds','dual':'both_100'}[key]]),'guard_active':False,'bear_filter_active':False} for r in signals]
        m=compare.audited_run(prices,name,orders)['metrics']
        for field,short in [('total_return','net'),('max_drawdown','mdd'),('order_count','orders'),('average_open_weight','weight')]:
            if key=='dual': assert abs(m[field]-float(refs[str(seed)][field]))<1e-8
            if seed==2026 or key=='utility': assert abs(m[field]-float(default[name][field]))<1e-8
            item[key+'_'+short]=m[field]
    out.append(item)
with (here/'paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
for key in ('tcn','utility','dual'):
    print(key,[round(s.median(r[key+'_'+k] for r in out)*100,3) for k in ['net','mdd','weight']])
    for k in ('net','mdd'):
        ds=[r['dual_'+k]-r[key+'_'+k] for r in out]
        print(k,sum(d>0 for d in ds),sum(d<0 for d in ds),s.median(ds))
print([(r['seed'],round(r['tcn_net']*100,2),round(r['dual_net']*100,2),round(r['tcn_mdd']*100,2),round(r['dual_mdd']*100,2)) for r in out])\n