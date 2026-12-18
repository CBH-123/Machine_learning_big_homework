"""Course window only. Retrain three architectures and five fixed TCN masks. No policy search."""
import argparse, csv, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
import compare, strategy, tcn, settings
from experiments.close_seeds import read_inputs,write_csv
from experiments.factor_training import GROUPS, MaskedTCN

OUT=settings.output_dir("paper_study")
class Recurrent(nn.Module):
    def __init__(self,extra=0):
        super().__init__()
        self.net=nn.LSTM(25,8,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.05),nn.Linear(8,1))
    def forward(self,x):
        return self.head(self.net(x.transpose(1,2))[0][:,-1]).squeeze(-1)

class Attention(nn.Module):
    def __init__(self,extra=0):
        super().__init__()
        self.embed=nn.Linear(25,8)
        self.pos=nn.Parameter(torch.empty(1,31,8))
        nn.init.normal_(self.pos,std=.02)
        self.block=nn.TransformerEncoderLayer(8,2,16,.05,batch_first=True)
        self.head=nn.Linear(8,1)
    def forward(self,x):
        # All 31 positions are observed at the signal close. Only the last position is read.
        return self.head(self.block(self.embed(x.transpose(1,2))+self.pos)[:,-1]).squeeze(-1)

def run(job):
    seed,key=job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    tcn.SEED=seed
    prices,records=read_inputs('course')
    close={str(p['date']):p['close'] for p in prices}
    factory={'full':tcn.TinyTCN,'LSTM':Recurrent,'Transformer':Attention}.get(key,lambda _:MaskedTCN(GROUPS[key]))
    nparam=sum(p.numel() for p in factory(0).parameters())
    forecasts,fits,_=tcn.rolling(prices,settings.MARKET.start,settings.MARKET.end,torch.device('cpu'),model_factory=factory,model_name=key)
    assert len(forecasts)==252 and len(fits)==13
    orders=[]
    daily=[]
    for v,r in zip(strategy.weighted_forecasts(forecasts,'buffer'),records[-252:],strict=True):
        assert v['target_date']==r['target_date'] and v['max_training_label_date']<=v['fit_asof']<=v['asof_date']==r['asof_date']<r['target_date']
        vote=bool(v['strategy_weight'])
        weight=float(vote and r['utility_holds'])
        orders.append({**r,**v,'tcn_holds':vote,strategy.BASE:weight,'strategy_weight':weight,'guard_active':False,'bear_filter_active':False})
        daily.append({**v,'actual_close':close[v['target_date']],'utility':int(r['utility_holds']),'dual':weight})
    m=compare.audited_run(prices,'dual_consensus',orders)['metrics']
    err=np.array([p['predicted_close']-p['actual_close'] for p in daily])
    hit=np.mean([p['predicted_return']*(p['actual_close']-p['close_asof'])>0 for p in daily])
    row=dict(seed=seed,model=key,params=nparam,mae=np.abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),hit=hit,net=m['total_return'],mdd=m['max_drawdown'],orders=m['order_count'],weight=m['average_open_weight'])
    write_csv(OUT/f'{seed}_{key}.csv',daily)
    write_csv(OUT/f'{seed}_{key}_fits.csv',fits)
    print('done',seed,key,row['net'],flush=True)
    return row

def summarize(rows):
    base={r['seed']:r for r in rows if r['model']=='full'}
    assert len(base)==10 and len(rows)==66
    with (settings.output_dir("close_ensemble")/'course_results.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['branch']=='dual_consensus' and r['model'].isdigit():
                z=base[int(r['model'])]
                assert abs(z['net']-float(r['total_return']))<1e-7 and abs(z['mdd']-float(r['max_drawdown']))<1e-7
    paired=[]
    for key in GROUPS:
        sub=[r for r in rows if r['model']==key]
        diffs=[r['net']-base[r['seed']]['net'] for r in sub]
        dd=[r['mdd']-base[r['seed']]['mdd'] for r in sub]
        paired.append(dict(removed=key,median_net_delta=median(diffs),lower_net=sum(v<0 for v in diffs),median_mdd_delta=median(dd),higher_mdd=sum(v>1e-9 for v in dd),min_delta=min(diffs),max_delta=max(diffs)))
    write_csv(OUT/'factor_pairs.csv',paired)
    write_csv(OUT/'networks.csv',[r for r in rows if r['seed']>=2024 and r['seed']<=2026 and r['model'] in ['full','LSTM','Transformer']])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs=[(s,k) for s in [2026,2024,2025] for k in ('full','LSTM','Transformer')]
    jobs+=[(s,k) for s in range(2020,2030) for k in ['full',*GROUPS] if (s,k) not in jobs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,jobs))
    write_csv(OUT/'results.csv',rows)
    summarize(rows)
