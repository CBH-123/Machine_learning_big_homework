"""V3 海外风险筛选与逐年删除敏感性分析。所有排名都只用当前年以前的样本。"""
from collections import deque
import numpy as np

LEVELS = np.asarray([1., 1.25, 1.5, 1.75, 2.])
COUNT = 3
BOUND = 1.5


def log_returns(opening, close, positions):
    """每个仓位序列独立计费，末日不增仓。"""
    expand = (-1,)+(1,)*(positions.ndim-1)
    before = np.roll(positions,1,axis=0)
    before[0] = False
    pos = positions.copy()
    pos[-1] &= before[-1]
    sell = before & ~pos
    sell[-1] |= pos[-1]
    return (pos*np.log(close/opening).reshape(expand)
            + before*np.log(opening/np.roll(close,1)).reshape(expand)
            - (pos & ~before)*np.log1p(.0005) + sell*np.log1p(-.0005))


def contributions(years, opening, close, reference, fields):
    """对各资产的 3 种变化、正反两个方向及 5 个阈值，分年计算过滤带来的对数收益增量。"""
    base = log_returns(opening, close, reference)
    labels = np.unique(years)
    chunks = []
    for i in range(0, fields.shape[1], 24):
        values = fields[:,i:i+24]
        z = np.stack((values,-values),axis=-1).reshape(len(years),-1)
        target = reference[:,None,None] & ~(z[:,:,None] > LEVELS)
        diff = log_returns(opening,close,target)-base[:,None,None]
        chunks.append(np.stack([diff[years==y].sum(axis=0) for y in labels]))
    return labels, np.concatenate(chunks,axis=1)


def pick(delta, omit=None):
    """保留原先的早期、近期分界。省略某年只用于检验排名稳定性。"""
    cut = len(delta)*2//3
    mask = np.arange(len(delta))!=omit if omit is not None else np.ones(len(delta),bool)
    old = delta[:cut][mask[:cut]].mean(0)
    new = delta[cut:][mask[cut:]].mean(0)
    scores = (.25*(old+new)+.5*np.minimum(old,new)).mean(1)
    selected, symbols = [], set()
    for j in np.argsort(-scores,kind="stable"):
        if j//6 not in symbols:
            selected.append(int(j))
            symbols.add(j//6)
            if len(selected)==COUNT:
                break
    return selected


class Screen:
    def __init__(self):
        self.assets = []
        self.names = []
        self.previous = None
        self.trail = deque(maxlen=126)
        self.history = []
        self.ranks = []
        self.locked_year = None

    def reselect(self, first):
        if not self.history or self.history[-1][0]>=first or self.history[-1][0][:4]>=first[:4]:
            raise ValueError("海外排名越界")
        days, opening, close, positions, features = zip(*self.history,strict=True)
        years = np.array([d[:4] for d in days])
        if len(set(years)) < (2 if first[:4]<"2022" else 4):
            raise ValueError("历史筛选年份不足")
        labels,delta=contributions(years,np.array(opening),np.array(close),
                                    np.array(positions,bool),np.stack(features))
        self.primary=pick(delta)
        self.omissions=[pick(delta,i) for i in range(len(labels))] if len(labels)>=4 else []
        self.locked_year=first[:4]
        for tag,choices in zip(["full",*labels[:len(self.omissions)]],[self.primary,*self.omissions],strict=True):
            self.ranks.append(dict(first_target=first,last_input=days[-1],omit=tag,
                                   indicators="|".join(self.names[j] for j in choices)))

    def observe(self, day, quote):
        if quote["date"]>=day or (self.previous and quote["date"]<self.previous["date"]):
            raise ValueError("海外日期错位")
        if not self.assets:
            self.assets=[k[:-5] for k in quote if k.endswith("_open") and not k.startswith("^")]
            if len(self.assets)!=73:
                raise ValueError("海外标的池发生变化")
            self.names=[f"{k}.{kind}{sign}" for k in self.assets for kind in ("day","body","gap")
                        for sign in ("+","-")]
        last=self.previous or quote
        cl,op,prev=(np.array([float(row[k+s]) for k in self.assets])
                    for row,s in ((quote,"_close"),(quote,"_open"),(last,"_close")))
        if not np.isfinite([cl,op,prev]).all() or min(cl.min(),op.min(),prev.min())<=0:
            raise ValueError("海外价格缺失")
        change=np.log(cl)-np.log(prev)
        body=np.log(cl/op) if quote["date"]!=last["date"] else np.zeros_like(cl)
        values=np.clip(np.stack([change,body,change-body],axis=1).ravel(),-.25,.25)
        self.previous=quote
        if len(self.trail)==126:
            past=np.stack(self.trail)
            z=(values-past.mean(0))/np.maximum(past.std(0),1e-9)
        else:
            z=np.full_like(values,np.nan)
        self.trail.append(values)
        return z

    def risk(self,day,z):
        if self.locked_year!=day[:4] or not np.isfinite(z).all():
            raise ValueError("缺失当年筛选或风险输入")
        signed=np.stack([z,-z],axis=1).ravel()
        shock=float(max(signed[self.primary]))
        votes=sum(max(signed[choices])>BOUND for choices in self.omissions)
        return dict(shock=shock, veto_count=int(votes), delete_years=len(self.omissions),
                    veto_share=float(votes/len(self.omissions)) if self.omissions else 0.)

