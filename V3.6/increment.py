"""仅从已完成的日线提取四组 V3 未使用的输入，估计给定基准特征后的增量。"""
import calendar
from collections import deque
from datetime import date
import math
import numpy as np

GROUPS = ("activity", "options", "style", "calendar")
VOLUME = ("sh000001","sh000016","sh000300","sh000852","sh000905","sz399001")
VOLATILITY = ("^GVZ","^OVX")
SECTORS = ("^DJT","^DJU","^XAX","^OEX")
WINDOW, STEP = 1260, 20


def positive_logs(quote, names, field):
    values = np.array([float(quote[k+"_"+field]) for k in names])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("新增输入缺失或非正")
    return np.log(values)


def activity(history):
    # 先在各自的时间序列上取相对量，避免把有交叉成分股的指数成交量直接相加。
    x = np.stack(history)
    def contrasts(change):
        return [change.mean(), change[3:5].mean()-change[1:3].mean(),
                change[5]-change[0], change.std()]
    return np.array(contrasts(x[-1]-x[-2]) + contrasts(x[-1]-x[-6:-1].mean(0))
                    + contrasts(x[-5:].mean(0)-x[-25:-5].mean(0)))


def calendar_fields(day, last, foreign):
    # 不查询下一交易日，也不使用年末整理的节假日表。
    d, prev, abroad = map(date.fromisoformat,(day,last,foreign))
    length = calendar.monthrange(d.year,d.month)[1]
    theta = d.day*2*math.pi/length
    return np.array([*(d.weekday()==i for i in range(5)),math.sin(theta),math.cos(theta),
                     d.month!=prev.month,d.day<=5,d.day>length-5,
                     (d-prev).days>3,(d-abroad).days>1],float)


def features(past, vec, pred, day, world, volumes, overseas):
    iv = positive_logs(world,VOLATILITY,"close")
    close = positive_logs(world,SECTORS,"close")
    body = close-positive_logs(world,SECTORS,"open")
    if overseas and overseas[-1][0]==world["date"]:
        body = np.zeros_like(body)
    overseas.append((world["date"],iv,close))
    if len(volumes)<25 or len(overseas)<21 or "rank" not in vec:
        return None
    ivs = np.stack([v[1] for v in overseas])
    vol = np.r_[iv,iv-ivs[-2],iv-ivs[-6],iv-ivs[:-1].mean(0)]
    def spread(x):
        return (x[0]-x[1],x[2]-x[3])
    # 运输与公用事业、交易所综合指数与大盘股的强弱差。
    style = np.array([z for x in (close-overseas[-2][2], body,
                                  close-overseas[-6][2],close-overseas[0][2]) for z in spread(x)])
    groups = dict(activity=activity(volumes),options=vol,style=style,
                  calendar=calendar_fields(day,past.days[-1],world["date"]))
    control = np.array([pred["open_ret"],pred["close_ret"],pred["utility"],pred["gate"],
                        pred["etf"] or 0.,float(pred["etf"] is None),
                        vec["index"],vec["sector"],vec["rank"],vec["volume63"]])
    if not all(np.isfinite(v).all() for v in (control,*groups.values())):
        raise ValueError("预测特征不是有限数")
    return control,groups


def standardize(train):
    mu = train.mean(axis=0)
    sd = np.maximum(train.std(axis=0),1e-8)
    return lambda x: np.clip((x-mu)/sd,-4,4)


class PartialModel:
    """只在训练样本里线性投影。新特征与控制变量的训练内样本协方差接近零。"""
    def __init__(self, x, groups, y):
        n = len(y)
        self.scale = standardize(x)
        z = self.scale(x)
        self.offset = z.mean(0)
        z = z-self.offset
        self.avg = float(y.mean())
        self.base = np.linalg.solve(z.T@z+n*np.eye(z.shape[1]), z.T@(y-self.avg))
        errors = y-self.avg-z@self.base
        design = np.column_stack((np.ones(n),z))
        self.experts = {}
        self.max_overlap = 0.
        for name,a in groups.items():
            scale = standardize(a)
            normalized = scale(a)
            projection = np.linalg.lstsq(design,normalized,rcond=1e-8)[0]
            residual = normalized-design@projection
            self.max_overlap=max(self.max_overlap,float(np.abs(design.T@residual/n).max()))
            coef = np.linalg.solve(residual.T@residual+n*np.eye(a.shape[1]),residual.T@errors)
            self.experts[name]=(scale,projection,coef)
        if self.max_overlap > 1e-7:
            raise ValueError("训练期投影残差不满足正交要求")

    def predict(self, x, groups):
        z = self.scale(x)-self.offset
        out = {"control":float(self.avg+z@self.base)}
        for name,(scale,projection,coef) in self.experts.items():
            out[name] = float((scale(groups[name])-np.r_[1.,z]@projection)@coef)
        out["mean_delta"]=float(np.mean([out[k] for k in GROUPS]))
        return out


class Increment:
    def __init__(self):
        self.volumes=deque(maxlen=25)
        self.overseas=deque(maxlen=21)
        self.train=deque(maxlen=WINDOW+1)
        self.log=[]
        self.forecast=None
        self.step=0
        self.last_cn=None
        self.year=None
        self.previous=False

    def after(self, observed):
        if self.last_cn and self.last_cn>=observed["date"]:
            raise ValueError("境内宽基日期错位")
        self.volumes.append(positive_logs(observed,VOLUME,"volume"))
        self.last_cn=observed["date"]

    def open_year(self,day):
        self.year=day[:4]

    def finish_year(self,rows,bars):
        if rows[-1]["date"]!=bars[-1]["date"] or rows[-1]["date"][:4]!=self.year:
            raise ValueError("年度错位")

    def fit(self,past,day):
        history=list(self.train)
        labeled=history[:-1]
        n=len(labeled)
        if n<300 or [r[0] for r in history]!=past.days[-n-1:] or history[-1][0]>=day:
            raise ValueError("开盘标签越界")
        prices=np.array([r[0] for r in past.cn[-n-1:]])
        y=np.clip(prices[1:]/prices[:-1]-1,-.05,.05)
        self.model=PartialModel(np.stack([r[1] for r in labeled]),
                                {k:np.stack([r[2][k] for r in labeled]) for k in GROUPS}, y)
        self.log.append(dict(first_prediction=day,first_signal=labeled[0][0],
                             last_signal=labeled[-1][0],label_end=history[-1][0],n=n,
                             max_abs_cross_moment=self.model.max_overlap))

    def before(self,past,vec,us,world,day,pred):
        if self.last_cn and self.last_cn!=past.days[-1]:
            raise ValueError("宽基滞后日期错位")
        if world["date"]!=us["date"] or world["date"]>=day:
            raise ValueError("海外日期越界")
        data=features(past,vec,pred,day,world,self.volumes,self.overseas)
        if data is None:
            if day >= "2020-01-01":
                raise ValueError("新增信息历史不足")
            return
        if day >= "2020-01-01":
            if self.step%STEP==0:
                self.fit(past,day)
            self.forecast=self.model.predict(*data)
            self.step+=1
        self.train.append((day,*data))

    def signals(self,row):
        if row["date"][:4]!=self.year or self.last_cn!=row["last_cn"]:
            raise ValueError("状态错位")
        result=dict(**self.forecast,increment_through=self.log[-1]["label_end"],
                    volume_date=self.last_cn,prior_v3=int(self.previous))
        from policy import original
        self.previous=bool(original(row))
        return result

