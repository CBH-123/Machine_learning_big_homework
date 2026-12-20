"""仅读取已存的信号、账本和汇总，不导入模型，不读取行情分区。"""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parent


def require(ok,label):
    if not ok:
        raise ValueError(label)


def load(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def audit(folder,summary):
    marks=load(folder/"daily.csv")
    plans=load(folder/"signals.csv")
    fits=load(folder/"fits.csv")
    orders=load(folder/"orders.csv")
    require(len(marks)==len(plans)==summary["days"],"交易天数")
    require(len(fits)==math.ceil(len(marks)/20)==summary["fit_count"],"训练批次")
    trades=defaultdict(list)
    for item in orders:
        trades[item["date"]].append(item)
    cash=equity=peak=100000.
    qty=fees=worst=0.
    flat=longest=held=0
    old=plans[0]["last_cn"]
    for i,(r,p) in enumerate(zip(marks,plans,strict=True)):
        d=r["date"]
        fit=fits[i//20]
        require(d==p["date"] and int(p["session"])==i+1 and int(p["batch"])==1+i//20,d)
        require(p["last_cn"]==old==p["volume_date"]<d and p["us_session"]<d,d)
        require(p["assumed_us_bjt"]<p["decision_bjt"] and p["decision_bjt"]==d+" 09:00",d)
        require(fit["first_prediction"]==plans[20*(i//20)]["date"] and int(fit["session"])==20*(i//20)+1,d)
        require(fit["open_last_signal"]==fit["increment_last_signal"]<fit["open_label_end"]
                ==fit["increment_label_end"]==fit["trained_through"]==p["trained_through"]
                ==p["increment_through"]==plans[20*(i//20)]["last_cn"]<=old,d)
        old=d
        target=float(r["target"])
        require(target==float(p["target"]) and target in (0.,.5,.75,1.),d)
        if target in (.5,.75):
            require(int(p["eligible"])==1 and float(p["p_score"])>0,d)
            require((target==.75)==(float(p["sigma20"])<=float(p["sigma126"])),d)
        available=qty
        op,cl=float(r["open"]),float(r["close"])
        opening_weight=qty*op/(cash+qty*op)
        for trade in trades.pop(d,[]):
            side,clock=trade["side"],trade["time"]
            require(side in ("SELL","BUY"),d)
            require(clock=="09:30" or (clock=="15:00" and side=="SELL" and i==len(marks)-1),d)
            if side=="BUY":
                require(i<len(marks)-1,d)
            price=float(trade["price"])
            size=float(trade["quantity"])
            require(size>0 and price==(op if clock=="09:30" else cl),d)
            cost=price*size*.0005
            require(abs(cost-float(trade["fee"]))<1e-7,d)
            fees+=cost
            if side=="SELL":
                require(size<=available+1e-8,d)
                available-=size
            signed=size if side=="BUY" else -size
            qty+=signed
            cash-=signed*price+cost
            require(min(cash,qty)>-1e-6,d)
            require(abs(cash-float(trade["cash"]))<1e-5 and abs(qty-float(trade["units"]))<1e-8,d)
            if clock=="09:30":
                opening_weight=qty*op/(cash+qty*op)
        require(abs(opening_weight-float(r["weight"]))<1e-8,d)
        held+=int(opening_weight>1e-8)
        flat=0 if opening_weight>1e-8 else flat+1
        longest=max(flat,longest)
        equity=cash+qty*cl
        peak=max(equity,peak)
        dd=1-equity/peak
        worst=max(worst,dd)
        require(abs(float(r["equity"])-equity)<1e-5 and abs(dd-float(r["drawdown"]))<1e-10,d)
    require(not trades and abs(qty)<1e-8 and summary["order_count"]==len(orders),"期末份额或委托")
    require(held==summary["held_days"] and longest==summary["longest_flat"],"持仓或空仓天数")
    require(abs(fees-summary["fees"])<1e-5 and abs(cash-summary["final_equity"])<1e-5,"终值或手续费")
    require(abs(cash/100000-1-summary["net_return"])<1e-10 and abs(worst-summary["max_drawdown"])<1e-10,"收益回撤")
    return dict(checked_days=len(marks),checked_trades=len(orders),timing_ok=True,t1_ok=True,
                ending_cash=round(cash,2),ending_units=round(qty,8),max_drawdown=worst)


if __name__=="__main__":
    folder=ROOT/"result"
    get=lambda file:json.loads(file.read_text(encoding="utf-8"))
    info=get(folder/"summary.json")
    lock=get(ROOT/"protocol.json")["protocol"]
    require(sha(ROOT/"protocol.json")==info["protocol_sha256"]==get(folder/"started.json")["lock_sha256"],"协议校验")
    require(sha(ROOT/"assess.py")==lock["runner"] and sha(Path(__file__))==lock["ledger_checker"],"脚本校验")
    for f,h in get(folder/"hashes.json").items():
        require(sha(folder/f)==h,f)
    require(info["version"]=="V3.7" and info["rule"]=="stable" and info["days"]==252,"考核配置")
    require(info["first"]=="2025-10-10" and info["last"]=="2026-10-23","日期范围")
    require(load(folder/"signals.csv")[0]["last_cn"]=="2025-10-09","初始时点")
    print(json.dumps(audit(folder,info),ensure_ascii=False,indent=2))

