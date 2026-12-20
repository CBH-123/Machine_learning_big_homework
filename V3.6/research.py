"""仅用截至 2022 年的早期样本记录主要探索性对照。"""
from itertools import groupby
from evaluate import account
from increment import GROUPS
from policy import original,veto
from walk import save


def alternatives(r):
    v3=original(r)
    open_for_trade=not veto(r) and not r["world_stop"]
    hold=bool(v3 and r["prior_v3"])
    free=open_for_trade and not v3
    delta=r["mean_delta"]
    cut=min(0.,r["proposed_change"])
    add=max(0.,r["proposed_change"])
    table=dict(v3=v3,raw=v3+cut+add,lighten=v3+cut,participate=v3+add,
               quarter=v3+.5*(cut+add),full=v3+2*(cut+add),
               flat_fee_5=v3+cut+.5*(free and delta>.0005),
               flat_fee_10=v3+cut+.5*(free and delta>.001),
               without_style_check=v3+add-.5*(hold and delta<0),
               without_joint_check=v3+add-.5*(hold and r["style"]<0),
               include_initial=v3+add-.5*(v3 and r["style"]<0 and delta<0))
    for k in (*GROUPS,"mean_delta"):
        table["reduce_"+k]=v3-.5*(v3 and r[k]<0)
        table["hold_"+k]=v3-.5*(hold and r[k]<0)
        table["add_"+k]=v3+.5*(free and r[k]>.001)
        table["confirm_"+k]=v3+.5*(free and r[k]>.001 and r["control"]>0)
    return table


def explore(folder,rows,bars):
    if rows[-1]["date"]!="2022-12-30":
        raise ValueError("禁止在后续年份重选策略")
    weights=[alternatives(r) for r in rows]
    windows=[(year,list(ix)) for year,ix in groupby(range(len(rows)), key=lambda i: rows[i]["date"][:4])]
    windows.append(("early",list(range(len(rows)))))
    output=[]
    for label,ix in windows:
        prices=[bars[i] for i in ix]
        for k in weights[0]:
            pos=[weights[i][k] for i in ix]
            outcomes=[account(prices,pos,s)[0] for s in (0.,.0005,.001)]
            output.append(dict(period=label,rule=k,changed=sum(weights[i][k]!=weights[i]["v3"] for i in ix),
                               net=outcomes[0]["net_return"],dd=outcomes[0]["max_drawdown"],
                               stress_net=outcomes[1]["net_return"],high_slip_net=outcomes[2]["net_return"]))
    save(folder/"exploration.csv",output)

