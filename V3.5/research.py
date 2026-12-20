"""仅在 2020 至 2022 年重建探索对照，保留失败的模型与去掉单项条件的结果。"""
from itertools import groupby

from evaluate import account
from policy import FEE_BUFFER, original
from walk import save


def options(r):
    base = original(r)
    first = base and not r["prior_base"]
    possible = not (base or r["prior_base"] or r["world_stop"] or r["local_stop"])
    bull = r["state"] == 1
    score = r["foreign_open"]
    positive = r["blend_open"]>0
    weak = r["blend_open"]<FEE_BUFFER
    overseas = r["macro_global"]<0
    change = r["proposed_change"]
    cut = min(change,0.)
    add = max(change,0.)
    result = dict(v3=base,raw=base+change,cut_only=base+cut,add_only=base+add,
                  full=base+2*change,weak_without_macro=base+add-.5*(first and weak),
                  weak_without_blend=base+add-.5*(first and overseas),
                  absolute=base+cut+.5*(possible and bull and positive and score>FEE_BUFFER),
                  relative=base+cut+.5*(possible and bull and positive and score>max(0.,r["foreign_mean"])),
                  no_trend=base+cut+.25*(possible and positive)*(
                      int(score>FEE_BUFFER)+int(score>max(0.,r["foreign_mean"]))),
                  dip=base+cut+.5*(possible and bull and score>0 and r["index"]<0))
    # 单模型对照及三个等权组合
    fields = {k:r[k] for k in ("macro_global","macro_state","gap_global","gap_state",
                                "foreign_open","gate","blend_open")}
    total = r["macro_state"]+r["gap_state"]
    fields.update(pair=total/2, triple=(total+score)/3, four=(total+score+r["blend_open"])/4)
    for k,x in fields.items():
        result["first_"+k]=base-.5*(first and x<0)
        result["buy_"+k]=base+.5*(possible and bull and x>FEE_BUFFER)
    return result


def explore(folder,rows,bars):
    if rows[-1]["date"] != "2022-12-30":
        raise ValueError("探索对照只允许早期历史")
    weights = [options(r) for r in rows]
    for i,r in enumerate(rows):
        for k in list(weights[i]):
            if not k.startswith("first_"):
                continue
            name = k.replace("first_","whole_")
            keep = i and r["prior_base"] and weights[i]["v3"]
            weights[i][name] = weights[i-1][name] if keep else weights[i][k]
    output = []
    windows = [(y,list(ix)) for y,ix in groupby(range(len(rows)),key=lambda i:rows[i]["date"][:4])]
    windows.append(("exploration",list(range(len(rows)))))
    for period,ids in windows:
        prices = [bars[j] for j in ids]
        for name in weights[0]:
            targets = [weights[j][name] for j in ids]
            base = [weights[j]["v3"] for j in ids]
            fees = [account(prices,targets,s)[0] for s in (0.,.0005,.001)]
            output.append(dict(period=period,rule=name,days=len(ids),
                               changed=sum(x!=y for x,y in zip(base,targets,strict=True)),
                               net=fees[0]["net_return"],dd=fees[0]["max_drawdown"],
                               stress_net=fees[1]["net_return"],high_slip_net=fees[2]["net_return"]))
    save(folder/"exploration.csv",output)

