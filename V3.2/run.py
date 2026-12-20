"""V3.2 历史实验。默认只开发，--confirm 将锁定的一个候选与固定基线比较。"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from walk import ROOT, save, stream
from strategy import RULES, REFERENCE, OPEN_REF, ROUND_ONE, ROUND_TWO, nominate, passes, decide
from evaluate import report


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def sources():
    return {name:sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ("model.py","walk.py","evaluate.py","strategy.py","run.py")}


def develop(folder, rows, bars):
    stats = report(folder/"development","development",rows,bars,RULES)
    winner, ranking = nominate(stats)
    save(folder/"ranking.csv",ranking)
    frozen = dict(through=bars[-1]["date"], primary=winner, baseline=REFERENCE,
                  first_round=ROUND_ONE, additional_development=ROUND_TWO,
                  chosen_by="2021-23 annual stress returns and maximum closing drawdowns",
                  promotion="both net and 5bp stressed return higher, neither maximum drawdown larger",
                  inputs={line.split("  ")[1]:line[:64] for line in
                          (ROOT/"inputs.sha256").read_text("ascii").splitlines() if "/development/" in line},
                  source=sources())
    write_json(folder/"frozen.json", frozen)
    print(f"截至 {bars[-1]['date']} 共 {len(rows)} 日，提名 {winner}",flush=True)
    return winner, stats


def show(stats,part):
    for r in stats:
        if r["period"]==part:
            print(f"{r['strategy']:18} 收益 {r['net']:+8.2%}  回撤 {r['dd']:7.2%}  "
                  f"额外单边 5bp 收益 {r['stress_net']:+8.2%}  回撤 {r['stress_dd']:7.2%}")


def run(folder,confirm=False,locked=None):
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} 非空，请使用新输出目录")
    policy = {"development":RULES}
    # 生成器在开发阶段 yield 后暂停。直到锁定规则、检查源码、核对指定锁文件，才打开后段。
    iterator = stream(folder,policy,decide,confirm=confirm)
    _,dev,dev_bars = next(iterator)
    winner, stats = develop(folder,dev,dev_bars)
    show(stats,"development")
    if locked is not None and (folder/"frozen.json").read_bytes() != Path(locked).read_bytes():
        raise ValueError("提名、代码或开发分区与预先锁定的实验不符")
    if not confirm or not winner:
        return
    frozen = json.loads((folder/"frozen.json").read_text(encoding="utf-8"))
    if frozen["source"]!=sources() or frozen["primary"]!=winner:
        raise ValueError("锁定内容发生变化")
    names = (REFERENCE,OPEN_REF,winner)
    policy["confirmation"] = names
    part,rows,bars = next(iterator)
    check = report(folder/part,part,rows,bars,names)
    show(check,part)
    chosen = {r["strategy"]:r for r in check if r["period"]==part}
    passed = passes(chosen[winner],chosen[REFERENCE])
    result = dict(nominated=winner,passed=passed,default=winner if passed else REFERENCE,
                  first=bars[0]["date"],last=bars[-1]["date"],days=len(bars),
                  changes_vs_baseline=sum(r[winner+"_target"]!=r[REFERENCE+"_target"] for r in rows))
    write_json(folder/"result.json",result)
    print(f"复核 {'通过' if passed else '未通过'}，保留 {result['default']}")
    # 只汇总已锁定候选及固定对照。开发与复核交界处的连续账户不用于排名。
    panel = dev+rows
    prices = dev_bars+bars
    for name, first in (("full","2021-01-01"),("since2023","2023-01-01")):
        start = next(i for i,b in enumerate(prices) if b["date"]>=first)
        overall = report(folder/name,name,panel[start:],prices[start:],names)
        show(overall,name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--confirm",action="store_true",help="开发后只用历史复核段检验提名方案")
    p.add_argument("--locked",type=Path,help="复核前核对已有冻结文件")
    args = p.parse_args()
    print("输出目录",args.out)
    run(args.out,args.confirm,args.locked)

