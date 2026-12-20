"""仅用历史里已登记的十九个输入，在隔离临时目录重新开发、冻结、复核和对账。"""
from pathlib import Path
import sys
import csv
import json
import math
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from hashlib import sha256

ROOT = Path(__file__).resolve().parent


def require(condition, note):
    if not condition:
        raise ValueError(str(note))


def read(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def equal(a,b,label):
    if isinstance(a,dict):
        require(a.keys()==b.keys(),label)
        for k in a:
            equal(a[k],b[k],f"{label}/{k}")
    elif isinstance(a,list):
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            equal(x,y,f"{label}/{i}")
    elif a!=b:
        require(math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),label)


def reconcile(folder):
    """从实际成交清单重建现金与 T+1 份额，逐日核对；不调用策略的交易函数。"""
    all_trades=read(folder/"orders.csv")
    daily=read(folder/"daily.csv")
    labels=[k[:-7] for k in daily[0] if k.endswith("_equity")]
    for name in labels:
        book={}
        for order in all_trades:
            if order["strategy"]==name:
                book.setdefault(order["date"],[]).append(order)
        cash,shares=100000.,0.
        for i,r in enumerate(daily):
            sellable=shares
            for o in book.pop(r["date"],[]):
                buy=o["side"]=="BUY"
                q,price=float(o["quantity"]),float(o["price"])
                require(q>0 and o["side"] in ("BUY","SELL"),o)
                require(o["time"]=="09:30" or (o["time"]=="15:00" and not buy and i==len(daily)-1),o)
                require(not (buy and i==len(daily)-1),o)
                require(price==float(r["open" if o["time"]=="09:30" else "close"]),o)
                if not buy:
                    require(q<=sellable+1e-8,o)
                    sellable-=q
                signed=q if buy else -q
                shares+=signed
                cash-=price*signed+price*q*.0005
                require(abs(float(o["cash"])-cash)<1e-5 and abs(float(o["units"])-shares)<1e-8,o)
                require(abs(float(o["fee"])-price*q*.0005)<1e-6 and cash>=-1e-6,o)
            require(abs(cash+shares*float(r["close"])-float(r[name+"_equity"]))<1e-5,(name,r["date"]))
        require(not book and abs(shares)<1e-8,name)
    return len(labels)*len(daily)


def compare(folder,reference):
    def paths(root):
        return {f.relative_to(root) for f in root.rglob("*") if f.suffix in (".csv",".json")}
    require(paths(folder)==paths(reference),"输出清单不一致")
    for file in reference.rglob("*"):
        if file.suffix not in (".csv",".json"):
            continue
        name=file.relative_to(reference)
        if file.suffix==".csv":
            equal(read(folder/name),read(file),name)
        else:
            get=lambda f:json.loads(f.read_text(encoding="utf-8"))
            equal(get(folder/name),get(file),name)


def main():
    for line in (ROOT/"SHA256SUMS.txt").read_text("utf-8").splitlines():
        h,name=line.split("  ",1)
        file=(ROOT/name).resolve()
        require(file.is_relative_to(ROOT) and sha256(file.read_bytes()).hexdigest()==h,name)

    with TemporaryDirectory() as temp:
        path=Path(temp)
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        env.update(PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        def call(*args,refusal=""):
            result=subprocess.run([sys.executable,"-B",*args],cwd=path,env=env,capture_output=True,encoding="utf-8")
            ok=result.returncode!=0 and refusal in result.stderr if refusal else result.returncode==0
            require(ok,result.stdout+"\n"+result.stderr)

        def inputs(part):
            names=("index","us","world","china")+(("tcn",) if part!="year25" else ())
            for n in names:
                item=Path("data")/part/(n+".csv")
                (path/item).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/item,path/item)

        src=json.loads((ROOT/"early_lock.json").read_text("utf-8"))["source"]
        for name in (*src,"audit.py"):
            shutil.copyfile(ROOT/name,path/name)
        saved=ROOT/"outputs"
        inputs("early")
        # 临时目录内故意给出无效锁，前一阶段应可复算，下一阶段应在读价前被阻止。
        def bad(key):
            return f"{key} 不一致，未读取后续行情"
        (path/"early_lock.json").write_text("{}",encoding="utf-8")
        call("trial.py","--stage","review","--out","first",refusal=bad("early_lock.json"))
        require(not (path/"first/year23").exists() and not (path/"data/year23").exists(),"早期隔离失效")
        require((path/"first/early_lock.json").read_bytes()==(ROOT/"early_lock.json").read_bytes(),"第一次锁定不一致")
        shutil.copyfile(path/"first/early_lock.json",path/"early_lock.json")
        print("仅用 2022 年及以前数据，第一次锁定一致。",flush=True)
        inputs("year23")
        inputs("year24")
        (path/"frozen.json").write_text("{}",encoding="utf-8")
        call("trial.py","--stage","review","--out","second",refusal=bad("frozen.json"))
        require(not (path/"second/year25").exists() and not (path/"data/year25").exists(),"开发期隔离失效")
        require((path/"second/frozen.json").read_bytes()==(ROOT/"frozen.json").read_bytes(),"第二次锁定不一致")
        equal(read(path/"second/selection.csv"),read(saved/"selection.csv"),"候选评估")
        for name in ("early","year23"):
            compare(path/"second"/name,saved/name)
        equal(read(path/"second/year24/signals.csv"),read(saved/"year24/signals.csv"),"2024 目标")
        shutil.copyfile(path/"second/frozen.json",path/"frozen.json")
        print("无 2025 年数据时复现选型，错误锁定均已被拒绝。",flush=True)
        inputs("year25")
        call("trial.py","--stage","review","--out","rebuilt")
        compare(path/"rebuilt",saved)
        days=sum(reconcile(f.parent) for f in (path/"rebuilt").glob("*/daily.csv"))
        call("audit.py","--source","rebuilt","--out","evidence")
        compare(path/"evidence",ROOT/"evidence")
        print(f"隔离重放一致，逐笔核算 {days} 个账户交易日，含分段、对照与连续账户。")


if __name__=="__main__":
    main()

