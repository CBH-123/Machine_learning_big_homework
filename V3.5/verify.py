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
    print("文件校验通过。",flush=True)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        env.update(PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        def call(*args):
            p=subprocess.run([sys.executable,"-B",*args],cwd=path,env=env,capture_output=True,encoding="utf-8")
            require(p.returncode==0,p.stdout+"\n"+p.stderr)
        lock = json.loads((ROOT/"development_lock.json").read_text("utf-8"))
        for n in (*lock["source"],"audit.py"):
            (path/n).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(ROOT/n,path/n)

        def inputs(part):
            for name in ("index","china","us","world") + (("tcn",) if part!="year25" else ()):
                d = Path("data")/part/(name+".csv")
                (path/d).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/d,path/d)

        inputs("early")
        call("run.py","--out","stage1")
        require((path/"stage1/frozen.json").read_bytes()==(ROOT/"development_lock.json").read_bytes(),"前推前锁定不一致")
        compare(path/"stage1/early",ROOT/"outputs/early")
        equal(read(path/"stage1/exploration.csv"),read(ROOT/"outputs/exploration.csv"),"早期模型对照")
        require(list((path/"data").iterdir())==[path/"data/early"],"早期隔离失败")
        print("没有 2023 年及以后行情时，早期收益、调整日期和程序摘要均重建一致。",flush=True)
        (path/"invalid.json").write_text("{}",encoding="utf-8")
        try:
            call("run.py","--through","year25","--lock","invalid.json","--out","invalid")
        except ValueError as failure:
            require("未读取后续分区" in str(failure),failure)
        else:
            raise AssertionError("错误锁定记录未被拒绝")
        require(not (path/"invalid/year23").exists(),"错误锁定产生后续结果")
        print("错误锁定受阻。",flush=True)
        inputs("year23")
        inputs("year24")
        call("run.py","--through","year24","--lock","stage1/frozen.json","--out","first_two")
        for name in ("year23","year24"):
            compare(path/"first_two"/name,ROOT/"outputs"/name)
        print("不含 2025 年行情时，前两年仓位、预测、账本与完整回放一致。",flush=True)
        inputs("year25")
        call("run.py","--through","year25","--lock","stage1/frozen.json","--out","rebuilt")
        compare(path/"rebuilt",ROOT/"outputs")
        days = sum(reconcile(p.parent) for p in (path/"rebuilt").glob("*/daily.csv"))
        call("audit.py","--source","rebuilt","--out","evidence")
        compare(path/"evidence",ROOT/"evidence")
        print(f"历史结果和独立核算一致，逐笔对账 {days} 个账户交易日。")


if __name__=="__main__":
    main()
