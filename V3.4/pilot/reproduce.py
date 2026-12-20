"""重建 2022 年末锁定的首轮试验。只写入开发诊断，不读取复核年。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# 本文件单独启动，使用 2022 年末锁定的试验模块及共用的逐日回放器。
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))
from adaptive import Annual
from evaluate import account
from policy import BASE, CURRENT, PROBES, decide, original
from walk import save, stream


def check_lock():
    record = json.loads((ROOT/"early_lock.json").read_text("utf8"))
    for name, digest in record["code"].items():
        source = HERE/name if (HERE/name).is_file() else ROOT/name
        if sha256(source.read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    files = (ROOT/"inputs.sha256").read_text("ascii").splitlines()
    if record["inputs"] != [row for row in files if "data/early/" in row]:
        raise ValueError("早期分区摘要不同")


def replay(folder):
    check_lock()
    engine = Annual()
    book = []
    results = []
    with TemporaryDirectory() as tmp:
        stages = stream(Path(tmp), {k:(BASE, CURRENT) for k in ("early","year23","year24")},
                        decide, through="year24", engine=engine)
        for part, rows, prices in stages:
            if part == "early":
                continue
            for name in (BASE, CURRENT):
                weights = [row[name+"_target"] for row in rows]
                stats = [account(prices, weights, slip=s)[0] for s in (0.,.0005,.001)]
                results.append(dict(year=rows[0]["date"][:4], strategy=BASE if name==BASE else "pilot",
                                    net=stats[0]["net_return"], dd=stats[0]["max_drawdown"],
                                    stress=stats[1]["net_return"], high_slip=stats[2]["net_return"]))
        for last, effects in engine.past:
            for k in PROBES:
                count, gain, best = effects[k]
                book.append(dict(last=last, proposal=k, count=count, log_gain_5bp=gain, best=best))
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/"pilot.csv",results)
    save(folder/"pilot_checks.csv",engine.checks)
    save(folder/"pilot_probes.csv",book)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    replay(parser.parse_args().out)

