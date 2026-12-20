"""默认检查归档完整性，--replay 在单独目录只用源码和六份行情复算。"""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def check():
    seen = set()
    for line in (ROOT/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        p = (ROOT/name).resolve()
        if p in seen or not p.is_relative_to(ROOT) or not p.is_file() or sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"缺失、重复或校验失败 {name}")
        seen.add(p)
    if not seen:
        raise ValueError("未找到归档清单")
    print(f"已校验 {len(seen)} 个文件", flush=True)


def equal(a, b, label):
    if isinstance(a,dict):
        if a.keys() != b.keys():
            raise ValueError(label)
        for k in a:
            equal(a[k],b[k],label+"/"+k)
    elif isinstance(a,list):
        for u,v in zip(a,b,strict=True):
            equal(u,v,label)
    elif a != b:
        if not math.isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-8):
            raise ValueError(f"{label} 与归档不一致，{a} / {b}")


def replay():
    with TemporaryDirectory(prefix="v31_") as folder:
        temp = Path(folder)
        for name in ("run.py","walk.py","model.py","evaluate.py"):
            shutil.copyfile(ROOT/name,temp/name)
        shutil.copytree(ROOT/"data",temp/"data")
        subprocess.run([sys.executable,"-B","run.py","--out","rebuilt"],cwd=temp,check=True)
        for part in ("validation","exam"):
            reference = ROOT/"outputs"/part
            rebuilt = temp/"rebuilt"/part
            for a in reference.glob("*.csv"):
                with a.open(encoding="utf-8-sig",newline="") as left, (rebuilt/a.name).open(encoding="utf-8-sig",newline="") as right:
                    for i,(u,v) in enumerate(zip(csv.DictReader(left),csv.DictReader(right),strict=True),1):
                        equal(u,v,f"{part}/{a.name}/{i}")
            equal(json.loads((reference/"summary.json").read_text(encoding="utf8")),
                  json.loads((rebuilt/"summary.json").read_text(encoding="utf8")),part)
        print("历史验证与考核的全部 CSV 和汇总数据均已对账。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    check()
    if args.replay:
        replay()

