"""V3 复核入口。把训练、重建和对账分开。不会写入存档目录。"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCE = "data/auxiliary/locked_walk"
SELECTED = "outputs/locked_walk/selection"
REPLICA = "experiments/locked_review/replica.py"
PARTS = ("index.csv", "china.csv", "us.csv", "world.csv")


def check(root):
    """逐字节检查清单。只检查原件，不要求复现过程生成的文件也在清单内。"""
    seen = set()
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        item = (root / name).resolve()
        if item in seen or not item.is_relative_to(root.resolve()):
            raise ValueError("重复或越界路径 " + name)
        if not item.is_file() or sha256(item.read_bytes()).hexdigest() != expected:
            raise ValueError("文件缺少或发生变化 " + name)
        seen.add(item)
    if not seen:
        raise ValueError("校验清单为空")
    return len(seen)


def inputs(mode):
    files = [f"{SOURCE}/history/{name}" for name in PARTS]
    if mode == "replay":
        return files + [f"{SOURCE}/exam/{name}" for name in PARTS] + [REPLICA, f"{SELECTED}/frozen.json"]
    if mode != "history":
        raise ValueError(mode)
    files += ["backtest.py", "features.py", "market_data.py", "settings.py", "tcn.py", "utility.py",
              "experiments/__init__.py"]
    for folder in ("locked_walk", "overnight_reversal", "relative_reversal"):
        files += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "experiments" / folder).glob("*.py"))]
    return files


def run(mode, workers):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with TemporaryDirectory(prefix="chinext_v3_") as folder:
        temp = Path(folder)
        for name in inputs(mode):
            (temp/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, temp/name)
        if mode == "history":
            cmd = ["-s", "-B", "-m", "experiments.locked_walk", "select", "--workers", str(workers)]
        else:
            cmd = ["-I", "-B", REPLICA, "--out", "rebuilt"]
        subprocess.run([sys.executable, *cmd], check=True, cwd=temp, env=env)
        if mode == "history":
            names = sorted(p.name for p in (temp / SELECTED).iterdir() if p.is_file())
            if len(names) != 9:
                raise ValueError("历史选模输出数量有误")
            for name in names:
                if (temp/SELECTED/name).read_bytes() != (ROOT/SELECTED/name).read_bytes():
                    raise ValueError(f"历史输出与存档存在差异，先核对环境与数值精度。首个差异 {name}")
            print("只用历史数据生成的 9 个选模文件与存档逐字节一致。")
        else:
            from experiments.locked_review.compare import compare

            proof = compare(temp/"rebuilt", temp/"reconciled")
            result = json.loads((temp/"rebuilt/result.json").read_text("utf-8"))
            print(f"逐日对账通过。{proof['days']} 日，{proof['batches']} 次拟合，"
                  f"{proof['orders']['fills']} 笔成交，期末 {result['equity']:,.2f} 元。")
            print(f"区间净收益 {result['net']:+.2%}，最大收盘回撤 {result['max_dd']:.2%}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--history", action="store_true", help="在没有考核数据和旧结果的临时目录重新选模")
    which.add_argument("--replay", action="store_true", help="从日线和冻结规则独立重算，再与存档对账")
    parser.add_argument("--workers", type=int, default=4, help="历史选模使用的进程数")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 需要大于零")
    if args.history or args.replay:
        run("history" if args.history else "replay", args.workers)
    else:
        print(f"清单中 {check(ROOT)} 个文件校验通过。独立复算请运行 python verify.py --replay")
