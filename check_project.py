"""项目维护入口。只读检查存档，按需在临时目录运行历史测试。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from maintenance.archive import ROOT, V2, V3, FROZEN, SERIES, HISTORY, check_frozen, snapshot
from maintenance.audit import check_links, check_scores, check_v3_ledger, history_inputs


def run(folder, *args):
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-B", *args], cwd=folder, env=env, check=True)


def historical_tests(folder, files, rebuild):
    # 独立目录只接收已登记文件，避免同名模块串用以及导入其他版本的数据。
    with TemporaryDirectory(prefix="course-history-") as tmp:
        for path in files:
            target = Path(tmp) / path.relative_to(folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        print(f"历史测试 {folder.name}", flush=True)
        run(tmp, "-m", "unittest", "test_history")
        if rebuild:
            run(tmp, "verify.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="增加 V3.2 至 V3.7 历史单元测试")
    parser.add_argument("--rebuild-history", action="store_true", help="包含上述测试及六版历史复算")
    args = parser.parse_args()
    archives = {d: snapshot(d) for d in [V2, V3, *SERIES]}
    check_frozen()
    count = sum(history_inputs(d, archives[d]) for d in [V3, *SERIES])
    print(f"归档清单与冻结协议通过，{count} 份历史输入日期通过", flush=True)
    stats = check_v3_ledger(V3 / "outputs/locked_walk/course")
    print(f"V3 已核对 {stats['days']} 天、{stats['orders']} 笔成交。V3.7 存档核对如下", flush=True)
    run(FROZEN, "-I", "check_result.py")
    check_scores(stats)
    pages = [p for files in archives.values() for p in files if p.suffix == ".md"]
    for folder in [ROOT, ROOT / "docs", ROOT / "paper", ROOT / "论文大纲", FROZEN]:
        pages.extend(folder.glob("*.md"))
    print(f"首页成绩与 {check_links(pages)} 个本地链接通过", flush=True)
    run(ROOT, "-m", "unittest", "maintenance.test_tools")
    if args.history or args.rebuild_history:
        for folder in HISTORY:
            historical_tests(folder, archives[folder], args.rebuild_history)
    print("检查通过。未运行考核策略。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"检查失败：{error}")
