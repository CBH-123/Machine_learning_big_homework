"""python -m experiments.locked_walk select / exam / check"""
import argparse
from pathlib import Path
from . import audit, data, freeze, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "exam", "check", "export-history", "export-exam"))
    parser.add_argument("--selection", type=Path, default=data.OUTPUT / "selection")
    parser.add_argument("--out", type=Path, default=data.OUTPUT / "course")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plot", action="store_true", help="考核结束后生成报告用图")
    a = parser.parse_args()
    if a.workers < 1:
        parser.error("并行进程数必须大于零")
    if a.action == "export-history":
        data.split(data.HISTORY)
    elif a.action == "select":
        freeze.select(a.selection, a.workers)
    elif a.action == "check":
        print(freeze.verify(a.selection))
    elif a.action == "export-exam":
        freeze.verify(a.selection)
        data.split(data.EXAM, exam=True)
    else:
        results = replay.play(a.selection, a.out, a.workers)
        audit.evaluate(a.selection, a.out, *results)
        if a.plot:
            from .plots import draw
            draw(a.out)


if __name__ == "__main__":
    main()
