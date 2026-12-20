"""可选的 TCN 重训。拼接已校验的开发期日线，在临时目录调用原版训练流程。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    import tcn_train as rebuild_tcn
    from walk import ROOT, checked

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/".cache/tcn_rebuilt.csv")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        rebuild_tcn.ROOT = Path(tmp)
        target = Path(tmp)/"data/development"
        target.mkdir(parents=True)
        sources = [checked(part) for part in ("early","year23","year24")]
        def merge(name):
            tables = [p[name].read_text(encoding="utf-8-sig").splitlines() for p in sources]
            if len(set(t[0] for t in tables)) != 1:
                raise ValueError("开发期表头不一致")
            return "\n".join([tables[0][0]]+[line for t in tables for line in t[1:]]) + "\n"
        (target/"index.csv").write_text(merge("index"), encoding="utf-8-sig",newline="\n")
        rebuild_tcn.rebuild(args.out, args.workers)
        if args.out.read_text(encoding="utf-8-sig") != merge("tcn"):
            raise ValueError("重训预测与随包版本存在差异，请检查软件环境和浮点精度")
        print("全部历史卷积预测一致。")


if __name__ == "__main__":
    main()

