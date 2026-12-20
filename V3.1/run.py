"""在独立目录重建 V3.1，默认不改写归档。"""
import argparse
from pathlib import Path
from datetime import datetime

from walk import ROOT, stream
from evaluate import evaluate


def run(output, history_only=False, plot=False, data=ROOT/"data"):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出目录非空，请更换 --out 路径 {output}")
    for dest, signals, bars in stream(data, output, history_only):
        result = evaluate(dest, signals, bars)
        print(f"{dest.name}  {result['first']} 至 {result['last']}")
        for key, q in result["prediction"].items():
            print(f"  {key:26} {q['n']} 个标签  命中 {q['accuracy']:.2%}  "
                  f"MAE {q['mae']:.3f} 点  无变化基准 {q['naive_mae']:.3f} 点")
        for key, m in result["strategies"].items():
            print(f"  {key:12} 净收益 {m['net_return']:+.2%}  最大收盘回撤 {m['max_drawdown']:.2%}  "
                  f"成交 {m['order_count']} 笔  期末 {m['final_equity']:,.2f} 元")
        if plot:
            from plot import draw
            draw(dest)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-only", action="store_true", help="只读历史分区")
    parser.add_argument("--plot", action="store_true", help="生成净值和回撤图")
    parser.add_argument("--out", type=Path, default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    print("结果目录", run(args.out, args.history_only, args.plot))

