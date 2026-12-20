"""可选重建 V3 海外筛选用的十个 TCN 均值。只读 2024 年底以前的课程指数日线。"""
import argparse
import csv
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import tcn_core as core

ROOT = Path(__file__).resolve().parent
N, STEP, LOOKBACK = 1260, 20, 31


def job(args):
    seed, train, y, forward = args
    core.torch.set_num_threads(1)
    core.torch.use_deterministic_algorithms(True)
    core.SEED = seed
    cpu = core.torch.device("cpu")
    windows = np.lib.stride_tricks.sliding_window_view(train, LOOKBACK, axis=0)
    net, mu, sd, _ = core.fit_window(windows, y, cpu, 12)
    series = np.lib.stride_tricks.sliding_window_view(forward, LOOKBACK, axis=0)
    return [core.predict(net, w[None], mu, sd, cpu) for w in series]


def rebuild(out, workers):
    with (ROOT/"data/development/index.csv").open(encoding="utf-8-sig") as f:
        rows = [{k:(v if k=="date" else float(v)) for k,v in r.items()} for r in csv.DictReader(f)]
    days = [r["date"] for r in rows]
    if days != sorted(set(days)) or days[-1] != "2024-12-31":
        raise ValueError("预热卷积网络仅接受历史开发段")
    x = core.build_features(rows)
    close = np.array([r["close"] for r in rows])
    cuts = [next(i for i,d in enumerate(days) if d.startswith(y)) for y in ("2018","2023")] + [len(rows)]
    out.parent.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool, out.open("x",encoding="utf-8-sig",newline="") as dest:
        w = csv.writer(dest,lineterminator="\n")
        w.writerow(["date","trained_through","mean"])
        count = 0
        for start,end in zip(cuts,cuts[1:]):
            for t in range(start,end,STEP):
                # t 日训练最多看到 t-1 的收盘。预测端每个窗口也只截至各自前一日。
                train = x[t-N-LOOKBACK:t-1]
                y = close[t-N:t]/close[t-N-1:t-1]-1
                stop = min(t+STEP,end)
                forward = x[t-LOOKBACK:stop-1]
                jobs = ((s,train,y,forward) for s in range(1,11))
                forecasts = np.array(list(pool.map(job,jobs))).T
                for d,p in zip(days[t:stop],forecasts,strict=True):
                    w.writerow([d,days[t-1],float(np.mean(p))])
                count += 1
                if count%10==0 or stop==end:
                    print(count,days[stop-1],flush=True)
    print("输出",out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".cache/tcn.csv")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    rebuild(args.out,args.workers)

