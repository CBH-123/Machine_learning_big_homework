"""仅用教师日线重建 TCN 价格票和交易效用票。归档不含事后持仓。"""
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import platform

import numpy as np
from threadpoolctl import threadpool_limits

import settings
import tcn
import utility
from .market import RAW, digest, read_csv, write_csv, write_json

SEEDS = tuple(range(2020, 2030))
DEFAULT = settings.TCN.seed
BLOCKS = ("early", "history", "course")
FILES = ("base.py", "market.py", "../../features.py", "../../settings.py",
         "../../market_data.py", "../../tcn.py", "../../utility.py")


def buffer(predictions, entry=settings.TRADING.entry_return):
    """与原策略一致，各训练区间开始前票为零。支持一列或多列种子。"""
    x = np.asarray(predictions, float)
    if x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("预测必须为有限的一维或二维数组")
    held = np.zeros(x.shape[1:], dtype=bool)
    votes = np.empty(x.shape, dtype=bool)
    for i, score in enumerate(x):
        held = (score > entry) | (held & (score > 0))
        votes[i] = held
    return votes


def clock(rows, block, end):
    start = settings.PERIODS[block][0]
    indices = [i for i, row in enumerate(rows) if start <= str(row["date"]) <= str(end)]
    if not indices or indices[0] < 1:
        raise ValueError(f"无可用的 {block} 历史")
    # 原效用模型在历史复核段从 2019 年启动重训日历。
    first_utility = (next(i for i, r in enumerate(rows) if r["date"].year == 2019)
                     if block == "history" else indices[0])
    for i in indices:
        def fit_day(first):
            return str(rows[i - 1 - (i - first) % settings.MARKET.refit_every]["date"])

        yield dict(block=block, target_date=str(rows[i]["date"]), asof_date=str(rows[i-1]["date"]),
                   tcn_fit=fit_day(indices[0]), utility_fit=fit_day(first_utility))


def train_one(job):
    rows, block, end, seed = job
    rows = [r for r in rows if r["date"] <= end]
    first = date.fromisoformat(settings.PERIODS[block][0])
    torch = tcn.torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    old = tcn.SEED
    try:
        tcn.SEED = seed
        with threadpool_limits(limits=1, user_api="blas"):
            fc, _, _ = tcn.rolling(rows, first, end, torch.device("cpu"))
            if seed == DEFAULT:
                since = date(2019, 1, 1) if block == "history" else first
                votes = utility.utility_decisions(rows, since, end)
                votes = [v for v in votes if v["target_date"] >= str(first)]
    finally:
        tcn.SEED = old
    expected = list(clock(rows, block, end))
    for r, x in zip(expected, fc, strict=True):
        if (x["target_date"] != r["target_date"] or x["asof_date"] != r["asof_date"]
                or x["max_training_label_date"] != x["fit_asof"] or x["fit_asof"] != r["tcn_fit"]):
            raise ValueError("TCN 训练日期错误")
        r["predicted_return"] = x["predicted_return"]
    if seed == DEFAULT:
        for r, v in zip(expected, votes, strict=True):
            if (v["target_date"] != r["target_date"] or v["asof_date"] != r["asof_date"]
                    or v["max_training_label_date"] != v["fit_asof"] or v["fit_asof"] != r["utility_fit"]):
                raise ValueError("效用模型训练日期错误")
            r["utility_score"] = v["utility_score"]
    return expected


def train(rows, folder, workers=2, followup=False):
    """Windows 多进程只在独立进程中切换种子，避免跨任务污染。"""
    end = rows[-1]["date"] if followup else settings.MARKET.end
    tasks = [(rows, block, date.fromisoformat(settings.PERIODS[block][1]), DEFAULT)
             for block in BLOCKS[:-1] if not followup]
    tasks.extend((rows, "course", end, seed) for seed in SEEDS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fits = {(block, seed): result for (_, block, _, seed), result
                in zip(tasks, pool.map(train_one, tasks), strict=True)}
    out = folder / ("followup_votes.csv" if followup else "votes.csv")
    records = []
    for block in (("course",) if followup else BLOCKS):
        for i, v in enumerate(fits[block, DEFAULT]):
            entry = dict(v)
            for seed in SEEDS:
                entry[f"tcn_{seed}"] = (fits[block, seed][i]["predicted_return"]
                                        if block == "course" else "")
            records.append(entry)
    write_csv(out, records)
    write_json(out.with_suffix(".json"), {
        "sources": sources(followup), "votes": digest(out),
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(tcn.torch.__version__), "seeds_course": SEEDS,
        "seed_history": DEFAULT, "method": "CPU, 2 threads per worker, deterministic",
    })


def sources(followup):
    from pathlib import Path
    from .market import EXTRA
    root = Path(__file__).resolve().parent
    files = {k: digest(root / k) for k in FILES}
    files[RAW.name] = digest(RAW)
    if followup:
        files[EXTRA.name] = digest(EXTRA)
    return files


def load(rows, folder, followup=False):
    path = folder / ("followup_votes.csv" if followup else "votes.csv")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["sources"] != sources(followup) or meta["votes"] != digest(path):
        raise ValueError(f"{path.name} 或模型与数据不符，请重新训练")
    expected = []
    for block in (("course",) if followup else BLOCKS):
        end = rows[-1]["date"] if followup else settings.PERIODS[block][1]
        expected.extend(clock(rows, block, end))
    results = read_csv(path)
    for r, dates in zip(results, expected, strict=True):
        if any(r[k] != value for k, value in dates.items()):
            raise ValueError("归档日期与模型时钟不一致")
        for key in ("predicted_return", "utility_score"):
            r[key] = float(r[key])
        if not (0 <= r["utility_score"] <= 1 and np.isfinite(r["predicted_return"])):
            raise ValueError("预测无效")
        if r["block"] == "course":
            values = np.array([float(r[f"tcn_{s}"]) for s in SEEDS])
            if not np.isfinite(values).all() or r["predicted_return"] != values[SEEDS.index(DEFAULT)]:
                raise ValueError("默认种子与多种子记录不一致")
    return results
