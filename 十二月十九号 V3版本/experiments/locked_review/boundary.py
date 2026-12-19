"""逐交易日遮住当日国内行情，物理截断未来文件，重跑原始 93.99% 程序。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.locked_walk import data, replay
from experiments.overnight_reversal import market

FROZEN = data.OUTPUT/"selection"
ORIGINAL = data.OUTPUT/"course"
HOME = data.OUTPUT.parent/"locked_review"
EXPECTED = "dc35ec68cfbe267abb0f4a9af2cc3f71dfece99d8fbb5a63c6e4c23804fde27a"


def hide(rows, day, foreign, prior=None):
    prefix = [r for r in rows if r["date"] < day]
    if foreign:
        return prefix
    source = prefix[-1] if prefix else prior
    if source is None:
        raise ValueError(f"{day} 缺少上一行")
    # 除日期以外完全不用 day 当天的实际值。虚构日线来自昨日，维持高低价大小关系。
    multiplier = 1.81 if len(prefix) % 2 else .37
    dummy = {k: day if k == "date" else str(float(v)*multiplier) if v else "" for k, v in source.items()}
    return [*prefix, dummy]


def require_written(path, day, count):
    if not path.is_file():
        raise ValueError(f"{day} 读取境内行情时尚无信号文件")
    table = market.read_csv(path)
    row = table[-1] if table else {}
    if (len(table) != count or row.get("target_date") != day or row.get("target") not in ("0", "1")
            or row.get("decision_bjt") != day+" 09:00"):
        raise ValueError(f"{day} 读取当天行情时缺少当日盘前指令")


def exact(archive, current, count):
    if len(current) != count or len(archive) < count:
        raise ValueError(f"截断长度不符 {count}")
    for old, new in zip(archive[:count], current, strict=True):
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                raise ValueError(f"{old['target_date']} 盘前记录变化 {key}")
    return True


@lru_cache(maxsize=1)
def inputs():
    reference = market.read_csv(ORIGINAL/"signals.csv")
    quotes = {name: market.read_csv(data.EXAM/name) for name in data.NAMES}
    anchors = {name: market.read_csv(data.HISTORY/name)[-1] for name in data.NAMES}
    if (len(reference) != 252 or any(r["frozen_sha256"] != EXPECTED for r in reference)
            or market.digest(FROZEN/"frozen.json") != EXPECTED):
        raise ValueError("不是原始冻结方案")
    return reference, quotes, anchors


def masked_replay(n):
    ref, raw, previous = inputs()
    day = ref[n-1]["target_date"]
    with TemporaryDirectory() as folder:
        exam, result = Path(folder)/"masked", Path(folder)/"run"
        for name in data.NAMES:
            rows = hide(raw[name], day, name in data.US, previous[name])
            if name in data.US:
                if not rows or rows[-1]["date"] != ref[n-1]["us_session"]:
                    raise ValueError(f"{day} 美国行情不完整")
            elif len(rows) != n or rows[-1] == raw[name][n-1]:
                raise ValueError(f"{day} 当日遮挡未生效")
            market.write_csv(exam/name, rows)
        with redirect_stdout(StringIO()):
            try:
                replay.play(FROZEN, result, 1, exam=exam)
            except ValueError as exc:
                # 原程序对不完整日历必然拒绝结算。只比较已写出的指令，截断日不补单。
                if n == 252 or "考核日历不完整" not in str(exc):
                    raise
            else:
                if n != 252:
                    raise ValueError("原程序没有拒绝提前结算")
        records = market.read_csv(result/"signals.csv")
        exact(ref, records, n)
        return dict(session=n, target=day, last_real_cn=records[-1]["china_close_date"],
                    last_us=records[-1]["us_session"], today_fictitious=True,
                    days_after=0, exact_rows=n, exact_fields=len(records[-1]),
                    position=records[-1]["target"], before_open_match=True)


def trace_reads():
    """在真实回放的两个境内数据读取点前，检查磁盘上已经存在当日指令。"""
    ref, _, _ = inputs()
    seen = [0, 0]
    original = replay.DailyFile.take
    with TemporaryDirectory() as name:
        run = Path(name)/"trace"
        path = run/"signals.csv"

        def checked(feed):
            source = Path(feed.stream.name).name
            if source in data.NAMES[:2]:
                key = data.NAMES.index(source)
                seen[key] += 1
                require_written(path, feed.day, seen[key])
            return original(feed)

        with patch.object(replay.DailyFile, "take", checked), redirect_stdout(StringIO()):
            replay.play(FROZEN, run, 1)
        if seen != [252, 252]:
            raise ValueError("未检查所有境内读取")
        exact(ref, market.read_csv(path), 252)
        for f in ("signals.csv", "fits.csv"):
            if market.digest(run/f) != market.digest(ORIGINAL/f):
                raise ValueError("原始重现不一致 "+f)
        return seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HOME/"boundary")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("请指定空的核验目录")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(masked_replay, range(1, 253)):
            if row["session"] in (1, 20, 21, 252) or row["session"] % 30 == 0:
                print(f"已遮挡 {row['session']} 天，最新日期 {row['target']}，当日与此前指令一致", flush=True)
            records.append(row)
    reads = trace_reads()
    market.write_csv(args.out/"masked.csv", records)
    market.write_json(args.out/"checks.json", dict(frozen=EXPECTED, daily_tests=len(records),
                      earlier_and_current_rows=sum(q["exact_rows"] for q in records),
                      verified_before_reveal=dict(zip(data.NAMES[:2], reads, strict=True)),
                      signals=market.digest(ORIGINAL/"signals.csv"), fits=market.digest(ORIGINAL/"fits.csv")))
    print("原始程序逐日遮挡和先写决定后读行情检查通过", flush=True)


if __name__ == "__main__":
    main()
