"""固定价格快照与交易日历。所有日期使用各交易所的本地交易日。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import market_data
from settings import MARKET, PROJECT_ROOT

RAW = PROJECT_ROOT / "data/raw/SZ#399006.txt"
DATA = PROJECT_ROOT / "data/auxiliary/overnight"
USA = DATA / "us_sessions.csv"
EXTRA = DATA / "chinext_followup.csv"
LAST = date(2026, 12, 18)
FRESH = date(2026, 11, 18)
FIRST_TRAIN = "2014-09-01"
SYMBOLS = (
    "GSPC", "IXIC", "DJI", "SPY", "SOX", "XLK", "XLF", "XLI", "XLY", "XBI",
    "XLE", "XLP", "QQQ", "DIA", "IWM", "SMH", "RUT", "ASHR", "KWEB", "CNXT", "VIX",
)
WITH_OPEN = ("SPY", "CNXT", "XLF", "XLI", "XLY")


def digest(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def verify_sources(followup=False):
    provenance = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    used = [RAW, USA] + ([EXTRA] if followup else [])
    for path in used:
        if digest(path) != provenance["sha256_lf"][path.name]:
            raise ValueError(f"行情快照被修改或不完整：{path.name}")


def prices(end=MARKET.end):
    """原文件最后两行及新下载的行情仅在延伸检验中加载到模型。"""
    rows, _ = market_data.read_prices(RAW)
    if end > MARKET.end:
        for record in read_csv(EXTRA):
            day = date.fromisoformat(record["date"])
            if day > end:
                break
            values = {k: float(record[k]) for k in market_data.FIELDS[1:]}
            o, h, lo, c, volume, amount = values.values()
            if (day <= rows[-1]["date"] or not np.isfinite(list(values.values())).all()
                    or not 0 < lo <= min(o, c) <= max(o, c) <= h or min(volume, amount) <= 0):
                raise ValueError(f"后续行情无效：{day}")
            rows.append({"date": day, **values})
    rows = [r for r in rows if r["date"] <= end]
    if not rows or rows[-1]["date"] != end:
        raise ValueError("缺少截止交易日")
    return rows


@dataclass(frozen=True)
class Overnight:
    session: np.ndarray
    count: np.ndarray
    returns: dict[str, np.ndarray]
    regular: dict[str, np.ndarray]


def align(dates, quotes):
    """中国 t 日开盘前，只用美股交易日严格小于 t 的已收盘行情。

    跨中国长假的收盘涨跌取累计对数收益。日内项只取最新一场美股的
    开盘到收盘。若两个中国开盘之间没有美股交易，两项均置零。
    """
    cn = np.asarray(dates, dtype="datetime64[D]")
    us = np.asarray([r["date"] for r in quotes], dtype="datetime64[D]")
    if (len(cn) == 0 or len(us) == 0 or np.isnat(cn).any() or np.isnat(us).any()
            or np.any(cn[1:] <= cn[:-1]) or np.any(us[1:] <= us[:-1])):
        raise ValueError("交易日历必须非空、无重复且按日期升序")
    last = np.searchsorted(us, cn, side="left") - 1
    count = np.diff(last, prepend=last[0])
    active = (last >= 0) & (count > 0) & (last - count >= 0)
    safe = np.maximum(last, 0)
    close_returns, regular = {}, {}
    for sym in SYMBOLS:
        close = np.array([float(q[sym]) for q in quotes])
        if not np.isfinite(close).all() or np.any(close <= 0):
            raise ValueError(f"{sym} 收盘价无效")
        logs = np.log(close[safe])
        close_returns[sym] = np.where(active, np.diff(logs, prepend=logs[0]), 0.)
        if sym in WITH_OPEN:
            opening = np.array([float(q[sym + '_open']) for q in quotes])
            if not np.isfinite(opening).all() or np.any(opening <= 0):
                raise ValueError(f"{sym} 开盘价无效")
            regular[sym] = np.where(active, np.log(close[safe] / opening[safe]), 0.)
    return Overnight(np.where(last >= 0, us[safe].astype(str), ""), count,
                     close_returns, regular)


def overnight(rows):
    days = [str(r["date"]) for r in rows]
    quotes = [q for q in read_csv(USA) if q["date"] < days[-1]]
    return align(days, quotes)
