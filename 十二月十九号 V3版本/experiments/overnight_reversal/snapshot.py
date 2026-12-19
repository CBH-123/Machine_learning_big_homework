"""可选的快照采集工具。复算已有实验无需联网，重新下载请使用新目录。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np

import market_data
from .market import RAW, USA, EXTRA, SYMBOLS, WITH_OPEN, digest, write_csv, write_json

US_API = ("https://query1.finance.yahoo.com/v8/finance/chart/{}?"
          "period1=1388534400&period2=1797552000&interval=1d&includePrePost=false")
CN_API = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?"
          "secid=0.399006&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,"
          "f58,f59,f60,f61&klt=101&fqt=0&beg=20260901&end=20261218&lmt=100")
INDICES = {"GSPC", "IXIC", "DJI", "SOX", "RUT", "VIX"}


def fetch(url):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def symbol(sym):
    return "^" + sym if sym in INDICES else sym


def us_rows(responses):
    columns = {}
    for sym in SYMBOLS:
        record = responses[sym]["chart"]["result"][0]
        if (record["meta"]["exchangeTimezoneName"] != "America/New_York"
                or record["meta"]["symbol"] != symbol(sym)):
            raise ValueError(f"{sym} 证券代码或时区不符")
        # 常规交易时段开市时间的 UTC 日期与纽约交易日期相同。
        days = [datetime.fromtimestamp(t, timezone.utc).date().isoformat()
                for t in record["timestamp"]]
        if days != sorted(set(days)):
            raise ValueError(f"{sym} 交易日历异常")
        bars = record["indicators"]["quote"][0]
        columns[sym] = dict(zip(days, bars["close"], strict=True))
        if sym in WITH_OPEN:
            columns[sym + "_open"] = dict(zip(days, bars["open"], strict=True))
    fields = (*SYMBOLS, *(k + "_open" for k in WITH_OPEN))
    calendar = [d for d in columns["GSPC"] if "2014-07-24" <= d <= "2026-12-17"]
    result = [{"date": d, **{key: float(columns[key][d]) for key in fields}} for d in calendar]
    if len(result) != 3120:
        raise ValueError("美股快照缺少交易日，请核对数据源")
    return result


def cn_rows(response):
    data = response["data"]
    if data["code"] != "399006":
        raise ValueError("创业板证券代码不符")
    ref = {str(r["date"]): r for r in market_data.read_prices(RAW)[0]}
    extra, differences = [], []
    for line in data["klines"]:
        day, o, c, h, lo, volume, amount, *_ = line.split(",")
        fields = market_data.FIELDS[1:]
        values = [float(x) for x in (o, h, lo, c, volume, amount)]
        if day in ref:
            differences.append(np.abs([v - ref[day][k] for v, k in zip(values, fields, strict=True)]))
        elif day > max(ref):
            extra.append({"date": day, **dict(zip(fields, values, strict=True))})
    if len(extra) != 38 or len(differences) != 35 or np.max(np.array(differences)[:, :4]) > 0.005:
        raise ValueError("与原行情重叠的价格不一致，或新增日历有缺失")
    return extra, {"days": len(differences),
                   "max_abs_diff": dict(zip(market_data.FIELDS[1:],
                                            np.max(differences, axis=0).tolist(), strict=True))}


def save(folder, responses, china):
    us = us_rows(responses)
    extension, checks = cn_rows(china)
    files = [folder / USA.name, folder / EXTRA.name]
    if any(p.exists() for p in [*files, folder / "sources.json"]):
        raise FileExistsError("请指定未使用的采集目录，避免覆盖原快照")
    write_csv(files[0], us)
    write_csv(files[1], extension)
    write_json(folder / "sources.json", {
        "collected": datetime.now(timezone.utc).date().isoformat(),
        "us_source": US_API, "us_symbols": {s: symbol(s) for s in SYMBOLS},
        "us_timezone": "America/New_York", "us_prices": "quote.open / quote.close, not adjclose",
        "us_range": [us[0]["date"], us[-1]["date"]], "us_sessions": len(us),
        "cn_source": CN_API, "cn_range": [extension[0]["date"], extension[-1]["date"]],
        "cn_sessions": len(extension), "overlap_with_teacher": checks,
        "sha256_lf": {p.name: digest(p) for p in [RAW, *files]},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    responses = {s: fetch(US_API.format(quote(symbol(s)))) for s in SYMBOLS}
    save(args.out, responses, fetch(CN_API))


if __name__ == "__main__":
    main()
