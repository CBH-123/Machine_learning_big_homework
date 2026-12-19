"""生成独立的价格快照。正常回测读取压缩前的 CSV，不需要访问网络。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np

import settings
from experiments.overnight_reversal import market
from experiments.overnight_reversal.snapshot import US_API, fetch

DATA = settings.PROJECT_ROOT / "data" / "auxiliary" / "relative"
US = "global_daily.csv"
CN = "china_daily.csv"
META = "sources.json"
SINA = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "CN_MarketData.getKLineData?symbol={}&scale=240&ma=no&datalen=5000")
# 探索时形成的固定名单。后期上市的标的未纳入，存在存续偏差。
LISTED = tuple("""
AAPL AMD AMZN ASHR ASML AVGO BABA BIDU CHAU CHIQ CNYA COPX CXSE EMB EWA EWG EWH
EWQ EWS EWU EWW EWZ FAN FXA FXB FXC FXE FXI FXY GDX GOOGL GXC HYG ICLN IEF INDA
INTC IWD IWF IWO JD JNK KBA KWEB LIT LQD META MSFT MU NFLX NTES NVDA PICK QCLN
QCOM REMX RSP SHY SLV SMH TAN TSLA TSM UUP VGT VTV VUG XLB XLP XLU XLV XME YINN
""".split())
# 另作对照，给筛选流程加入美国市场及波动率指数。
INDICES = tuple("^DJI ^DJT ^DJU ^GSPC ^GVZ ^MID ^NDX ^NYA ^OEX ^OVX ^VIX3M ^VIX9D ^XAX".split())
COMPARE = ("sh000300", "sh000016", "sh000905", "sz399001", "sh000852", "sh000001")
PAIRS = (("sz159915", "sz399006"), ("sh510300", "sh000300"),
         ("sh510500", "sh000905"), ("sh510050", "sh000016"))
LOCAL = tuple(sorted(set(COMPARE).union(*PAIRS)))
MISSING = {("sz159915", "2021-02-08")}


def fields(symbol):
    return ("open", "close", "volume") if symbol in COMPARE else ("open", "close")


def verify(directory=DATA):
    meta = json.loads((directory / META).read_text(encoding="utf-8"))
    if (meta["us_listed"] != list(LISTED) or meta["us_indices"] != list(INDICES)
            or meta["cn_symbols"] != list(LOCAL)):
        raise ValueError("数据代码与实验清单不一致")
    for name in (US, CN):
        if market.digest(directory / name) != meta["sha256_lf"][name]:
            raise ValueError(f"辅助数据快照被修改 {name}")
    return meta


def _read(raw, name, url):
    if raw is None:
        return fetch(url)
    return json.loads((raw / name).read_bytes())


def us_rows(raw=None):
    quotes = [q for q in market.read_csv(market.USA) if "2017-12-20" <= q["date"] < str(market.LAST)]
    result = {q["date"]: {"date": q["date"]} for q in quotes}
    for symbol in LISTED + INDICES:
        src = _read(raw, f"asset_{symbol}.json", US_API.format(quote(symbol)))
        record = src["chart"]["result"][0]
        meta = record["meta"]
        if (meta["symbol"] != symbol or
                meta["exchangeTimezoneName"] not in ("America/New_York", "America/Chicago")):
            raise ValueError(f"标的身份与交易时区错误 {symbol}")
        q = record["indicators"]["quote"][0]
        seen = set()
        for stamp, op, close in zip(record["timestamp"], q["open"], q["close"], strict=True):
            day = str(datetime.fromtimestamp(stamp, timezone.utc).date())
            if day not in result:
                continue
            if (day in seen or not op or not close or min(op, close) <= 0
                    or not np.isfinite([op, close]).all()):
                raise ValueError(f"美股行情无效 {symbol} {day}")
            result[day].update({symbol + "_open": op, symbol + "_close": close})
            seen.add(day)
        if seen != set(result):
            raise ValueError(f"美股行情缺失 {symbol}")
    return list(result.values())


def china_rows(raw=None):
    days = [str(r["date"]) for r in market.prices(market.LAST) if r["date"].year >= 2018]
    result = {day: {"date": day} for day in days}
    missing = []
    for sym in LOCAL:
        raw_rows = _read(raw, f"sina_day_{sym}.json", SINA.format(sym))
        lookup = {q["day"]: q for q in raw_rows}
        if len(lookup) != len(raw_rows):
            raise ValueError(f"重复的交易日 {sym}")
        for day in days:
            if day not in lookup:
                if (sym, day) not in MISSING:
                    raise ValueError(f"意外缺失 {sym} {day}")
                missing.append([sym, day])
                result[day].update({f"{sym}_{k}": "" for k in fields(sym)})
                continue
            for k in fields(sym):
                val = lookup[day][k]
                if not np.isfinite(float(val)) or float(val) <= 0:
                    raise ValueError(f"行情价格或成交量无效 {sym} {day} {k}")
                result[day][f"{sym}_{k}"] = val
    return list(result.values()), missing


def save(folder, raw=None):
    if any((folder / name).exists() for name in (US, CN, META)):
        raise FileExistsError("请用一个新目录保存快照")
    market.verify_sources(True)
    us = us_rows(raw)
    cn, missing = china_rows(raw)
    for name, rows in ((US, us), (CN, cn)):
        market.write_csv(folder / name, rows)
    market.write_json(folder / META, {
        "collected": str(datetime.now(timezone.utc).date()),
        "us_url": US_API, "us_listed": LISTED, "us_indices": INDICES,
        "us_fields": "quote.open and quote.close, regular US session, local trade dates",
        "us_range": [us[0]["date"], us[-1]["date"]], "us_sessions": len(us),
        "cn_url": SINA, "cn_symbols": LOCAL, "cn_missing": missing,
        "cn_fields": "open, close; volume only for the six comparison indices",
        "cn_range": [cn[0]["date"], cn[-1]["date"]], "cn_sessions": len(cn),
        "selection": "Exploratory list, not a point-in-time universe. Indices for sensitivity only.",
        "sha256_lf": {k: market.digest(folder / k) for k in (US, CN)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, help="已有的 JSON 目录，省略时联网下载")
    opts = parser.parse_args()
    save(opts.out, opts.raw)
