"""事后核对独立程序与原始存档。不会向训练或交易程序返回任何数值。"""
from datetime import datetime
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from . import design as d, replica


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def orders(new, archive):
    fee, size, last = 0., 0., ""
    for i, (a, b) in enumerate(zip(new, archive, strict=True)):
        if (a["day"] != b["date"] or a["day"] <= last or a["time"] != b["time"]
                or b["signal_bjt"] != b["date"]+" 09:00" or b["signal_bjt"] >= b["date"]+" "+b["time"]
                or a["side"] != b["side"] or a["side"] != ("BUY" if i % 2 == 0 else "SELL")
                or float(a["price"]) != float(b["price"])):
            raise ValueError("交易日期、方向或价格不一致 "+a["day"])
        last = a["day"]
        fee = max(fee, abs(float(a["fee"])-float(b["fee"])))
        size = max(size, abs(float(a["units"])-float(b["units"])))
        if fee > 1e-6 or size > 1e-8:
            raise ValueError(f"{last} 费用或份额有误")
    if len(new) % 2:
        raise ValueError("买卖笔数不符")
    return dict(fills=len(new), max_fee_error=fee, max_units_error=size)


def quality(prior, estimated, actual):
    if (len(actual) == 0 or len(prior) != len(actual) or len(estimated) != len(prior)
            or not np.isfinite([prior, estimated, actual]).all()):
        raise ValueError("预测或真实价格缺少必要数据")
    e = estimated-actual
    q = prior-actual
    good = np.sign(estimated-prior) == np.sign(actual-prior)
    return dict(n=len(e), mae=float(np.mean(abs(e))), naive_mae=float(np.mean(abs(q))),
                rmse=float(np.mean(e*e)**.5), naive_rmse=float(np.mean(q*q)**.5),
                accuracy=float(good.mean()), hits=int(good.sum()))


def interval(series):
    """20 日连续区块有放回抽样，固定 10000 次，只用于描述考核年度误差的波动性。"""
    rng = np.random.default_rng(20261219)
    starts = rng.integers(0, len(series), (10000, math.ceil(len(series)/20)))
    index = ((starts[:, :, None]+np.arange(20)) % len(series)).reshape(len(starts), -1)[:, :len(series)]
    draws = np.mean(series[index], axis=1)
    return np.quantile(draws, [.025, .975]).tolist()


def score(p, daily):
    prior = np.array([float(s["prev_close"]) for s in p])
    actual = np.array([float(row["close"]) for row in daily])
    estimated = np.array([float(s["predicted_close"]) for s in p])
    open_prices = np.array([float(q["open"]) for q in daily])
    q = quality(prior, estimated, actual)
    err_delta = np.abs(estimated-actual)-np.abs(prior-actual)
    hit = (np.sign(estimated-prior) == np.sign(actual-prior)).astype(float)
    q.update(mae_delta=float(err_delta.mean()), mae_delta_block95=interval(err_delta),
             direction_block95=interval(hit), mape=float(np.mean(abs(estimated/actual-1))),
             naive_mape=float(np.mean(abs(prior/actual-1))))
    hold = np.array([float(x["gate_log_return"]) for x in p[:-1]])
    change = np.log(open_prices[1:]/open_prices[:-1])
    h = quality(np.zeros(len(hold)), hold, change)
    h["unit"] = "log(open[t+1]/open[t]), from the gate return head. Final day has no course label."
    return dict(close=q, opening_to_opening=h, block_resample_length=20, resamples=10000, seed=20261219)


def compare(rebuild, target):
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(target)
    target.mkdir(exist_ok=True, parents=True)
    old = d.SELECTION.parent/"course"
    r = json.loads((rebuild/"result.json").read_text(encoding="utf8"))
    archive = json.loads((old/"summary.json").read_text(encoding="utf8"))
    if not r["frozen"] == archive["frozen_sha256"] == d.BASE_SHA or archive["input_files"] != r["raw"]:
        raise ValueError("两个账户不属于同一份输入/冻结")
    for group, known in ((rebuild, r["files"]), (old, archive["output_csv"])):
        if any(d.sha(group/k) != v for k, v in known.items()):
            raise ValueError("表格与校验值不符")
    p = read(rebuild/"decisions.csv")
    old_signal = read(old/"signals.csv")
    old_book, daily = read(old/"daily.csv"), read(rebuild/"daily.csv")
    checks = orders(read(rebuild/"orders.csv"), read(old/"orders.csv"))
    fields = "ridge utility gate etf etf_z index sector style rank volume63 volume126 shock".split()
    err = {k: 0. for k in fields}
    timings, progress = [], []
    previous = d.END
    prior = float(read(d.HISTORY/"index.csv")[-1]["close"])
    asset_err = dd_err = 0.
    triggers = entries = only_price = 0
    for j, (cur, hist, book, base) in enumerate(zip(p, old_signal, daily, old_book, strict=True)):
        day = cur["date"]
        if j % 20 == 0:
            end = previous
        if not (day == hist["target_date"] == book["date"] == base["date"]
                and cur["fit_asof"] == hist["max_label_date"] == hist["fit_asof"] == end
                and cur["last_cn"] == hist["china_close_date"] == previous
                and hist["session"] == cur["session"] == str(j+1)
                and hist["batch"] == cur["batch"] == str(j//20+1)
                and float(cur["prev_close"]) == prior and book["target"] == cur["target"] == base["target"]
                and all(cur[k] == hist[k] for k in
                        ("target", "veto", "buy_reasons", "us_session", "decision_bjt"))):
            raise ValueError(f"逐日决定不匹配 {day}")
        replica.validate_clock(day, cur["last_cn"], cur["us_session"], cur["fit_asof"])
        delta = datetime.fromisoformat(cur["decision_bjt"])-datetime.fromisoformat(cur["assumed_us_known"])
        timings.append(delta.total_seconds()/3600)
        for k in fields:
            diff = abs(float(cur[k])-float(hist[k]))
            if not diff <= 1e-8:
                raise ValueError(f"{day} {k} 重建差异 {diff}")
            err[k] = max(err[k], diff)
        asset_err = max(asset_err, abs(float(book["equity"])-float(base["equity"])))
        dd_err = max(dd_err, abs(float(book["drawdown"])-float(base["drawdown"])))
        if asset_err > 1e-6 or dd_err > 1e-10 or (float(base["units"]) > 0) != (float(book["units"]) > 0):
            raise ValueError("逐日账本不符 "+day)
        if hist["target"] == "1" and "price" in hist["buy_reasons"].split("|"):
            triggers += 1
            if book["action"] == "买入":
                entries += 1
                only_price += int(hist["buy_reasons"] == "price")
        pred = float(cur["predicted_close"])
        prior = float(book["close"])
        progress.append({"序号": j+1, "交易日": day, "训练批次": cur["batch"], "答案截止": end,
                         "国内最新日": cur["last_cn"], "美国交易日": cur["us_session"],
                         "美东18点折算北京时间": cur["assumed_us_known"], "盘前决定": cur["decision_bjt"],
                         "昨日收盘": cur["prev_close"], "盘前预测收盘": f"{pred:.4f}",
                         "预计涨跌": f"{float(cur['ridge']):.4%}", "盘前目标仓位": cur["target"],
                         "实际操作": "期末不新买" if day == replica.LAST and cur["target"] == "1"
                         and book["action"] == "空仓" else book["action"],
                         "成交费元": f"{float(book['fee']):.2f}", "开盘点位": book["open"], "实际收盘": book["close"],
                         "收盘误差点数": f"{abs(pred-prior):.4f}", "隔夜盈亏元": f"{float(book['overnight']):.2f}",
                         "日内盈亏元": f"{float(book['intraday']):.2f}", "收盘净资产元": f"{float(book['equity']):.2f}",
                         "收盘回撤": f"{float(book['drawdown']):.4%}", "与原版一致": "是"})
        previous = day
    if len(p) != 252 or previous != replica.LAST or checks["fills"] != 134:
        raise ValueError("复核对象长度错误")
    samples = read(rebuild/"samples.csv")
    old_fit = read(old/"fits.csv")
    for i, f in enumerate(old_fit):
        block = samples[i*2520:(i+1)*2520]
        if not (f["first_prediction"] == block[0]["first_forecast"]
                and f["first_price_target"] == block[0]["decision_session"]
                and f["last_price_target"] == block[1259]["decision_session"]
                and f["first_open_signal"] == block[1260]["decision_session"]
                and f["last_open_signal"] == block[-1]["decision_session"]
                and f["last_open_label"] == block[-1]["label_end"]
                and all(q["feature_date"] < q["decision_session"] <= q["label_end"] <= f["fit_asof"]
                        < f["first_prediction"] and q["us_session"] < q["decision_session"] for q in block)):
            raise ValueError("训练标签日期不匹配 "+str(i+1))
    if len(samples) != 32760 or len(old_fit) != 13:
        raise ValueError("训练批次数量错误")
    totals = {k: math.fsum(float(row[k]) for row in daily) for k in ("overnight", "intraday", "fee")}
    if abs(totals["overnight"]+totals["intraday"]-totals["fee"]+100000-r["equity"]) > 1e-6:
        raise ValueError("分段损益不能核平")
    info = dict(frozen=d.BASE_SHA, days=len(p), batches=len(old_fit), examples=len(samples),
                price_condition_target_days=triggers, price_in_openings=entries, only_price_openings=only_price,
                total_target_days=sum(int(j["target"]) for j in p), errors=err, pnl=totals,
                all_decisions_equal=True, all_orders_equal_within_tolerance=True,
                max_equity_difference=asset_err, max_drawdown_difference=dd_err, orders=checks,
                price=score(p, daily), minimum_hours_if_1800_et=min(timings),
                caution="Retrospective audit. Cannot verify original publication times or data vintages.")
    replica.save(target/"daily_check_zh.csv", progress)
    d.write(target/"proof.json", info)
    return info


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--replica", type=Path, default=d.HOME/"replica")
    arg.add_argument("--out", type=Path, default=d.HOME/"comparison")
    ns = arg.parse_args()
    summary = compare(ns.replica, ns.out)
    print("Original and reconstruction match on", summary["days"], "sessions,", summary["orders"]["fills"], "fills")
