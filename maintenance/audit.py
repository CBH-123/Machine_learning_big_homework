"""只读检查历史输入日期、存量账本和文档，不导入交易程序。"""
from collections import defaultdict
import csv
from datetime import date
from math import isclose
import re
from urllib.parse import unquote

from .archive import ROOT, V2, V3, SERIES, FROZEN, read_json, require, manifest


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_dates(path):
    cutoff = "2025-10-08" if path.name in {"us.csv", "world.csv"} else "2025-10-09"
    previous = ""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day = row["date"]
            require(date.fromisoformat(day).isoformat() == day and previous < day <= cutoff,
                    f"{path} 日期越界或顺序异常 {day}")
            if path.name == "tcn.csv":
                require(date.fromisoformat(row["trained_through"]) < date.fromisoformat(day),
                        f"{path} 训练日期越界 {day}")
            previous = day
    require(previous, f"缺少记录 {path}")


def history_inputs(folder, files):
    if folder == V3:
        data = folder / "data/auxiliary/locked_walk/history"
    elif folder == SERIES[0]:
        data = folder / "data/history"
    else:
        data = folder / "data"
    expected = {p for p in files if p.is_relative_to(data)}
    actual = {p for p in data.rglob("*") if p.is_file() or p.is_symlink()}
    require(expected and expected == actual, f"{data} 输入文件集合不符 {actual ^ expected}")
    if folder not in (V3, SERIES[0]):
        require(manifest(folder / "inputs.sha256", folder) == expected, f"{folder} 输入清单不符")
    for path in sorted(expected):
        check_dates(path)
    return len(expected)


def check_v3_ledger(folder):
    """从已有成交单核算现金、隔日可卖份额和收盘回撤，不生成信号或订单。"""
    stats = read_json(folder / "summary.json")["course"]
    marks = csv_rows(folder / "daily.csv")
    trades = csv_rows(folder / "orders.csv")
    require(len(marks) == stats["days"] == 252 and len(trades) == stats["orders"], "V3 记录数")
    require(marks[0]["date"] == "2025-10-10" and marks[-1]["date"] == "2026-10-23", "V3 起止日")
    orders = defaultdict(list)
    for trade in trades:
        orders[trade["date"]].append(trade)

    def match(a, b, field):
        require(isclose(a, float(b), abs_tol=1e-6, rel_tol=1e-10), f"V3 {day} {field}")

    cash = peak = 100000.0
    units = worst = fees = 0.0
    day = ""
    for row in marks:
        require(day < row["date"], "V3 账本日期顺序")
        day = row["date"]
        sellable = units
        for trade in orders.pop(day, []):
            qty, price = float(trade["units"]), float(trade["price"])
            side, clock = trade["side"], trade["time"]
            require(qty > 0 and side in {"BUY", "SELL"}, f"V3 {day} 成交")
            require(clock == "09:30" or (clock == "15:00" and side == "SELL" and
                                         day == marks[-1]["date"]), f"V3 {day} 成交时间")
            match(price, row["open" if clock == "09:30" else "close"], "成交价")
            if side == "SELL":
                require(qty <= sellable + 1e-8, f"V3 {day} T+1")
                sellable -= qty
            signed = qty if side == "BUY" else -qty
            fee = price * qty * 0.0005
            match(fee, trade["fee"], "手续费")
            fees += fee
            cash -= signed * price + fee
            units += signed
            require(cash >= -1e-6, f"V3 {day} 透支")
            match(cash, trade["cash_after"], "成交后现金")
        equity = cash + units * float(row["close"])
        peak = max(peak, equity)
        drawdown = 1 - equity / peak
        worst = max(worst, drawdown)
        for key, value in [("cash", cash), ("units", units), ("equity", equity), ("drawdown", drawdown)]:
            match(value, row[key], key)
    require(not orders and abs(units) < 1e-8, "V3 未核对订单或期末持仓")
    match(cash, stats["final_equity"], "终值")
    match(cash / 100000 - 1, stats["net_return"], "收益")
    match(worst, stats["max_drawdown"], "回撤")
    match(fees, stats["fees_paid"], "总费用")
    return stats


def check_scores(v3):
    rows = csv_rows(V2 / "outputs/step43_drawdown_jump/comparison.csv")
    v2, = [r for r in rows if r["name"] == "two_stage_midcap" and r["trading_days"] == "252"]
    v31 = read_json(SERIES[0] / "outputs/exam/summary.json")["strategies"]["close"]
    v37 = read_json(FROZEN / "result/summary.json")
    page = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    for name, stats in [("V2", v2), ("V3", v3), ("V3.1", v31), ("V3.7", v37)]:
        net = float(stats["total_return" if name == "V2" else "net_return"])
        expected = f"| {name} | {net:.2%} | {float(stats['max_drawdown']):.2%} |"
        require(sum(line.startswith(expected) for line in page) == 1, f"首页成绩不符 {expected}")


def check_links(pages):
    count = 0
    for page in pages:
        for url in re.findall(r"\]\(([^)\n]+)\)", page.read_text(encoding="utf-8-sig")):
            link = unquote(url.split("#")[0].strip("<>"))
            if not link or "://" in link or link.startswith("mailto:"):
                continue
            path = (page.parent / link).resolve()
            require(path.is_relative_to(ROOT) and path.exists(), f"{page.name} 链接失效 {link}")
            count += 1
    return count
