"""将已经封存的预测和账户流水翻译为中文记录，无训练、调参或下单操作。"""
from pathlib import Path
import json

from experiments.overnight_reversal import account, market


TRIGGERS = {
    "price": "价格和持仓预测都通过",
    "index": "美股三大指数平均跌幅触发反弹规则",
    "sector": "美股周期行业跌幅触发反弹规则",
    "rank": "创业板前一交易日盘中相对大盘偏弱",
    "style": "创业板前一交易日盘中相对大盘偏弱",
    "etf": "基金与指数的价差信号较强",
    "spread": "市场间价差信号较强",
}
STOPS = {
    "world": "海外标的波动触发风控",
    "gate": "隔夜持有风险评分未通过",
    "volume": "前一交易日成交量偏低",
}


def describe(codes, mapping):
    return "、".join(mapping[x] for x in codes.split("|") if x) or "无"


def export(folder):
    folder = Path(folder)
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for name in ("signals.csv", "daily.csv", "fits.csv", "orders.csv"):
        if market.digest(folder / name) != meta["output_csv"][name]:
            raise ValueError(f"账本与考核摘要不符 {name}")
    marks = market.read_csv(folder / "daily.csv")
    signals = market.read_csv(folder / "signals.csv")
    fits = market.read_csv(folder / "fits.csv")
    orders = {o["date"]: o for o in market.read_csv(folder / "orders.csv")}
    col = meta["model"] if meta["model"] in ("ridge", "trees") else "mean"
    days, batches = [], []
    prior = account.CAPITAL
    for i, (s, m) in enumerate(zip(signals, marks, strict=True)):
        day = s["target_date"]
        fit = fits[int(s["batch"])-1]
        if day != m["date"] or s["fit_asof"] != fit["fit_asof"] or s["target"] != m["target"]:
            raise ValueError("预测、训练或账本日期发生错位")
        event = "沿用" if day != fit["first_prediction"] else ("首次训练" if i == 0 else "重新训练")
        order = orders.get(day)
        if order:
            action = "开盘买入" if order["side"] == "BUY" else "开盘卖出"
            if order["time"] == "15:00":
                action = "期末收盘清仓"
        elif s["target"] == "1" and m["held_after_open"] == "0":
            if i != len(signals)-1:
                raise ValueError("仅允许最后一天因 T+1 取消新开仓")
            action = "最后一天不新买"
        else:
            action = "继续持有" if m["held_after_open"] == "1" else "保持空仓"
        asset = float(m["equity"])
        days.append({
            "交易日序号": s["session"], "交易日期": day,
            "训练批次": s["batch"], "当日训练": event, "训练答案截止": s["max_label_date"],
            "已知中国行情截至": s["china_close_date"], "已知美股交易日截至": s["us_session"],
            "北京时间决定时刻": s["decision_bjt"], "预测收盘较昨收涨跌": f"{float(s[col]):.4%}",
            "满足的入场条件": describe(s["buy_reasons"], TRIGGERS),
            "触发的风险限制": describe(s["veto"], STOPS),
            "盘前目标": "持有" if s["target"] == "1" else "空仓", "实际操作": action,
            "模拟成交点位": f"{float(order['price']):.2f}" if order else "",
            "手续费元": f"{float(order['fee']):.2f}" if order else "0.00",
            "实际开盘点位": f"{float(m['open']):.2f}", "实际收盘点位": f"{float(m['close']):.2f}",
            "当日盈亏元": f"{asset-prior:.2f}", "收盘账户元": f"{asset:.2f}",
            "累计净收益率": f"{asset/account.CAPITAL-1:.2%}",
            "较此前最高收盘资产回撤": f"{float(m['drawdown']):.2%}",
        })
        prior = asset
    for i, f in enumerate(fits):
        start = int(f["first_session"])
        end = int(fits[i+1]["first_session"])-1 if i+1 < len(fits) else len(days)
        batches.append({
            "训练批次": f["batch"], "类型": "重训" if i else "初训",
            "训练答案截止": f["fit_asof"], "收盘训练样本数": f["n_close"],
            "最后已知开盘收益起日": f["last_open_signal"], "最后已知开盘收益止日": f["last_open_label"],
            "预测起始序号": start, "预测结束序号": end, "首次预测": f["first_prediction"],
            "最后预测": signals[end-1]["target_date"], "预测天数": end-start+1,
        })
    market.write_csv(folder / "guide" / "decisions_zh.csv", days)
    market.write_csv(folder / "guide" / "training_zh.csv", batches)
