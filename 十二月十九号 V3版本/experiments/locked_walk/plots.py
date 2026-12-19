"""仅从已完成的账本、训练日期和摘要绘制考核图。"""
from datetime import date
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from experiments.overnight_reversal import account, market
from . import guide


def draw(folder):
    folder = Path(folder)
    guide.export(folder)
    fonts = font_manager.get_font_names()
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                              "Source Han Sans SC", "SimHei", "WenQuanYi Zen Hei") if f in fonts), None)
    if font is None:
        raise RuntimeError("绘制中文图需要微软雅黑或 Noto Sans CJK SC 等中文字体")
    with plt.rc_context({"font.family": font, "font.size": 10, "axes.unicode_minus": False}):
        _plot(folder)


def _plot(folder):
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for name in ("daily.csv", "fits.csv"):
        if market.digest(folder/name) != meta["output_csv"][name]:
            raise ValueError(f"请核实 {name} 与考核摘要是否一致")
    daily = market.read_csv(folder/"daily.csv")
    fits = market.read_csv(folder/"fits.csv")
    m, base = meta["course"], meta["buy_hold"]
    d = [date.fromisoformat(r["date"]) for r in daily]
    x = np.arange(len(daily)+1)
    start = account.CAPITAL
    v = np.r_[start, [float(r["equity"]) for r in daily]] / 1e4
    b = np.r_[start, [float(r["hold_equity"]) for r in daily]] / 1e4
    dd = np.r_[0., [-float(r["drawdown"]) for r in daily]]
    trough = int(np.argmin(dd))
    peak = int(np.argmax(v[:trough+1]))
    at = [int(r["first_session"]) for r in fits]
    navy, muted, grid = "#122F4A", "#4D6178", "#DFE7EE"
    teal, grey, red, gold = "#00776B", "#667B97", "#B54239", "#996306"
    fig = plt.figure(figsize=(12, 8.3), facecolor="white")
    fig.text(.065, .93, "创业板指   |   先选定策略，再逐日考核", weight="bold", color=navy, size=20)
    fig.text(.946, .936, f"{d[0]:%Y.%m.%d}  至  {d[-1]:%Y.%m.%d}     /     {len(d)} 个交易日",
             ha="right", color=muted, size=11)
    fig.text(.066, .874, f"净收益  {m['net_return']:+.2%}       期末资产  {m['final_equity']:,.2f} 元"
             f"       最大收盘回撤  {m['max_drawdown']:.2%}       完整买卖  {m['roundtrips']} 次",
             color=navy, size=12)
    top, risk, clock = (fig.add_axes([.093, y, .725, h]) for y, h in
                        ((.482, .295), (.245, .148), (.113, .038)))
    for axis in (top, risk, clock):
        axis.set_axisbelow(True)
        axis.set_xlim(0, x[-1])
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, colors=muted, pad=8, labelsize=9.5)
        axis.grid(axis="y", color=grid, linewidth=.85)
        axis.set_xticks([])
    top.set_title("收盘资产（万元）", pad=12, loc="left", color=navy, weight="bold", size=12)
    top.set_ylim(min(5, b.min()-.8, v.min()-.8), max(31, v.max()+1, b.max()+1))
    top.set_yticks([5, 10, 15, 20, 25, 30])
    top.axhline(3*start/1e4, color=gold, lw=1.4, ls=(0, (4, 3)))
    top.axvspan(peak, trough, color="#FAE8E5", alpha=.8)
    top.plot(x, b, color=grey, lw=1.8)
    top.plot(x, v, color=teal, lw=2.3)
    for last, color, label in ((3*start/1e4, gold, "收益目标  +200%"),
                               (v[-1], teal, f"本次策略  {m['net_return']:+.2%}"),
                               (b[-1], grey, f"持续持有  {base['net_return']:+.2%}")):
        top.text(x[-1]+4, last, label, va="center", color=color, weight="bold")
    for values, color in ((v, teal), (b, grey)):
        top.scatter(x[-1], values[-1], s=27, c=color, zorder=4, clip_on=False)
    risk.set_title("距离此前最高收盘资产的跌幅", pad=12, loc="left", color=navy, weight="bold", size=12)
    risk.set_ylim(min(-.10, 1.12*dd.min()), 0)
    risk.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    risk.set_yticks([0, -.05, -.10])
    risk.axvspan(peak, trough, color="#FAE8E5", alpha=.8)
    risk.fill_between(x, dd, 0, fc="#F5D2CC")
    risk.plot(x, dd, color=red, lw=1.45)
    risk.scatter(trough, dd[trough], color=red, s=24, zorder=3)
    risk.annotate(f"最大回撤  {m['max_drawdown']:.2%}", xy=(trough, dd[trough]),
                  xytext=(-32, 4), textcoords="offset points", color=red, ha="right",
                  weight="bold", arrowprops={"color": red, "arrowstyle": "-", "lw": 1.1})
    risk.text(1.015, .51, f"高点  {meta['close_peak']}\n低点  {meta['close_trough']}",
              transform=risk.transAxes, color=red, linespacing=1.8, va="center", size=9.6)
    marks = [1] + [i for i in range(2, len(d)+1)
                   if d[i-1].month != d[i-2].month and d[i-1].month % 2 == 0] + [len(d)]
    marks = [i for i in marks[:-1] if i <= len(d)-15] + [len(d)]
    risk.set_xticks(marks, [f"{d[i-1]:%Y.%m.%d}" if i in (1, len(d)) else f"{d[i-1]:%Y.%m}"
                           for i in marks])
    clock.set_yticks([])
    clock.axhline(.5, color=grid, lw=2)
    clock.set_ylim(0, 1)
    clock.scatter(at[0], .5, color=navy, s=45, marker="s", clip_on=False, zorder=3)
    clock.scatter(at[1:], [.5]*(len(at)-1), color=teal, s=32, zorder=3)
    clock.text(1.015, .5, f"初训 1 次   重训 {len(at)-1} 次", color=navy, va="center",
               transform=clock.transAxes, size=9.6)
    fig.text(.066, .076, "方块表示首次训练，圆点表示每满 20 个交易日后的重训。每天开盘前预测一次。",
             color=muted, size=9.6)
    fig.text(.066, .035, f"按指数开盘点位模拟，买卖各扣 {m['fee']:.2%} 手续费，未加滑点。"
             "本次选模只使用考核前数据，早期实验已查看过这段行情。", color=muted, size=9.6)
    fig.savefig(folder / "results.png", dpi=155, facecolor="white")
    plt.close(fig)
