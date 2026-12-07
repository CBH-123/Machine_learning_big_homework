"""Reproduce the frozen 2022 holdout and the original rolling comparison."""
import json
import os
import sys
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
from matplotlib import dates, font_manager, pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
from threadpoolctl import threadpool_limits

import backtest
import features
import market_data
import run
import strategy
import tcn
import utility

FIRST, LAST = date(2022, 1, 1), date(2022, 12, 31)


def frozen_signals(rows, prior, last):
    torch = tcn.torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    default_interval = features.REFIT_EVERY
    # All models fit on the first forecast's previous close and then keep those
    # parameters for the entire test. Daily inputs can still update at each close.
    features.REFIT_EVERY = len(rows) + 1
    try:
        predictions, fits, _ = tcn.rolling(rows, FIRST, last, torch.device("cpu"))
        trades = utility.utility_decisions(rows, FIRST, last)
        votes = backtest.consensus_decisions(strategy.weighted_forecasts(predictions, "buffer"), trades)
        panel = strategy.panel(rows, "early", raw=votes)
        assert len(fits) == 1
        assert all(r["max_training_label_date"] <= r["fit_asof"] < str(FIRST) for r in panel)
    finally:
        features.REFIT_EVERY = default_interval
    return strategy.plans_for(rows, prior + panel, (strategy.PRIMARY,))[strategy.PRIMARY]


def chart(tested, results):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#aab4be",
                         "text.color": "#253449", "axes.labelcolor": "#253449"})
    fig, (nav, dd) = plt.subplots(2, 1, figsize=(10, 6.3), sharex=True, layout="constrained",
                                  gridspec_kw={"height_ratios": [1.5, 1]})
    x = [tested[0]["date"]] + [r["date"] for r in tested]
    lines = [("buy_hold", "买入持有创业板指", "#a55138", "-"),
             ("rolling", "第二版 · 原滚动训练", "#516a90", "--"),
             ("frozen", "第二版 · 2022 年冻结训练", "#007969", "-")]
    for key, label, color, style in lines:
        result = results[key]
        s = result["metrics"]
        nav.plot(x, [r["equity"]/10000 for r in result["curve"]], color=color, ls=style,
                 lw=2, label=f"{label}  {s['total_return']:+.2%}")
        dd.plot(x, [r["drawdown"] for r in result["curve"]], color=color, ls=style, lw=1.65,
                label=f"{label}  {s['max_drawdown']:.2%}")
    nav.set_title("2022 年创业板指数与第二版策略", loc="left", fontsize=16, fontweight="bold")
    nav.set_ylabel("账户资产（万元）")
    nav.axhline(10, color="#8d9aa7", lw=.8, alpha=.7)
    dd.set_title("每日回撤 · 从账户此前最高点跌了多少", loc="left", fontsize=12)
    dd.set_ylabel("收盘回撤")
    dd.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    dd.yaxis.set_major_locator(MultipleLocator(.10))
    dd.xaxis.set_major_locator(dates.MonthLocator(interval=2))
    dd.xaxis.set_major_formatter(dates.DateFormatter("%m 月"))
    dd.set_xlabel("2022 年交易日 · 三个账户均以 10 万元起步，买卖单边费用 0.05%")
    for ax in (nav, dd):
        ax.legend(loc="best", frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=.20)
        ax.margins(x=.012)
    fig.savefig(OUT / "创业板2022独立测试.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    prices, _ = market_data.read_prices(PROJECT / "data/raw/SZ#399006.txt")
    rows = [r for r in prices if r["date"] <= LAST]
    tested = [r for r in rows if FIRST <= r["date"]]
    names = json.loads((strategy.ROOT / "step43_drawdown_jump/selection.json").read_text())
    name = names["recommended"]
    archived = [r for r in strategy.archive_signals(rows) if r["target_date"] <= str(LAST)]
    prior = [r for r in archived if r["target_date"] < str(FIRST)]
    frozen = frozen_signals(rows, prior, tested[-1]["date"])
    paths = {
        key: [r for r in run.policies(rows, signals, (name,))[name] if str(FIRST) <= r["target_date"]]
        for key, signals in [("frozen", frozen), ("rolling", archived)]
    }
    paths["buy_hold"] = [{"target_date": str(r["date"]), "asof_date": str(p["date"]), "strategy_weight": 1.}
                         for p, r in zip(rows, rows[1:]) if r["date"] >= FIRST]
    summarized, results = {}, {}
    for key, signals in paths.items():
        assert [r["target_date"] for r in signals] == [str(r["date"]) for r in tested]
        metrics, result = strategy.ledger(rows, key, signals)
        results[key] = result
        metrics["guarded_sessions"] = sum(r.get("guard_active", False) for r in signals)
        metrics["ridge_mode_sessions"] = sum(r.get("switched", False) for r in signals)
        if key != "buy_hold":
            metrics["latest_training_label"] = max(r["max_training_label_date"] for r in signals)
            metrics["model_fit_dates"] = sorted({r["fit_asof"] for r in signals})
        summarized[key] = metrics
        for field in ("curve", "trades"):
            market_data.write_csv(OUT / f"{key}_{field}.csv", result[field])
        market_data.write_csv(OUT / f"{key}_signals.csv", signals)
    before = next(r for r in reversed(rows) if r["date"] < FIRST)
    low = min(tested, key=lambda r:r["close"])
    low_i = tested.index(low)
    summarized["index"] = {
        "prior_year_end_close": before["close"],
        "last_close": tested[-1]["close"],
        "year_return": tested[-1]["close"]/before["close"]-1,
        "close_low": low["close"],
        "close_low_date": str(low["date"]),
        "low_return": low["close"]/before["close"]-1,
        "max_drawdown": -min(r["close"]/max([before["close"], *[p["close"] for p in tested[:i+1]]])-1
                             for i, r in enumerate(tested)),
        "recovery_to_year_end": tested[-1]["close"]/low["close"]-1
    }
    tcn.write_json(OUT / "metrics.json", summarized)
    chart(tested, results)
    print(json.dumps(summarized, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
