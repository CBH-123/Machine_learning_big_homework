"""Reproduce the paper's diagnostics from versioned forecasts and daily prices."""
import csv
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1] / "11 月 20 号第二版主方案"
OUTPUTS = PROJECT / "outputs"
FEE = 0.0005


def read(name):
    with (OUTPUTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def series(rows, key):
    return np.array([float(row[key]) for row in rows])


def course_data():
    daily = read("coursework_evaluation/course_daily.csv")[1:]  # omit initial cash
    dates = [r["timestamp"][:10] for r in daily]
    assert len(dates) == len(set(dates)) == 252 and dates == sorted(dates)
    assert (dates[0], dates[-1]) == ("2025-10-10", "2026-10-23")
    prices = {}
    for line in (PROJECT / "data/raw/SZ#399006.txt").read_text(encoding="gb18030").splitlines():
        fields = line.split()
        if len(fields) == 7 and fields[0][4:5] == "/":
            prices[fields[0].replace("/", "-")] = list(map(float, fields[1:5]))
    opens, _, lows, closes = np.array([prices[d] for d in dates]).T
    return dates, daily, opens, lows, closes


def equity_curves():
    """Start each benchmark at its specified post-fee weight, then keep units fixed."""
    dates, daily, opens, _, closes = course_data()
    curves = {"final_guard": series(daily, "equity") / 100_000}
    for name, weight in (("buy_hold_25", 0.25), ("buy_hold_100", 1.0)):
        asset = weight / (1 + weight * FEE)
        cash = 1 - asset * (1 + FEE)
        equity = cash + asset * closes / opens[0]
        equity[-1] -= FEE * asset * closes[-1] / opens[0]
        curves[name] = equity
    comparison = {r["name"]: r for r in read("unified_comparison/comparison.csv")
                  if r["phase"] == "course"}
    for name, equity in curves.items():
        e = np.r_[1.0, equity]
        dd = e / np.maximum.accumulate(e) - 1
        ref = comparison[name]
        np.testing.assert_allclose([e[-1] - 1, -dd.min()],
                                   [float(ref["total_return"]), float(ref["max_drawdown"])])
        yield name, dates, e, dd


def votes(signals, scale=1.0, threshold=0.001):
    hold = False
    weights = []
    for row in signals:
        forecast = float(row["predicted_return"]) * scale
        if forecast > threshold:
            hold = True
        elif forecast <= 0:
            hold = False
        weights.append(int(hold and row["utility_holds"] == "True"))
    return np.array(weights)


def attribution(weights, opens, closes):
    # The course account is either all-in or flat and exits before the final close.
    assert weights[-1] == 0 and set(weights) <= {0, 1}
    trips = np.count_nonzero(np.diff(np.r_[0, weights]) > 0)
    intraday = weights @ np.log(closes / opens)
    overnight = weights[:-1] @ np.log(opens[1:] / closes[:-1])
    cost = trips * np.log((1 + FEE) / (1 - FEE))
    net = intraday + overnight - cost
    print(f"Days held {weights.sum()}, trips {trips}, exposure {weights.mean():.2%}")
    print(f"Log returns: intraday {intraday:.4%}, overnight {overnight:.4%}, "
          f"cost {cost:.4%}, net {net:.4%}. Simple return {np.expm1(net):.4%}")
    return np.expm1(net)


def main():
    dates, daily, opens, lows, closes = course_data()
    signals = [r for r in read("unified_comparison/input_signals.csv")
               if dates[0] <= r["target_date"] <= dates[-1]]
    assert [s["target_date"] for s in signals] == dates
    assert all(s["max_training_label_date"] <= s["fit_asof"] <= s["asof_date"]
               < s["target_date"] for s in signals)
    trades = read("coursework_evaluation/course_trades.csv")
    assert len(trades) == 82 and all(t["signal_asof"] < t["date"] for t in trades)
    for name, _, equity, dd in equity_curves():
        print(f"{name}: return {equity[-1]-1:.2%}, MDD {-dd.min():.2%}")

    w = votes(signals)
    np.testing.assert_array_equal(w, series(daily, "target_weight"))
    np.testing.assert_array_equal(w, votes(signals, 0.25, 0.00025))
    net = attribution(w, opens, closes)
    np.testing.assert_allclose(net, float(daily[-1]["equity"]) / 100_000 - 1)
    print("25% amplitude at the original threshold:")
    attribution(votes(signals, 0.25), opens, closes)

    # At each low, value the post-open holdings against the PREVIOUS closing peak.
    # There is no terminal position, so the last close does not change these holdings.
    peak = np.maximum.accumulate(np.r_[100_000, series(daily, "equity")[:-1]])
    stress = 1 - (series(daily, "cash") + series(daily, "units") * lows) / peak
    order = np.argsort(closes / opens)
    print(f"Low vs prior peak: {stress.max():.4%} on {dates[stress.argmax()]}")
    print(f"Held on worst/best 10 intraday moves: {w[order[:10]].sum()}/{w[order[-10:]].sum()}")
    forecast = [r for r in read("coursework_evaluation/prediction_daily.csv")
                if r["period"] == "course"]
    assert [r["target_date"] for r in forecast] == dates
    correct = (closes - series(forecast, "close_asof")) * series(forecast, "tcn_return") > 0
    print(f"Correct close direction: {correct.sum()}/252; on held days: {w @ correct}/{w.sum()}")
    print(f"Positive open-to-open moves held: {w[:-1] @ (np.diff(opens) > 0)}")


if __name__ == "__main__":
    main()
