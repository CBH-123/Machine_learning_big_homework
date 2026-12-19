"""只使用早期原版历史选模包。提名后不根据最后一段成绩递补候选。"""
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.locked_walk import data, freeze, selection
from experiments.overnight_reversal import account, market

from . import design as d


@dataclass
class Fit:
    heads: tuple

    def predict(self, x):
        return tuple(float(a + np.clip((x-mu)/sd, -4., 4.) @ b) for mu, sd, a, b in self.heads)


def train(j, x, opening, close, days):
    if j < d.N+1 or not j < len(days):
        raise ValueError("尚未积累足够的已知答案")
    # x[i] 是 i 日开盘前记录，收盘答案在 i 日已知，持有答案要等 i+1 开盘。
    lo = j-d.N
    heads = []
    for xx, yy in (
        (x[lo:j], close[lo:j]/close[lo-1:j-1]-1),
        (x[lo-1:j-1], opening[lo:j]/opening[lo-1:j-1]-1),
    ):
        if len(xx) != d.N or len(yy) != d.N or not np.isfinite(xx).all() or not np.isfinite(yy).all():
            raise ValueError(f"{days[j]} 训练窗无效")
        mu = xx.mean(axis=0)
        sd = np.maximum(xx.std(axis=0), 1e-6)
        y = np.clip(yy, -.05, .05)
        z = np.clip((xx-mu)/sd, -4., 4.)
        centered = z-z.mean(axis=0)
        coef = np.linalg.solve(centered.T@centered + np.eye(xx.shape[1])*d.N*d.ALPHA,
                               centered.T@(y-y.mean()))
        heads.append((mu, sd, float(y.mean()-z.mean(axis=0)@coef), coef))
    trace = dict(first_prediction=days[j], first_close_signal=days[lo], last_completed_close=days[j-1],
                 first_open_signal=days[lo-1], last_open_pair_start=days[j-2], last_open_pair_end=days[j-1],
                 samples=d.N)
    if not trace["last_open_pair_start"] < trace["last_open_pair_end"] < days[j]:
        raise ValueError("拟合标签未按期揭晓")
    return Fit(tuple(heads)), trace


def decide(r, rule, close, holding):
    share = rule.price_share
    price = float(r["ridge"])*(1-share) + close*share
    base = any(k not in ("price", "") for k in r["buy_reasons"].split("|"))
    triggers = (base or (price > rule.entry_bp/10000 and float(r["utility"]) > .5)
                or (rule.add_open and holding > .002 and price > 0.))
    stop = bool(r["veto"]) or (rule.adverse and max(close, holding) < -.0025)
    return int(triggers and not stop), price


def check_days(days, nominate=False):
    limit = "2024-12-31" if nominate else d.END
    if not days or days[-1] > limit or days != sorted(set(days)):
        raise ValueError("日期乱序、重复或超出允许阶段")


def causes(candidate, base):
    delta = [v-b for v, b in zip(candidate["stressed"], base["stressed"], strict=True)]
    checks = dict(annual=min(delta) < -.03,
                  drawdown=max(candidate["drawdown"]) > max(base["drawdown"])+1e-12,
                  stress=sum(delta)/len(delta) < .03,
                  plain=np.mean(candidate["plain"])-np.mean(base["plain"]) < .03,
                  price=candidate["mae"] > 1.01*base["mae"],
                  turnover=candidate["trades"] > 1.10*base["trades"])
    return [key for key, flag in checks.items() if flag]


def load():
    registration = json.loads((d.HOME/"design.json").read_text(encoding="utf-8"))
    registration.pop("registered_utc")
    if registration != d.design() or len(d.RULES) != 36:
        raise ValueError("研究登记已更改")
    policy, _, key = freeze.verify(d.SELECTION, d.HISTORY)
    if key != d.BASE_SHA or policy.code != d.BASE:
        raise ValueError("必须由原方案的考核前存档生成")
    prices = [q for q in data.history(d.HISTORY)[0] if q["date"] >= date(2018, 1, 1)]
    signals = selection.read_forecasts(d.SELECTION/"history_forecasts.csv", prices)
    val = market.read_csv(d.SELECTION/"validation_signals.csv")
    days = [str(p["date"]) for p in prices]
    check_days(days)
    first = days.index(val[0]["target_date"])
    if (days[first:] != [v["target_date"] for v in val] or len(val) != 668
            or days[first] != "2023-01-03" or days[-1] != d.END):
        raise ValueError("历史原版日期不匹配")
    for j, ref in enumerate(val, first):
        if (ref["fit_asof"] != days[first+(j-first)//d.PERIOD*d.PERIOD-1]
                or ref["max_label_date"] != ref["fit_asof"]):
            raise ValueError("基础预测拟合日期有误")
        for k in d.FIELDS:
            if float(ref[k]) != signals[j][k]:
                raise ValueError("不一致的基础预测")
        signals[j].update({k: ref[k] for k in ("target", "buy_reasons", "veto")})
    return prices, signals, days, first


def walk(bundle, stop):
    prices, signals, days, first = bundle
    days = days[:stop]
    columns = np.array([[row[k] for k in d.FIELDS] for row in signals[:stop]], dtype=float)
    opening, close = (np.array([p[k] for p in prices[:stop]]) for k in ("open", "close"))
    predictions, fits = [], []
    for i in range(first, stop):
        if (i-first) % d.PERIOD == 0:
            fitted, rec = train(i, columns, opening, close, days)
            fits.append(rec)
        y, h = fitted.predict(columns[i])
        if decide(signals[i], d.REFERENCE, y, h)[0] != int(signals[i]["target"]):
            raise ValueError(f"原方案复现失败 {days[i]}")
        predictions.append(dict(day=days[i], fit_asof=fits[-1]["last_completed_close"],
                                close_return=y, open_return=h, prev_close=close[i-1]))
    return fits, predictions


def performance(prices, signals, predictions, rule):
    decisions = [decide(s, rule, p["close_return"], p["open_return"])
                 for s, p in zip(signals, predictions, strict=True)]
    target = np.array([a for a, _ in decisions], dtype=bool)
    err = [abs(p["prev_close"]*(1+f)-row["close"])
           for p, row, (_, f) in zip(predictions, prices, decisions, strict=True)]
    naive = [abs(p["prev_close"]-row["close"]) for p, row in zip(predictions, prices, strict=True)]
    plain, _, log_ret, pos = account.performance(prices, target, fee=d.FEE)
    stress = account.performance(prices, target, fee=d.FEE, slip=d.STRESS)[0]
    transactions = []
    start = None
    for i, held in enumerate(pos):
        if held and start is None:
            start = i
        if start is not None and (not held or i+1 == len(pos)):
            transactions.append(float(log_ret[start:i+1].sum()))
            start = None
    if len(transactions) != plain["roundtrips"]:
        raise ValueError("完整买卖不符")
    return dict(name=rule.name, first=predictions[0]["day"], last=predictions[-1]["day"],
                days=len(prices), plain=plain["net_return"], plain_dd=plain["max_drawdown"],
                stressed=stress["net_return"], drawdown=stress["max_drawdown"], trades=plain["roundtrips"],
                mae=float(np.mean(err)), naive=float(np.mean(naive)),
                no_best=math.expm1(sum(transactions)-max(transactions, default=0)))


def span(bundle, predictions, rule, year=None):
    rows, signals, days, start = bundle
    idx = [i for i, item in enumerate(predictions) if not year or item["day"][:4] == year]
    lo, hi = idx[0], idx[-1]+1
    return performance(rows[start+lo:start+hi], signals[start+lo:start+hi], predictions[lo:hi], rule)


def nominate(bundle, predictions):
    check_days([q["day"] for q in predictions], nominate=True)
    ranking, results, metrics = [], [], {}
    for r in d.RULES:
        stats = [span(bundle, predictions, r, y) for y in ("2023", "2024")]
        results.extend(stats)
        s = {k: [z[k] for z in stats] for k in ("plain", "stressed", "drawdown")}
        g = [math.log1p(v) for v in s["stressed"]]
        s.update(mae=sum(z["mae"]*z["days"] for z in stats)/len(predictions),
                 trades=sum(z["trades"] for z in stats),
                 score=.5*np.mean(g)+.5*min(g)-.5*max(s["drawdown"]))
        metrics[r] = s
    base = metrics[d.REFERENCE]
    for r, s in metrics.items():
        flags = ["reference"] if r == d.REFERENCE else causes(s, base)
        ranking.append(dict(name=r.name, score=float(s["score"]), eligible=int(not flags),
                            failed="|".join(flags), mean_plain=float(np.mean(s["plain"])),
                            mean_stress=float(np.mean(s["stressed"])), worst_dd=max(s["drawdown"]),
                            mae=s["mae"], trades=s["trades"]))
    ranking.sort(key=lambda x: (-x["score"], x["trades"], x["worst_dd"], x["name"]))
    nominee = next((q["name"] for q in ranking if q["eligible"]), None)
    return ranking, results, next((r for r in d.RULES if r.name == nominee), None)

def run(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("不覆盖原有研究")
    started = d.now()
    setup = load()
    j = next(i for i, day in enumerate(setup[2]) if day >= "2025")
    with threadpool_limits(1):
        first_fits, preds = walk(setup, j)
        ranked, annual, new = nominate(setup, preds)
        market.write_csv(out/"2023_24.csv", annual)
        market.write_csv(out/"ranking.csv", ranked)
        d.write(out/"nomination.json", dict(first=preds[0]["day"], last=preds[-1]["day"],
                nominated=new.name if new else None, rank_sha=d.sha(out/"ranking.csv"),
                historical_source=d.BASE_SHA, code=d.sha(__file__), registered=d.sha(d.HOME/"design.json")))
        fits, all_preds = walk(setup, len(setup[2]))
    if all_preds[:len(preds)] != preds or first_fits != fits[:len(first_fits)]:
        raise ValueError("引入后续历史改变了前期输出")
    market.write_csv(out/"fits.csv", fits)
    market.write_csv(out/"predictions.csv", all_preds)
    allowed = [d.REFERENCE] + ([new] if new else [])
    rest = [span(setup, all_preds, r, "2025") for r in allowed]
    total = [span(setup, all_preds, r) for r in allowed]
    market.write_csv(out/"2025.csv", rest)
    market.write_csv(out/"total.csv", total)
    failed = ["no_candidate_qualified_in_2023_24"]
    if new:
        old, proposed = rest
        a, b = total
        check = dict(net=proposed["plain"] >= old["plain"], stressed=proposed["stressed"] >= old["stressed"],
                     dd=proposed["drawdown"] <= old["drawdown"]+1e-12,
                     mae=proposed["mae"] <= proposed["naive"], extra=b["plain"]-a["plain"] >= .05,
                     total_dd=b["plain_dd"] <= a["plain_dd"]+1e-12,
                     no_best=b["no_best"] >= a["no_best"])
        failed = [key for key, ok in check.items() if not ok]
    info = dict(primary=d.BASE, additional=new.name if new and not failed else None, rejected_on=failed,
                eligible=sum(r["eligible"] for r in ranked), total=len(ranked), candidate=new.name if new else None,
                latest_date=all_preds[-1]["day"], prediction_count=len(all_preds),
                files={p.name: d.sha(p) for p in sorted(out.iterdir())})
    d.write(out/"outcome.json", info)
    d.write(out/"time.json", dict(started=started, finished=d.now(), digest=d.sha(out/"outcome.json")))
    print({k: v for k, v in info.items() if k != "files"}, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=d.HOME/"study")
    run(parser.parse_args().out)
