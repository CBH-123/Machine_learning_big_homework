"""先定候选范围、交易时钟、评分和并列时的排序。考核入口不调用参数搜索。"""
from dataclasses import asdict, dataclass
from itertools import product
import math

from settings import MARKET, TRADING
from . import learn

ENTRIES = (.0005, .001, .0015)
LAYERS = ("overnight", "style", "spread", "etf")
VOLUMES = (0, 63, 126)
STRESS = .0005
YEARS = (2023, 2024, 2025)
RISK_ASSETS = 3


@dataclass(frozen=True)
class Policy:
    model: str
    entry: float
    layer: str
    volume_window: int
    filter_world: bool

    @property
    def code(self):
        status = "on" if self.filter_world else "off"
        return f"{self.model}-{round(10000*self.entry)}bp-{self.layer}-v{self.volume_window}-{status}"

    @property
    def family(self):
        return (self.model, self.layer, self.volume_window, self.filter_world)

    @property
    def flows(self):
        return (self.layer,) if self.layer in ("spread", "etf") else ()

    def decision(self, r):
        reasons, stops = [], []
        if self.model.startswith("vote"):
            n = sum(r[f"seed_{s}"] > self.entry for s in learn.SEEDS)
            up = n >= int(self.model[-1])
        else:
            up = r[self.model] > self.entry
        if up and r["utility"] > .5:
            reasons.append("price")
        if self.layer != "teacher":
            if r["index"] < -.01:
                reasons.append("index")
            if r["sector"] < -1.:
                reasons.append("sector")
            if self.layer in ("style", "spread") and r["style"] is not None and r["style"] > 1.:
                reasons.append("style")
            if self.layer == "etf" and r["rank"] > .75:
                reasons.append("rank")
            for name in self.flows:
                if r[name + "_z"] > 1.5:
                    reasons.append(name)
            if r["gate"] <= -.003:
                stops.append("gate")
        if self.volume_window and r[f"volume{self.volume_window}"] < -1.5:
            stops.append("volume")
        if self.filter_world and r["shock"] > 1.5:
            stops.append("world")
        return dict(target=int(bool(reasons) and not stops),
                    buy_reasons="|".join(reasons), veto="|".join(stops))


def candidates():
    for model, entry in product(learn.MODELS, ENTRIES):
        yield Policy(model, entry, "teacher", 0, False)
        for layer, vol, world in product(LAYERS, VOLUMES, (False, True)):
            yield Policy(model, entry, layer, vol, world)


def objective(periods):
    """每个时段从现金开始。对最弱年份、回撤和额外交易成本进行惩罚。"""
    growth = [math.log1p(p["net_return"]) * 252 / p["days"] for p in periods]
    worst_dd = max(p["max_drawdown"] for p in periods)
    return .75 * sum(growth) / len(growth) + .25 * min(growth) - .50 * worst_dd


def protocol():
    return dict(training_cutoff=str(MARKET.training_cutoff),
                validation_start=str(MARKET.validation_start),
                first_target=str(MARKET.start), last_target=str(MARKET.end),
                train_window=learn.WINDOW, refit_every=learn.CLOCK,
                training_seeds=list(learn.SEEDS),
                fee_rate=TRADING.fee_rate, capital=TRADING.capital, stress_slip=STRESS,
                score="75% mean annual log growth + 25% worst annual log growth - 50% largest fold drawdown",
                smoothing="50% own score + 50% mean across three entry levels within family",
                tie_break="smaller worst fold drawdown, fewer trades, alphabetical code",
                selection_years=list(YEARS), choices=[asdict(c) for c in candidates()])
