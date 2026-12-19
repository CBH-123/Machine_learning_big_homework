"""第二版共享配置；修改参数后须重训并重新验证归档，禁止按考核期挑参。"""
from dataclasses import asdict, dataclass
from datetime import date
from math import log1p
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class MarketConfig:
    start: date = date(2025, 10, 10)
    end: date = date(2026, 10, 23)
    validation_start: date = date(2023, 1, 1)
    training_cutoff: date = date(2025, 10, 9)
    train_window: int = 1260
    refit_every: int = 20


@dataclass(frozen=True)
class TradingConfig:
    capital: float = 100_000.0
    fee_rate: float = 0.0005
    entry_return: float = 0.001
    final_guard: str = "two_stage_midcap"

    @property
    def roundtrip_log_cost(self):
        return log1p(self.fee_rate) - log1p(-self.fee_rate)

    @property
    def cost_scenarios(self):
        return ((0.0, 0.0), (self.fee_rate, 0.0), (2*self.fee_rate, 0.0),
                (self.fee_rate, 0.0005), (self.fee_rate, 0.001))


@dataclass(frozen=True)
class BearConfig:
    momentum_window: int = 252
    decline: float = 0.05
    trend_window: int = 10
    volatility_window: int = 20
    annual_volatility: float = 0.20
    sessions_per_year: int = 252

    @property
    def screen_rule(self):
        return (self.momentum_window, self.trend_window, self.decline, 0.0, "vol", self.annual_volatility)


@dataclass(frozen=True)
class TCNConfig:
    epochs: int = 12
    lookback: int = 31
    channels: int = 8
    dilations: tuple = (1, 2, 4, 8)
    seed: int = 2026
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    batch: int = 128
    dropout: float = 0.05


@dataclass(frozen=True)
class UtilityConfig:
    cutoff: float = 0.5
    turnover_smoothing: float = 0.02
    l2: float = 0.0001


@dataclass(frozen=True)
class ForecastConfig:
    shrink: float = 0.25
    bootstrap_seed: int = 2026
    bootstrap_block_days: int = 10
    bootstrap_draws: int = 4000


MARKET = MarketConfig()
TRADING = TradingConfig()
BEAR = BearConfig()
TCN = TCNConfig()
UTILITY = UtilityConfig()
FORECAST = ForecastConfig()

PERIODS = {
    "early": ("2018-01-01", "2022-12-31"),
    "development": ("2023-01-01", "2024-12-31"),
    "check_2025": ("2025-01-01", MARKET.training_cutoff.isoformat()),
    "history": (MARKET.validation_start.isoformat(), MARKET.training_cutoff.isoformat()),
    "course": (MARKET.start.isoformat(), MARKET.end.isoformat()),
    "forward": ("2026-10-28", "2026-11-17"),
}
COMPARISON_PERIODS = {**PERIODS, "2018": ("2018-01-01", "2018-12-31"),
                      "2022": ("2022-01-01", "2022-12-31")}


def output_dir(name):
    return OUTPUT_ROOT / name


def snapshot():
    return {name: {key: item.isoformat() if isinstance(item, date) else item
                   for key, item in asdict(value).items()} for name, value in
            (("market", MARKET), ("trading", TRADING), ("bear", BEAR),
             ("tcn", TCN), ("utility", UTILITY), ("forecast", FORECAST))}
