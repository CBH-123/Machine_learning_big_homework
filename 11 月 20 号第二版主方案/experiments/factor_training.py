"""TCN leave-one-group-out runs. Only writes to the research output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import features
import market_data
import strategy
import tcn
from settings import PERIODS, PROJECT_ROOT, output_dir

OUT = output_dir("research_evidence")
PHASES = ("early", "history", "course")
GROUPS = {
    "returns": ("return_1", "return_2", "return_5", "return_10", "return_20",
                "lag_return_1", "lag_return_2", "lag_return_3"),
    "moving_average": ("ma_gap_5", "ma_gap_10", "ma_gap_20", "ma_gap_60"),
    "volatility": ("volatility_5", "volatility_10", "volatility_20"),
    "candle": ("candle_body", "candle_range", "upper_shadow", "lower_shadow"),
    "activity_position": ("volume_ratio_5", "volume_ratio_20", "log_volume_change",
                          "amount_ratio_20", "log_amount_change", "price_position_20"),
}
VARIANTS = ("full", *GROUPS)


class MaskedTCN(tcn.TinyTCN):
    """Zero standardized channels during fitting AND inference; preserve initialization."""
    def __init__(self, excluded):
        super().__init__()
        mask = tcn.torch.ones(1, len(features.FEATURE_NAMES), 1)
        mask[:, [features.FEATURE_NAMES.index(name) for name in excluded], :] = 0
        self.register_buffer("mask", mask)

    def forward(self, x):
        return super().forward(x * self.mask)


def train_variant(job):
    variant, out = job
    torch = tcn.torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    prices, _ = market_data.read_prices(PROJECT_ROOT / "data/raw/SZ#399006.txt")
    factory = tcn.TinyTCN if variant == "full" else lambda _: MaskedTCN(GROUPS[variant])
    predictions = []
    for phase in PHASES:
        first, last = map(date.fromisoformat, PERIODS[phase])
        rows = [r for r in prices if r["date"] <= last]
        forecasts, _, _ = tcn.rolling(rows, first, last, torch.device("cpu"), model_factory=factory)
        for r in strategy.weighted_forecasts(forecasts, "buffer"):
            predictions.append(dict(phase=phase, excluded=variant, asof_date=r["asof_date"],
                                    target_date=r["target_date"], fit_asof=r["fit_asof"],
                                    max_training_label_date=r["max_training_label_date"],
                                    predicted_return=r["predicted_return"], tcn_vote=int(r["strategy_weight"])))
    market_data.write_csv(out / "predictions" / f"{variant}.csv", predictions)
    print("Finished", variant, len(predictions), flush=True)


def train_all(out, workers):
    if sorted(f for group in GROUPS.values() for f in group) != sorted(features.FEATURE_NAMES):
        raise ValueError("Factor groups must partition the model inputs")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(train_variant, [(variant, out) for variant in VARIANTS]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    train_all(args.out, args.workers)
