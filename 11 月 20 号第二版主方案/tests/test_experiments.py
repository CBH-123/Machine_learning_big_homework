import importlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import unittest
from unittest.mock import patch

import features
import market_data
import settings
from experiments.__main__ import EXPERIMENTS


LEGACY = {
    "holdout_2022": "holdout_2022/reproduce.py",
    "bear_market_2022": "bear_market_2022/run_experiment.py",
    "bear_screen": "bear_repair_revision/screen.py",
    "bear_frozen": "bear_repair_revision/verify_frozen.py",
    "coursework_evaluation": "coursework_evaluation/evaluate.py",
    "outline_audit": "coursework_evaluation/audit_outline.py",
    "price_forecast": "price_forecast_improvement/experiment.py",
    "stable_price_forecast": "stable_price_forecast/experiment.py",
}


class ExperimentLayoutTest(unittest.TestCase):
    def test_config_snapshot_serializes_and_existing_aliases_match(self):
        json.dumps(settings.snapshot(), allow_nan=False)
        self.assertEqual(features.FEE_RATE, settings.TRADING.fee_rate)
        self.assertEqual(features.TRAIN_WINDOW, settings.MARKET.train_window)
        self.assertEqual(market_data.START, settings.MARKET.start)
        self.assertEqual(market_data.END, settings.MARKET.end)

    def test_package_imports_have_unambiguous_dependencies_and_original_outputs(self):
        for name, relative in LEGACY.items():
            with self.subTest(name=name):
                module = importlib.import_module(f"experiments.{name}")
                self.assertEqual(module.OUT, settings.OUTPUT_ROOT / Path(relative).parent)
        stable = importlib.import_module("experiments.stable_price_forecast")
        self.assertEqual(stable.prior.__name__, "experiments.price_forecast")
        self.assertEqual(stable.base.__name__, "experiments.coursework_evaluation")

    def test_legacy_cli_delegates_to_package_without_losing_flags(self):
        original_path = sys.path[:]
        try:
            for name, relative in LEGACY.items():
                args = [str(settings.OUTPUT_ROOT / relative), "--reuse-screen", "--reuse-normalized"]
                with self.subTest(name=name), patch.object(sys, "argv", args), patch("runpy.run_module") as run:
                    runpy.run_path(str(settings.OUTPUT_ROOT / relative), run_name="__main__")
                    run.assert_called_once_with(f"experiments.{name}", run_name="__main__")
                    self.assertEqual(sys.argv, args)
        finally:
            sys.path[:] = original_path
        listing = subprocess.run([sys.executable, "-m", "experiments", "--list"],
                                 cwd=settings.PROJECT_ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(tuple(listing.stdout.splitlines()), EXPERIMENTS)

    def test_frozen_annual_call_does_not_mutate_shared_defaults(self):
        from experiments import bear_frozen, holdout_2022
        from datetime import date
        rows = [{"date": date(2018, 1, 2), "close": 100.}]
        defaults = (holdout_2022.FIRST, features.REFIT_EVERY)
        with patch.object(holdout_2022, "frozen_signals", return_value=[]) as fit, \
                patch.object(bear_frozen.run, "policies", return_value={settings.TRADING.final_guard: []}):
            bear_frozen.frozen_for_year(rows, [], 2018)
        self.assertEqual(fit.call_args.kwargs["first"], date(2018, 1, 1))
        self.assertEqual((holdout_2022.FIRST, features.REFIT_EVERY), defaults)


if __name__ == "__main__":
    unittest.main()
