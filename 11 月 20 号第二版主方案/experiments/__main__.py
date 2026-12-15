"""Run a research entry point: python -m experiments NAME [original flags]."""
import argparse
import runpy
import sys

EXPERIMENTS = (
    "research_evidence",
    "holdout_2022", "bear_market_2022", "bear_screen", "bear_frozen",
    "coursework_evaluation", "outline_audit", "price_forecast", "stable_price_forecast",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=EXPERIMENTS)
    parser.add_argument("--list", action="store_true", help="列出实验入口")
    args, remaining = parser.parse_known_args()
    if args.list:
        print("\n".join(EXPERIMENTS))
        return
    if args.name is None:
        parser.error("请选择实验名称，或使用 --list")
    sys.argv = [f"experiments.{args.name}", *remaining]
    runpy.run_module(f"experiments.{args.name}", run_name="__main__")


if __name__ == "__main__":
    main()
