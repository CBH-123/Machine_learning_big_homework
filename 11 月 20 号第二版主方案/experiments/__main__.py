"""Run a research entry point: python -m experiments NAME [original flags]."""
import argparse
import runpy
import sys

EXPERIMENTS = (
    "research_evidence",
    "holdout_2022", "bear_market_2022", "bear_screen", "bear_frozen",
    "coursework_evaluation", "outline_audit", "price_forecast", "stable_price_forecast",
    "close_seeds", "close_ensemble", "disjoint_votes", "switch_attribution",
    "review_evidence", "review_plot", "second_review",
    "architecture_comparison", "parallel_ensemble",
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
    if args.name == "second_review":
        from experiments import second_review
        return second_review.main()
    if args.name == "close_seeds":
        # Spawned CPU workers on Windows need an importable module for train_one.
        from experiments import close_seeds
        return close_seeds.main()
    runpy.run_module(f"experiments.{args.name}", run_name="__main__")


if __name__ == "__main__":
    main()
