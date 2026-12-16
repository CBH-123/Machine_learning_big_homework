"""Replay switch tests and optionally retrain all twenty TCN schedules."""
import argparse
from experiments import switch_review, switch_followup, switch_plot, refit_offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="从原始行情重跑全部二十种 TCN 重训日程")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    switch_review.evaluate("history")
    switch_review.evaluate("course")
    switch_followup.main()
    switch_plot.main()
    if args.refit:
        refit_offsets.run(args.workers)
    print("Results:", switch_review.OUT)


if __name__=="__main__":
    main()
