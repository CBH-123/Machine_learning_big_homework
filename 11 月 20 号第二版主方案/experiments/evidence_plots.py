"""Static figures for the three retrospective experiments."""
import os

import numpy as np

import features
from experiments.factor_training import PHASES, VARIANTS
from settings import PROJECT_ROOT

LABELS = ("2018–2022", "2023–Oct 9, 2025", "Course period")
TEAL = "#00766c"
NAVY = "#193552"
RED = "#b44333"


def render(out, scores, corr, votes, draws, summary):
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with plt.rc_context({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "axes.titlecolor":NAVY, "font.size":10}):
        names = features.FEATURE_NAMES
        fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
        data = np.array([[r[k] for k in names] for r in corr if r["phase"] == "history"])
        im = ax.imshow(data, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title("Factor correlations   /   2023 to Oct 9, 2025", pad=14)
        fig.colorbar(im, ax=ax, shrink=.75, label="Pearson correlation")
        fig.savefig(out/"factor_heatmap.png", dpi=155)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        groups = ("Returns", "MA gaps", "Volatility", "Candlesticks", "Activity & position")
        for ax, (field, title) in zip(axes, (("price_rmse","Change in price RMSE (points)"),
                                             ("total_return","Change in net return (pp)")), strict=True):
            a = np.array([[next(r["difference_vs_full_"+field] for r in scores
                                if r["phase"]==p and r["excluded"]==v) for p in PHASES] for v in VARIANTS[1:]])
            if field == "total_return":
                a *= 100
            bound = np.max(abs(a))
            ax.imshow(a, vmin=-bound, vmax=bound, aspect="auto",
                      cmap="RdBu_r" if field=="price_rmse" else "RdBu")
            for (i,j), value in np.ndenumerate(a):
                ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                        color="white" if abs(value) > bound*.54 else NAVY)
            ax.set_yticks(range(5), groups)
            ax.set_xticks(range(3), LABELS, fontsize=8)
            ax.set_title(title, pad=12)
        fig.suptitle("TCN retrained without each group   /   fixed utility votes", color=NAVY, fontsize=14)
        fig.savefig(out/"ablation.png", dpi=160)
        plt.close(fig)

        fig, (left,right) = plt.subplots(1, 2, figsize=(11,4.6), layout="constrained")
        for j, (p,label,c) in enumerate(zip(PHASES,LABELS,("#9fb2c5",NAVY,TEAL),strict=True)):
            sub = [r["mean_return"] for r in votes if r["phase"]==p]
            left.bar(np.arange(4)+(j-1)*.25, sub, width=.235, color=c, label=label)
        left.set_xticks(range(4), ["Neither", "Utility only", "TCN only", "Both"])
        left.axhline(0, color=NAVY, lw=.7)
        left.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        left.set_title("Next open-to-open market return by vote")
        left.legend(frameon=False, fontsize=8, loc="upper left")
        left.set_ylabel("Mean before fees")
        sim = summary["random_timing"]
        right.scatter([r["max_drawdown"] for r in draws], [r["total_return"] for r in draws],
                      s=5, alpha=.19, c=TEAL, linewidths=0)
        dd, ret = sim["max_drawdown"]["actual"], sim["total_return"]["actual"]
        right.axhline(ret, color=RED, ls="--", lw=.8)
        right.axvline(dd, color=RED, ls="--", lw=.8)
        right.scatter([dd],[ret], s=115, marker="*", color=RED, zorder=3, label="Original strategy")
        right.set_title(f"Course period   /   {len(draws):,} matched schedules")
        right.legend(frameon=False, loc="lower right", fontsize=9)
        right.set_xlabel("Maximum drawdown at daily close")
        right.set_ylabel("Net return")
        for axis in (right.xaxis, right.yaxis):
            axis.set_major_formatter(PercentFormatter(1, decimals=0))
        fig.savefig(out/"timing.png", dpi=160)
        plt.close(fig)
