"""Compare the four Word tables and selected prose claims against experiment outputs.

Run after both network entry points. The printed precision of the paper is used.
No document value is an input to model training or strategy selection.
"""
import argparse
import csv
from math import prod
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PAPER = HERE / "创业板指数增强研究_课程论文融合稿.docx"
OUTPUTS = HERE.parent / "11 月 20 号第二版主方案" / "outputs"
REPORT = HERE / "fusion_check.csv"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def read(path):
    with (OUTPUTS / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tables():
    with ZipFile(PAPER) as doc:
        body = ET.fromstring(doc.read("word/document.xml")).find(W+"body")
    for table in body.findall(W+"tbl"):
        yield [["".join(t.text or "" for t in cell.iter(W+"t")).strip()
                for cell in row.findall(W+"tc")] for row in table.findall(W+"tr")]


def check():
    rows = []

    def record(section, item, printed, observed):
        match = printed.replace("−", "-") == observed
        rows.append(dict(section=section, item=item, manuscript=printed, rerun=observed, match=match))

    def check_table(number, table, observed, start=1):
        for row, values in zip(table[1:], observed, strict=True):
            for label, printed, actual in zip(table[0][start:], row[start:], values, strict=True):
                record(f"表{number}", f"{row[0]} / {label}", printed, actual)

    periods = ("early", "history", "course")
    samples, models, accounts, stages = tables()
    base = {(r["phase"], r["name"]): r for r in read("unified_comparison/comparison.csv")}
    primary = base["course", "final_guard"]
    check_table(1, [r[:3] for r in samples],
                [[f"{int(base[p, 'final_guard']['trading_days']):,}"] for p in periods], start=2)

    nets = {r["model"]: r for r in read("architecture_comparison/summary.csv")
            if r["period"] == "course" and (r["branch"] == "price" or
                                            (r["seed"] == "2026" and r["branch"] == "full"))}
    parallel = {(r["model"], r["seed"]): r for r in read("parallel_ensemble/summary.csv")
                if r["period"] == "course" and r["branch"] == "full"}
    for model in ("tcn", "transformer"):
        if nets[model] != parallel[model, "2026"]:
            raise ValueError("Inconsistent single-model baselines between runs")
    nets["parallel"] = parallel["parallel", "2026"]
    fields = ("mae", "rmse", "direction", "total_return", "max_drawdown")
    order = ("persistence", "tcn", "lstm", "transformer", "serial", "parallel")
    check_table(2, models, [["—" if not nets[m][k] else
                             format(float(nets[m][k]), ".2f" if k in ("mae", "rmse") else ".2%")
                             for k in fields] for m in order])
    strategies = ("buy_hold_100", "buy_hold_25", "ma20", "tcn_only", "utility_only", "final_guard")
    check_table(3, accounts, [[f"{float(r['average_open_weight']):.2%}", r["order_count"],
                               f"{float(r['total_return']):.2%}", f"{float(r['max_drawdown']):.2%}"]
                              for r in (base["course", name] for name in strategies)])
    check_table(4, stages, [[f"{float(base[p, name]['total_return']):.2%} / "
                             f"{float(base[p, name]['max_drawdown']):.2%}" for p in periods]
                            for name in ("dual_consensus", "adaptive_no_guard", "final_guard")])

    # Prose and figure references are transcribed from the fusion draft at 4b876fb.
    rank = {(r["factor"], r["phase"]): float(r["rank_ic"])
            for r in read("research_evidence/factor_ic.csv") if r["label"] == "next_close"}
    for factor, expected in (("return_1", "-0.013 -0.021 -0.129"),
                             ("ma_gap_20", "+0.022 +0.024 -0.010"),
                             ("volatility_10", "+0.021 +0.073 +0.049"),
                             ("upper_shadow", "+0.068 +0.091 +0.140"),
                             ("log_amount_change", "-0.014 -0.020 -0.129")):
        for phase, value in zip(periods, expected.split(), strict=True):
            record("图1", factor+" "+phase, value, f"{rank[factor, phase]:+.3f}")
    diff = float(nets["tcn"]["total_return"]) - float(nets["transformer"]["total_return"])
    record("摘要", "TCN 净收益减 Transformer（百分点）", "10.76", f"{100*diff:.2f}")
    for model, expected in (("tcn", "22.59%"), ("transformer", "23.24%")):
        mid = median(float(parallel[model, str(seed)]["total_return"]) for seed in (2024, 2025, 2026))
        record("表2注", f"{model} 三种子净收益中位数", expected, f"{mid:.2%}")
    for key, expected in (("rmse_delta", "-0.30"), ("ci_low", "-1.63"), ("ci_high", "1.06")):
        record("3.2", f"Transformer 对前收盘 {key}", expected, f"{float(nets['transformer'][key]):.2f}")
    for model in ("tcn", "parallel"):
        record("3.2", f"{model} 持仓日", "65", nets[model]["held_days"])
    overlap = {r["group"]: r for r in read("parallel_ensemble/course_overlap.csv") if r["seed"] == "2026"}
    record("3.2", "共同持有区间", "58", overlap["both"]["intervals"])
    for group, expected in (("tcn_only", "10.29%"), ("parallel_only", "-2.64%")):
        record("3.2", group+" 区间数", "7", overlap[group]["intervals"])
        record("3.2", group+" 指数复合毛收益", expected, f"{float(overlap[group]['gross_index_return']):.2%}")
    votes = {(r["tcn"], r["utility"]): r for r in read("research_evidence/vote_groups.csv")
             if r["phase"] == "course"}
    for key, count, average in (("11", "65", "0.607%"), ("10", "48", "-0.694%"),
                                ("01", "80", "-0.261%"), ("00", "58", "-0.066%")):
        vote = votes[tuple(key)]
        record("图3", key+" 区间数", count, vote["n"])
        record("图3", key+" 平均毛收益", average, f"{float(vote['mean_return']):.3%}")
    trips = {r["entry"]: float(r["net_return"]) for r in read("research_evidence/round_trips.csv")}
    for day, expected in (("2025-10-13", "4.80%"), ("2025-10-31", "-2.58%")):
        record("3.2", day+" 买入的往返收益", expected, f"{trips[day]:.2%}")
    shrunk = next(r for r in read("close_ensemble/course_points.csv")
                  if r["model"] == "2026" and r["scale"] == "0.25")
    record("3.3", "缩幅 RMSE", "77.18", f"{float(shrunk['rmse']):.2f}")
    _, fixed, scaled = read("close_ensemble/scale_check.csv")
    record("3.3", "缩幅后持仓日", "24", fixed["dual_days"])
    record("3.3", "同步缩放后投票差异日", "0", scaled["changed"])
    for r in read("research_evidence/ablation.csv"):
        if r["excluded"] == "candle" and r["phase"] in ("early", "course"):
            expected = "12.71%" if r["phase"] == "early" else "17.28%"
            record("3.3", r["phase"]+" 去形态双票收益", expected, f"{float(r['total_return']):.2%}")
    record("4.2", "期末资产", "140684.41", f"{float(primary['final_equity']):.2f}")
    record("4.2", "最长完整空仓", "30", primary["longest_flat_full_sessions"])
    for field, expected in (("excess_return_vs_buy_hold", "57.68"), ("excess_return_vs_buy_hold_25", "44.93")):
        record("4.2", field+"（百分点）", expected, f"{100*float(primary[field]):.2f}")
    returns = [float(r["total_return"]) for r in read("close_ensemble/course_results.csv")
               if r["model"].isdigit() and r["branch"] == "final_guard"]
    for func, expected in ((min, "3.93%"), (median, "21.70%"), (max, "40.68%")):
        record("5.1", "十种子 "+func.__name__, expected, f"{func(returns):.2%}")
    frozen = next(r for r in read("close_ensemble/frozen_control.csv")
                  if r["mode"] == "frozen" and r["branch"] == "final_guard")
    for field, expected in (("total_return", "10.21%"), ("max_drawdown", "13.72%")):
        record("5.1", "冻结 "+field, expected, f"{float(frozen[field]):.2%}")
    paths = read("research_evidence/random_timing.csv")
    better = [r for r in paths if float(r["total_return"]) >= float(primary["total_return"])]
    joint = sum(float(r["max_drawdown"]) <= float(primary["max_drawdown"]) for r in better)
    record("5.1", "随机路径数", "10000", str(len(paths)))
    record("5.1", "随机净收益中位数", "-9.01%", f"{median(float(r['total_return']) for r in paths):.2%}")
    record("5.1", "随机收益不低于主策略", "13", str(len(better)))
    record("5.1", "同时回撤不高于主策略", "4", str(joint))
    record("5.2", "手续费", "4955.94", f"{float(primary['fees_paid']):.2f}")
    record("5.2", "往返次数", "41", str(len(trips)))
    record("5.2", "盈利次数", "29", str(sum(r > 0 for r in trips.values())))
    stripped = prod(1+r for r in sorted(trips.values())[:-5])-1
    record("5.2", "去掉最佳五笔", "16.96%", f"{stripped:.2%}")
    stress = next(r for r in read("unified_comparison/cost_sensitivity.csv")
                  if r["phase"] == "course" and r["name"] == "final_guard"
                  and float(r["slippage_rate_each_side"]) == .001 and float(r["fee_rate_each_side"]) == .0005)
    record("5.2", "单边另加 0.10% 滑点", "29.61%", f"{float(stress['total_return']):.2%}")
    record("5.2", "历史接管天数", "645", base["history", "final_guard"]["fallback_days"])
    record("5.2", "历史保护天数", "38", base["history", "final_guard"]["guard_active_days"])
    record("5.2", "考核期主策略接管天数", "0", primary["fallback_days"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="更新逐项对照表")
    parser.add_argument("--strict", action="store_true", help="出现任何论文差异时返回非零状态")
    args = parser.parse_args()
    rows = check()
    differences = [r for r in rows if not r["match"]]
    for r in differences:
        print(r["section"], r["item"], r["manuscript"], "->", r["rerun"])
    print(f"{len(rows)} checks, {len(differences)} differences")
    if args.write:
        with REPORT.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.strict and differences:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
