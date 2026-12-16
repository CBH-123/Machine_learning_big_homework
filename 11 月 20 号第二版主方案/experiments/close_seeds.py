"""Train fixed initializations of the existing close-return TCN, with independent CPU workers."""
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import argparse
import csv
import json
import math
import platform

from threadpoolctl import threadpool_limits
import compare
import market_data
import settings
import strategy
import tcn

OUT = settings.output_dir("close_ensemble")
SEEDS = tuple(range(2020, 2030))
DEFAULT = settings.TCN.seed
BLOCKS = {"warm": ("2016-01-01", "2017-12-31"), **{
    k: settings.PERIODS[k] for k in ("early", "history", "course")}}
STAGES = {"history": ("warm", "early", "history"), "course": ("course",)}
FIELDS = ("asof_date", "target_date", "fit_asof", "max_training_label_date")
POLICY = {
    "seeds": list(SEEDS), "default": DEFAULT,
    "candidate": "equal mean of the ten RAW close returns before the original buffer vote",
    "fixed": "unchanged utility and Ridge votes, monthly switch, final_guard, fees, T+1",
    "years": "2018-2024, 2025 through Oct 9; cash reset for yearly accounts only",
    "stability": "mean pairwise disagreement: singles vs leave-one-out averages (overlapping)",
    "adoption": "require >=5/8 higher annual net returns, no worse worst annual drawdown, "
                "and no lower return or higher drawdown in either early or history; "
                "compare pairwise dual vote and fallback disagreement over all pre-course sessions; "
                "no promotion if disagreement increases. Course is descriptive only.",
    "secondary": "turnover, fallback days, fee stress, dual only, bear upgrade, point errors",
}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_inputs(stage):
    last = BLOCKS[STAGES[stage][-1]][1]
    prices, _ = market_data.read_prices(settings.PROJECT_ROOT / "data/raw/SZ#399006.txt")
    archive = compare.load_inputs(compare.OUT/"input_signals.csv", compare.OUT/"input_manifest.json")
    return ([r for r in prices if str(r["date"]) <= last],
            [r for r in archive if r["target_date"] <= last])


def train_one(job):
    seed, stage = job
    torch = tcn.torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    prices, _ = read_inputs(stage)
    old_seed = tcn.SEED
    result = []
    try:
        tcn.SEED = seed
        with threadpool_limits(limits=1, user_api="blas"):
            for name in STAGES[stage]:
                first, last = map(date.fromisoformat, BLOCKS[name])
                rows = [p for p in prices if p["date"] <= last]
                entries, _, _ = tcn.rolling(rows, first, last, torch.device("cpu"))
                result.extend((name, *(r[k] for k in FIELDS), r["predicted_return"]) for r in entries)
                print(seed, name, len(entries), flush=True)
    finally:
        tcn.SEED = old_seed
    return result


def provenance(stage):
    files = ["experiments/close_seeds.py", "run.py", "risk.py", "compare.py",
             "outputs/unified_comparison/input_signals.csv"]
    return {"stage": stage, "policy": POLICY, "source_sha256": {**compare.source_hashes(),
            **{p: compare.file_hash(settings.PROJECT_ROOT/p) for p in files}}}


def validate(stage, rows):
    prices, archive = read_inputs(stage)
    lookup = {str(p["date"]): i for i, p in enumerate(prices)}
    expected = [r for r in archive if r["target_date"] >= BLOCKS[STAGES[stage][0]][0]]
    for entry, ref in zip(rows, expected, strict=True):
        a, b, fit, label = [entry[k] for k in FIELDS]
        block = entry["block"]
        if (block not in STAGES[stage] or not BLOCKS[block][0] <= b <= BLOCKS[block][1]
                or (a, b) != (ref["asof_date"], ref["target_date"])
                or lookup[b] != lookup[a]+1 or not label <= fit <= a < b):
            raise ValueError(f"日期错位或出现未来标签 {b}")
        if not all(math.isfinite(float(entry[str(s)])) for s in SEEDS):
            raise ValueError(f"缺少种子预测 {b}")
        # Archived inputs were fitted with another torch build. Compare forecasts and
        # trading decisions separately in close_ensemble, keeping both baselines.


def load(stage):
    path = OUT/f"{stage}_returns.csv"
    meta = json.loads((OUT/f"{stage}_training.json").read_text(encoding="utf-8"))
    if meta["inputs"] != provenance(stage) or meta["sha256"] != compare.file_hash(path):
        raise ValueError("训练协议、归档或预测已改变，请先重训")
    rows = strategy.read(path)
    validate(stage, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGES), required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    stage = args.stage
    OUT.mkdir(exist_ok=True)
    if stage == "course":
        load("history")
        if not (OUT/"history_decision.json").is_file():
            raise RuntimeError("请先完成历史评估")
    inputs = provenance(stage)
    write_json(OUT/f"{stage}_protocol.json", inputs)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        series = list(executor.map(train_one, [(s, stage) for s in SEEDS]))
    rows = []
    for batch in zip(*series, strict=True):
        if len({r[:-1] for r in batch}) != 1:
            raise ValueError("种子间拟合日期不一致")
        rows.append({**dict(zip(("block", *FIELDS), batch[0][:-1], strict=True)),
                     **{str(s): r[-1] for s, r in zip(SEEDS, batch, strict=True)}})
    validate(stage, rows)
    path = OUT/f"{stage}_returns.csv"
    write_csv(path, rows)
    write_json(OUT/f"{stage}_training.json", {"inputs": inputs, "sha256": compare.file_hash(path),
               "python": platform.python_version(), "torch": str(tcn.torch.__version__),
               "sessions": len(rows), "fits_per_seed": len({r["fit_asof"] for r in rows})})


if __name__ == "__main__":
    main()
