"""冻结训练与决策代码、历史数据、候选清单和胜出配置。摘要用于发现意外变更。"""
from dataclasses import asdict
import json
from pathlib import Path

from experiments.overnight_reversal import market
from settings import PROJECT_ROOT
from . import data, development, selection, strategy

LOCK = "frozen.json"
TABLES = ("history_forecasts.csv", "history_fits.csv", "validation_ranking.csv",
          "validation_signals.csv", "screen_history.csv", "omit_period.csv", "protocol.json")


def code_hashes():
    names = ["features.py", "settings.py", "market_data.py", "tcn.py", "utility.py", "backtest.py"]
    for folder, stems in [
        ("locked_walk", "data inputs learn strategy selection development freeze replay"),
        ("overnight_reversal", "account base market signals"),
        ("relative_reversal", "screen indicators snapshot"),
    ]:
        names.extend(f"experiments/{folder}/{s}.py" for s in stems.split())
    return {name: market.digest(PROJECT_ROOT / name) for name in names}


def authorize(folder, history=data.HISTORY):
    if (folder / LOCK).exists():
        raise FileExistsError("已有冻结记录，请使用独立输出目录")
    prior = data.history(history)
    policy, results, picks = selection.select(folder, prior)
    market.write_json(folder / "protocol.json", strategy.protocol())
    record = {
        "version": 1, "last_history_day": str(prior[0][-1]["date"]),
        "first_target": data.FIRST, "last_target": data.LAST,
        "decision": asdict(policy), "code": policy.code, "world": picks,
        "top_validation_row": results, "history": data.fingerprints(history),
        "source": code_hashes(), "selection": {k: market.digest(folder / k) for k in TABLES},
    }
    market.write_json(folder / LOCK, record)
    fingerprint = market.digest(folder / LOCK)
    (folder / "frozen.sha256").write_text(fingerprint+"\n", encoding="ascii", newline="\n")
    print(f"历史排名首位 {policy.code} | 截止 {record['last_history_day']} | SHA-256 {fingerprint}")
    return record


def select(folder, count, history=data.HISTORY):
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("请使用空的选模目录，旧结果会保留")
    market.write_json(folder / "protocol.json", strategy.protocol())
    original = (data.fingerprints(history), code_hashes())
    development.train_history(folder, count, history)
    if original != (data.fingerprints(history), code_hashes()):
        raise ValueError("选模过程中数据或代码变化")
    return authorize(folder, history)


def verify(folder, history=data.HISTORY):
    folder = Path(folder)
    fingerprint = market.digest(folder / LOCK)
    if fingerprint != (folder / "frozen.sha256").read_text(encoding="ascii").strip():
        raise ValueError("冻结文件校验失败")
    record = json.loads((folder / LOCK).read_text(encoding="utf-8"))
    if (record["history"] != data.fingerprints(history) or record["source"] != code_hashes()
            or record["selection"] != {k: market.digest(folder / k) for k in TABLES}):
        raise ValueError("交易规则、历史数据或选模输出已变化，审核未通过")
    if (record["last_history_day"], record["first_target"], record["last_target"]) != (
            data.CUTOFF, data.FIRST, data.LAST):
        raise ValueError("考核日期不一致")
    if json.loads((folder / "protocol.json").read_text(encoding="utf-8")) != strategy.protocol():
        raise ValueError("候选与初始约定不符")
    policy = strategy.Policy(**record["decision"])
    first = market.read_csv(folder / "validation_ranking.csv")[0]
    if (policy.code != record["code"] or policy.code != first["code"] or first["validation_rank"] != "1"
            or len(record["world"]) != (strategy.RISK_ASSETS if policy.filter_world else 0)):
        raise ValueError("考核必须采用历史排名首位的配置")
    return policy, record["world"], fingerprint
