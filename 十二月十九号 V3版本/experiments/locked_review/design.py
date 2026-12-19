"""本轮只保存 93.99% 冻结方案之外的历史对照试验设计，不改原始策略。"""
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT/"outputs/locked_review"
BASE = "ridge-15bp-etf-v63-on"
BASE_SHA = "dc35ec68cfbe267abb0f4a9af2cc3f71dfece99d8fbb5a63c6e4c23804fde27a"
END = "2025-10-09"
SELECTION = ROOT/"outputs/locked_walk/selection"
HISTORY = ROOT/"data/auxiliary/locked_walk/history"
FIELDS = ("ridge", "utility", "gate", "etf_z", "index", "sector", "style", "rank", "volume63")
N, PERIOD = 504, 20
ALPHA = .50
FEE, STRESS = .0005, .0005


@dataclass(frozen=True)
class Rule:
    price_share: float
    entry_bp: int
    add_open: bool
    adverse: bool

    @property
    def name(self):
        if self == REFERENCE:
            return BASE
        return f"m{int(100*self.price_share):03d}-b{self.entry_bp:02d}-o{int(self.add_open)}-a{int(self.adverse)}"


REFERENCE = Rule(0., 15, False, False)
RULES = tuple(Rule(*row) for row in product((0., .5, 1.), (5, 10, 15), (False, True), (False, True)))
PROTOCOL = {
    "primary": BASE, "primary_freeze": BASE_SHA, "status": "Previously observed course remains retrospective.",
    "purpose": "Check additional historical merit. No replacement based on known evaluation returns.",
    "history_cutoff": END, "first_two": ["2023", "2024"], "forward_check": ["2025-01-01", END],
    "inputs": FIELDS,
    "stack": "Regress previous close to this close and this open to next open, independently on 504 fully "
             "matured prior walk-forward outputs. Never take an unfinished price label. Standardize using the "
             "training subset only. Clip X to ±4, target simple returns to ±5%. Ridge penalty 0.50 times n.",
    "window": N, "period": PERIOD, "alpha_fraction": ALPHA, "fee": FEE, "extra_slip": STRESS,
    "cases": [dict(name=r.name, **asdict(r)) for r in RULES],
    "hypotheses": ["Blending a market-aware model can improve the price forecast.",
                   "A new open-to-open signal above 0.20% and positive price score may add tradable upside.",
                   "Do not take any buy signal when both added predictions are below -0.25%."],
    "preserve": "Original price trigger uses the blended predicted return > entry_bp with utility >0.5. "
                "Keep old triggers and all old vetoes, optional changes as above. Same clock, fees and account.",
    "nomination": "Only 2023 and 2024, each starting flat. Exclude the reference from contenders. In each year, "
                  "stressed return may not trail reference by over 0.03, worse of two stressed drawdowns no "
                  "larger than reference, mean stressed net gain >=0.03, plain mean net gain >=0.03, "
                  "pooled close MAE <=1.01 times the reference, total round trips <=1.10 times reference. "
                  "Rank by 0.5 mean + 0.5 worst stressed log growth minus 0.5 maximum stressed drawdown, "
                  "then fewer trades, smaller worst DD, name. Nominate at most one. Do not backfill on failure.",
    "promotion": "Compare just nominee and reference on remaining 2025 pre-course data. Require no lower "
                 "net or stressed return and no larger stressed drawdown, no greater MAE than prior close. "
                 "Also require >=0.05 extra cumulative net, no worse cumulative daily drawdown and no "
                 "deterioration in net excluding each strategy's single best trip over all 668 days. "
                 "If no nominee or any requirement fails, stop at the historical stage. Remain with reference. "
                 "Only one development-qualified alternative may be evaluated for description. "
                 "Never change the main version using the 2025–26 result.",
    "no_retuning": "36 fixed candidates including reference. No tuning or grid extensions after results.",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write(path, info):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def design():
    return dict(code=sha(__file__), plan=json.loads(json.dumps(PROTOCOL)))


if __name__ == "__main__":
    write(HOME/"design.json", dict(registered_utc=now(), **design()))
