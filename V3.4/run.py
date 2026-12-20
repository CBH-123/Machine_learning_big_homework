"""默认截止 2024 年。--review 需要先核对冻结记录，只复核一套 V3.4。"""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from diagnostics import describe, development, dump
from policy import BASE, PREVIOUS, CURRENT, decide
from strategy import Strategy
from walk import ROOT, LIMITS, save, stream

FILES = ("run.py","policy.py","strategy.py","diagnostics.py","walk.py","model.py","world.py",
         "evaluate.py","rebuild_tcn.py","tcn_core.py","early_lock.json","pilot/pressure.py",
         "pilot/adaptive.py","pilot/policy.py","pilot/rebuild_tcn.py","pilot/reproduce.py")
NAMES = (BASE,PREVIOUS,CURRENT)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def record(folder):
    return dict(development_end="2024-12-31", selected=CURRENT, baseline=BASE,
                method="Keep the original long one more session only with both forecasts, mild US decline and no veto.",
                admission="3 prior years, at least 12 events, at least 2 positive years and positive after best day removed at 5 bp extra.",
                review="Higher net at 0/5/10 bp additional slippage and no larger close drawdown at 0/5 bp. Also report gain without best session.",
                source={name:sha(ROOT/name) for name in FILES},
                inputs=[l for l in (ROOT/"inputs.sha256").read_text("ascii").splitlines()
                        if "data/year25/" not in l],
                schedule=[x["date"] for x in folder if x["v34_target"]!=x["v3_target"]])


def verdict(metrics, proof):
    a, b = metrics[CURRENT], metrics[BASE]
    diff = {k:a[k]-b[k] for k in ("net","stress_net","high_slip_net","dd","stress_dd")}
    passed = (min(diff[k] for k in ("net","stress_net","high_slip_net")) > 1e-10
              and max(diff["dd"],diff["stress_dd"]) <= 1e-10)
    robust = passed and proof["relative_ex_best_day"] > 1e-10
    return dict(review_differences=diff, review_passed=passed,
                still_ahead_without_best_day=proof["relative_ex_best_day"]>1e-10,
                review_changes=proof["changed_targets"],
                historical_candidate=CURRENT if robust else BASE,
                caveat="The review period was known in past studies. No independent proof of generalization.")


def run(out, review=False, lock=None):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("请指定新的结果目录")
    out.mkdir(parents=True,exist_ok=True)
    pilot = ROOT/"pilot/reproduce.py"
    subprocess.run([sys.executable,"-B",str(pilot),"--out",str(out.resolve())],check=True)
    plans = {part:NAMES if part!="early" else (BASE,) for part in LIMITS}
    policy = Strategy()
    stages = stream(out, plans, decide, through="year25" if review else "year24",engine=policy)
    history,bars,eligible = [],[],[]
    for name in ("early","year23","year24"):
        part,day,quotes = next(stages)
        if part != name:
            raise ValueError("分区顺序错误")
        history.extend(day)
        bars.extend(quotes)
        if part!="early":
            eligible.extend(day)
    save(out/"prior_years.csv",policy.years)
    development(out,history,bars)
    save(out/"development_checks.csv",policy.decisions)
    describe(out,"development_run",eligible,bars[-len(eligible):],("year23","year24"))
    dump(out/"frozen.json",record(eligible))
    if not review:
        return
    if not lock or (out/"frozen.json").read_bytes() != lock.read_bytes():
        raise ValueError("锁定记录或开发仓位不一致，未打开复核分区")
    part,tail,latest = next(stages)
    save(out/"annual_checks.csv",policy.decisions)
    metrics,proof = describe(out,part,tail,latest,(part,))
    result = verdict(metrics,proof)
    dump(out/"decision.json",result)
    print("历史复核通过" if result["review_passed"] else "未满足历史复核条件")
    describe(out,"comparable",eligible+tail,bars[-len(eligible):]+latest,("year23","year24","year25"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--review",action="store_true")
    parser.add_argument("--lock",type=Path,default=ROOT/"development_lock.json")
    options=parser.parse_args()
    print("结果目录",options.out,flush=True)
    run(options.out,options.review,options.lock)

