"""只读校验与打包共用的文件清单。只允许快照中的文件进入交付包。"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "11 月 20 号第二版主方案"
V3 = ROOT / "十二月十九号 V3版本"
REPORTS = {
    "V2": ROOT / "paper/创业板指数增强研究_修订版.pdf",
    "V3": V3 / "report/创业板指数增强_滚动预测与回测.pdf",
}
FROZEN = ROOT / "V3.7_冻结考核"
SERIES = [ROOT / f"V3.{i}" for i in range(1, 8)]
HISTORY = SERIES[1:]


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path, *, normalize=False):
    data = path.read_bytes()
    if normalize and path.suffix not in {".png", ".pdf"}:
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def check_hash(path, expected, *, normalize=False):
    require(path.is_file() and path.resolve() == path, f"缺失或路径异常 {path}")
    require(digest(path, normalize=normalize) == expected, f"校验值不符 {path}")


def manifest(path, folder, *, normalize=False):
    files = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        item = folder / name
        require(not Path(name).is_absolute() and item.resolve().is_relative_to(folder)
                and item not in files, f"重复或越界的清单项 {name}")
        check_hash(item, expected, normalize=normalize)
        files.add(item)
    require(files, f"空清单 {path}")
    return files


def snapshot(folder):
    """返回已逐一校验的文件。V2 早期文本在不同平台使用不同换行。"""
    pins = read_json(ROOT / "maintenance/snapshots.json")
    if folder == V2:
        index = ROOT / "maintenance/v2.sha256"
        check_hash(index, pins[index.relative_to(ROOT).as_posix()])
        files = manifest(index, ROOT, normalize=True)
        require(REPORTS["V2"] in files and all(
            p.is_relative_to(V2) or p == REPORTS["V2"] for p in files
        ), "第二版交付范围异常")
        return files
    index = folder / "SHA256SUMS.txt"
    check_hash(index, pins[index.relative_to(ROOT).as_posix()])
    return manifest(index, folder) | {index}


def check_frozen():
    pins = read_json(ROOT / "maintenance/snapshots.json")
    for path in [FROZEN / "protocol.json", FROZEN / "result/hashes.json"]:
        check_hash(path, pins[path.relative_to(ROOT).as_posix()])
    protocol = read_json(FROZEN / "protocol.json")["protocol"]
    require(protocol["training_through"] == "2025-10-09" and protocol["rule"] == "stable",
            "V3.7 冻结配置不符")
    check_hash(FROZEN / "check_result.py", protocol["ledger_checker"])
    check_hash(FROZEN / "assess.py", protocol["runner"])
    check_hash(SERIES[-1] / "SHA256SUMS.txt", protocol["snapshot"])
    check_hash(SERIES[-1] / "frozen.json", protocol["v37_lock"])
    for name, expected in protocol["source"].items():
        check_hash(SERIES[-1] / name, expected)
