"""从已验证的第二版或 V3 归档生成交付包。不会运行任何交易程序。"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import sys
from urllib.parse import quote, unquote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from maintenance.archive import ROOT, REPORTS, V2, V3, require, snapshot

VERSIONS = {"V2": V2, "V3": V3}
ARCHIVE_URL = ("https://github.com/CBH-123/Machine_learning_big_homework/blob/"
               "e4ca06973dc26d66e5f3e8f312db3c7e624a6451/")


def delivery_bytes(path):
    """仅调整第二版包内说明中指向仓库其他目录的资料链接。"""
    if path.suffix != ".md" or not path.is_relative_to(V2):
        return path.read_bytes()

    def reference(match):
        url = match.group(1)
        target = (path.parent / unquote(url)).resolve()
        if target.is_relative_to(V2):
            return match.group()
        return "](" + ARCHIVE_URL + quote(target.relative_to(ROOT).as_posix()) + ")"

    return re.sub(r"\]\((\.\./[^)\n]+)\)", reference, path.read_bytes().decode("utf-8")).encode("utf-8")


def content(version, report=None):
    folder = VERSIONS[version]
    files = snapshot(folder)
    original = REPORTS[version]
    require(original in files, "清单缺少配套论文")
    pdf = (report or original).read_bytes()
    require(pdf.startswith(b"%PDF-") and b"%%EOF" in pdf[-1024:], "请提供有效的 PDF 文件")
    # 保留 V3 内部原始 PDF，使原来的 SHA256SUMS.txt 在解压后仍然有效。
    entries = {path.relative_to(ROOT).as_posix(): delivery_bytes(path)
               for path in sorted(files) if path.is_relative_to(folder)}
    entries["课程报告.pdf"] = pdf
    if version == "V3":
        command = "python -B verify.py"
        note = "该命令仅用标准库校验存档。report/ 下为原件，提交请使用外层课程报告.pdf。"
    else:
        command = "python -m pip install -r requirements.txt"
        note = ("安装后如需复现实验，可运行 python run.py --out .cache/replay。"
                "此命令会回放考核期信号，日常检查无需执行。")
    guide = (f"创业板指数增强课程作业 {version}\n"
             f"请先核对外层课程报告.pdf 的姓名、学号及版本。\n"
             f"解压后使用 Python 3.12，进入 {folder.name} 目录，详见目录内 README.md。\n"
             f"{command}\n{note}\n"
             "根目录 SHA256SUMS.txt 记录除自身外所有文件的 SHA-256。\n")
    entries["提交说明.txt"] = guide.encode("utf-8-sig")
    entries["SHA256SUMS.txt"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(entries.items())
    ).encode("utf-8")
    return entries


def build(version, output, report=None):
    require(output.suffix.lower() == ".zip", "目标文件扩展名须为 .zip")
    if output.exists():
        raise FileExistsError(f"文件已存在，请另选 --out 路径 {output}")
    entries = content(version, report)
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(buffer) as archive:
        require(len(archive.namelist()) == len(entries), "压缩包条目数不符")
        for name, data in entries.items():
            require(archive.read(name) == data, f"压缩包校验失败 {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(buffer.getbuffer())
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, choices=VERSIONS)
    parser.add_argument("--out", type=Path, help="新 ZIP 文件，默认写入 dist 目录")
    parser.add_argument("--report", type=Path, help="与所选版本匹配的已署名 PDF 副本")
    args = parser.parse_args()
    output = args.out or ROOT / "dist" / f"coursework-{args.version}.zip"
    count = build(args.version, output, args.report)
    print(f"{output} 已核对 {count} 个文件。提交前请确认报告版本及姓名、学号。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"打包失败：{error}")
