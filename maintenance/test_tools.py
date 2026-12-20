"""所有破坏性测试只改动临时目录中的样本。"""
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from maintenance.archive import REPORTS, V2, V3, manifest
from maintenance.audit import check_dates, check_v3_ledger
from package_coursework import ARCHIVE_URL, build


class ToolTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_manifest_rejects_changed_file(self):
        item = self.root / "sample"
        item.write_bytes(b"old")
        index = self.root / "manifest"
        index.write_text(f"{sha256(b'old').hexdigest()}  sample\n", encoding="utf-8")
        self.assertEqual(manifest(index, self.root), {item})
        item.write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "校验值不符"):
            manifest(index, self.root)

    def test_manifest_rejects_escape(self):
        index = self.root / "manifest"
        index.write_text("bad  ../sample", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "越界"):
            manifest(index, self.root)

    def test_boundary_checks_every_row(self):
        for name, bad in [("index.csv", "2025-10-10"), ("world.csv", "2025-10-09"),
                          ("us.csv", "2025-10-09")]:
            path = self.root / name
            path.write_text(f"date\n{bad}\n2025-10-07\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, bad):
                check_dates(path)

    def test_rejects_same_day_training(self):
        path = self.root / "tcn.csv"
        path.write_text("date,trained_through\n2023-01-04,2023-01-04\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "训练日期"):
            check_dates(path)

    def test_t_plus_one(self):
        source = V3 / "outputs/locked_walk/course"
        for name in ("daily.csv", "summary.json"):
            shutil.copyfile(source / name, self.root / name)
        lines = (source / "orders.csv").read_text(encoding="utf-8-sig").splitlines()
        lines[1] = lines[1].replace(",BUY,", ",SELL,")
        (self.root / "orders.csv").write_text("\n".join(lines), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"T\+1"):
            check_v3_ledger(self.root)

    def test_delivery(self):
        for version, folder in (("V2", V2), ("V3", V3)):
            target = self.root / (version + ".zip")
            build(version, target)
            with ZipFile(target) as archive:
                names = set(archive.namelist())
                self.assertEqual(archive.read("课程报告.pdf"), REPORTS[version].read_bytes())
                self.assertIn(folder.name + "/requirements.txt", names)
                if version == "V2":
                    self.assertIn(ARCHIVE_URL.encode(), archive.read(folder.name + "/README.md"))
                self.assertTrue(any(n.startswith(folder.name + "/data/") for n in names))
                self.assertTrue(all(n.startswith(folder.name + "/") or n in
                                    {"课程报告.pdf", "提交说明.txt", "SHA256SUMS.txt"} for n in names))
                self.assertFalse(any(".cache/" in n or "__pycache__/" in n for n in names))
                verified = set()
                for line in archive.read("SHA256SUMS.txt").decode().splitlines():
                    digest, name = line.split("  ", 1)
                    self.assertEqual(digest, sha256(archive.read(name)).hexdigest())
                    verified.add(name)
                self.assertEqual(verified, names - {"SHA256SUMS.txt"})
            with self.assertRaises(FileExistsError):
                build(version, target)

    def test_report_copy_preserves_v3_original(self):
        copy = self.root / "copy.pdf"
        copy.write_bytes(REPORTS["V3"].read_bytes() + b"\n")
        target = self.root / "copy.zip"
        build("V3", target, copy)
        with ZipFile(target) as archive:
            self.assertEqual(archive.read("课程报告.pdf"), copy.read_bytes())
            self.assertEqual(archive.read(V3.name + "/report/" + REPORTS["V3"].name),
                             REPORTS["V3"].read_bytes())

    def test_invalid_report(self):
        bad = self.root / "bad.pdf"
        bad.write_bytes(b"not a PDF")
        target = self.root / "bad.zip"
        with self.assertRaisesRegex(ValueError, "PDF"):
            build("V3", target, bad)
        self.assertFalse(target.exists())
