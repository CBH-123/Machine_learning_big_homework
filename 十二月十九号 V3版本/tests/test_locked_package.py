"""V3 的交付边界。纯历史运行不能预装任何答案。"""
import hashlib
from pathlib import Path
import tempfile
import unittest

import verify


class PackageTests(unittest.TestCase):
    def test_history_has_four_inputs_no_selection_or_exam(self):
        files = verify.inputs("history")
        self.assertEqual(len([n for n in files if n.endswith(".csv")]), 4)
        self.assertTrue(all("/history/" in n or n.endswith(".py") for n in files))
        self.assertFalse(any("outputs/" in n or "/exam/" in n or "/locked_review/" in n for n in files))
        self.assertIn("experiments/locked_walk/selection.py", files)

    def test_replica_directory_gets_no_predictions(self):
        files = verify.inputs("replay")
        self.assertEqual(len(files), 10)
        self.assertEqual(sum(n.endswith(".csv") for n in files), 8)
        self.assertIn("outputs/locked_walk/selection/frozen.json", files)
        self.assertIn("experiments/locked_review/replica.py", files)
        self.assertFalse(any("course/" in n for n in files))

    def test_manifest_rejects_changed_input_and_bad_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            f = root / "index.csv"
            f.write_bytes(b"date\n")
            sha = hashlib.sha256(f.read_bytes()).hexdigest()
            manifest = root / "SHA256SUMS.txt"
            manifest.write_text(f"{sha}  index.csv\n", encoding="utf-8")
            self.assertEqual(verify.check(root), 1)
            f.write_bytes(b"date,price\n")
            with self.assertRaises(ValueError):
                verify.check(root)
            manifest.write_text(f"{sha}  ../index.csv\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify.check(root)
