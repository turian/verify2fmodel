"""Synthetic records only. No network or production traces."""
from pathlib import Path
import tempfile
import unittest

from records import pairs, read_record


class RecordTest(unittest.TestCase):
    def setUp(self):
        case = {"reference": "r", "test": "t"}
        self.manifest = {"cases": [case], "sha256": {"r": "a", "t": "b"}}
        self.arm = {**case, "earlier_start": {"first": 6, "last": 8},
                    "historical": {"first": 7, "last": 8, "feature_bits": ["x", "y"]}}
        self.anchor = {**case, "original_reducer_bits": ["x", "y"],
                       "instrumented_bits": ["x", "y"], "raw": 101.0}
        self.header = "case frame mt_left mt_right wt_left wt_right pc qc\n".replace(" ", "\t")

    def extract(self, frames):
        table = self.header + "".join(f"0\t{k}\t0\t0\t0\t0\t{k:016x}\t0\n" for k in frames)
        return list(pairs(self.manifest, [self.arm], [self.anchor], table))

    def test_exclude_earlier_start_and_require_exact_order(self):
        self.assertEqual(self.extract([6, 7, 8]), [(7, 1, 101.0, ["0000000000000007", "0000000000000008"])])
        for frames in ([7, 8], [6, 8, 7], [6, 7, 7], [6, 7], [6, 7, 8, 8]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                self.extract(frames)

    def test_reject_inconsistent_observer(self):
        self.anchor["instrumented_bits"][0] = "z"
        with self.assertRaisesRegex(ValueError, "instrumented"):
            self.extract([6, 7, 8])

    def test_require_exact_blob(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            oid = "ce013625030ba8dba906f756967f9e9ca394464a"  # Git blob for hello + LF
            (root / "sample").write_bytes(b"hello\n")
            self.assertEqual(read_record(root, "sample", 6, oid), b"hello\n")
            (root / "sample").write_bytes(b"jello\n")
            with self.assertRaisesRegex(ValueError, "Wrong Git blob"):
                read_record(root, "sample", 6, oid)


if __name__ == "__main__":
    unittest.main()
