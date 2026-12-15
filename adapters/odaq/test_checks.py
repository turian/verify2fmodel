"""Fast comparator controls. No audio, network or scorer dependency."""
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from progress import progress
from receipt import candidate_receipt, write_receipt

from checks import LIMITS, Divergence, compare, controls


class Checks(unittest.TestCase):
    def test_full_candidate_receipt(self):
        identity = dict(source_sha="a" * 40, verifier_sha="b" * 40, run_id="12", run_attempt="2",
                        artifact_id="34", artifact_digest="c" * 64, wheel_sha256="d" * 64,
                        sdist_sha256="e" * 64, mode="private", unrelated="withheld row")
        errors = dict.fromkeys(LIMITS, 0.0)
        counts = dict(trials=210, unique=194, references=22, frames=100, max_abs=errors)
        def receipt(actual=identity["wheel_sha256"], aggregate=counts):
            return candidate_receipt(identity, actual, "f" * 64, {"python": "3.12"}, aggregate, errors)
        for changed, expected in [(dict(trials=4, unique=4), "full original coverage"),
                                  (dict(unique=193), "full original coverage"),
                                  (dict(references=21), "full original coverage"),
                                  (dict(max_abs={}), "aggregate error fields"),
                                  (dict(max_abs=errors | {"raw": 1.0}), "raw")]:
            with self.subTest(changed=changed), self.assertRaisesRegex(Divergence, expected):
                receipt(aggregate=counts | changed)
        with self.assertRaisesRegex(Divergence, "installed wheel digest"):
            receipt(actual="0" * 64)
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            summary, outputs = (Path(folder) / name for name in ("summary", "outputs"))
            record = receipt()
            write_receipt(record, summary, outputs)
            line = summary.read_text().split("```json\n", 1)[1].split("\n```", 1)[0]
            self.assertEqual(json.loads(line), record)
            self.assertNotIn("withheld row", line)
            expected = hashlib.sha256((line + "\n").encode()).hexdigest()
            self.assertEqual(outputs.read_text(), f"receipt_sha256={expected}\n")

    def test_phase_estimates(self):
        groups = [[{"samples_per_channel": n, "id": "private"} for n in sizes]
                  for sizes in ([10, 10, 10, 10], [30, 30])]
        for parallel, offset, seconds in [(False, 0, 3), (True, 4, 6)]:
            with self.subTest(parallel=parallel), redirect_stdout(StringIO()) as out:
                batches = progress(iter(groups), "phase", completed=offset, parallel=parallel,
                                   clock=iter([40, 42, 47]).__next__, utc=lambda: 86399)
                self.assertEqual(list(batches), groups)
                start, halfway, end = out.getvalue().splitlines()
                self.assertIn(f"{offset}/{offset + 6}", start)
                self.assertIn(f"{offset + 4}/{offset + 6} | elapsed 00:00:02", halfway)
                self.assertIn("120.00 pairs/min", halfway)
                self.assertIn(f"remaining ~00:00:0{seconds}", halfway)
                self.assertIn(f"ETA 1970-01-02 00:00:0{seconds - 1} UTC", halfway)
                self.assertIn(f"{offset + 6}/{offset + 6} | elapsed 00:00:07 | phase finished", end)
                self.assertNotIn("private", out.getvalue())

    def test_failed_group_never_counts(self):
        with redirect_stdout(StringIO()) as out:
            groups = [[{"samples_per_channel": 42}]] * 2
            with self.assertRaisesRegex(RuntimeError, "stop"):
                for n, _ in enumerate(progress(groups, "test", clock=lambda: 0)):
                    if n == 1:
                        raise RuntimeError("stop")
            self.assertIn("1/2 | elapsed 00:00:00 | estimating", out.getvalue())
            self.assertNotIn("2/2", out.getvalue())

    def test_comparison(self):
        row = dict.fromkeys(LIMITS, 0.0) | dict(
            pair=("ref", "test"), bounds=[0, 2047], warmup=0, stored=[0, 1],
            reads=[[0, 0, 0], [1024, 1024, 1]], padding=1024, detected=[True, False])
        self.assertEqual(compare(row, row), dict.fromkeys(LIMITS, 0.0))
        controls(row, row | {"pair": ("ref", "other")})
        for key, value in dict(warmup=1, bounds=[1, 2047], reads=row["reads"][1:],
                               padding=0, detected=[False, True], raw=1e-12,
                               clipped=float("nan"), avg_mod_diff_1b=2e-8, adb_b=2e-9).items():
            with self.subTest(key=key), self.assertRaises(Divergence):
                compare(row, row | {key: value})


if __name__ == "__main__":
    unittest.main()
