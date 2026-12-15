"""Offline controls for mixed-condition ODAQ summaries. We use exact binary offsets."""
import unittest

from checks import Divergence, cpu_summary, identity, original_summary


def offsets(modulation=0, adb=0, raw=0, clipped=0):
    unit = 2 ** -35
    return dict(avg_mod_diff_1b=modulation * unit, adb_b=adb * unit,
                raw=raw * unit, clipped=clipped * unit)


class Conditions(unittest.TestCase):
    def setUp(self):
        self.rows, self.expected, self.actual = [], {}, {}
        labels = ["DE", "LP", "PE", "SH", "TM", "UN"] * 28 + ["DE"] * 42
        for n, label in enumerate(labels):
            pcm = n % 194
            key = f"{label}_private/{n}"
            pair = dict(id=key, reference_sha256=f"ref-{pcm % 22}", estimate_sha256=f"test-{pcm}")
            self.rows.append(pair)
            gate = dict(pair=identity(pair), bounds=[0, 2047], warmup=0, stored=[0, 1],
                        reads=[[0, 0, 0], [1024, 1024, 1]], padding=1024, detected=[True, False])
            scores = dict(avg_mod_diff_1b=1.5, adb_b=2.5, raw=102.0 if pcm == 0 else 50.0,
                          clipped=100.0 if pcm == 0 else 50.0)
            self.expected[identity(pair)] = gate | scores
            self.actual[key] = dict(decisions=gate, scalar=scores.copy(), batch=scores.copy())

    def shift(self, index, scalar, batch):
        row = self.actual[self.rows[index]["id"]]
        for mode, changes in (("scalar", scalar), ("batch", batch)):
            for field, difference in changes.items():
                row[mode][field] += difference

    def test_mixed_conditions_and_repeated_pcm(self):
        # LP trial 1 and DE trial 195 share one original, with different candidate errors.
        self.assertEqual(identity(self.rows[1]), identity(self.rows[195]))
        self.shift(0, offsets(2, 4, -9, 0), offsets(1, 7, 1, 0))
        self.shift(1, offsets(-5, 0, 6, 6), offsets(-4, -3, 2, 2))
        self.shift(195, offsets(-1, -4, 3, 3), offsets(-8, 1, 1, 1))
        cpu = cpu_summary(self.rows, self.actual, full=True)
        result = original_summary(self.rows, self.expected, self.actual, "full", cpu=cpu)
        counts = dict(DE=70, LP=28, PE=28, SH=28, TM=28, UN=28)
        unchanged = {label: offsets() for label in ("PE", "SH", "TM", "UN")}
        between = dict(DE=offsets(7, 5, 10, 2), LP=offsets(1, 3, 4, 4), **unchanged)
        original = dict(DE=offsets(8, 7, 9, 3), LP=offsets(5, 3, 6, 6), **unchanged)
        self.assertEqual(cpu, dict(by_condition=counts, max_abs=offsets(7, 5, 10, 4),
                                   max_abs_by_condition=between))
        self.assertEqual(result, dict(trials=210, unique=194, references=22, frames=420,
                                      by_condition=counts, max_abs=offsets(8, 7, 9, 6),
                                      max_abs_by_condition=original, cpu_max_abs_by_condition=between))

    def test_partial_reports_keep_only_counts_and_overall_errors(self):
        self.shift(1, offsets(3), offsets(-2))
        rows = self.rows[:4]
        expected = {identity(row): self.expected[identity(row)] for row in rows}
        counts = dict(DE=1, LP=1, PE=1, SH=1)
        self.assertEqual(cpu_summary(rows, self.actual, full=False),
                         dict(by_condition=counts, max_abs=offsets(5)))
        self.assertEqual(original_summary(rows, expected, self.actual, "pilot"),
                         dict(trials=4, unique=4, references=4, frames=8,
                              by_condition=counts, max_abs=offsets(3)))

    def test_wrong_cohort_and_unsafe_label(self):
        pair = self.rows[0]
        for key, reason in (("LP_private/moved", "condition coverage"),
                            ("private-identifier", "unexpected trial condition")):
            rows = [pair | dict(id=key), *self.rows[1:]]
            actual = self.actual | {key: self.actual[pair["id"]]}
            with self.subTest(key=key), self.assertRaisesRegex(Divergence, reason) as error:
                cpu_summary(rows, actual, full=True)
            self.assertNotIn("private", str(error.exception))

    def test_empty_groups(self):
        with self.assertRaisesRegex(Divergence, "^empty trial group$"):
            cpu_summary([], {}, full=False)
        with self.assertRaisesRegex(Divergence, "^empty trial group$"):
            original_summary([], {}, {}, "pilot")

    def test_first_divergence_stays_anonymous(self):
        self.shift(1, offsets(), offsets(adb=100))
        with self.assertRaisesRegex(Divergence, "^pilot row 2 batch adb_b$") as error:
            original_summary(self.rows, self.expected, self.actual, "pilot")
        self.assertEqual(error.exception.operands, (2.5, 2.5 + 100 * 2 ** -35))
        row = self.actual[self.rows[1]["id"]]
        row["batch"]["adb_b"] = float("nan")
        with self.assertRaisesRegex(Divergence, "^CPU row 2 scalar/batch adb_b$"):
            cpu_summary(self.rows, self.actual, full=True)


if __name__ == "__main__":
    unittest.main()
