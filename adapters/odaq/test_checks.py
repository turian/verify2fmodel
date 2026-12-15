"""Fast comparator controls. No audio, network or scorer dependency."""
import unittest

from checks import LIMITS, Divergence, compare, controls


class Checks(unittest.TestCase):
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
