"""Regression tests for resolution checks and the direct observation API."""
import math
import unittest

import numpy as np

from transport_path_test import UnresolvedVariationError, transport_test


FIRST = (
    ("levy", {}), ("levy_moment", {}), ("levy_long", {}),
    ("levy_long_eight", {}), ("levy_long_residue", {}),
    ("levy_long_shrinking", {}), ("levy_long_unpaired", {}),
    ("levy_long_unpaired_grid", {}), ("levy_long_random", {}),
    ("levy_long_known", {"scale": .25}),
    ("levy_long_single", {"frequency": (.75, -.5)}),
)
SECOND = ("gaussian", "gaussian_wide", "integrated_levy")


class ResolutionTests(unittest.TestCase):
    def test_unresolved_ordinary_and_integrated_drift(self):
        t = np.arange(1001) / 1000
        for mode, x, kind, bad, exact, score in (
            ("levy", t, "increments", np.diff(t),
             np.full(1000, 1/1000), 1.1484614554),
            ("integrated_levy", t*t/2, "filtered", np.diff(t*t/2, n=2)[::2],
             np.full(500, 1/1000**2), 1.0148567614),
        ):
            with self.subTest(model=mode):
                with self.assertRaisesRegex(UnresolvedVariationError, kind):
                    transport_test(x, x, mode, B=99, seed=10, levels_resolved=True)
                # Deliberate misuse to reproduce the original rejection.
                old = transport_test(bad, bad, mode, B=99, seed=10, input_kind=kind)
                self.assertAlmostEqual(old.statistic, score, places=9)
                self.assertLess(old.pvalue, .005)
                tied = transport_test(exact, exact, mode, B=99, seed=10, input_kind=kind)
                self.assertEqual((tied.statistic, tied.equal, tied.greater), (0, 100, 0))
                self.assertEqual(tied.pvalue, np.random.default_rng(10).random())

    def test_exact_dyadic_level_ties(self):
        t = np.arange(129) / 128
        for mode, x in (("levy", t), ("integrated_levy", t*t/2)):
            result = transport_test(x, x, mode, B=99, seed=10, levels_resolved=True)
            self.assertEqual((result.statistic, result.greater, result.equal),
                             (0, 0, 100))
            self.assertEqual(result.pvalue, np.random.default_rng(10).random())

    def test_second_column_checked_before_randomization(self):
        t = np.arange(1001) / 1000
        for mode, options in FIRST:
            with self.subTest(model=mode):
                gen = np.random.default_rng(1)
                with self.assertRaisesRegex(UnresolvedVariationError, r"y: increments"):
                    transport_test(t*t, t, mode, B=3, seed=gen, levels_resolved=True, **options)
                self.assertEqual(gen.random(), np.random.default_rng(1).random())

    def test_selected_second_differences_and_original_precision(self):
        for dtype in (np.float16, np.float32):
            t = np.arange(1001, dtype=dtype) / dtype(1000)
            with self.assertRaises(UnresolvedVariationError):
                transport_test(t, t, "levy", B=5, levels_resolved=True)
        # Large variation outside both Gaussian windows must not conceal
        # rounding errors inside the windows.
        t = np.arange(1001, dtype=np.float32) / np.float32(1000)
        t[1] = 1.
        for mode in ("gaussian", "gaussian_wide"):
            with self.assertRaisesRegex(UnresolvedVariationError, "filtered"):
                transport_test(t, t, mode, B=5, levels_resolved=True)

    def test_small_resolved_signals_survive_scaling(self):
        a = np.array([0., 1., 3., 1., 0.])
        expected = transport_test(a, a, "levy", B=99, seed=3, levels_resolved=True)
        self.assertGreater(expected.statistic, 0)
        for exponent in (-1022, -250, 500, 1022):
            b = np.ldexp(a, exponent)
            self.assertEqual(transport_test(b, b, "levy", B=99, seed=3, levels_resolved=True), expected)

    def test_perturbation_screen_is_not_zero_imputation(self):
        t = np.arange(1001) / 1000
        t[798] += 2.**-52
        with self.assertRaises(UnresolvedVariationError):
            transport_test(t, t, "levy", B=5, levels_resolved=True)
        t[798] += 2.**-46
        self.assertGreater(transport_test(t, t, "levy", B=5, levels_resolved=True).statistic, 1)


class DirectReadingsTests(unittest.TestCase):
    def test_increments_match_level_interface(self):
        x, y = np.random.default_rng(701).normal(size=(2, 65))
        for mode, options in FIRST:
            with self.subTest(model=mode):
                expected = transport_test(x, y, mode, B=17, seed=55, levels_resolved=True, **options)
                result = transport_test(np.diff(x), np.diff(y), mode, B=17,
                                        input_kind="increments", seed=55, **options)
                self.assertEqual(result, expected)

    def test_filtered_input_no_double_differencing_or_thinning(self):
        n = 4096
        x, y = np.random.default_rng(702).normal(size=(2, n+1))
        for mode in SECOND:
            if mode == "gaussian":
                m = math.floor(n**.4)
                starts = n//2 + math.ceil(m**.25)*np.arange(m)
            elif mode == "gaussian_wide":
                m = math.floor(n/math.log(n)**2)
                starts = n//2 + math.ceil(math.log(n))*np.arange(m)
            else:
                starts = slice(None, None, 2)
            dx, dy = np.diff(x, n=2)[starts], np.diff(y, n=2)[starts]
            expected = transport_test(x, y, mode, weight=2, B=17, seed=55, levels_resolved=True)
            result = transport_test(dx, dy, mode, weight=2, B=17, seed=55,
                                    input_kind="filtered")
            self.assertEqual(result, expected)
            self.assertEqual(result.pairs, len(dx))
        # An odd number of supplied disjoint differences is valid.
        result = transport_test([1, 2, 1], [3, 4, 5], "integrated_levy",
                                input_kind="filtered", B=9)
        self.assertEqual(result.pairs, 3)

    def test_reject_mislabelled_or_invalid_direct_data(self):
        a = [0, 1, 2]
        for mode in ("levy", "levy_long", "levy_moment", *SECOND):
            invalid = "increments" if mode in SECOND else "filtered"
            for kind in (invalid, None, True, "other", np.array(["levels"])):
                with self.assertRaisesRegex(ValueError, "input_kind"):
                    transport_test(a, a, mode, input_kind=kind, B=5)
        for x, y in (([1], [1]), (a, [1, 2]), (a, [0, 2, np.nan]),
                     (a, [1, 2, 3j]), (a, np.ma.array(a, mask=[0, 1, 0]))):
            with self.assertRaises(ValueError):
                transport_test(x, y, "levy", input_kind="increments", B=5)


if __name__ == "__main__":
    unittest.main()
