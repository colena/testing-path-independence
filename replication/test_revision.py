"""Independent numerical checks of the sixth revision, with no input files."""
import math
import unittest
from statistics import NormalDist

import numpy as np

import diagnostics as diag
from functools import partial
from transport_path_test import transport_test as _transport_test, _gaussian_wide_indices

# Arithmetic tests take the supplied levels themselves as resolved.
transport_test = partial(_transport_test, levels_resolved=True)


class RevisionTests(unittest.TestCase):
    def test_shrinking_equals_prescribed_block(self):
        rng = np.random.default_rng(190)
        for m in (32, 127, 512):
            x, y = rng.normal(size=(2, m + 1))
            first = transport_test(x, y, "levy_long_shrinking", B=39, seed=13)
            second = transport_test(x, y, "levy_long_known",
                                    scale=m**(-1/8), B=39, seed=13)
            self.assertEqual(first, second)
            self.assertEqual(first.pairs, m)
            with self.assertRaises(ValueError):
                transport_test(x, y, "levy_long_shrinking", scale=1.)

    def test_wide_window(self):
        for n, m, stride in ((4096, 59, 9), (16384, 173, 10)):
            rng = np.random.default_rng(23)
            x, y = rng.normal(size=(2, n+1))
            starts = _gaussian_wide_indices(n)
            self.assertEqual(list(starts), list(n//2+stride*np.arange(m)))
            self.assertLessEqual(starts[-1]+2, n)
            result = transport_test(x, y, "gaussian_wide", B=19, seed=2, weight=2)
            self.assertEqual(result.pairs, m)
            a, b = np.diff([x, y], n=2, axis=1)[:, starts]
            a, b = a-a.mean(), b-b.mean()
            self.assertAlmostEqual(result.statistic,
                                   ((a@b)**2+2*((a*b)@(a*b)))/((a@a)*(b@b)))
        with self.assertRaises(ValueError):
            transport_test([0, 1, 2], [1, 3, 4], "gaussian_wide")

    def test_counter_overlap(self):
        m = 128
        u, v = np.zeros((2, m))
        u[:2] = (1, -1)
        v[:2] = 1
        x = np.r_[0, u.cumsum()]
        y = np.r_[0, v.cumsum()]
        coef = 2*(1-2/m)**2
        for c in (1, 2):
            result = transport_test(x, y, "levy", weight=c, B=999, seed=74)
            self.assertAlmostEqual(result.statistic, c*coef/(2*(2-4/m)))
            self.assertEqual(result.greater > 0, c == 1)
            if c == 1:
                self.assertEqual(result, transport_test(x, y, "levy", B=999, seed=74))
        self.assertAlmostEqual(diag.opposite_miss(m), 0.19503008063509172)
        q = 4*(m-2)/(m*(m-1))
        self.assertLess(1-diag.rank_tail(q), diag.opposite_miss(m))

    def test_weight_validation(self):
        x = [1, 3, 5, 4]
        for c in (0, -2, float('nan'), float('inf'), 10**400):
            with self.assertRaises(ValueError):
                transport_test(x, x, "levy", weight=c)
        for c in (True, "two", []):
            with self.assertRaises(TypeError):
                transport_test(x, x, "levy", weight=c)
        for key in ("levy_moment", "levy_long", "levy_long_shrinking"):
            with self.assertRaises(ValueError):
                transport_test(x, x, key, weight=2)

    def test_gaussian_quadrature(self):
        for h, power in enumerate((.05, .1659058674, .5021970066, .8382314401)):
            rank, analytic = diag.gaussian_power(h)
            self.assertAlmostEqual(rank, power, places=8)
            z = NormalDist().inv_cdf(.975)
            q = (math.erfc((z-h)/math.sqrt(2))+math.erfc((z+h)/math.sqrt(2)))/2
            self.assertAlmostEqual(analytic, q)

    def test_spectral_quadrature(self):
        for model, expected in (("shared_3", .1308420726), ("shared_1", .0872566134)):
            obs, perm, power = diag.spectral(model, 64)
            self.assertTrue(np.all(obs>0) and np.all(perm>0))
            self.assertAlmostEqual(power, expected, places=8)
            self.assertAlmostEqual(diag.spectral(model, 128)[2], power, places=10)


if __name__ == "__main__":
    unittest.main()
