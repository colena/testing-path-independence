"""Checks of the six-vector witness, its certificate and the simulation."""
import math
import unittest
from fractions import Fraction

import numpy as np

import six_jumps as ex


class SixJumpTests(unittest.TestCase):
    def test_interval_arithmetic_and_special_angles(self):
        def encloses(interval, expected):
            self.assertLessEqual(interval.lo, expected*ex.D)
            self.assertGreaterEqual(interval.hi, expected*ex.D)
        a, b = ex.ONE.div(3), ex.ONE.div(7)
        for x in (a, -a):
            for y in (b, -b):
                sign = 1 if x.lo*y.lo > 0 else -1
                encloses(x*y, Fraction(sign, 21))
        pi = ex.atan_reciprocal(5)*16 - ex.atan_reciprocal(239)*4
        # The first 33 decimal places of pi give a separate check.
        encloses(pi, Fraction('3.141592653589793238462643383279502'))
        for k in (-12, -1, 1, 13):
            s, c = ex.trig((pi*k).div(6))
            encloses(s, {1: Fraction(1, 2), -1: Fraction(-1, 2),
                         -12: 0, 13: Fraction(1, 2)}[k])
            if k == -12:
                encloses(c, 1)
            else:
                encloses(c*c, Fraction(3, 4))

    def test_contraction_and_support(self):
        residual, error, lipschitz = ex.certify()
        self.assertLess(residual*10**15, 21*ex.D)
        self.assertLess(error*10**14, ex.D)
        self.assertLess(lipschitz*1000, 3*ex.D)
        np.testing.assert_allclose(ex.newton(), ex.CENTRE, atol=1e-13, rtol=0)
        self.assertGreater(min(ex.W), .1)
        self.assertTrue(np.all(ex.Y != 0))
        self.assertEqual(len(set(ex.Y)), 3)
        for values in ((1,) + ex.A, (1,) + tuple(map(abs, ex.C))):
            for i, x in enumerate(values):
                for y in values[:i]:
                    self.assertNotEqual(math.isqrt(x*y)**2, x*y)

    def test_six_mark_characteristic_functions(self):
        x = ex.X * np.repeat([1, -1], 3)
        y = np.r_[ex.Y, -ex.Y]
        w = np.tile(ex.W/2, 2)
        pairs = ex.FIVE + [ex.EXTRA] + ex.SIX
        for dt in (.01, 1., 2.5):
            def phi(z):
                return np.exp(dt * (np.expm1(1j*z) @ w))
            f = [phi(a*x + b*y) - phi(a*x)*phi(b*y) for a, b in pairs]
            np.testing.assert_allclose(f, ex.discrepancies(pairs, dt),
                                       atol=1e-13, rtol=0)
            np.testing.assert_allclose(f[:5], 0., atol=1e-13)
            self.assertGreater(f[5].real, .001)

    def test_permutation_scores_and_ties(self):
        rng = np.random.default_rng(411)
        for shared in (False, True):
            x, y = ex.increments(rng, 64, shared)
            orders = np.stack([np.arange(64)] + [rng.permutation(64) for _ in range(20)])
            def direct(pairs):
                return sum(abs(np.exp(1j*(a*ex.X*x + b*y[orders])).mean(axis=1)
                               - np.exp(1j*a*ex.X*x).mean()*np.exp(1j*b*y).mean())**2
                           for a, b in pairs)
            raw = np.column_stack([direct(pairs) for pairs in
                                   (ex.FIVE, ex.FIVE+[ex.EXTRA], ex.SIX)])
            np.testing.assert_allclose(ex.scores(x, y, orders), raw, atol=2e-13, rtol=0)
            self.assertTrue(np.all(ex.scores(0*x, y, orders) == 0))
            self.assertTrue(np.all(ex.scores(x, 0*y, orders) == 0))


if __name__ == '__main__':
    unittest.main()
